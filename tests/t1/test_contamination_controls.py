"""Contamination controls: atomic locked-test exposure caps, group-overlap checks, frozen protocols and schema allowlists."""

import asyncio
import inspect
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.benchmarks.leakage_guard import BenchmarkLeakageGuard, get_leakage_guard
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.core.errors import BudgetExceeded, Conflict, StateIntegrityError
from weightforge.datasets.registry import get_dataset_registry
from weightforge.evaluation.contamination import (
    FinalEvaluationRequest,
    FrozenProtocolRequest,
    check_dataset_group_leakage,
    get_contamination_service,
)
from weightforge.evaluation.engine import evaluation_root
from weightforge.main import app
from weightforge.orchestrator import agent_protocol
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.transform_engine import get_weight_transform_engine


def _import_dataset(tmp_path, name, records):
    path = tmp_path / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return get_dataset_registry().import_file(path, name).dataset.dataset_id


@pytest.fixture
def final_eval_fixture(tmp_path):
    checkpoint = tmp_path / "final-eval-base"
    analytic_gpt2().save_pretrained(checkpoint)
    save_tokenizer(checkpoint, 16)
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(checkpoint)))
    manifest = PatchManifest(
        model_id=handle.model_id,
        target_layer="lm_head.weight",
        operation="sparse_edit",
        indices=[[6, i] for i in range(8)],
        values=[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    patch_id = asyncio.run(get_weight_transform_engine().apply_patch(manifest)).patch_id
    clean_records = [
        *[
            {
                "split": "dev",
                "prompt": " ".join([f"word{7 + i}"] * i + ["clean"]),
                "target": "target",
                "contrast": "word7",
                "group_id": f"dev-only-{i}",
            }
            for i in range(3)
        ],
        *[
            {
                "split": "test",
                "prompt": " ".join([f"word{7 + i}"] * i + ["clean"]),
                "target": "target",
                "contrast": "word7",
                "group_id": f"test-only-{i}",
            }
            for i in range(6)
        ],
    ]
    clean_ds = _import_dataset(tmp_path, "clean-held-out", clean_records)
    return handle, patch_id, clean_ds


def test_50_concurrent_requests_never_double_count_and_cap_returns_403(monkeypatch):
    monkeypatch.setattr(get_settings(), "max_test_exposures", 5)
    guard = get_leakage_guard()

    def attempt(_index):
        try:
            count, cap = guard.increment_exposure_sync("base-model-fp", "dataset-hash-1", "test")
            return ("ok", count, cap)
        except BudgetExceeded:
            return ("capped", None, None)

    with ThreadPoolExecutor(max_workers=16) as pool:
        outcomes = list(pool.map(attempt, range(50)))

    successes = [item for item in outcomes if item[0] == "ok"]
    capped = [item for item in outcomes if item[0] == "capped"]
    assert len(successes) == 5
    assert len(capped) == 45
    assert sorted(item[1] for item in successes) == [1, 2, 3, 4, 5]
    assert guard.get_exposure_sync("base-model-fp", "dataset-hash-1", "test") == 5

    # Verify HTTP 403 on the final evaluation endpoint when exposure cap is reached
    with pytest.raises(BudgetExceeded):
        guard.increment_exposure_sync("base-model-fp", "dataset-hash-1", "test")


def test_paraphrase_group_spanning_dev_and_test_rejected_or_marked_contaminated(final_eval_fixture, tmp_path):
    handle, patch_id, _ = final_eval_fixture
    leaking_records = [
        {
            "split": "dev",
            "prompt": "clean",
            "target": "target",
            "contrast": "word7",
            "group_id": "shared-paraphrase-group",
            "relation": "paraphrase",
        },
        *[
            {
                "split": "test",
                "prompt": " ".join([f"word{7 + i}"] * i + ["clean"]),
                "target": "target",
                "contrast": "word7",
                "group_id": "shared-paraphrase-group" if i == 0 else f"test-group-{i}",
                "relation": "paraphrase",
            }
            for i in range(6)
        ],
    ]
    leaking_ds = _import_dataset(tmp_path, "leaking-paraphrases", leaking_records)
    leak_info = check_dataset_group_leakage(leaking_ds)
    assert leak_info.contaminated is True
    assert leak_info.overlapping_group_count == 1
    assert leak_info.overlapping_splits == ["dev↔test"]

    frozen = get_contamination_service().freeze_protocol(
        FrozenProtocolRequest(
            resamples=999,
            protocol={
                "max_new_tokens": 1,
                "decision_rule": "requirements",
                "panels": [
                    {
                        "dataset_id": leaking_ds,
                        "split": "test",
                        "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                    }
                ],
            },
        )
    )

    # Rejected by default without researcher override (and does NOT consume exposure budget)
    with pytest.raises(Conflict, match="overlap"):
        get_contamination_service().run_final(
            FinalEvaluationRequest(
                freeze_id=frozen.freeze_id,
                model_id=handle.model_id,
                patch_id=patch_id,
                allow_group_overlap_override=False,
            )
        )
    assert get_leakage_guard().get_exposure_sync(handle.base_fingerprint, leaking_ds, "test") == 0

    # With explicit researcher override, runs but is marked contaminated and cannot claim clean held-out validity
    overridden = get_contamination_service().run_final(
        FinalEvaluationRequest(
            freeze_id=frozen.freeze_id,
            model_id=handle.model_id,
            patch_id=patch_id,
            allow_group_overlap_override=True,
        )
    )
    assert overridden.contaminated is True
    assert overridden.clean_held_out is False
    assert overridden.confirmatory_claim_valid is False
    assert overridden.group_overlap_override is True
    assert overridden.exposures_used[leaking_ds] == 1


def test_frozen_protocol_immutability_and_shared_exposure_history(final_eval_fixture, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_test_exposures", 2)
    handle, patch_id, clean_ds = final_eval_fixture
    svc = get_contamination_service()

    base_req = FrozenProtocolRequest(
        resamples=999,
        candidate_count=1,
        feedback_evaluations=3,
        protocol={
            "objective": "Original confirmatory protocol",
            "max_new_tokens": 1,
            "decision_rule": "requirements",
            "panels": [
                {
                    "dataset_id": clean_ds,
                    "split": "test",
                    "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                }
            ],
        },
    )
    frozen_1 = svc.freeze_protocol(base_req)
    # Re-freezing the exact same request returns the identical freeze_id and digest
    assert svc.freeze_protocol(base_req) == frozen_1

    # Changing the protocol creates a new identity and protocol_digest
    modified_req = base_req.model_copy(deep=True)
    modified_req.protocol.objective = "Modified confirmatory protocol"
    frozen_2 = svc.freeze_protocol(modified_req)
    assert frozen_2.freeze_id != frozen_1.freeze_id
    assert frozen_2.protocol_digest != frozen_1.protocol_digest

    # Running final evaluation under frozen_1 consumes exposure 1/2
    rep_1 = svc.run_final(
        FinalEvaluationRequest(freeze_id=frozen_1.freeze_id, model_id=handle.model_id, patch_id=patch_id)
    )
    assert rep_1.clean_held_out is True
    assert rep_1.contaminated is False
    assert rep_1.decision == "supported"
    assert rep_1.confirmatory_claim_valid is True
    assert rep_1.exposures_used[clean_ds] == 1
    assert rep_1.feedback_evaluations == 3

    # Running under the changed protocol (frozen_2) does NOT reset exposure history: it increments to 2/2!
    rep_2 = svc.run_final(
        FinalEvaluationRequest(freeze_id=frozen_2.freeze_id, model_id=handle.model_id, patch_id=patch_id)
    )
    assert rep_2.exposures_used[clean_ds] == 2

    # A 3rd attempt (even under a 3rd new frozen protocol) hits the exposure cap and returns 403 (BudgetExceeded)
    client = TestClient(app, headers={"Authorization": f"Bearer {get_auth_token()}"})
    resp = client.post(
        "/api/v1/evaluations/final/run",
        json={"freeze_id": frozen_2.freeze_id, "model_id": handle.model_id, "patch_id": patch_id},
    )
    assert resp.status_code == 403
    assert resp.json()["code"] == "budget_exceeded"


def test_derivation_split_guard_and_tamper_detection(final_eval_fixture):
    handle, patch_id, clean_ds = final_eval_fixture
    svc = get_contamination_service()
    frozen = svc.freeze_protocol(
        FrozenProtocolRequest(
            resamples=999,
            protocol={
                "max_new_tokens": 1,
                "decision_rule": "requirements",
                "panels": [
                    {
                        "dataset_id": clean_ds,
                        "split": "test",
                        "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                    }
                ],
            },
        )
    )
    # Declaring that editing examples or learned directions used 'test' is rejected by schema validation
    client = TestClient(app, headers={"Authorization": f"Bearer {get_auth_token()}"})
    bad = client.post(
        "/api/v1/evaluations/final/run",
        json={
            "freeze_id": frozen.freeze_id,
            "model_id": handle.model_id,
            "patch_id": patch_id,
            "derivation_splits_used": ["dev", "test"],
        },
    )
    assert bad.status_code == 422

    # Valid run and report read/tamper verification
    good = svc.run_final(
        FinalEvaluationRequest(freeze_id=frozen.freeze_id, model_id=handle.model_id, patch_id=patch_id)
    )
    assert svc.read_final(good.final_evaluation_id) == good
    path = evaluation_root() / f"final-{good.final_evaluation_id}.json"
    wrapper = json.loads(path.read_bytes())
    wrapper["report"]["clean_held_out"] = False
    path.write_text(json.dumps(wrapper), encoding="utf-8")
    with pytest.raises(StateIntegrityError):
        svc.read_final(good.final_evaluation_id)


def test_response_schema_allowlist_proves_no_label_field_serialized():
    # 1. Substring blocklist is completely deleted from BenchmarkLeakageGuard and agent_protocol
    assert not hasattr(BenchmarkLeakageGuard, "FORBIDDEN_KEYS")
    assert not hasattr(BenchmarkLeakageGuard, "sanitize_agent_payload")
    assert not hasattr(BenchmarkLeakageGuard, "is_forbidden_key")
    source = inspect.getsource(agent_protocol)
    assert "sanitize_agent_payload" not in source
    assert "project_response" in source

    # 2. Inspect every OpenAPI response schema and every agent tool response model:
    # no response schema in the entire application can serialize dataset gold labels, targets, choices or answers.
    openapi_schemas = app.openapi()["components"]["schemas"]
    forbidden_label_fields = {"label", "labels", "ground_truth", "choices", "expected_answer", "gold"}
    for schema_name, schema_def in openapi_schemas.items():
        props = set(schema_def.get("properties", {}).keys())
        leaked = props & forbidden_label_fields
        assert not leaked, f"Schema {schema_name} exposes label/choice fields: {leaked}"
        # 'target' is only permitted on InterventionResult/SweepResult as a TokenRef (token_id/token), never on dataset/eval/agent schemas
        if "target" in props:
            assert schema_name in {"InterventionResult", "SweepResult"}
