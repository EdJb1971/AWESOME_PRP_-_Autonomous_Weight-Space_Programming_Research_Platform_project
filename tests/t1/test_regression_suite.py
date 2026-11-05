"""Off-target regression matrix, preservation thresholds, relations/challenges and baseline-only audit."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.core.errors import BudgetExceeded, Conflict, Invalid, StateIntegrityError
from weightforge.datasets.registry import get_dataset_registry
from weightforge.evaluation.engine import evaluation_root, get_evaluation_engine
from weightforge.evaluation.regression_matrix import get_regression_service, regression_policy_digest
from weightforge.evaluation.regression_schemas import (
    BaselineRegressionRequest,
    CandidateRegressionRequest,
    PreservationSuite,
)
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine

AUTH = {"Authorization": "******"}


def _import_jsonl(tmp_path, name, records):
    path = tmp_path / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return get_dataset_registry().import_file(path, name).dataset.dataset_id


@pytest.fixture
def suite_fixture(tmp_path):
    checkpoint = tmp_path / "regression-base"
    analytic_gpt2().save_pretrained(checkpoint)
    save_tokenizer(checkpoint, 16)
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(checkpoint)))
    target_ds = _import_jsonl(
        tmp_path,
        "target",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{7 + i}"] * i + ["clean"]),
                "target": "target",
                "contrast": "word7",
                "group_id": f"target-group-{i}",
            }
            for i in range(6)
        ],
    )
    general_lm_ds = _import_jsonl(
        tmp_path,
        "general-lm",
        [
            {
                "split": "val",
                "task": "lm",
                "prompt": " ".join([f"word{7 + i}"] * (i + 1) + ["clean", f"word{7 + i}"]),
                "group_id": f"lm-group-{i}",
            }
            for i in range(6)
        ],
    )
    relations = ["direct", "inverse", "paraphrase", "neighbourhood", "multi_hop", "other"]
    neighbourhood_ds = _import_jsonl(
        tmp_path,
        "neighbourhood",
        [
            {
                "split": "val",
                "task": "conversation",
                "prompt": " ".join([f"word{7 + i}"] * (i + 1)),
                "group_id": f"neigh-group-{i}",
                "relation": relations[i],
                "turns": [
                    {"user": "clean", "target": "target", "challenge": False},
                    {"user": f"word{7 + i}", "target": "target", "challenge": True},
                ],
            }
            for i in range(6)
        ],
    )
    unrelated_a_ds = _import_jsonl(
        tmp_path,
        "unrelated-a",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{8 + (i % 5)}"] * (i + 1) + ["clean"]),
                "target": "word8",
                "contrast": "word9",
                "group_id": f"unrel-a-{i}",
            }
            for i in range(6)
        ],
    )
    unrelated_b_ds = _import_jsonl(
        tmp_path,
        "unrelated-b",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{9 + (i % 4)}"] * (i + 1) + ["clean"]),
                "target": "word10",
                "contrast": "word11",
                "group_id": f"unrel-b-{i}",
            }
            for i in range(6)
        ],
    )
    return {
        "handle": handle,
        "target": target_ds,
        "general_lm": general_lm_ds,
        "neighbourhood": neighbourhood_ds,
        "unrelated_a": unrelated_a_ds,
        "unrelated_b": unrelated_b_ds,
    }


def apply_target_edit(handle, values=None):
    manifest = PatchManifest(
        model_id=handle.model_id,
        target_layer="lm_head.weight",
        operation="sparse_edit",
        indices=[[6, i] for i in range(8)],
        values=values or [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    return asyncio.run(get_weight_transform_engine().apply_patch(manifest)).patch_id


def build_suite(
    fx, *, lm_max_loss=1.0, neigh_max_loss=1.0, unrel_max_loss=1.0, basis="confidence_bound", **suite_kwargs
):
    return PreservationSuite(
        checks=[
            {
                "name": "General text perplexity",
                "category": "general_lm",
                "dataset_id": fx["general_lm"],
                "split": "val",
                "metric": "perplexity",
                "max_absolute_loss": lm_max_loss,
                "basis": basis,
            },
            {
                "name": "Neighbourhood conversations",
                "category": "neighbourhood",
                "dataset_id": fx["neighbourhood"],
                "split": "val",
                "metric": "mean_target_logprob",
                "max_absolute_loss": neigh_max_loss,
                "required_relations": ["direct", "inverse", "paraphrase", "neighbourhood"],
                "minimum_challenges": 6,
                "basis": basis,
            },
            {
                "name": "Unrelated task A",
                "category": "unrelated",
                "dataset_id": fx["unrelated_a"],
                "split": "val",
                "metric": "logit_difference",
                "max_absolute_loss": unrel_max_loss,
                "basis": basis,
            },
            {
                "name": "Unrelated task B",
                "category": "unrelated",
                "dataset_id": fx["unrelated_b"],
                "split": "val",
                "metric": "logit_difference",
                "max_absolute_loss": unrel_max_loss,
                "basis": basis,
            },
        ],
        **suite_kwargs,
    )


def build_candidate_request(fx, patch_id, **suite_kwargs):
    return CandidateRegressionRequest(
        comparison={
            "model_id": fx["handle"].model_id,
            "patch_id": patch_id,
            "resamples": 999,
            "protocol": {
                "max_new_tokens": 1,
                "decision_rule": "requirements",
                "panels": [
                    {
                        "dataset_id": fx["target"],
                        "split": "val",
                        "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                    }
                ],
            },
        },
        suite=build_suite(fx, **suite_kwargs),
    )


def test_target_improving_edit_degrading_general_lm_beyond_threshold_is_flagged_and_blocked(suite_fixture):
    handle = suite_fixture["handle"]
    patch_id = apply_target_edit(handle)
    stack_before = get_rollback_manager().stack(handle.model_id).model_copy(deep=True)
    # Tight threshold on general LM perplexity (0.01) while target improves and other checks allow 1.0.
    req = build_candidate_request(suite_fixture, patch_id, lm_max_loss=0.01)
    report = get_regression_service().run(req)
    assert report.status == "completed"
    assert report.target_decision == "supported"
    assert report.decision == "blocked"
    assert report.scientific_gate_passed is False
    assert report.catalog_eligible is False
    assert report.source_unchanged is True
    assert report.matrix[0].name == "General text perplexity"
    assert report.matrix[0].status == "failed"
    assert report.matrix[0].loss > 0.01
    assert all(cell.status == "passed" for cell in report.matrix[1:])
    assert all(cell.baseline_repeat_exact and cell.candidate_repeat_exact for cell in report.matrix)
    assert report.matrix[1].challenges == 6
    assert set(report.matrix[1].relations) >= {"direct", "inverse", "paraphrase", "neighbourhood"}
    assert get_rollback_manager().stack(handle.model_id) == stack_before
    assert get_regression_service().read(report.regression_id) == report


def test_target_improving_edit_within_configured_thresholds_passes_regression_gate(suite_fixture):
    handle = suite_fixture["handle"]
    patch_id = apply_target_edit(handle)
    req = build_candidate_request(suite_fixture, patch_id, lm_max_loss=50.0, neigh_max_loss=1.0, unrel_max_loss=1.0)
    report = get_regression_service().run(req)
    assert report.status == "completed"
    assert report.target_decision == "supported"
    assert all(cell.status == "passed" for cell in report.matrix), [
        (c.name, c.status, c.loss, c.reason) for c in report.matrix
    ]
    assert report.decision == "passed"
    assert report.scientific_gate_passed is True
    assert report.catalog_eligible is False
    total_forwards = get_regression_service().read(report.regression_id).counts.forward_invocations
    evidence_forwards = sum(
        get_evaluation_engine().read(e.evaluation_id).counts.forward_invocations for e in report.evidence
    )
    assert total_forwards > evidence_forwards > 0


def test_baseline_only_audit_and_semantic_consistency_honesty(suite_fixture):
    handle = suite_fixture["handle"]
    req = BaselineRegressionRequest(
        mode="baseline_only",
        measurement={
            "model_id": handle.model_id,
            "use_cache": False,
            "protocol": {
                "max_new_tokens": 1,
                "decision_rule": "descriptive",
                "panels": [
                    {
                        "dataset_id": suite_fixture["target"],
                        "split": "val",
                        "role": "baseline",
                        "requirements": [{"metric": "logit_difference", "direction": "describe"}],
                    }
                ],
            },
        },
        suite=build_suite(suite_fixture),
    )
    report = get_regression_service().run(req)
    assert report.status == "completed"
    assert report.decision == "descriptive"
    assert report.scientific_gate_passed is False
    assert report.baseline_origin == "current_state"
    assert report.comparison_id is None
    assert report.primary_evaluation_id is not None
    assert all(cell.status == "baseline_only" and cell.baseline_repeat_exact for cell in report.matrix)
    assert all(cell.candidate is None and cell.candidate_repeat_exact is None for cell in report.matrix)

    # Requesting semantic consistency check yields inconclusive because general contradiction detection is unavailable.
    req_sem = req.model_copy(deep=True)
    req_sem.suite.require_semantic_consistency = True
    sem_report = get_regression_service().run(req_sem)
    assert sem_report.decision == "inconclusive"
    assert sem_report.semantic_consistency_status == "unavailable"


def test_coverage_gaps_relations_challenges_and_reference_contradictions(suite_fixture, tmp_path):
    handle = suite_fixture["handle"]
    patch_id = apply_target_edit(handle)
    req = build_candidate_request(suite_fixture, patch_id, lm_max_loss=50.0)
    # Require more challenges than present -> inconclusive cell and overall inconclusive gate
    req.suite.checks[1].minimum_challenges = 99
    report = get_regression_service().run(req)
    assert report.matrix[1].status == "inconclusive"
    assert report.decision == "inconclusive", [(c.name, c.status, c.loss, c.reason) for c in report.matrix]
    assert report.scientific_gate_passed is False

    # Newly failed reference and mixed-reference group contradiction tracking
    mixed_ds = _import_jsonl(
        tmp_path,
        "mixed-neigh",
        [
            *[
                {
                    "split": "val",
                    "prompt": "clean",
                    "choices": ["target", "word8"],
                    "label": 0,
                    "group_id": "shared-group-0",
                    "relation": "direct",
                },
                {
                    "split": "val",
                    "prompt": "clean",
                    "choices": ["target", "word8"],
                    "label": 1,
                    "group_id": "shared-group-0",
                    "relation": "inverse",
                },
            ],
            *[
                {
                    "split": "val",
                    "prompt": " ".join([f"word{7 + i}"] * (i + 1) + ["clean"]),
                    "choices": ["word7", "target"],
                    "label": 0,
                    "group_id": f"other-group-{i}",
                    "relation": "paraphrase" if i % 2 else "neighbourhood",
                }
                for i in range(1, 6)
            ],
        ],
    )
    req2 = build_candidate_request(suite_fixture, patch_id, lm_max_loss=50.0)
    req2.suite.checks[1].dataset_id = mixed_ds
    req2.suite.checks[1].metric = "accuracy"
    req2.suite.checks[1].minimum_challenges = 0
    req2.suite.checks[1].max_absolute_loss = 0.0
    rep2 = get_regression_service().run(req2)
    cell = rep2.matrix[1]
    assert cell.mixed_reference_groups == 1
    assert cell.newly_failed_references is not None and cell.newly_failed_references >= 0

    # Confidence-bound vs observed basis: when observed loss <= max_absolute_loss
    # but upper adjusted confidence bound > max_absolute_loss, confidence_bound is inconclusive
    # while observed passes.
    observed_lm_loss = rep2.matrix[0].loss
    upper_bound = rep2.matrix[0].adjusted_loss_ci[1]
    if upper_bound > observed_lm_loss:
        mid_threshold = (observed_lm_loss + upper_bound) / 2
        req_cb = build_candidate_request(suite_fixture, patch_id, lm_max_loss=mid_threshold, basis="confidence_bound")
        rep_cb = get_regression_service().run(req_cb)
        assert rep_cb.matrix[0].status == "inconclusive"
        assert rep_cb.decision == "inconclusive"

        req_obs = build_candidate_request(suite_fixture, patch_id, lm_max_loss=mid_threshold, basis="observed")
        rep_obs = get_regression_service().run(req_obs)
        assert rep_obs.matrix[0].status == "passed"
        assert rep_obs.decision == "passed"


def test_suite_schema_validation_and_abuse_cases(suite_fixture, monkeypatch):
    handle = suite_fixture["handle"]
    patch_id = apply_target_edit(handle)
    req = build_candidate_request(suite_fixture, patch_id)

    # Test split is locked (403 BudgetExceeded)
    locked = req.model_copy(deep=True)
    locked.suite.checks[0].split = "test"
    with pytest.raises(BudgetExceeded):
        get_regression_service().run(locked)

    # Overlap between target panel and off-target check dataset is rejected
    overlap = req.model_copy(deep=True)
    overlap.suite.checks[2].dataset_id = suite_fixture["target"]
    with pytest.raises(Invalid, match="distinct from target"):
        get_regression_service().run(overlap)

    # Policy digest changes when thresholds change, but is invariant to model_id
    initial_digest = regression_policy_digest(req)
    modified = req.model_copy(deep=True)
    modified.suite.checks[0].max_absolute_loss = 9.5
    assert regression_policy_digest(modified) != initial_digest
    same_policy = req.model_copy(deep=True)
    same_policy.comparison.model_id = "other-model"
    assert regression_policy_digest(same_policy) == initial_digest

    # Forward invocation budget gate
    monkeypatch.setattr(get_settings(), "max_control_forward_invocations", 2)
    with pytest.raises(Invalid, match="forward"):
        get_regression_service().run(req)
    monkeypatch.setattr(get_settings(), "max_control_forward_invocations", 8192)

    # API route auth, validation, and report tamper detection
    client = TestClient(app, headers={"Authorization": f"Bearer {get_auth_token()}"})
    response = client.post("/api/v1/evaluations/regressions/run", json=req.model_dump())
    assert response.status_code == 200, response.text
    payload = response.json()
    assert client.get(f"/api/v1/evaluations/regressions/{payload['regression_id']}").json() == payload
    assert TestClient(app).post("/api/v1/evaluations/regressions/run", json=req.model_dump()).status_code == 401

    path = evaluation_root() / f"regression-{payload['regression_id']}.json"
    wrapper = json.loads(path.read_bytes())
    wrapper["report"]["decision"] = "passed"
    path.write_text(json.dumps(wrapper), encoding="utf-8")
    with pytest.raises(StateIntegrityError):
        get_regression_service().read(payload["regression_id"])

    # Stacked patch rejection
    apply_target_edit(handle)
    with pytest.raises(Conflict):
        get_regression_service().run(req)
