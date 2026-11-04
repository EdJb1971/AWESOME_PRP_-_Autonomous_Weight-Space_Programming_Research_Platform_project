import asyncio
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.errors import BudgetExceeded, Conflict, Invalid, StateIntegrityError
from weightforge.datasets.registry import get_dataset_registry
from weightforge.evaluation.control_schemas import ComparisonRequest
from weightforge.evaluation.controls import get_comparison_service, random_direction
from weightforge.evaluation.engine import get_evaluation_engine
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.payloads import load_payload
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def experiment(tmp_path):
    path = tmp_path / "control-base"
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))
    records = [
        {
            "prompt": " ".join([f"word{7 + i}"] * i + ["clean"]),
            "target": "target",
            "contrast": "word7",
            "group_id": f"private-group-{i}",
        }
        for i in range(6)
    ]
    source = tmp_path / "controls.jsonl"
    source.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    dataset_id = get_dataset_registry().import_file(source, "Planted toy").dataset.dataset_id
    return handle, dataset_id


def edit(handle, values=None, operation="sparse_edit", **kwargs):
    manifest = PatchManifest(
        model_id=handle.model_id,
        target_layer="lm_head.weight",
        operation=operation,
        **(
            {"indices": [[6, i] for i in range(8)], "values": values or [1.0, -1.0, 0, 0, 0, 0, 0, 0]}
            if operation == "sparse_edit"
            else kwargs
        ),
    )
    return asyncio.run(get_weight_transform_engine().apply_patch(manifest)).patch_id


def request(handle, dataset_id, patch_id, **kwargs):
    return ComparisonRequest(
        model_id=handle.model_id,
        patch_id=patch_id,
        resamples=999,
        protocol={
            "max_new_tokens": 1,
            "decision_rule": "requirements",
            "panels": [
                {"dataset_id": dataset_id, "requirements": [{"metric": "logit_difference", "direction": "maximize"}]}
            ],
        },
        **kwargs,
    )


def test_planted_edit_supported_and_live_stack_untouched(experiment):
    handle, dataset_id = experiment
    patch_id = edit(handle)
    stack = get_rollback_manager().stack(handle.model_id).model_copy(deep=True)
    result = get_comparison_service().run(request(handle, dataset_id, patch_id))
    assert result.status == "completed" and result.decision == "supported"
    assert result.catalog_eligible is False
    assert result.no_op_r1 and result.no_op_r2 and result.candidate_r2 and result.source_unchanged
    assert len(result.runs) == 25
    assert len(result.claims[0].random_effects) == 20
    assert result.claims[0].effect == pytest.approx(2 / (0.25 + 1e-5) ** 0.5, abs=1e-6)
    assert result.claims[0].effect > result.claims[0].random_percentile95
    assert result.claims[0].adjusted_p_value == 2 / 64
    assert all(run.norm_matched for run in result.runs)
    assert get_rollback_manager().stack(handle.model_id) == stack
    assert [model.model_id for model in get_model_runtime().list()] == [handle.model_id]
    assert get_comparison_service().read(result.comparison_id) == result
    assert "private-group" not in result.model_dump_json()
    total = sum(get_evaluation_engine().read(run.evaluation_id).counts.forward_invocations for run in result.runs)
    assert result.counts.forward_invocations == total > 0


def test_control_seed_r2_and_zero_edit_rejected(experiment):
    handle, dataset_id = experiment
    patch_id = edit(handle, [0.0] * 8)
    req = request(handle, dataset_id, patch_id)
    first = get_comparison_service().run(req)
    second = get_comparison_service().run(req)
    assert first.decision == second.decision == "rejected"
    assert first.claims == second.claims
    assert [run.content_digest for run in first.runs] == [run.content_digest for run in second.runs]
    assert all(run.delta_l2 == 0 for run in first.runs)


def test_random_rank_and_sparse_subspace_norms():
    delta = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    first = random_direction(delta, (3,), 9)
    assert torch.equal(first, random_direction(delta, (3,), 9))
    assert first.norm() == pytest.approx(delta.norm())
    matrix = random_direction(torch.ones(4, 8), (4, 8), 10, rank=2)
    assert torch.linalg.matrix_rank(matrix) == 2
    assert matrix.norm() == pytest.approx(torch.ones(4, 8).double().norm())


def test_low_rank_controls_record_construction_and_realized_norm(experiment):
    handle, dataset_id = experiment
    patch_id = edit(
        handle,
        operation="low_rank_update",
        rank=1,
        u_matrix=[[1.0] if i == 6 else [0.0] for i in range(16)],
        v_matrix=[[1.0, -1.0, 0, 0, 0, 0, 0, 0]],
    )
    result = get_comparison_service().run(request(handle, dataset_id, patch_id))
    assert result.construction_rank == 1
    for trial in result.runs:
        if trial.kind == "random":
            payload = load_payload(trial.patch)
            realized = (payload["after"] - payload["before"]).reshape(16, 8)
            assert int(torch.linalg.matrix_rank(realized)) == 1
            assert trial.norm_matched


@pytest.mark.parametrize("direction,scale", [("maximize", 1), ("minimize", -1)])
def test_improvement_and_suppression_directions(experiment, direction, scale):
    handle, dataset_id = experiment
    patch_id = edit(handle, [float(scale), -float(scale), 0, 0, 0, 0, 0, 0])
    req = request(handle, dataset_id, patch_id)
    req.protocol.panels[0].requirements[0].direction = direction
    result = get_comparison_service().run(req)
    assert result.decision == "supported"
    assert result.claims[0].effect * scale > 0


def test_preservation_bounds_descriptive_and_multiple_selection(experiment):
    handle, dataset_id = experiment
    patch_id = edit(handle)
    req = request(handle, dataset_id, patch_id)
    req.protocol.panels[0].role = "preservation"
    metric = req.protocol.panels[0].requirements[0]
    metric.direction, metric.threshold = "at_least", 7.0
    assert get_comparison_service().run(req).decision == "supported"
    metric.threshold = 100.0
    assert get_comparison_service().run(req).decision == "rejected"
    req.protocol.decision_rule = "descriptive"
    assert get_comparison_service().run(req).decision == "descriptive"
    selected = get_comparison_service().run(request(handle, dataset_id, patch_id, candidate_count=2))
    assert selected.family_size == 2 and selected.decision == "inconclusive"


def test_missing_metric_inconclusive_and_immutable_source(experiment):
    handle, dataset_id = experiment
    patch_id = edit(handle)
    req = request(handle, dataset_id, patch_id)
    req.protocol.panels[0].requirements[0].metric = "perplexity"
    result = get_comparison_service().run(req)
    assert result.decision == "inconclusive" and result.status == "incomplete"
    assert result.claims[0].effect is None
    assert result.source_unchanged
    assert not result.no_op_r2 and not result.candidate_r2


def test_admission_resource_test_split_and_stacked_patches(experiment, monkeypatch):
    handle, dataset_id = experiment
    patch_id = edit(handle)
    req = request(handle, dataset_id, patch_id)
    req.protocol.panels[0].split = "test"
    with pytest.raises(BudgetExceeded):
        get_comparison_service().run(req)
    req.protocol.panels[0].split = "dev"
    monkeypatch.setattr(get_settings(), "max_control_elements", 1)
    with pytest.raises(Invalid, match="element"):
        get_comparison_service().run(req)
    monkeypatch.setattr(get_settings(), "max_control_elements", 16384)
    monkeypatch.setattr(get_settings(), "max_control_forward_invocations", 1)
    with pytest.raises(Invalid, match="forward"):
        get_comparison_service().run(req)
    edit(handle)
    with pytest.raises(Conflict):
        get_comparison_service().run(req)


def test_api_auth_schema_and_report_integrity(experiment):
    handle, dataset_id = experiment
    patch_id = edit(handle)
    req = request(handle, dataset_id, patch_id).model_dump()
    client = TestClient(app, headers=AUTH)
    response = client.post("/api/v1/evaluations/comparisons/run", json=req)
    assert response.status_code == 200, response.text
    result = response.json()
    assert client.get("/api/v1/evaluations/comparisons/" + result["comparison_id"]).json() == result
    assert TestClient(app).post("/api/v1/evaluations/comparisons/run", json=req).status_code == 401
    req["random_seeds"] = [True] * 20
    assert client.post("/api/v1/evaluations/comparisons/run", json=req).status_code == 422
    req["random_seeds"] = [0, True, *range(2, 20)]
    assert client.post("/api/v1/evaluations/comparisons/run", json=req).status_code == 422
    req["random_seeds"] = ["0", *range(1, 20)]
    assert client.post("/api/v1/evaluations/comparisons/run", json=req).status_code == 422
    from weightforge.evaluation.engine import evaluation_root

    path = evaluation_root() / ("comparison-" + result["comparison_id"] + ".json")
    wrapper = json.loads(path.read_bytes())
    wrapper["report"]["decision"] = "supported"
    wrapper["report"]["source_unchanged"] = False
    path.write_text(json.dumps(wrapper), encoding="utf-8")
    with pytest.raises(StateIntegrityError):
        get_comparison_service().read(result["comparison_id"])


def test_random_candidates_rejected_at_control_rank_expected_rate():
    # Closed-form planted-feature oracle: uniformly random directions vs 20 iid
    # norm-matched controls. The candidate's rank is uniform among 21 directions.
    rng = np.random.default_rng(19)
    directions = rng.normal(size=(1000, 21, 8))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    effects = directions[..., 0] - directions[..., 1]
    accepted = (effects[:, 0] > np.max(effects[:, 1:], axis=1)) & (effects[:, 0] > 0)
    from types import SimpleNamespace

    from weightforge.evaluation.controls import decide_claim

    req = ComparisonRequest(
        model_id="oracle",
        patch_id="00000000-0000-0000-0000-000000000000",
        resamples=999,
        protocol={
            "decision_rule": "requirements",
            "panels": [
                {"dataset_id": "0" * 64, "requirements": [{"metric": "logit_difference", "direction": "maximize"}]}
            ],
        },
    )

    def evaluation(effect):
        examples = [
            SimpleNamespace(
                example_id=str(i), turn=None, group=str(i), task="completion", logit_difference=4 + float(effect)
            )
            for i in range(6)
        ]
        return SimpleNamespace(status="completed", panels=[SimpleNamespace(examples=examples)])

    actual = []
    runs = [
        SimpleNamespace(kind=kind)
        for kind in ["baseline", "candidate", "no_op", "candidate_repeat", "shuffle"] + ["random"] * 20
    ]
    for candidate_and_controls in effects:
        values = [
            evaluation(0),
            evaluation(candidate_and_controls[0]),
            evaluation(0),
            evaluation(candidate_and_controls[0]),
            evaluation(0),
        ]
        values += [evaluation(value) for value in candidate_and_controls[1:]]
        claim = decide_claim(req, 0, req.protocol.panels[0].requirements[0], values, runs, True)
        actual.append(claim.decision == "supported")
    np.testing.assert_array_equal(actual, accepted)
    assert 0.02 <= accepted.mean() <= 0.08


def test_decision_policy_identity_includes_statistics_and_selection(experiment):
    from weightforge.evaluation.controls import comparison_protocol_digest

    handle, dataset_id = experiment
    req = request(handle, dataset_id, edit(handle))
    initial = comparison_protocol_digest(req)
    changed = req.model_copy(deep=True)
    changed.alpha = 0.025
    assert comparison_protocol_digest(changed) != initial
    changed = req.model_copy(deep=True)
    changed.candidate_count = 2
    assert comparison_protocol_digest(changed) != initial
    changed = req.model_copy(deep=True)
    changed.model_id = "another-model"
    assert comparison_protocol_digest(changed) == initial


def test_control_failure_cleans_worker_and_retains_source(experiment, monkeypatch):
    import weightforge.evaluation.controls as module

    handle, dataset_id = experiment
    req = request(handle, dataset_id, edit(handle))
    before = get_rollback_manager().stack(handle.model_id).model_copy(deep=True)

    def fail(*_, **__):
        raise Invalid("PRIVATE_INTERNAL_DETAIL")

    monkeypatch.setattr(module, "random_direction", fail)
    result = get_comparison_service().run(req)
    assert result.status == "failed" and result.decision == "inconclusive"
    assert result.error_code == "control_execution_rejected"
    assert "PRIVATE_INTERNAL_DETAIL" not in result.model_dump_json()
    assert get_rollback_manager().stack(handle.model_id) == before
    assert [model.model_id for model in get_model_runtime().list()] == [handle.model_id]


def test_rounded_norm_mismatch_inconclusive_and_tiny_norm_not_silently_matched(experiment):
    from weightforge.evaluation.controls import norm_matches

    assert not norm_matches(0, 1e-15, 1e-4)
    assert norm_matches(0, 0, 0)
    handle, dataset_id = experiment
    result = get_comparison_service().run(request(handle, dataset_id, edit(handle), norm_relative_tolerance=0.0))
    assert any(not trial.norm_matched for trial in result.runs if trial.kind == "random")
    assert result.decision == "inconclusive"
