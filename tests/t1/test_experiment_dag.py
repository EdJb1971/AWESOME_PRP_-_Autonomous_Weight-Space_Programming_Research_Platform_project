"""Typed experiment DAG, Alembic tables, concurrent runs, specification matrices, and multi-parameter stack controls (Slice 4.2)."""

import asyncio
import json
import math
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.core.auth import get_auth_token
from weightforge.core.errors import Conflict, Invalid
from weightforge.datasets.registry import get_dataset_registry
from weightforge.evaluation.control_schemas import ComparisonRequest
from weightforge.evaluation.controls import get_comparison_service
from weightforge.main import app
from weightforge.orchestrator.db_models import (
    ExperimentRecord,
    PatchTableRecord,
    RunRecord,
    get_engine,
    init_db,
    new_session,
)
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.services import ExperimentSpec, ExperimentSpecExecutionReport, scratch_session_id
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.transform_engine import get_weight_transform_engine


def _client():
    return TestClient(app, headers={"Authorization": f"Bearer {get_auth_token()}"})


def _load_toy(tmp_path, name="dag-toy"):
    path = tmp_path / name
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))


def _import_eval_dataset(tmp_path, name="dag-eval"):
    records = [
        {
            "split": "dev",
            "prompt": " ".join([f"word{7 + i}"] * i + ["clean"]),
            "target": "target",
            "contrast": "word7",
            "group_id": f"grp-{i}",
        }
        for i in range(6)
    ]
    path = tmp_path / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return get_dataset_registry().import_file(path, name).dataset.dataset_id


@pytest.mark.asyncio
async def test_alembic_creates_all_dag_tables():
    await init_db()
    async with get_engine().connect() as conn:
        tables = await conn.run_sync(lambda sync_conn: set(inspect(sync_conn).get_table_names()))
    assert {"experiments", "runs", "patches", "evaluations", "datasets", "alembic_version"} <= tables


@pytest.mark.asyncio
async def test_dag_for_session_with_revert_shows_two_branches_and_verified_digests(tmp_path):
    client = _client()
    handle = _load_toy(tmp_path, "branch-model")
    scratch_id = scratch_session_id(handle.model_id)

    # Branch 1: apply patch A
    r1 = client.post(
        "/api/v1/transforms/apply",
        json={
            "model_id": handle.model_id,
            "patch_name": "branch-A",
            "target_layer": "lm_head.weight",
            "operation": "sparse_edit",
            "indices": [[6, 0]],
            "values": [0.5],
        },
    )
    assert r1.status_code == 200
    patch_a = r1.json()
    digest_after_a = handle.verify_state("full")
    assert patch_a["content_digest"] == digest_after_a

    # Revert patch A back to baseline
    r_rev = client.post(f"/api/v1/models/{handle.model_id}/patches/{patch_a['patch_id']}/revert")
    assert r_rev.status_code == 200
    digest_after_rev = handle.verify_state("full")
    assert digest_after_rev == handle.base_fingerprint

    # Branch 2: apply patch B from the reverted baseline
    r2 = client.post(
        "/api/v1/transforms/apply",
        json={
            "model_id": handle.model_id,
            "patch_name": "branch-B",
            "target_layer": "lm_head.weight",
            "operation": "sparse_edit",
            "indices": [[6, 1]],
            "values": [-0.5],
        },
    )
    assert r2.status_code == 200
    patch_b = r2.json()
    digest_after_b = handle.verify_state("full")
    assert patch_b["content_digest"] == digest_after_b

    lineage = client.get(f"/api/v1/experiments/{scratch_id}/lineage").json()
    assert len(lineage["steps"]) == 3
    # Both branch A and branch B have parent_step_id == None (rooted at baseline), creating 2 distinct branches!
    assert len(lineage["branches"]) == 2
    branch_digests = [b["content_digest"] for b in lineage["branches"]]
    assert branch_digests == [digest_after_a, digest_after_b]
    assert lineage["steps"][0]["content_digest_after"] == digest_after_a
    assert lineage["steps"][1]["content_digest_after"] == digest_after_rev
    assert lineage["steps"][2]["content_digest_after"] == digest_after_b

    # Verify DB tables `experiments`, `runs`, and `patches` hold the exact records
    async with new_session() as db:
        exp_row = (
            await db.execute(select(ExperimentRecord).where(ExperimentRecord.experiment_id == scratch_id))
        ).scalar_one()
        assert exp_row.head_run_id == lineage["steps"][2]["step_id"]
        run_rows = (await db.execute(select(RunRecord).where(RunRecord.experiment_id == scratch_id))).scalars().all()
        assert len(run_rows) == 3
        patch_rows = (
            (await db.execute(select(PatchTableRecord).where(PatchTableRecord.experiment_id == scratch_id)))
            .scalars()
            .all()
        )
        assert len(patch_rows) == 2


def test_parallel_tool_calls_have_no_lost_updates(tmp_path):
    client = _client()
    handle = _load_toy(tmp_path, "parallel-model")
    sess_resp = client.post(
        "/api/v1/agent/session",
        json={
            "hypothesis": "Concurrent tool calls",
            "model_id": handle.model_id,
            "max_tool_calls": 50,
            "max_token_budget": 100000,
        },
    )
    assert sess_resp.status_code == 200
    session_id = sess_resp.json()["session_id"]

    def invoke(idx: int):
        res = client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": session_id,
                "tool_name": "inspect_tensor",
                "tool_arguments": {
                    "model_id": handle.model_id,
                    "tensor_name": "lm_head.weight",
                    "max_singular_values": (idx % 4) + 1,
                },
            },
        )
        assert res.status_code == 200, res.text
        return res.json()["call_id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        call_ids = list(pool.map(invoke, range(16)))

    assert len(set(call_ids)) == 16
    lineage = client.get(f"/api/v1/experiments/{session_id}/lineage").json()
    assert len(lineage["steps"]) == 16
    assert {s["step_id"] for s in lineage["steps"]} == set(call_ids)


def test_specification_runs_with_two_methods_analysis_only_and_matrix_round_trip(tmp_path):
    client = _client()
    handle = _load_toy(tmp_path, "spec-model")
    ds_id = _import_eval_dataset(tmp_path, "spec-ds")

    # Invalid version fails before any side effects (422)
    bad_spec = {
        "schema_version": 99,
        "hypothesis": "Invalid version",
        "protocol": {"max_new_tokens": 1, "panels": [{"dataset_id": ds_id}]},
        "models": [{"model_id": handle.model_id, "family": "gpt2"}],
        "methods": [{"name": "noop", "kind": "analysis_only"}],
    }
    assert client.post("/api/v1/experiments/specs/run", json=bad_spec).status_code == 422

    # Scripted matrix with 2 model entries (supported gpt2 + unsupported llama on this handle),
    # 3 methods (analysis_only, sparse_edit, and a failing disallowed operation), and 1 entity pair
    spec_payload = {
        "schema_version": 1,
        "hypothesis": "Compare analysis-only, sparse edit, and disallowed operation across model targets",
        "objective": "Evaluate target logit difference",
        "protocol": {
            "max_new_tokens": 1,
            "decision_rule": "descriptive",
            "panels": [
                {
                    "dataset_id": ds_id,
                    "split": "dev",
                    "requirements": [{"metric": "logit_difference", "direction": "describe"}],
                }
            ],
        },
        "models": [
            {"model_id": handle.model_id, "family": "gpt2"},
            {"model_id": handle.model_id, "family": "llama"},
        ],
        "methods": [
            {"name": "baseline-analysis", "kind": "analysis_only"},
            {
                "name": "sparse-boost",
                "kind": "sparse_edit",
                "supported_families": ["gpt2"],
                "patches": [
                    {
                        "target_layer": "lm_head.weight",
                        "operation": "sparse_edit",
                        "indices": [[6, 0], [6, 1]],
                        "values": [1.0, -1.0],
                    }
                ],
            },
            {
                "name": "disallowed-scale",
                "kind": "scalar_scale",
                "supported_families": ["gpt2"],
                "patches": [
                    {
                        "target_layer": "lm_head.weight",
                        "operation": "scalar_scale",
                        "scale_factor": 1.1,
                    }
                ],
            },
        ],
        "entity_pairs": ["clean->target"],
        "seeds": [0],
        "constraints": {
            "permitted_operations": ["inspect", "trace", "sparse_edit", "evaluate"],
            "max_delta_l2": 5.0,
        },
    }

    resp = client.post("/api/v1/experiments/specs/run", json=spec_payload)
    assert resp.status_code == 200, resp.text
    report = ExperimentSpecExecutionReport.model_validate(resp.json())
    assert report.total_cells == 6
    assert report.completed_cells == 2  # analysis_only + sparse-boost on gpt2
    assert report.failed_cells == 1  # disallowed-scale on gpt2
    assert report.skipped_cells == 3  # 3 methods on llama mismatch

    # Round-trip specification identity and verify model_id exclusion keeps spec_digest portable across architectures
    re_spec = ExperimentSpec.model_validate(report.spec.model_dump())
    assert re_spec.spec_digest() == report.spec_digest
    assert handle.verify_state("full") == handle.base_fingerprint


def test_two_parameter_candidate_stack_controlled_against_declared_baseline_and_ambiguous_refused(tmp_path):
    handle = _load_toy(tmp_path, "stack-control-model")
    ds_id = _import_eval_dataset(tmp_path, "stack-control-ds")
    engine = get_weight_transform_engine()

    # Apply a prior baseline edit (p_base) followed by a two-parameter candidate stack (p_cand_1, p_cand_2)
    p_base = asyncio.run(
        engine.apply_patch(
            PatchManifest(
                model_id=handle.model_id,
                patch_name="prior-base-edit",
                target_layer="transformer.h.0.mlp.c_proj.bias",
                operation="sparse_edit",
                indices=[[0], [1]],
                values=[0.1, -0.1],
            )
        )
    )
    p_cand_1 = asyncio.run(
        engine.apply_patch(
            PatchManifest(
                model_id=handle.model_id,
                patch_name="cand-param-1",
                target_layer="transformer.h.1.mlp.c_proj.bias",
                operation="sparse_edit",
                indices=[[0], [1]],
                values=[0.5, -0.5],
            )
        )
    )
    p_cand_2 = asyncio.run(
        engine.apply_patch(
            PatchManifest(
                model_id=handle.model_id,
                patch_name="cand-param-2",
                target_layer="lm_head.weight",
                operation="sparse_edit",
                indices=[[6, i] for i in range(8)],
                values=[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
        )
    )

    # 1. Ambiguous baseline (comparing only the last patch without declaring p_base and p_cand_1) is refused!
    with pytest.raises(Conflict, match="baseline_patch_ids"):
        get_comparison_service().run(
            ComparisonRequest(
                model_id=handle.model_id,
                patch_id=p_cand_2.patch_id,
                resamples=999,
                protocol={
                    "max_new_tokens": 1,
                    "decision_rule": "requirements",
                    "panels": [
                        {
                            "dataset_id": ds_id,
                            "split": "dev",
                            "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                        }
                    ],
                },
            )
        )

    # 2. Mismatched parameter subspace/shape is refused!
    with pytest.raises(Invalid, match="Mismatched subspace/shape"):
        get_comparison_service().run(
            ComparisonRequest(
                model_id=handle.model_id,
                baseline_patch_ids=[p_base.patch_id],
                candidate_patch_ids=[p_cand_1.patch_id, p_cand_2.patch_id],
                expected_parameter_shapes={"lm_head.weight": [99, 99]},
                resamples=999,
                protocol={
                    "max_new_tokens": 1,
                    "decision_rule": "requirements",
                    "panels": [
                        {
                            "dataset_id": ds_id,
                            "split": "dev",
                            "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                        }
                    ],
                },
            )
        )

    # 3. Full two-parameter candidate stack controlled against declared baseline [p_base] succeeds with aggregate norm
    result = get_comparison_service().run(
        ComparisonRequest(
            model_id=handle.model_id,
            baseline_patch_ids=[p_base.patch_id],
            candidate_patch_ids=[p_cand_1.patch_id, p_cand_2.patch_id],
            expected_parameter_shapes={
                "transformer.h.1.mlp.c_proj.bias": [8],
                "lm_head.weight": [16, 8],
            },
            resamples=999,
            protocol={
                "max_new_tokens": 1,
                "decision_rule": "requirements",
                "panels": [
                    {
                        "dataset_id": ds_id,
                        "split": "dev",
                        "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                    }
                ],
            },
        )
    )
    assert result.status == "completed"
    assert result.decision == "supported"
    assert result.no_op_r1 and result.no_op_r2 and result.candidate_r2
    assert result.addressed_elements == 2 + 8
    expected_agg_norm = math.sqrt(p_cand_1.delta_norm**2 + p_cand_2.delta_norm**2)
    cand_run = next(r for r in result.runs if r.kind == "candidate")
    assert cand_run.delta_l2 == pytest.approx(expected_agg_norm, rel=1e-5)
    assert len(cand_run.patches) == 2
    assert all(r.norm_matched and len(r.patches) == 2 for r in result.runs if r.kind == "random")
