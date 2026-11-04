import pytest
from fastapi.testclient import TestClient

from backend.src.catalog.catalog_models import CatalogRegistrationRequest
from backend.src.catalog.catalog_service import get_catalog_service
from backend.src.main import app
from backend.src.orchestrator.lineage_tracker import get_lineage_tracker

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.mark.asyncio
async def test_catalog_registration_and_search():
    tracker = get_lineage_tracker()
    session_id = "test-sess-cat-1"
    patch_id = "patch-cat-verified-1"
    await tracker.create_session(
        session_id=session_id, hypothesis="Weight modification improves attention", model_id="model-1"
    )
    await tracker.append_step(
        session_id=session_id,
        step_id="step-apply",
        phase="weight_transformation",
        action="apply_patch",
        metrics={"delta_norm": 0.12},
        tool_arguments={
            "patch_id": patch_id,
            "patch_name": "attn_patch",
            "target_layer": "layers.0.weight",
            "transform_type": "DIRECT_WSP",
            "operation": "sparse_edit",
        },
        output_summary={
            "patch_id": patch_id,
            "baseline_hash": "aaa",
            "patched_hash": "bbb",
            "delta_norm": 0.12,
            "category": "DIRECT_WSP",
        },
    )
    await tracker.append_step(
        session_id=session_id,
        step_id="step-bench",
        phase="benchmarking",
        action="run_benchmark",
        metrics={"candidate_score": 0.88},
        tool_arguments={"patch_id": patch_id, "benchmark_suite": "suite_a", "split": "val"},
        output_summary={
            "candidate_score": 0.88,
            "delta_vs_baseline": 0.08,
            "regression_detected": False,
            "exposure_count": 1,
            "controls": {
                "unmodified_baseline": 0.80,
                "random_perturbation": 0.50,
                "magnitude_matched_noise": 0.55,
                "no_op_control": 0.80,
            },
        },
    )
    reg_payload = {
        "patch_id": patch_id,
        "session_id": session_id,
        "hypothesis": "Weight modification improves attention",
        "reproduction_conditions": {"seed": 42},
    }
    reg_resp = client.post("/api/v1/catalog/register", json=reg_payload, headers=AUTH_HEADERS)
    assert reg_resp.status_code == 200, reg_resp.text
    reg_data = reg_resp.json()
    assert "catalog_id" in reg_data
    assert reg_data["status"] == "indexed"
    catalog_id = reg_data["catalog_id"]
    search_resp = client.get("/api/v1/catalog/entries?query=attention", headers=AUTH_HEADERS)
    assert search_resp.status_code == 200
    search_data = search_resp.json()
    assert search_data["total"] >= 1
    detail_resp = client.get(f"/api/v1/catalog/entries/{catalog_id}", headers=AUTH_HEADERS)
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["patch_id"] == patch_id
    assert detail["target_layer"] == "layers.0.weight"
    assert detail["transform_category"] == "DIRECT_WSP"


@pytest.mark.asyncio
async def test_duplicate_registration_rejected():
    tracker = get_lineage_tracker()
    session_id = "any-session"
    patch_id = "duplicate-patch"
    await tracker.create_session(session_id=session_id, hypothesis="Hypothesis dup", model_id="model-1")
    await tracker.append_step(
        session_id=session_id,
        step_id="step-bench-dup",
        phase="benchmarking",
        action="run_benchmark",
        metrics={"candidate_score": 0.85},
        tool_arguments={"patch_id": patch_id, "benchmark_suite": "suite_a", "split": "val"},
        output_summary={
            "candidate_score": 0.85,
            "delta_vs_baseline": 0.05,
            "regression_detected": False,
            "exposure_count": 1,
            "controls": {
                "unmodified_baseline": 0.80,
                "random_perturbation": 0.50,
                "magnitude_matched_noise": 0.55,
                "no_op_control": 0.80,
            },
        },
    )
    service = get_catalog_service()
    req = CatalogRegistrationRequest(patch_id=patch_id, session_id=session_id, hypothesis="Hypothesis dup")
    await service.register_patch(req)
    dup_resp = client.post(
        "/api/v1/catalog/register",
        json={"patch_id": patch_id, "session_id": session_id, "hypothesis": "Hypothesis dup"},
        headers=AUTH_HEADERS,
    )
    assert dup_resp.status_code == 409


def test_catalog_auth_enforcement():
    resp = client.get("/api/v1/catalog/entries")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_regression_detected_registration_rejected():
    tracker = get_lineage_tracker()
    session_id = "reg-sess"
    patch_id = "reg-patch"
    await tracker.create_session(session_id=session_id, hypothesis="Regression test", model_id="model-1")
    await tracker.append_step(
        session_id=session_id,
        step_id="step-bench-reg",
        phase="benchmarking",
        action="run_benchmark",
        metrics={"candidate_score": 0.40},
        tool_arguments={"patch_id": patch_id, "benchmark_suite": "suite_a", "split": "val"},
        output_summary={
            "candidate_score": 0.40,
            "delta_vs_baseline": -0.40,
            "regression_detected": True,
            "exposure_count": 1,
            "controls": {
                "unmodified_baseline": 0.80,
                "random_perturbation": 0.50,
                "magnitude_matched_noise": 0.55,
                "no_op_control": 0.80,
            },
        },
    )
    reg_payload = {
        "patch_id": patch_id,
        "session_id": session_id,
        "hypothesis": "Regression test",
    }
    resp = client.post("/api/v1/catalog/register", json=reg_payload, headers=AUTH_HEADERS)
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_unbenchmarked_registration_rejected():
    tracker = get_lineage_tracker()
    session_id = "unbench-sess"
    patch_id = "unbench-patch"
    await tracker.create_session(session_id=session_id, hypothesis="Unbenchmarked test", model_id="model-1")
    reg_payload = {
        "patch_id": patch_id,
        "session_id": session_id,
        "hypothesis": "Unbenchmarked test",
    }
    resp = client.post("/api/v1/catalog/register", json=reg_payload, headers=AUTH_HEADERS)
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_nonexistent_session_registration_rejected():
    reg_payload = {
        "patch_id": "patch-no-sess",
        "session_id": "nonexistent-session-id",
        "hypothesis": "No session test",
    }
    resp = client.post("/api/v1/catalog/register", json=reg_payload, headers=AUTH_HEADERS)
    assert resp.status_code == 404
