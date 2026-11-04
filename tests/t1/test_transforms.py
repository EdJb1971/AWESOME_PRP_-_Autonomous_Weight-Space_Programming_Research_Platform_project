import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from backend.src.hardware.memory_guard import get_memory_guard
from backend.src.hardware.tensor_loader import get_tensor_loader
from backend.src.main import app
from backend.src.transforms.manifest_validator import (
    PatchManifest,
    TransformCategory,
    TransformOperation,
    categorize_transformation,
)
from backend.src.transforms.rollback_manager import get_rollback_manager
from backend.src.transforms.transform_engine import get_weight_transform_engine

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def setup_test_model(tmp_path):
    loader = get_tensor_loader()
    model_file = tmp_path / "test_weights.safetensors"
    w1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    b1 = torch.tensor([0.1, 0.2], dtype=torch.float32)
    save_file({"dense.weight": w1, "dense.bias": b1}, str(model_file))
    loader.register_model_checkpoint("test-model-wf", str(model_file))
    return "test-model-wf"


@pytest.fixture
def isolated_model(tmp_path):
    loader = get_tensor_loader()
    model_file = tmp_path / "isolated_weights.safetensors"
    weight = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32)
    save_file({"layer.weight": weight}, str(model_file))
    model_id = "test-iso-model"
    loader.register_model_checkpoint(model_id, str(model_file))
    return model_id


def test_apply_sparse_patch_and_rollback(setup_test_model):
    model_id = setup_test_model
    loader = get_tensor_loader()
    orig_tensor = loader.load_tensor_slice(model_id, "dense.weight")
    orig_hash = loader.compute_tensor_sha256(orig_tensor)

    # 1. Apply sparse edit
    payload = {
        "model_id": model_id,
        "patch_name": "sparse_intervention_1",
        "target_layer": "dense.weight",
        "transform_type": "DIRECT_WSP",
        "operation": "sparse_edit",
        "indices": [[0, 1]],
        "values": [0.5],
        "max_delta_l2": 1.0,
    }
    response = client.post("/api/v1/transforms/apply", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["baseline_hash"] == orig_hash
    assert data["patched_hash"] != orig_hash
    assert data["budget_cleared"] is True
    assert data["category"] == "DIRECT_WSP"
    patch_id = data["patch_id"]

    # Verify tensor modification in memory
    patched_tensor = loader.load_tensor_slice(model_id, "dense.weight")
    assert patched_tensor[0, 1].item() == pytest.approx(2.5)

    # 2. Rollback to baseline and verify SHA-256 equivalence
    rb_payload = {
        "model_id": model_id,
        "patch_id": patch_id,
    }
    rb_response = client.post("/api/v1/transforms/rollback", json=rb_payload, headers=AUTH_HEADERS)
    assert rb_response.status_code == 200, rb_response.text
    rb_data = rb_response.json()
    assert rb_data["success"] is True
    assert rb_data["verified_hash"] == orig_hash

    # Check tensor bitwise restored
    restored_tensor = loader.load_tensor_slice(model_id, "dense.weight")
    assert loader.compute_tensor_sha256(restored_tensor) == orig_hash
    assert torch.equal(restored_tensor, orig_tensor)


def test_patch_l2_budget_exceeded(setup_test_model):
    model_id = setup_test_model
    payload = {
        "model_id": model_id,
        "patch_name": "exceed_budget",
        "target_layer": "dense.weight",
        "transform_type": "DIRECT_WSP",
        "operation": "sparse_edit",
        "indices": [[0, 0]],
        "values": [10.0],
        "max_delta_l2": 1.0,
    }
    response = client.post("/api/v1/transforms/apply", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 400
    assert "budget" in response.text.lower()


def test_low_rank_update_and_categorization(setup_test_model):
    model_id = setup_test_model
    payload = {
        "model_id": model_id,
        "patch_name": "lora_rank_1",
        "target_layer": "dense.weight",
        "transform_type": "HYBRID_WSP",
        "operation": "low_rank_update",
        "rank": 1,
        "u_matrix": [[0.1], [0.2]],
        "v_matrix": [[0.3, 0.4]],
    }
    response = client.post("/api/v1/transforms/apply", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["category"] == "HYBRID_WSP"
    assert data["delta_norm"] > 0.0

    # Rollback
    patch_id = data["patch_id"]
    rb_resp = client.post(
        "/api/v1/transforms/rollback",
        json={"model_id": model_id, "patch_id": patch_id},
        headers=AUTH_HEADERS,
    )
    assert rb_resp.status_code == 200


def test_scalar_scale_categorization(setup_test_model):
    model_id = setup_test_model
    payload = {
        "model_id": model_id,
        "patch_name": "scaling",
        "target_layer": "dense.bias",
        "transform_type": "CONVENTIONAL",
        "operation": "scalar_scale",
        "values": [0.8],
    }
    response = client.post("/api/v1/transforms/apply", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["category"] == "CONVENTIONAL"


def test_invalid_rollback_patch_id(setup_test_model):
    response = client.post(
        "/api/v1/transforms/rollback",
        json={"model_id": setup_test_model, "patch_id": "nonexistent_patch"},
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 404


def test_export_preserves_transformed_model(setup_test_model):
    model_id = setup_test_model
    client.post(
        "/api/v1/transforms/apply",
        json={
            "model_id": model_id,
            "patch_name": "mod",
            "target_layer": "dense.bias",
            "transform_type": "DIRECT_WSP",
            "operation": "sparse_edit",
            "indices": [[0]],
            "values": [0.05],
        },
        headers=AUTH_HEADERS,
    )

    export_resp = client.post(
        "/api/v1/models/export",
        json={"model_id": model_id, "target_format": "gguf", "parity_tolerance": 0.01},
        headers=AUTH_HEADERS,
    )
    assert export_resp.status_code == 200
    res = export_resp.json()
    assert res["verified"] is True
    assert res["format"] == "gguf"


@pytest.mark.asyncio
async def test_failed_budget_does_not_leak_backup(isolated_model):
    engine = get_weight_transform_engine()
    rollback_mgr = get_rollback_manager()
    manifest = PatchManifest(
        patch_id="patch-exceed-test",
        model_id=isolated_model,
        patch_name="budget_overflow",
        target_layer="layer.weight",
        transform_type=TransformCategory.DIRECT_WSP,
        operation=TransformOperation.SPARSE_EDIT,
        indices=[[0, 0]],
        values=[50.0],
        max_delta_l2=0.5,
    )
    with pytest.raises(ValueError, match="exceeds budget limit"):
        await engine.apply_patch(manifest)

    assert not rollback_mgr.has_patch("patch-exceed-test")


@pytest.mark.asyncio
async def test_low_rank_dimension_validation(isolated_model):
    engine = get_weight_transform_engine()
    manifest = PatchManifest(
        patch_id="patch-rank-mismatch",
        model_id=isolated_model,
        patch_name="lora_mismatch",
        target_layer="layer.weight",
        transform_type=TransformCategory.HYBRID_WSP,
        operation=TransformOperation.LOW_RANK_UPDATE,
        rank=2,
        u_matrix=[[1.0, 2.0]],
        v_matrix=[[1.0, 0.0]],
    )
    with pytest.raises(ValueError, match="Inner dimension mismatch"):
        await engine.apply_patch(manifest)


def test_categorization_boundary_conditions():
    manifest_sparse = PatchManifest(
        model_id="m1",
        target_layer="l1",
        transform_type=TransformCategory.DIRECT_WSP,
        operation=TransformOperation.SPARSE_EDIT,
        indices=[[0, 0]],
        values=[0.1],
    )
    cat_direct = categorize_transformation(manifest_sparse, [10, 10])
    assert cat_direct == TransformCategory.DIRECT_WSP

    manifest_dense_sparse = PatchManifest(
        model_id="m1",
        target_layer="l1",
        transform_type=TransformCategory.DIRECT_WSP,
        operation=TransformOperation.SPARSE_EDIT,
        indices=[[i, 0] for i in range(10)],
        values=[0.1] * 10,
    )
    cat_hybrid = categorize_transformation(manifest_dense_sparse, [10, 10])
    assert cat_hybrid == TransformCategory.HYBRID_WSP


@pytest.mark.asyncio
async def test_rollback_synchronizes_memory_guard(setup_test_model):
    model_id = setup_test_model
    guard = get_memory_guard()
    engine = get_weight_transform_engine()
    rollback_mgr = get_rollback_manager()

    loader = get_tensor_loader()
    orig_tensor = loader.load_tensor_slice(model_id, "dense.weight")
    await guard.allocate_tensor_slice("dense.weight", orig_tensor, device="cpu")

    manifest = PatchManifest(
        model_id=model_id,
        target_layer="dense.weight",
        transform_type=TransformCategory.DIRECT_WSP,
        operation=TransformOperation.SPARSE_EDIT,
        indices=[[0, 0]],
        values=[9.0],
    )
    res = await engine.apply_patch(manifest)
    patched_guard_tensor = await guard.allocate_tensor_slice("dense.weight", device="cpu")
    assert patched_guard_tensor[0, 0].item() == pytest.approx(10.0)

    await rollback_mgr.rollback_to_baseline(model_id, res.patch_id)
    restored_guard_tensor = await guard.allocate_tensor_slice("dense.weight", device="cpu")
    assert restored_guard_tensor[0, 0].item() == pytest.approx(1.0)
