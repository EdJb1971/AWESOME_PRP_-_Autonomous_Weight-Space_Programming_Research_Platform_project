"""Edits, inspection and forward passes must see the same actual parameters."""

import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load_file, save_file

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.core.errors import NotFound, StateIntegrityError
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.main import app
from weightforge.runtime.models import content_digest, get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def live_identity(tmp_path):
    path = tmp_path / "identity"
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))


def manifest(handle, **kwargs):
    return PatchManifest(
        model_id=handle.model_id,
        target_layer="lm_head.weight",
        transform_type="DIRECT_WSP",
        operation="sparse_edit",
        indices=[[6, 0]],
        values=[0.5],
        **kwargs,
    )


def test_live_forward_and_baseline_rollback_r1_r2(live_identity):
    handle = live_identity
    loader = get_tensor_loader()
    source = handle.checkpoint_path / "model.safetensors"
    file_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    original = handle.info()
    tokens = torch.tensor([[4, 5]])
    with torch.inference_mode():
        before = handle.module(tokens).logits.clone()
    with TestClient(app, headers=AUTH) as client:
        response = client.post("/api/v1/transforms/apply", json=manifest(handle).model_dump(mode="json"))
        assert response.status_code == 200, response.text
        patched = response.json()
        assert patched["state_id"] != original.state_id
        assert patched["content_digest"] != original.content_digest
        assert patched["content_digest"] == content_digest(handle.module)
        with torch.inference_mode():
            after = handle.module(tokens).logits
        assert not torch.equal(before, after)
        assert torch.equal(loader.load_tensor_slice(handle.model_id, "lm_head.weight"), handle.module.lm_head.weight)
        stats = client.post(
            "/api/v1/models/inspect/tensor", json={"model_id": handle.model_id, "tensor_name": "lm_head.weight"}
        )
        assert stats.status_code == 200
        assert stats.json()["l2_norm"] == pytest.approx(float(handle.module.lm_head.weight.norm().detach()), abs=5e-5)
        result = client.post(
            "/api/v1/transforms/rollback", json={"model_id": handle.model_id, "patch_id": patched["patch_id"]}
        )
        assert result.status_code == 200, result.text
        restored = result.json()
        assert restored["verification_scope"] == "live_parameter"
        assert restored["content_digest"] == original.base_fingerprint == original.content_digest  # R1
        assert restored["state_id"] == original.state_id
        with torch.inference_mode():
            assert torch.equal(handle.module(tokens).logits, before)  # R2, same process/environment
    assert hashlib.sha256(source.read_bytes()).hexdigest() == file_hash


def test_baseline_is_checkpoint_not_live_memory(live_identity):
    handle = live_identity
    loader = get_tensor_loader()
    expected = loader.load_baseline_tensor(handle.model_id, "lm_head.weight")
    with torch.no_grad():
        handle.module.lm_head.weight.fill_(99)
    manager = get_rollback_manager()
    baseline_hash = manager.save_patch_backup(
        "corrupted-live", handle.model_id, "lm_head.weight", handle.module.lm_head.weight
    )
    assert baseline_hash == loader.compute_tensor_sha256(expected)
    assert torch.equal(manager._baseline_tensors[handle.model_id]["lm_head.weight"], expected)
    with pytest.raises(StateIntegrityError):
        handle.info()


def test_changed_checkpoint_refuses_patch(live_identity):
    handle = live_identity
    before = content_digest(handle.module)
    path = handle.checkpoint_path / "model.safetensors"
    weights = load_file(path)
    weights["lm_head.weight"] = weights["lm_head.weight"].clone() + 2
    save_file(weights, path, metadata={"format": "pt"})
    with TestClient(app, headers=AUTH) as client:
        response = client.post("/api/v1/transforms/apply", json=manifest(handle).model_dump(mode="json"))
        assert response.status_code == 409
    assert content_digest(handle.module) == before


def test_reregister_clears_old_parameter_and_rollback(tmp_path):
    loader = get_tensor_loader()
    path = tmp_path / "weights.safetensors"
    save_file({"dense.weight": torch.ones(2, 2)}, path)
    loader.register_model_checkpoint("same-id", str(path))
    patch = PatchManifest(
        model_id="same-id",
        target_layer="dense.weight",
        transform_type="DIRECT_WSP",
        operation="sparse_edit",
        indices=[[0, 0]],
        values=[5],
    )
    asyncio.run(get_weight_transform_engine().apply_patch(patch))
    assert loader.load_tensor_slice("same-id", "dense.weight")[0, 0] == 6
    loader.register_model_checkpoint("same-id", str(path))
    assert torch.equal(loader.load_tensor_slice("same-id", "dense.weight"), torch.ones(2, 2))
    with pytest.raises(NotFound):
        asyncio.run(get_rollback_manager().rollback_to_baseline("same-id", patch.patch_id))
    assert not hasattr(loader, "_active_overrides")


def test_tied_aliases_share_parameter_and_lock(tiny_gpt2):
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(tiny_gpt2.path)))
    loader = get_tensor_loader()
    assert loader.parameter(handle.model_id, "lm_head.weight") is loader.parameter(
        handle.model_id, "transformer.wte.weight"
    )
    assert loader.parameter_lock(handle.model_id, "lm_head.weight") is loader.parameter_lock(
        handle.model_id, "transformer.wte.weight"
    )


def test_threaded_edits_no_lost_updates(live_identity):
    handle = live_identity
    engine = get_weight_transform_engine()
    before = handle.module.lm_head.weight[6, 0].item()

    def edit(_):
        return asyncio.run(engine.apply_patch(manifest(handle)))

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(edit, range(8)))
    assert handle.module.lm_head.weight[6, 0].item() == before + 4
    assert len({result.state_id for result in results}) == 8


def test_unload_removes_parameter_and_patch_access(live_identity):
    handle = live_identity
    result = asyncio.run(get_weight_transform_engine().apply_patch(manifest(handle)))
    get_model_runtime().unload(handle.model_id)
    with pytest.raises(NotFound):
        get_tensor_loader().load_tensor_slice(handle.model_id, "lm_head.weight")
    with pytest.raises(NotFound):
        asyncio.run(get_rollback_manager().rollback_to_baseline(handle.model_id, result.patch_id))


def test_nonfinite_edit_rejected_before_mutation(live_identity):
    handle = live_identity
    before = content_digest(handle.module)
    payload = manifest(handle).model_dump_json().replace('"values":[0.5]', '"values":[NaN]')
    with TestClient(app, headers=AUTH) as client:
        response = client.post(
            "/api/v1/transforms/apply", content=payload, headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
    assert content_digest(handle.module) == before


def test_duplicate_patch_id_does_not_overwrite_backup(live_identity):
    handle = live_identity
    patch = manifest(handle, patch_id="unique-patch")
    with TestClient(app, headers=AUTH) as client:
        assert client.post("/api/v1/transforms/apply", json=patch.model_dump(mode="json")).status_code == 200
        digest = content_digest(handle.module)
        assert client.post("/api/v1/transforms/apply", json=patch.model_dump(mode="json")).status_code == 409
        assert content_digest(handle.module) == digest


def test_nonfinite_derived_delta_refused(live_identity):
    handle = live_identity
    patch = manifest(handle).model_dump(mode="json")
    patch["values"] = [1e38]
    before = content_digest(handle.module)
    with TestClient(app, headers=AUTH) as client:
        response = client.post("/api/v1/transforms/apply", json=patch)
        assert response.status_code == 400
    assert content_digest(handle.module) == before


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_low_precision_baseline_restore_r1(live_identity, dtype):
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(live_identity.checkpoint_path), dtype=dtype))
    initial = handle.info()
    result = asyncio.run(get_weight_transform_engine().apply_patch(manifest(handle)))
    report = asyncio.run(get_rollback_manager().rollback_to_baseline(handle.model_id, result.patch_id))
    assert report.state_id == initial.state_id
    assert report.content_digest == initial.content_digest == initial.base_fingerprint


def test_out_of_band_write_is_hard_integrity_error(live_identity):
    handle = live_identity
    state_id = handle.state_id
    with torch.no_grad():
        handle.module.lm_head.weight[0, 0] += 1
    digest = content_digest(handle.module)
    with TestClient(app, headers=AUTH) as client:
        info = client.get(f"/api/v1/models/{handle.model_id}")
        assert info.status_code == 409
        assert info.json()["code"] == "state_integrity_error"
        response = client.post("/api/v1/transforms/apply", json=manifest(handle).model_dump(mode="json"))
        assert response.status_code == 409
        assert response.json()["code"] == "state_integrity_error"
    assert handle.state_id == state_id
    assert content_digest(handle.module) == digest


def test_reload_same_checkpoint_is_clean(live_identity):
    handle = live_identity
    asyncio.run(get_weight_transform_engine().apply_patch(manifest(handle)))
    reloaded = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(handle.checkpoint_path)))
    assert reloaded.model_id != handle.model_id
    assert reloaded.info().content_digest == reloaded.base_fingerprint == handle.base_fingerprint
    assert content_digest(handle.module) != content_digest(reloaded.module)
