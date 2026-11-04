"""R1 stack/replay acceptance and transactional failure boundaries, without network."""

import asyncio

import pytest
import torch
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.core.errors import Conflict, StateIntegrityError
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.main import app
from weightforge.runtime.models import content_digest, get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.payloads import payload_path
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "stack-model"
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))


def apply(handle, column=0, **changes):
    body = {
        "model_id": handle.model_id,
        "target_layer": "lm_head.weight",
        "transform_type": "DIRECT_WSP",
        "operation": "sparse_edit",
        "indices": [[6, column]],
        "values": [0.375],
    }
    body.update(changes)
    return asyncio.run(get_weight_transform_engine().apply_patch(PatchManifest(**body)))


def identity(handle):
    return handle.state_id, handle.verify_state(), handle.module.lm_head.weight.detach().clone()


def assert_identity(handle, saved):
    assert (handle.state_id, handle.verify_state()) == saved[:2]
    assert torch.equal(handle.module.lm_head.weight, saved[2])


def test_top_revert_preserves_a_and_both_identifiers_r1(model):
    initial = identity(model)
    a = apply(model)
    post_a = identity(model)
    b = apply(model)
    report = get_rollback_manager().revert(model.model_id, b.patch_id)
    assert report.success and not report.restores_original_baseline
    assert_identity(model, post_a)
    get_rollback_manager().revert(model.model_id, a.patch_id)
    assert_identity(model, initial)


def test_fast_verify_remembers_reverted_parameters(model):
    manager = get_rollback_manager()
    patch = apply(model)
    manager.revert(model.model_id, patch.patch_id)
    with torch.no_grad():
        model.module.lm_head.weight[6, 0].add_(1)
    with pytest.raises(StateIntegrityError, match="lm_head.weight"):
        manager.report(model.model_id, mode="fast")


def test_disjoint_middle_revert_then_top_restores_base(model):
    initial = identity(model)
    a = apply(model, 0)
    b = apply(model, 1)
    get_rollback_manager().revert(model.model_id, a.patch_id)
    assert model.module.lm_head.weight[6, 0] == initial[2][6, 0]
    assert model.module.lm_head.weight[6, 1] == initial[2][6, 1] + 0.375
    get_rollback_manager().revert(model.model_id, b.patch_id)
    assert_identity(model, initial)


@pytest.mark.parametrize("dense", [False, True])
def test_noncommuting_middle_is_refused_atomically(model, dense):
    a = apply(model)
    if dense:
        apply(model, operation="scalar_scale", indices=None, values=None, scale_factor=1.1)
    else:
        apply(model)
    before = identity(model)
    with pytest.raises(Conflict, match="Non-commuting"):
        get_rollback_manager().revert(model.model_id, a.patch_id)
    assert_identity(model, before)
    assert len(get_rollback_manager().stack(model.model_id).patches) == 2


def test_corruption_named_full_verify_and_explicit_recovery(model):
    initial = identity(model)
    apply(model)
    unchanged_id = model.state_id
    name = "transformer.ln_f.weight"
    with torch.no_grad():
        model.module.get_parameter(name).add_(1)
    with TestClient(app, headers=AUTH) as client:
        prefix = f"/api/v1/models/{model.model_id}"
        fast = client.post(prefix + "/verify", json={"mode": "fast"})
        assert fast.status_code == 200
        assert name not in fast.json()["checked_parameters"]
        result = client.post(prefix + "/verify", json={"mode": "full"})
        assert result.status_code == 409 and name in result.text
        assert model.state_id == unchanged_id
        stack = client.get(prefix + "/patches")
        assert stack.status_code == 200 and stack.json()["integrity"] == "corrupted"
        assert client.get("/api/v1/models").json()[0]["integrity"] == "corrupted"
        assert client.post(prefix + "/reset", json={}).status_code == 409
        recovered = client.post(prefix + "/reset", json={"recover_corruption": True})
        assert recovered.status_code == 200, recovered.text
        assert recovered.json()["verification_scope"] == "full_model"
        assert recovered.json()["restores_original_baseline"]
    assert_identity(model, initial)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("dense", [False, True])
def test_stored_value_replay_fresh_runtime_identity_r1(model, dtype, dense):
    runtime = get_model_runtime()
    path = str(model.checkpoint_path)
    runtime.unload(model.model_id)
    first = runtime.load(LoadModelRequest(checkpoint_path=path, dtype=dtype))
    kwargs = {"operation": "scalar_scale", "indices": None, "values": None, "scale_factor": 1.123} if dense else {}
    apply(first, **kwargs)
    saved = identity(first)
    record = get_rollback_manager().stack(first.model_id).patches[0]
    second = runtime.load(LoadModelRequest(checkpoint_path=path, dtype=dtype))
    report = get_rollback_manager().replay(second.model_id, record)
    assert report.verification_scope == "full_model"
    assert_identity(second, saved)
    assert "model_id" not in record.state_manifest()
    with pytest.raises(Conflict, match="already active"):
        get_rollback_manager().replay(second.model_id, record)


def test_payload_tampering_refused_without_mutation(model):
    apply(model)
    manager = get_rollback_manager()
    record = manager.stack(model.model_id).patches[0]
    before = identity(model)
    path = payload_path(record.payload_digest)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(StateIntegrityError, match="hash check"):
        manager.revert(model.model_id, record.patch_id)
    assert_identity(model, before)


@pytest.mark.parametrize("failure", ["writer", "ledger"])
def test_partial_failure_restores_live_weights_and_ledger(model, monkeypatch, failure):
    apply(model)
    before = identity(model)
    manager = get_rollback_manager()
    records = manager.stack(model.model_id).patches
    loader = get_tensor_loader()
    original = loader.write_parameter if failure == "writer" else model.commit_state

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected failure after mutation")

    monkeypatch.setattr(
        loader if failure == "writer" else model, "write_parameter" if failure == "writer" else "commit_state", fail
    )
    with pytest.raises(RuntimeError, match="injected failure"):
        apply(model, 1)
    assert_identity(model, before)
    assert manager.stack(model.model_id).patches == records


def test_partial_reset_failure_restores_entire_patched_state(model, monkeypatch):
    apply(model)
    before = identity(model)
    loader = get_tensor_loader()
    write = loader.write_parameter
    calls = 0

    def fail_after_second_write(*args):
        nonlocal calls
        write(*args)
        calls += 1
        if calls == 2:
            raise RuntimeError("injected reset failure")

    monkeypatch.setattr(loader, "write_parameter", fail_after_second_write)
    with pytest.raises(RuntimeError, match="reset failure"):
        get_rollback_manager().reset(model.model_id)
    assert_identity(model, before)
    assert len(get_rollback_manager().stack(model.model_id).patches) == 1


def test_middle_overlap_refusal_resolves_tied_aliases(tiny_gpt2):
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(tiny_gpt2.path)))
    a = apply(handle)
    apply(handle, target_layer="transformer.wte.weight")
    records = get_rollback_manager().stack(handle.model_id).patches
    assert records[0].target_layer == records[1].target_layer
    with pytest.raises(Conflict, match="overlap"):
        get_rollback_manager().revert(handle.model_id, a.patch_id)
    handle.verify_state()


def test_duplicate_uuid_and_changed_manifest_replay_refused(model):
    a = apply(model)
    before = identity(model)
    with pytest.raises(Conflict, match="already been used"):
        apply(model, patch_id=a.patch_id)
    assert_identity(model, before)
    manager = get_rollback_manager()
    record = manager.stack(model.model_id).patches[0]
    manager.revert(model.model_id, a.patch_id)
    with pytest.raises(Conflict, match="different stored manifest"):
        manager.replay(model.model_id, record.model_copy(update={"patch_name": "changed"}))


def test_incremental_apply_hashes_only_written_parameter(model, monkeypatch):
    from weightforge.runtime import models

    def unexpected_full_scan(*args):
        raise AssertionError("Apply must not scan every live parameter")

    monkeypatch.setattr(models, "model_leaves", unexpected_full_scan)
    apply(model)
    monkeypatch.undo()
    assert model.expected_digest == content_digest(model.module)


def test_new_stack_endpoints_require_auth_and_validate_inputs(model):
    prefix = f"/api/v1/models/{model.model_id}"
    with TestClient(app) as client:
        assert client.get(prefix + "/patches").status_code == 401
        assert client.post(prefix + "/reset", json={}).status_code == 401
        assert client.post(prefix + "/verify", json={}).status_code == 401
    with TestClient(app, headers=AUTH) as client:
        assert client.post(prefix + "/verify", json={"mode": "pretend"}).status_code == 422
        assert client.post(prefix + "/patches/replay", json={"payload_digest": "../escape"}).status_code == 422
        assert client.post(prefix + "/patches/absent/revert").status_code == 404


def test_patch_budgets_refuse_before_live_mutation(model, monkeypatch):
    from weightforge.config import get_settings
    from weightforge.core.errors import Invalid

    before = identity(model)
    monkeypatch.setattr(get_settings(), "max_patch_blob_bytes", 1)
    with pytest.raises(Invalid, match="byte budget"):
        apply(model)
    assert_identity(model, before)
    monkeypatch.setattr(get_settings(), "max_patch_blob_bytes", 512 * 1024**2)
    monkeypatch.setattr(get_settings(), "max_active_patches", 1)
    apply(model)
    before = identity(model)
    with pytest.raises(Conflict, match="budget"):
        apply(model)
    assert_identity(model, before)


def test_replay_preimage_refusal_and_wrong_base_are_atomic(model):
    manager = get_rollback_manager()
    apply(model)
    record = manager.stack(model.model_id).patches[0]
    manager.revert(model.model_id, record.patch_id)
    apply(model, values=[0.125])
    before = identity(model)
    with pytest.raises(StateIntegrityError, match="preimage"):
        manager.replay(model.model_id, record)
    assert_identity(model, before)
    other = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(model.checkpoint_path), dtype="float16"))
    with pytest.raises(StateIntegrityError, match="base model"):
        manager.replay(other.model_id, record)


def test_patch_blob_root_cannot_escape_data_dir(model, tmp_path):
    from weightforge.config import get_settings
    from weightforge.core.paths import PathNotAllowedError

    outside = tmp_path / "outside-blobs"
    outside.mkdir()
    root = get_settings().data_dir / "patch-blobs"
    try:
        root.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks requires Windows Developer Mode or elevated privileges")
    before = identity(model)
    with pytest.raises(PathNotAllowedError):
        apply(model)
    assert_identity(model, before)
    assert list(outside.iterdir()) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable; CPU replay is always covered")
def test_cpu_payload_replay_cuda_r1(model):
    apply(model)
    saved = identity(model)
    record = get_rollback_manager().stack(model.model_id).patches[0]
    other = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(model.checkpoint_path), device="cuda:0"))
    get_rollback_manager().replay(other.model_id, record)
    assert (other.state_id, other.verify_state()) == saved[:2]
    assert torch.equal(other.module.lm_head.weight.cpu(), saved[2])
