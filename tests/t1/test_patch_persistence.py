"""Durable R1 restore and fail-closed metadata/payload/storage surfaces."""

import asyncio
import json
import subprocess
import uuid

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load_file, save_file

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound, StateIntegrityError
from weightforge.core.singletons import reset_singletons
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.journals import canonical, journal_path, list_journals, read_journal
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.payloads import payload_path
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / "persistent-base"
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    return path


def load(path, dtype="float32"):
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path), dtype=dtype))


def apply(handle, column=0, **changes):
    values = {
        "model_id": handle.model_id,
        "target_layer": "lm_head.weight",
        "transform_type": "DIRECT_WSP",
        "operation": "sparse_edit",
        "indices": [[6, column]],
        "values": [0.375],
    }
    values.update(changes)
    return asyncio.run(get_weight_transform_engine().apply_patch(PatchManifest(**values)))


def saved(handle):
    return get_rollback_manager().stack(handle.model_id).journal_id


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_restart_restores_ordered_stack_state_records_and_undo_r1(model_path, dtype):
    first = load(model_path, dtype)
    a = apply(first)
    post_a = first.state_id, first.verify_state()
    b = apply(first)
    before_restart = first.state_id, first.verify_state()
    states = dict(first.state_records)
    journal_id = saved(first)
    reset_singletons()  # same data directory, entirely new runtime/loader/manager
    second = load(model_path, dtype)
    assert second.model_id != first.model_id
    report = get_rollback_manager().restore(second.model_id, journal_id)
    assert (report.state_id, report.content_digest) == before_restart
    assert report.verification_scope == "full_model"
    assert torch.equal(first.module.lm_head.weight, second.module.lm_head.weight)
    assert second.state_records == states
    get_rollback_manager().revert(second.model_id, b.patch_id)
    assert (second.state_id, second.verify_state()) == post_a
    assert read_journal(journal_id).revision == 3
    with pytest.raises(Conflict, match="already been used"):
        apply(second, patch_id=a.patch_id)


def test_restore_in_fresh_python_process_r1(model_path):
    first = load(model_path)
    apply(first)
    journal_id = saved(first)
    code = """
import json,sys,torch
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.rollback_manager import get_rollback_manager
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
h=get_model_runtime().load(LoadModelRequest(checkpoint_path=sys.argv[1],device='cpu'))
r=get_rollback_manager().restore(h.model_id,sys.argv[2])
print('RESTORED:'+json.dumps([r.state_id,r.content_digest]))
"""
    import sys

    result = subprocess.run(
        [sys.executable, "-c", code, str(model_path), journal_id],
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("RESTORED:"))
    assert json.loads(line.removeprefix("RESTORED:")) == [first.state_id, first.verify_state()]


@pytest.mark.parametrize(
    "kind", ["payload", "missing_payload", "provenance", "metadata", "duplicate_json", "version", "state"]
)
def test_tamper_and_missing_state_refused_before_any_live_write(model_path, monkeypatch, kind):
    first = load(model_path)
    apply(first)
    journal_id = saved(first)
    document = read_journal(journal_id)
    record = document.patches[0]
    if kind == "payload":
        path = payload_path(record.payload_digest)
        path.write_bytes(path.read_bytes() + b"tamper")
    elif kind == "missing_payload":
        payload_path(record.payload_digest).unlink()
    elif kind == "provenance":
        from weightforge.transforms.payloads import blob_root

        (blob_root() / (record.provenance.request_digest + ".json")).write_text("{}")
    else:
        path = journal_path(journal_id)
        envelope = json.loads(path.read_bytes())
        if kind == "metadata":
            envelope["document"]["content_digest"] = "0" * 64
        elif kind == "duplicate_json":
            path.write_bytes(b'{"document":{},"document":{},"sha256":"x"}')
        else:
            import hashlib

            envelope["document"]["schema_version" if kind == "version" else "state_id"] = (
                99 if kind == "version" else "0" * 64
            )
            envelope["sha256"] = hashlib.sha256(canonical(envelope["document"])).hexdigest()
        if kind != "duplicate_json":
            path.write_bytes(canonical(envelope))
    reset_singletons()
    second = load(model_path)
    baseline = second.state_id, second.verify_state()

    def never_write(*args):
        pytest.fail("Invalid restore must fail before any live parameter write")

    monkeypatch.setattr(get_tensor_loader(), "write_parameter", never_write)
    with pytest.raises(NotFound if kind == "missing_payload" else StateIntegrityError):
        get_rollback_manager().restore(second.model_id, journal_id)
    assert (second.state_id, second.verify_state()) == baseline


@pytest.mark.parametrize("change_after_load", [False, True])
def test_changed_checkpoint_is_refused_before_patch_write(model_path, monkeypatch, change_after_load):
    first = load(model_path)
    apply(first)
    journal_id = saved(first)
    reset_singletons()
    second = load(model_path) if change_after_load else None
    path = model_path / "model.safetensors"
    weights = load_file(path)
    weights["transformer.ln_f.weight"] = weights["transformer.ln_f.weight"].clone() + 1
    save_file(weights, path, metadata={"format": "pt"})
    second = second or load(model_path)
    baseline = second.state_id, second.verify_state()
    monkeypatch.setattr(get_tensor_loader(), "write_parameter", lambda *args: pytest.fail("Changed base was written"))
    with pytest.raises(StateIntegrityError):
        get_rollback_manager().restore(second.model_id, journal_id)
    assert (second.state_id, second.verify_state()) == baseline


def test_disjoint_middle_revert_and_reset_survive_restart(model_path):
    first = load(model_path)
    a = apply(first, 0)
    b = apply(first, 1)
    manager = get_rollback_manager()
    manager.revert(first.model_id, a.patch_id)
    journal_id = saved(first)
    expected = first.state_id, first.verify_state()
    reset_singletons()
    second = load(model_path)
    manager = get_rollback_manager()
    manager.restore(second.model_id, journal_id)
    assert (second.state_id, second.verify_state()) == expected
    manager.revert(second.model_id, b.patch_id)
    apply(second)
    manager.reset(second.model_id)
    assert not read_journal(journal_id).patches
    reset_singletons()
    third = load(model_path)
    manager = get_rollback_manager()
    manager.restore(third.model_id, journal_id)
    assert third.verify_state() == third.base_fingerprint
    with pytest.raises(Conflict, match="already been used"):
        apply(third, patch_id=a.patch_id)


def test_disk_commit_failure_rolls_back_live_and_ledger(model_path, monkeypatch):
    import weightforge.transforms.rollback_manager as manager_module

    first = load(model_path)
    apply(first)
    journal_id = saved(first)
    before_file = journal_path(journal_id).read_bytes()
    before_state = first.state_id, first.verify_state(), dict(first.state_records)

    def fail(*args):
        raise StateIntegrityError("Injected storage failure")

    monkeypatch.setattr(manager_module, "save_journal", fail)
    with pytest.raises(StateIntegrityError, match="storage failure"):
        apply(first, 1)
    assert (first.state_id, first.verify_state(), first.state_records) == before_state
    assert journal_path(journal_id).read_bytes() == before_file
    assert len(get_rollback_manager().stack(first.model_id).patches) == 1


def test_stale_journal_writer_refused_atomically(model_path):
    first = load(model_path)
    apply(first)
    journal_id = saved(first)
    other = load(model_path)
    manager = get_rollback_manager()
    manager.restore(other.model_id, journal_id)
    apply(first, 1)
    expected = other.state_id, other.verify_state()
    with pytest.raises(Conflict, match="changed"):
        apply(other, 2)
    assert (other.state_id, other.verify_state()) == expected
    assert read_journal(journal_id).content_digest == first.verify_state()


@pytest.mark.parametrize("operation", ["apply", "revert", "reset"])
def test_failed_atomic_replacement_preserves_previous_journal_and_weights(model_path, monkeypatch, operation):
    from pathlib import Path

    first = load(model_path)
    patch = apply(first)
    journal_id = saved(first)
    previous = journal_path(journal_id).read_bytes()
    state = first.state_id, first.verify_state(), dict(first.state_records)
    replace = Path.replace

    def fail_only_journal(path, target):
        if path.parent == journal_path(journal_id).parent:
            raise OSError("Injected rename failure")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_only_journal)
    manager = get_rollback_manager()
    with pytest.raises(StateIntegrityError, match="Unable to commit saved journal"):
        if operation == "apply":
            apply(first, 1)
        elif operation == "revert":
            manager.revert(first.model_id, patch.patch_id)
        else:
            manager.reset(first.model_id)
    assert (first.state_id, first.verify_state(), first.state_records) == state
    assert journal_path(journal_id).read_bytes() == previous
    assert manager.stack(first.model_id).journal_revision == 1
    assert not list(journal_path(journal_id).parent.glob("*.tmp"))


def test_partial_restore_write_failure_restores_baseline(model_path, monkeypatch):
    first = load(model_path)
    apply(first)
    apply(first, target_layer="transformer.wpe.weight")
    journal_id = saved(first)
    reset_singletons()
    second = load(model_path)
    baseline = second.state_id, second.verify_state()
    loader = get_tensor_loader()
    original = loader.write_parameter
    calls = 0

    def fail(*args):
        nonlocal calls
        original(*args)
        calls += 1
        if calls == 2:
            raise RuntimeError("Injected restore failure")

    monkeypatch.setattr(loader, "write_parameter", fail)
    with pytest.raises(RuntimeError, match="restore failure"):
        get_rollback_manager().restore(second.model_id, journal_id)
    assert (second.state_id, second.verify_state()) == baseline
    assert saved(second) is None
    assert not get_rollback_manager().stack(second.model_id).patches


def test_api_bounds_auth_missing_and_corrupt_listing(model_path, monkeypatch):
    handle = load(model_path)
    apply(handle)
    journal_id = saved(handle)
    with TestClient(app) as client:
        assert client.get("/api/v1/models/patch-journals/saved").status_code == 401
        assert (
            client.post(
                f"/api/v1/models/{handle.model_id}/patches/restore", json={"journal_id": journal_id}
            ).status_code
            == 401
        )
    with TestClient(app, headers=AUTH) as client:
        url = f"/api/v1/models/{handle.model_id}/patches/restore"
        assert client.post(url, json={"journal_id": "../escape"}).status_code == 422
        assert client.post(url, json={"journal_id": str(uuid.uuid4())}).status_code == 404
        assert client.post(url, json={"journal_id": journal_id}).status_code == 409  # active model
        assert client.get("/api/v1/models/patch-journals/saved?limit=101").status_code == 422
        assert client.get("/api/v1/models/patch-journals/saved?offset=-1").status_code == 422
        result = client.get("/api/v1/models/patch-journals/saved")
        assert result.status_code == 200 and result.json()[0]["journal_id"] == journal_id
        monkeypatch.setattr(get_settings(), "max_patch_journal_bytes", 1)
        result = client.get("/api/v1/models/patch-journals/saved")
        assert result.status_code == 200 and result.json()[0]["integrity"] == "corrupted"


def test_metadata_and_restore_staging_budgets(model_path, monkeypatch):
    handle = load(model_path)
    apply(handle)
    journal_id = saved(handle)
    expected = handle.state_id, handle.verify_state()
    monkeypatch.setattr(get_settings(), "max_patch_journal_bytes", 1)
    with pytest.raises(Invalid, match="metadata byte budget"):
        apply(handle, 1)
    assert (handle.state_id, handle.verify_state()) == expected
    reset_singletons()
    other = load(model_path)
    monkeypatch.setattr(get_settings(), "max_patch_restore_bytes", 1)
    with pytest.raises(Invalid, match="staging byte budget"):
        get_rollback_manager().restore(other.model_id, journal_id)
    assert other.verify_state() == other.base_fingerprint


def test_journal_symlink_escape_refused(model_path, tmp_path):
    from weightforge.core.paths import PathNotAllowedError

    handle = load(model_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    path = get_settings().data_dir / "patch-journals"
    try:
        path.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink creation requires Developer Mode or elevation")
    before = handle.state_id, handle.verify_state()
    with pytest.raises(PathNotAllowedError):
        apply(handle)
    assert (handle.state_id, handle.verify_state()) == before
    assert not list(outside.iterdir())


def test_missing_journal_does_not_silently_restore_baseline(model_path):
    handle = load(model_path)
    with pytest.raises(NotFound, match="not found"):
        get_rollback_manager().restore(handle.model_id, str(uuid.uuid4()))
    assert list_journals() == []


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("operation", ["scalar_scale", "low_rank_update"])
def test_dense_payloads_and_operation_factors_survive_restart_r1(model_path, dtype, operation, monkeypatch):
    first = load(model_path, dtype)
    options = {"operation": operation, "indices": None, "values": None}
    if operation == "scalar_scale":
        options["scale_factor"] = 1.123
    else:
        rows, columns = first.module.lm_head.weight.shape
        options.update(rank=1, u_matrix=[[0.125]] * rows, v_matrix=[[0.375] * columns])
    apply(first, **options)
    journal_id = saved(first)
    expected = first.state_id, first.verify_state(), first.module.lm_head.weight.detach().clone()
    reset_singletons()
    second = load(model_path, dtype)
    monkeypatch.setattr(
        get_weight_transform_engine(),
        "_construct_delta_tensor",
        lambda *args: pytest.fail("Restore recomputed an operation"),
    )
    get_rollback_manager().restore(second.model_id, journal_id)
    assert (second.state_id, second.verify_state()) == expected[:2]
    assert torch.equal(second.module.lm_head.weight, expected[2])
    from weightforge.transforms.payloads import load_provenance

    request = load_provenance(read_journal(journal_id).patches[0])
    assert request.operation.value == operation
    if operation == "low_rank_update":
        assert request.u_matrix == options["u_matrix"] and request.v_matrix == options["v_matrix"]


def test_parallel_repository_writers_cannot_lose_a_revision(model_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from weightforge.transforms.journals import save_journal

    handle = load(model_path)
    apply(handle)
    document = read_journal(saved(handle))
    barrier = threading.Barrier(2)

    def writer(_):
        barrier.wait(timeout=10)
        try:
            save_journal(document.model_copy(update={"revision": document.revision + 1}), document.revision)
        except Conflict:
            return "conflict"
        return "committed"

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(writer, range(2))) == ["committed", "conflict"]
    assert read_journal(document.journal_id).revision == document.revision + 1
