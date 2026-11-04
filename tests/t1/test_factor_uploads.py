"""Binary ingress, pre-allocation validation and durable uploaded-factor provenance."""

import asyncio
import json
import struct
from urllib.parse import urlencode

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.singletons import reset_singletons
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine

TOKEN = "test-only-token-00000000000000000000000000000000"
AUTH = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/octet-stream"}


@pytest.fixture
def handle(tmp_path):
    path = tmp_path / "factors-model"
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))


def payload(handle, dtype=torch.float32):
    rows, cols = handle.module.lm_head.weight.shape
    return save({"U": torch.full((rows, 2), 0.25, dtype=dtype), "V": torch.full((2, cols), 0.125, dtype=dtype)})


def upload(client, handle, data, headers=None):
    return client.post(
        "/api/v1/transforms/factors",
        params={"model_id": handle.model_id, "target_layer": "lm_head.weight"},
        content=data,
        headers=headers or AUTH,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_uploaded_factor_preview_apply_revert_and_restart_r1(handle, dtype):
    before = handle.module.lm_head.weight.detach().clone()
    original = handle.state_id, handle.verify_state()
    with TestClient(app) as client:
        response = upload(client, handle, payload(handle, dtype))
    assert response.status_code == 200, response.text
    artifact = response.json()
    manifest = PatchManifest(
        model_id=handle.model_id,
        target_layer="lm_head.weight",
        operation="low_rank_update",
        factor_id=artifact["factor_id"],
        rank=2,
    )
    preview = asyncio.run(get_weight_transform_engine().apply_patch(manifest.model_copy(update={"dry_run": True})))
    result = asyncio.run(get_weight_transform_engine().apply_patch(manifest))
    expected = (before.float() + torch.full_like(before.float(), 0.0625)).to(before.dtype)
    assert torch.equal(handle.module.lm_head.weight, expected)
    assert preview.patched_hash == result.patched_hash
    identity = handle.state_id, handle.verify_state()
    journal_id = get_rollback_manager().stack(handle.model_id).journal_id
    path = handle.checkpoint_path
    reset_singletons()
    other = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))
    get_rollback_manager().restore(other.model_id, journal_id)
    assert (other.state_id, other.verify_state()) == identity
    get_rollback_manager().revert(other.model_id, result.patch_id)
    assert (other.state_id, other.verify_state()) == original


@pytest.mark.parametrize(
    "kind",
    [
        "bad_format",
        "truncated",
        "large_header",
        "wrong_shape",
        "inner",
        "wrong_keys",
        "integer",
        "nan",
        "inf",
        "bf16_nan",
    ],
)
def test_invalid_uploads_fail_before_torch_allocation_or_weight_mutation(handle, monkeypatch, kind):
    from weightforge.transforms import factors

    monkeypatch.setattr(factors, "load_file", lambda *args, **kwargs: pytest.fail("Upload allocated Torch tensors"))
    rows, cols = handle.module.lm_head.weight.shape
    data = payload(handle)
    if kind == "bad_format":
        data = b"not a safetensor file"
    elif kind == "truncated":
        data = data[:-1]
    elif kind == "large_header":
        data = struct.pack("<Q", 65537) + b"{}"
    elif kind == "wrong_shape":
        data = save({"U": torch.ones(rows + 1, 2), "V": torch.ones(2, cols)})
    elif kind == "inner":
        data = save({"U": torch.ones(rows, 3), "V": torch.ones(2, cols)})
    elif kind == "wrong_keys":
        data = save({"U": torch.ones(rows, 2), "X": torch.ones(2, cols)})
    elif kind == "integer":
        data = save({"U": torch.ones(rows, 2, dtype=torch.int64), "V": torch.ones(2, cols)})
    else:
        value = float("inf") if kind == "inf" else float("nan")
        data = save(
            {
                "U": torch.full((rows, 2), value, dtype=torch.bfloat16 if kind == "bf16_nan" else torch.float32),
                "V": torch.ones(2, cols),
            }
        )
    original = handle.state_id, handle.verify_state()
    with TestClient(app) as client:
        response = upload(client, handle, data)
    assert response.status_code == 400, response.text
    assert (handle.state_id, handle.verify_state()) == original
    assert not list((get_settings().data_dir / "patch-factors").glob("*"))


def test_valid_upload_also_scans_without_torch_allocation(handle, monkeypatch):
    from weightforge.transforms import factors

    monkeypatch.setattr(factors, "load_file", lambda *args, **kwargs: pytest.fail("Upload allocated Torch tensors"))
    with TestClient(app) as client:
        assert upload(client, handle, payload(handle)).status_code == 200


async def ingress(handle, chunks, headers=(), authenticated=True, disconnect=False):
    events = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1 or disconnect}
        for index, chunk in enumerate(chunks)
    ]
    if disconnect:
        events.append({"type": "http.disconnect"})
    sent = []

    async def receive():
        return events.pop(0) if events else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "http",
        "method": "POST",
        "path": "/api/v1/transforms/factors",
        "raw_path": b"/api/v1/transforms/factors",
        "root_path": "",
        "query_string": urlencode({"model_id": handle.model_id, "target_layer": "lm_head.weight"}).encode(),
        "headers": [(b"content-type", b"application/octet-stream"), *headers]
        + ([(b"authorization", ("Bearer " + TOKEN).encode())] if authenticated else []),
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 1000),
    }
    await app(scope, receive, send)
    return sent[0]["status"], json.loads(b"".join(message.get("body", b"") for message in sent[1:]))


@pytest.mark.parametrize(
    "mode,status",
    [
        ("chunked", 200),
        ("too_large", 413),
        ("dishonest", 400),
        ("trailing", 413),
        ("declared", 413),
        ("disconnect", 400),
        ("unauthorized", 401),
    ],
)
async def test_streaming_limits_lengths_cleanup_and_auth(handle, monkeypatch, mode, status):
    data = payload(handle)
    monkeypatch.setattr(get_settings(), "max_factor_upload_bytes", len(data))
    chunks = [data[:24], data[24:]]
    headers = []
    if mode == "too_large":
        chunks = [data + b"x"]
    elif mode == "dishonest":
        headers = [(b"content-length", str(len(data) - 1).encode())]
    elif mode == "trailing":
        chunks.append(b"x")
    elif mode == "declared":
        headers = [(b"content-length", str(len(data) + 1).encode())]
    actual, body = await ingress(
        handle, chunks, headers, authenticated=mode != "unauthorized", disconnect=mode == "disconnect"
    )
    assert actual == status, body
    root = get_settings().data_dir / "patch-factors"
    assert not list(root.glob("*.upload"))
    if status != 200:
        assert not list(root.glob("*.json")) and not list(root.glob("*.safetensors"))


def test_factor_payload_tamper_and_wrong_target_are_refused(handle):
    from weightforge.core.errors import Invalid, StateIntegrityError
    from weightforge.transforms.factors import factor_path

    with TestClient(app) as client:
        artifact = upload(client, handle, payload(handle)).json()
    manifest = PatchManifest(
        model_id=handle.model_id,
        target_layer="transformer.wpe.weight",
        operation="low_rank_update",
        factor_id=artifact["factor_id"],
    )
    with pytest.raises(Invalid, match="different base or parameter"):
        asyncio.run(get_weight_transform_engine().apply_patch(manifest))
    other = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(handle.checkpoint_path), dtype="float16"))
    manifest.model_id = other.model_id
    manifest.target_layer = "lm_head.weight"
    with pytest.raises(Invalid, match="different base or parameter"):
        asyncio.run(get_weight_transform_engine().apply_patch(manifest))
    manifest.model_id = handle.model_id
    path = factor_path(artifact["payload_digest"], ".safetensors")
    path.write_bytes(path.read_bytes() + b"tamper")
    manifest.target_layer = "lm_head.weight"
    with pytest.raises(StateIntegrityError, match="hash check"):
        asyncio.run(get_weight_transform_engine().apply_patch(manifest))


def test_inline_factor_element_cap_and_handle_path_syntax():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="4096 elements"):
        PatchManifest(
            model_id="m", target_layer="p", operation="low_rank_update", u_matrix=[[1]] * 4096, v_matrix=[[1, 2]]
        )
    with pytest.raises(ValidationError):
        PatchManifest(model_id="m", target_layer="p", operation="low_rank_update", factor_id="../../escape")


def test_upload_root_symlink_cannot_escape_data_directory(handle, tmp_path):
    outside = tmp_path / "outside-factors"
    outside.mkdir()
    root = get_settings().data_dir / "patch-factors"
    try:
        root.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink creation requires Developer Mode or elevation")
    before = handle.state_id, handle.verify_state()
    with TestClient(app) as client:
        response = upload(client, handle, payload(handle))
    assert response.status_code == 400, response.text
    assert (handle.state_id, handle.verify_state()) == before
    assert not list(outside.iterdir())


def test_legacy_large_inline_provenance_still_restores_r1(handle):
    from weightforge.transforms.journals import read_journal, save_journal
    from weightforge.transforms.payloads import store_provenance

    rows, columns = handle.module.lm_head.weight.shape
    body = {
        "model_id": handle.model_id,
        "target_layer": "lm_head.weight",
        "operation": "low_rank_update",
        "rank": 400,
        "u_matrix": [[0.25] * 400] * rows,
        "v_matrix": [[0.125] * columns] * 400,
    }
    # Version 2.2 permitted these inline factors; new requests must upload them.
    manifest = PatchManifest.model_validate(body, context={"stored_provenance": True})
    asyncio.run(get_weight_transform_engine().apply_patch(manifest))
    state = handle.state_id, handle.verify_state()
    journal_id = get_rollback_manager().stack(handle.model_id).journal_id
    document = read_journal(journal_id)
    legacy = {
        key: value
        for key, value in manifest.model_dump(mode="json").items()
        if key
        not in {
            "dry_run",
            "factor_id",
            "axis_indices",
            "max_delta_linf",
            "max_touched_elements",
            "max_relative_norm",
            "model_id",
            "patch_id",
        }
    }
    legacy["transform_type"] = "HYBRID_WSP"
    digest = store_provenance(json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode())
    document.patches[0].provenance.request_digest = digest
    document.history[0].provenance.request_digest = digest
    document.revision += 1
    save_journal(document, document.revision - 1)
    path = handle.checkpoint_path
    reset_singletons()
    other = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))
    get_rollback_manager().restore(other.model_id, journal_id)
    assert (other.state_id, other.verify_state()) == state
