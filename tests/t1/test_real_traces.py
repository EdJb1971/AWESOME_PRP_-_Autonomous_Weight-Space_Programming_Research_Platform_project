import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoConfig, AutoModelForCausalLM

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.activations.real_tracer import (
    RealTraceRequest,
    capture_forward,
    load_cached_activations,
    prepare_batch,
    project_residual,
    trace_real_model,
)
from weightforge.config import get_settings
from weightforge.core.errors import Invalid, NotFound, StateIntegrityError
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def planted_model(tmp_path):
    path = tmp_path / "planted-traces"
    analytic_gpt2("planted").save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))


def test_analytic_projection_lens_and_lossless_cache(planted_model):
    handle = planted_model
    result = trace_real_model(
        handle.model_id,
        RealTraceRequest(
            prompts=["clean corrupt"],
            hook_points=["blocks[0].resid_pre", "blocks[1].resid_post"],
            include_logit_lens=True,
            cache_activations=True,
        ),
    )
    cached, tensors = load_cached_activations(handle.model_id, result.trace_id)
    assert cached == result
    residual = tensors["blocks[1].resid_post"]
    direction = torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert torch.equal(residual[0] @ direction, torch.tensor([6.0, 2.0]))
    ids = torch.tensor([[4, 5]])
    with torch.inference_mode():
        actual = handle.module(ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    lens = project_residual(handle, residual)
    assert torch.equal(lens, actual)  # R2: independently computed final lens, not copied forward logits
    assert lens.dtype == actual.dtype
    assert result.logit_lens[-1].top_tokens[0][0][0].token_id == 6
    assert result.state_id == handle.state_id
    assert result.content_digest == handle.base_fingerprint
    fresh, _ = capture_forward(handle, ids, torch.ones_like(ids), list(tensors))
    for name in tensors:
        assert torch.equal(tensors[name], fresh[name])


@pytest.mark.parametrize("model_type", ["gpt2", "llama", "qwen2"])
def test_adapter_shapes_and_exact_last_lens(tmp_path, model_type):
    kwargs = (
        {"n_layer": 2, "n_head": 2, "n_embd": 16, "n_positions": 32}
        if model_type == "gpt2"
        else {
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "max_position_embeddings": 32,
        }
    )
    config = AutoConfig.for_model(model_type, vocab_size=16, bos_token_id=1, eos_token_id=2, **kwargs)
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).eval()
    path = tmp_path / model_type
    model.save_pretrained(path)
    save_tokenizer(path, 16)
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))
    ids, mask, _ = prepare_batch(handle, ["clean corrupt"])
    names = list(handle.adapter.hook_points(handle.config))
    captured, logits = capture_forward(handle, ids, mask, names)
    for name, tensor in captured.items():
        expected_width = 16
        assert list(tensor.shape) == [1, 2, expected_width], name
    assert torch.equal(project_residual(handle, captured["blocks[1].resid_post"]), logits)
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in handle.module.modules())


def test_batch_statistics_exclude_padding(planted_model):
    result = trace_real_model(
        planted_model.model_id,
        RealTraceRequest(prompts=["clean", "clean corrupt clean"], hook_points=["blocks[0].resid_pre"]),
    )
    point = result.activations["blocks[0].resid_pre"]
    assert point.shape == [2, 3, 8]
    assert [len(row) for row in point.position_norms] == [1, 3]
    assert point.mean == 0
    assert point.std == 0.5
    assert point.l2_norm == pytest.approx(8**0.5)


def test_capture_budget_before_forward(planted_model, monkeypatch):
    handle = planted_model
    ids, mask, _ = prepare_batch(handle, ["clean"])
    monkeypatch.setattr(handle.module, "forward", lambda **kwargs: pytest.fail("Ran over-budget forward"))
    with pytest.raises(Invalid, match="budget"):
        capture_forward(handle, ids, mask, ["embed"], limit=1)


def test_cache_tamper_and_ownership(planted_model):
    handle = planted_model
    result = trace_real_model(
        handle.model_id, RealTraceRequest(prompts=["clean"], hook_points=["embed"], cache_activations=True)
    )
    with pytest.raises(NotFound):
        load_cached_activations("other-model", result.trace_id)
    path = get_settings().data_dir / "activation-cache" / f"{result.trace_id}.safetensors"
    with path.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(StateIntegrityError, match="hash"):
        load_cached_activations(handle.model_id, result.trace_id)


def test_cache_id_escape_refused(planted_model):
    with pytest.raises(Invalid, match="trace ID"):
        load_cached_activations(planted_model.model_id, "../../outside")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_low_precision_cache_is_lossless(planted_model, dtype):
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(planted_model.checkpoint_path), dtype=dtype))
    result = trace_real_model(
        handle.model_id,
        RealTraceRequest(prompts=["clean"], hook_points=["blocks[1].resid_post"], cache_activations=True),
    )
    _, tensors = load_cached_activations(handle.model_id, result.trace_id)
    ids, mask, _ = prepare_batch(handle, ["clean"])
    fresh, logits = capture_forward(handle, ids, mask, ["blocks[1].resid_post"])
    cached = tensors["blocks[1].resid_post"]
    assert cached.dtype == getattr(torch, dtype)
    assert torch.equal(cached.view(torch.uint8), fresh["blocks[1].resid_post"].view(torch.uint8))
    assert torch.equal(project_residual(handle, cached), logits)


def test_cached_trace_remains_a_historical_snapshot(planted_model):
    import asyncio

    from weightforge.transforms.manifest_validator import PatchManifest
    from weightforge.transforms.transform_engine import get_weight_transform_engine

    handle = planted_model
    result = trace_real_model(
        handle.model_id, RealTraceRequest(prompts=["clean"], hook_points=["embed"], cache_activations=True)
    )
    asyncio.run(
        get_weight_transform_engine().apply_patch(
            PatchManifest(
                model_id=handle.model_id,
                target_layer="lm_head.weight",
                operation="sparse_edit",
                transform_type="DIRECT_WSP",
                indices=[[6, 0]],
                values=[0.5],
            )
        )
    )
    cached, _ = load_cached_activations(handle.model_id, result.trace_id)
    assert cached.state_id == result.state_id != handle.state_id
    assert cached.content_digest == result.content_digest != handle.info().content_digest


def test_cache_symlink_escape_refused(planted_model, tmp_path):
    handle = planted_model
    result = trace_real_model(
        handle.model_id, RealTraceRequest(prompts=["clean"], hook_points=["embed"], cache_activations=True)
    )
    path = get_settings().data_dir / "activation-cache" / f"{result.trace_id}.safetensors"
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"private")
    path.unlink()
    try:
        path.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks requires Windows Developer Mode")
    with pytest.raises(Invalid, match="outside permitted"):
        load_cached_activations(handle.model_id, result.trace_id)


@pytest.mark.parametrize(
    "body,status",
    [
        ({"prompts": [], "hook_points": ["embed"]}, 422),
        ({"prompts": ["clean"] * 5, "hook_points": ["embed"]}, 422),
        ({"prompts": ["clean"], "hook_points": ["embed"], "top_k": 11}, 422),
        ({"prompts": ["clean"], "hook_points": ["unknown"]}, 404),
    ],
)
def test_real_trace_http_bounds(planted_model, body, status):
    with TestClient(app, headers=AUTH) as client:
        response = client.post(f"/api/v1/models/{planted_model.model_id}/traces", json=body)
        assert response.status_code == status
