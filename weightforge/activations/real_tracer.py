"""Bounded real-model traces, final-normalized logit lens and verified activation snapshots."""

import hashlib
import json
import platform
import re
import uuid
from pathlib import Path
from typing import Annotated, Literal

import torch
import transformers
from pydantic import BaseModel, Field, ValidationError
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from weightforge.config import get_settings
from weightforge.core.errors import Invalid, NotFound, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.core.provenance import get_source_provenance
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.runtime.checkpoints import read_json
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.structure import activation_tensor, encoded_prompt

CAPTURE_LIMIT = 64 * 1024**2
Prompt = Annotated[str, Field(min_length=1, max_length=4096)]
PointName = Annotated[str, Field(min_length=1, max_length=256)]


class RealTraceRequest(BaseModel):
    prompts: list[Prompt] = Field(..., min_length=1, max_length=4)
    hook_points: list[PointName] = Field(..., min_length=1, max_length=16)
    include_logit_lens: bool = False
    cache_activations: bool = False
    top_k: int = Field(5, ge=1, le=10)


class TraceInput(BaseModel):
    token_ids: list[int] = Field(..., min_length=1, max_length=128)
    tokens: list[str] = Field(..., min_length=1, max_length=128)


class ActivationPositions(BaseModel):
    module_path: str
    hook_kind: Literal["pre", "post"]
    shape: list[int]
    dtype: str
    position_norms: list[list[float]] = Field(..., description="One unpadded norm per input/token position")
    mean: float
    std: float = Field(..., description="Population standard deviation over unpadded activations")
    l2_norm: float


class LensToken(BaseModel):
    token_id: int
    token: str = Field(..., max_length=256)
    token_truncated: bool = False
    logit: float


class LensLayer(BaseModel):
    hook_point: str
    top_tokens: list[list[list[LensToken]]]


class RealTraceResult(BaseModel):
    execution_kind: Literal["real_model"] = "real_model"
    trace_id: str
    model_id: str
    base_fingerprint: str
    state_id: str
    content_digest: str
    config_digest: str
    tokenizer_digest: str
    environment: dict[str, str]
    inputs: list[TraceInput] = Field(..., min_length=1, max_length=4)
    activations: dict[str, ActivationPositions] = Field(..., min_length=1, max_length=16)
    logit_lens: list[LensLayer] = Field(..., max_length=128)
    cache_available: bool
    cache_points: list[str] = Field(..., max_length=160)


def prepare_batch(handle, prompts: list[str]):
    inputs = [encoded_prompt(handle, prompt)[0] for prompt in prompts]
    lengths = [value.numel() for value in inputs]
    if max(lengths) * len(lengths) > 256:
        raise Invalid("Padded batch exceeds the 256-token trace budget")
    pad = handle.tokenizer.pad_token_id
    if pad is None:
        pad = handle.tokenizer.eos_token_id
    if pad is None:
        pad = 0
    if not 0 <= pad < handle.config.vocab_size:
        raise Invalid("Invalid tokenizer padding ID")
    ids = torch.full((len(inputs), max(lengths)), pad, dtype=torch.long, device=inputs[0].device)
    mask = torch.zeros_like(ids)
    for i, values in enumerate(inputs):
        ids[i, : lengths[i]] = values
        mask[i, : lengths[i]] = 1
    return ids, mask, lengths


def capture_forward(handle, ids, mask, names: list[str], *, limit=CAPTURE_LIMIT):
    if any(module.training for module in handle.module.modules()):
        raise Invalid("Research inference requires evaluation mode")
    points = handle.adapter.hook_points(handle.config)
    names = list(dict.fromkeys(names))
    if any(name not in points for name in names):
        raise NotFound("Canonical hook point not found")
    estimate = sum(
        ids.numel() * (handle.config.vocab_size if name == "unembed" else handle.config.hidden_size) * 4
        for name in names
    )
    if estimate > limit:
        raise Invalid("Requested activations exceed the trace capture budget")
    get_memory_guard().admit_allocation(estimate, device="cpu", context="activation trace capture")
    captured = {}
    hooks = []
    byte_count = 0

    def capture(name, value):
        nonlocal byte_count
        tensor = activation_tensor(value)
        if tensor.ndim != 3 or tuple(tensor.shape[:2]) != tuple(ids.shape):
            raise Invalid("Canonical hook returned an unsupported activation shape")
        if name in captured:
            raise Invalid("Canonical hook executed more than once")
        byte_count += tensor.numel() * tensor.element_size()
        if byte_count > limit:
            raise Invalid("Activations exceed the trace capture budget")
        captured[name] = tensor.detach().cpu().clone()

    try:
        for name in names:
            point = points[name]
            module = handle.module.get_submodule(point.module_path)
            if point.kind == "pre":
                hook = module.register_forward_pre_hook(lambda _m, inputs, key=name: capture(key, inputs))
            else:
                hook = module.register_forward_hook(lambda _m, _inputs, output, key=name: capture(key, output))
            hooks.append(hook)
        with torch.inference_mode():
            output = handle.module(input_ids=ids, attention_mask=mask, use_cache=False)
        if set(captured) != set(names):
            raise Invalid("A requested hook did not execute")
        if any(not torch.isfinite(value).all() for value in captured.values()):
            raise Invalid("Non-finite model activations cannot be summarized")
        return captured, output.logits
    finally:
        for hook in hooks:
            hook.remove()


def project_residual(handle, residual: torch.Tensor) -> torch.Tensor:
    """Apply the architecture's actual final normalization and unembedding, without approximation."""
    points = handle.adapter.hook_points(handle.config)
    parameter = next(handle.module.parameters())
    with torch.inference_mode():
        value = residual.to(device=parameter.device, dtype=parameter.dtype)
        value = handle.module.get_submodule(points["ln_final"].module_path)(value)
        return handle.module.get_submodule(points["unembed"].module_path)(value)


def _summary(tensor, point, mask, lengths):
    values = tensor.double()
    selected = values[mask.cpu().bool()]
    norms = values.norm(dim=-1)
    return ActivationPositions(
        module_path=point.module_path,
        hook_kind=point.kind,
        shape=list(tensor.shape),
        dtype=str(tensor.dtype),
        position_norms=[norms[i, :length].tolist() for i, length in enumerate(lengths)],
        mean=selected.mean().item(),
        std=selected.std(unbiased=False).item(),
        l2_norm=selected.norm().item(),
    )


def _lens(handle, captured, lengths, top_k, actual_dtype):
    layers = []
    decoded = {}
    for i in range(handle.config.num_hidden_layers):
        name = f"blocks[{i}].resid_post"
        logits = project_residual(handle, captured[name]).to(actual_dtype)
        if not torch.isfinite(logits).all():
            raise Invalid("Non-finite logit-lens values")
        values, indices = logits.topk(min(top_k, logits.shape[-1]), dim=-1)
        values, indices = values.cpu(), indices.cpu()
        batch = []
        for b, length in enumerate(lengths):
            positions = []
            for t in range(length):
                tokens = []
                for token_id, logit in zip(indices[b, t].tolist(), values[b, t].tolist()):
                    if token_id not in decoded:
                        decoded[token_id] = handle.tokenizer.decode([token_id])
                    text = decoded[token_id]
                    tokens.append(
                        LensToken(token_id=token_id, token=text[:256], token_truncated=len(text) > 256, logit=logit)
                    )
                positions.append(tokens)
            batch.append(positions)
        layers.append(LensLayer(hook_point=name, top_tokens=batch))
    return layers


def model_evidence(handle) -> dict:
    if not hasattr(handle.tokenizer, "backend_tokenizer"):
        raise Invalid("Trace provenance currently requires a fast tokenizer backend")
    tokenizer_state = {
        "backend": json.loads(handle.tokenizer.backend_tokenizer.to_str()),
        "special_tokens": handle.tokenizer.special_tokens_map,
        "padding_side": handle.tokenizer.padding_side,
        "truncation_side": handle.tokenizer.truncation_side,
    }
    config_state = json.loads(handle.config.to_json_string())
    for key in ("_name_or_path", "transformers_version"):
        config_state.pop(key, None)
    parameter = next(handle.module.parameters())
    return {
        "config_digest": hashlib.sha256(json.dumps(config_state, sort_keys=True).encode()).hexdigest(),
        "tokenizer_digest": hashlib.sha256(
            json.dumps(tokenizer_state, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        "environment": {
            **get_source_provenance(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": str(parameter.device),
            "dtype": str(parameter.dtype),
            "deterministic_algorithms": str(torch.are_deterministic_algorithms_enabled()),
            "torch_initial_seed": str(torch.initial_seed()),
            "batch_padding": "right",
            "cpu_threads": str(torch.get_num_threads()),
        },
    }


def trace_real_model(model_id: str, request: RealTraceRequest, *, capture_limit=CAPTURE_LIMIT) -> RealTraceResult:
    request = RealTraceRequest.model_validate(request)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        ids, mask, lengths = prepare_batch(handle, request.prompts)
        names = list(dict.fromkeys(request.hook_points))
        if request.include_logit_lens:
            if handle.config.num_hidden_layers * sum(lengths) * request.top_k > 32768:
                raise Invalid("Logit-lens response exceeds its token budget")
            names.extend(f"blocks[{i}].resid_post" for i in range(handle.config.num_hidden_layers))
        captured, logits = capture_forward(handle, ids, mask, names, limit=capture_limit)
        points = handle.adapter.hook_points(handle.config)
        lens = _lens(handle, captured, lengths, request.top_k, logits.dtype) if request.include_logit_lens else []
        handle.verify_state()
        evidence = model_evidence(handle)
        result = RealTraceResult(
            trace_id=uuid.uuid4().hex,
            model_id=model_id,
            base_fingerprint=handle.base_fingerprint,
            state_id=handle.state_id,
            content_digest=digest,
            **evidence,
            inputs=[
                TraceInput(
                    token_ids=ids[i, :length].tolist(),
                    tokens=handle.tokenizer.convert_ids_to_tokens(ids[i, :length].tolist()),
                )
                for i, length in enumerate(lengths)
            ],
            activations={
                name: _summary(captured[name], points[name], mask, lengths)
                for name in dict.fromkeys(request.hook_points)
            },
            logit_lens=lens,
            cache_available=request.cache_activations,
            cache_points=sorted(captured) if request.cache_activations else [],
        )
        if len(result.model_dump_json().encode("utf-8")) > 16 * 1024**2 - 1024:
            raise Invalid("Trace metadata exceeds its response budget")
        if request.cache_activations:
            _store_cache(result, captured)
        return result


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_paths(trace_id: str):
    if not re.fullmatch(r"[0-9a-f]{32}", trace_id):
        raise Invalid("Invalid trace ID")
    root = get_settings().data_dir / "activation-cache"
    return (
        root,
        safe_path(f"{trace_id}.json", [root], base=root, must_exist=False),
        safe_path(f"{trace_id}.safetensors", [root], base=root, must_exist=False),
    )


def _store_cache(result: RealTraceResult, captured: dict[str, torch.Tensor]):
    from weightforge.hardware.memory_guard import get_memory_guard

    root, metadata_path, tensor_path = _cache_paths(result.trace_id)
    root.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in captured.items()}, tensor_path)
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pinned": False,
                "result": result.model_dump(mode="json"),
                "tensor_sha256": _file_hash(tensor_path),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    get_memory_guard().enforce_disk_retention("activation_cache")


def load_cached_activations(model_id: str, trace_id: str) -> tuple[RealTraceResult, dict[str, torch.Tensor]]:
    root, metadata_path, tensor_path = _cache_paths(trace_id)
    metadata_path = safe_path(metadata_path, [root])
    metadata = read_json(metadata_path, 16 * 1024**2)
    if metadata.get("schema_version") != 1:
        raise Invalid("Unsupported activation-cache schema version")
    try:
        result = RealTraceResult.model_validate(metadata["result"])
        if result.trace_id != trace_id or result.model_id != model_id:
            raise NotFound("Trace does not belong to this model")
        tensor_path = safe_path(tensor_path, [root])
        if tensor_path.stat().st_size > CAPTURE_LIMIT + 1024**2:
            raise Invalid("Cached activation file exceeds its limit")
        if _file_hash(tensor_path) != metadata["tensor_sha256"]:
            raise StateIntegrityError("Cached activation payload failed its hash check")
        tensors = load_file(tensor_path, device="cpu")
        if set(tensors) != set(result.cache_points):
            raise StateIntegrityError("Cached activation names differ from trace metadata")
        for name, tensor in tensors.items():
            if (
                tensor.ndim != 3
                or tensor.shape[0] != len(result.inputs)
                or tensor.shape[1] != max(len(item.token_ids) for item in result.inputs)
                or tensor.dtype not in {torch.float32, torch.float16, torch.bfloat16}
                or not torch.isfinite(tensor).all()
            ):
                raise StateIntegrityError("Cached activation shape/dtype/values are invalid")
            if name in result.activations and list(tensor.shape) != result.activations[name].shape:
                raise StateIntegrityError("Cached activation shape differs from recorded shape")
        return result, tensors
    except (KeyError, ValidationError) as exc:
        if isinstance(exc, NotFound):
            raise
        raise Invalid("Malformed activation-cache metadata") from exc
    except (OSError, SafetensorError) as exc:
        raise StateIntegrityError("Invalid cached activation payload") from exc
