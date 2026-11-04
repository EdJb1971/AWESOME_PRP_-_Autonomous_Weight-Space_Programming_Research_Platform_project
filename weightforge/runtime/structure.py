"""Module ownership and a bounded single-hook trace for the explorer."""

from typing import Literal

import torch
from pydantic import BaseModel, Field

from weightforge.core.errors import Invalid
from weightforge.hardware.schemas import LayerInfo
from weightforge.runtime.models import get_model_runtime


class ModuleInfo(BaseModel):
    path: str
    parent_path: str | None
    class_name: str
    hook_points: list[str]


class ParameterInfo(LayerInfo):
    owner_module: str
    tied_to: str | None = None


class ModelStructure(BaseModel):
    model_id: str
    state_id: str
    content_digest: str
    modules: list[ModuleInfo]
    parameters: list[ParameterInfo]


class ModuleTraceRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4096)
    hook_point: str = Field(..., min_length=1, max_length=256)


class ModuleTraceResult(BaseModel):
    execution_kind: Literal["real_model"] = "real_model"
    trace_id: str
    model_id: str
    state_id: str
    content_digest: str
    hook_point: str
    hook_kind: Literal["pre", "post"]
    module_path: str
    token_ids: list[int]
    tokens: list[str]
    shape: list[int]
    mean: float
    std: float
    l2_norm: float


def model_structure(model_id: str) -> ModelStructure:
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        points = handle.adapter.hook_points(handle.config)
        modules = [
            ModuleInfo(
                path=path,
                parent_path=path.rpartition(".")[0] if path else None,
                class_name=type(module).__name__,
                hook_points=[name for name, point in points.items() if point.module_path == path],
            )
            for path, module in handle.module.named_modules()
        ]
        canonical = {id(parameter): name for name, parameter in handle.module.named_parameters()}
        parameters = [
            ParameterInfo(
                name=name,
                owner_module=name.rpartition(".")[0],
                tied_to=canonical[id(parameter)] if canonical[id(parameter)] != name else None,
                shape=list(parameter.shape),
                numel=parameter.numel(),
                dtype=str(parameter.dtype),
                device=str(parameter.device),
            )
            for name, parameter in handle.module.named_parameters(remove_duplicate=False)
        ]
        return ModelStructure(
            model_id=model_id, state_id=handle.state_id, content_digest=digest, modules=modules, parameters=parameters
        )


def encoded_prompt(handle, prompt: str, *, max_tokens: int = 128):
    """Bound text before tokenization and tensor allocation, using the model's real tokenizer."""
    if not prompt.strip():
        raise Invalid("Prompt must contain text")
    ids = handle.tokenizer.encode(prompt, add_special_tokens=True)
    if any(type(token) is not int or not 0 <= token < handle.config.vocab_size for token in ids):
        raise Invalid("Tokenizer produced IDs outside the model vocabulary")
    ceiling = min(max_tokens, getattr(handle.config, "max_position_embeddings", max_tokens))
    if not ids or len(ids) > ceiling:
        raise Invalid(f"Prompt must encode to 1â€“{ceiling} tokens")
    return torch.tensor([ids], dtype=torch.long, device=next(handle.module.parameters()).device)


def activation_tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
        return value[0]
    raise Invalid("Hook did not produce a tensor activation")


def trace_module(model_id: str, request: ModuleTraceRequest) -> ModuleTraceResult:
    from weightforge.activations.real_tracer import RealTraceRequest, trace_real_model

    result = trace_real_model(
        model_id,
        RealTraceRequest(prompts=[request.prompt], hook_points=[request.hook_point]),
        capture_limit=32 * 1024**2,
    )
    point = result.activations[request.hook_point]
    return ModuleTraceResult(
        trace_id=result.trace_id,
        model_id=model_id,
        state_id=result.state_id,
        content_digest=result.content_digest,
        hook_point=request.hook_point,
        hook_kind=point.hook_kind,
        module_path=point.module_path,
        token_ids=result.inputs[0].token_ids,
        tokens=result.inputs[0].tokens,
        shape=point.shape,
        mean=point.mean,
        std=point.std,
        l2_norm=point.l2_norm,
    )
