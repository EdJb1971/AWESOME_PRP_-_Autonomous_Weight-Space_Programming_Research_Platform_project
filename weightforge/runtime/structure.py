"""Module ownership and a bounded single-hook trace for the explorer."""

import uuid
from typing import Literal

import torch
from pydantic import BaseModel, Field

from weightforge.core.errors import Invalid, NotFound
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
        raise Invalid(f"Prompt must encode to 1–{ceiling} tokens")
    return torch.tensor([ids], dtype=torch.long, device=next(handle.module.parameters()).device)


def activation_tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
        return value[0]
    raise Invalid("Hook did not produce a tensor activation")


def trace_module(model_id: str, request: ModuleTraceRequest) -> ModuleTraceResult:
    request = ModuleTraceRequest.model_validate(request)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        point = handle.adapter.hook_points(handle.config).get(request.hook_point)
        if point is None:
            raise NotFound("Canonical hook point not found")
        ids = encoded_prompt(handle, request.prompt)
        width = handle.config.vocab_size if request.hook_point == "unembed" else handle.config.hidden_size
        if ids.numel() * width * 4 > 32 * 1024**2:
            raise Invalid("Requested activation exceeds the 32 MiB trace limit")
        captured = []

        def capture(value):
            tensor = activation_tensor(value)
            if tensor.numel() * tensor.element_size() > 32 * 1024**2:
                raise Invalid("Activation exceeds the trace limit")
            captured.append(tensor.detach().float().cpu().clone())

        module = handle.module.get_submodule(point.module_path)
        hook = (
            module.register_forward_pre_hook(lambda _module, inputs: capture(inputs))
            if point.kind == "pre"
            else module.register_forward_hook(lambda _module, _inputs, output: capture(output))
        )
        try:
            with torch.inference_mode():
                handle.module(input_ids=ids, use_cache=False)
        finally:
            hook.remove()
        handle.verify_state()
        if len(captured) != 1:
            raise Invalid("Expected the selected hook to execute exactly once")
        tensor = captured[0]
        if not torch.isfinite(tensor).all():
            raise Invalid("Non-finite model activations cannot be summarized")
        tensor = tensor.double()
        return ModuleTraceResult(
            trace_id=uuid.uuid4().hex,
            model_id=model_id,
            state_id=handle.state_id,
            content_digest=digest,
            hook_point=request.hook_point,
            hook_kind=point.kind,
            module_path=point.module_path,
            token_ids=ids[0].tolist(),
            tokens=handle.tokenizer.convert_ids_to_tokens(ids[0].tolist()),
            shape=list(tensor.shape),
            mean=tensor.mean().item(),
            std=tensor.std(unbiased=False).item(),
            l2_norm=tensor.norm().item(),
        )
