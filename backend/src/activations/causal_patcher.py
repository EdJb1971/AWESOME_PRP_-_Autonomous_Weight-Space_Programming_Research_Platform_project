import uuid
from typing import Any, List, Literal, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field
from backend.src.activations.hook_manager import get_hook_manager
from backend.src.activations.tracer import (
    _get_model_device,
    encode_tokens_to_tensor,
    get_model_registry,
    tokenize_prompt,
    SimpleTransformerStub,
)
from backend.src.hardware.memory_guard import get_memory_guard


class CausalInterventionSpec(BaseModel):
    model_id: str = Field(..., description="Model identifier")
    base_prompt: str = Field(..., description="Base context input")
    source_prompt: Optional[str] = Field(None, description="Source donor prompt for patch operations")
    target_layer: str = Field(..., description="Layer name to intervene upon")
    intervention_type: Literal["patch", "ablate", "steer"] = Field(
        ..., description="Type of causal intervention"
    )
    steering_scale: float = Field(1.0, description="Scale multiplier for steer intervention")


class CausalEffectReport(BaseModel):
    intervention_id: str = Field(..., description="Unique intervention identifier")
    baseline_logits: List[float] = Field(..., description="Baseline top-k logit distribution")
    intervened_logits: List[float] = Field(..., description="Intervened top-k logit distribution")
    kl_divergence: float = Field(..., description="Kullback-Leibler divergence between baseline and intervened logits")
    causal_effect_score: float = Field(..., description="Normalized magnitude of causal shift")


class CausalInterventionEngine:
    """Executes causal activation patching, ablation, and directional steering during forward inference."""

    def __init__(self):
        self.hook_manager = get_hook_manager()
        self.registry = get_model_registry()
        self.memory_guard = get_memory_guard()

    def _get_or_create_model(self, model_id: str) -> nn.Module:
        model = self.registry.get_model(model_id)
        if model is None:
            model = SimpleTransformerStub()
            model.eval()
            self.registry.register_model(model_id, model)
        return model

    def _compute_kl_divergence(self, p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
        p_log_probs = F.log_softmax(p_logits, dim=-1)
        q_log_probs = F.log_softmax(q_logits, dim=-1)
        p_probs = F.softmax(p_logits, dim=-1)
        kl = torch.sum(p_probs * (p_log_probs - q_log_probs), dim=-1).mean().item()
        return float(max(0.0, kl))

    async def patch_and_evaluate(self, spec: CausalInterventionSpec) -> CausalEffectReport:
        if not spec.base_prompt or not spec.base_prompt.strip():
            raise ValueError("base_prompt cannot be empty")
        if not spec.target_layer or not spec.target_layer.strip():
            raise ValueError("target_layer cannot be empty")

        model = self._get_or_create_model(spec.model_id)
        intervention_id = f"intervene-{uuid.uuid4().hex}"
        device = _get_model_device(model)

        base_tokens = tokenize_prompt(spec.base_prompt)
        base_inputs = encode_tokens_to_tensor(base_tokens).to(device)

        model.eval()
        with torch.no_grad():
            baseline_out = model(base_inputs)
            baseline_last_logits = baseline_out[:, -1, :].clone()

        source_activation: Optional[torch.Tensor] = None
        if spec.intervention_type == "patch":
            if not spec.source_prompt:
                raise ValueError("source_prompt is required when intervention_type is 'patch'")
            donor_session = f"donor-{uuid.uuid4().hex}"
            try:
                self.hook_manager.register_recording_hook(donor_session, model, spec.target_layer)
                source_tokens = tokenize_prompt(spec.source_prompt)
                source_inputs = encode_tokens_to_tensor(source_tokens).to(device)
                with torch.no_grad():
                    _ = model(source_inputs)
                captured = self.hook_manager.get_captured_activations(donor_session)
                if spec.target_layer not in captured:
                    raise KeyError(f"Target layer '{spec.target_layer}' could not be hooked on source pass")
                source_activation = captured[spec.target_layer]
            finally:
                self.hook_manager.remove_session_hooks(donor_session)

        def _intervention_callback(act: torch.Tensor) -> torch.Tensor:
            target_device = act.device
            if spec.intervention_type == "ablate":
                return torch.zeros_like(act)
            elif spec.intervention_type == "patch":
                assert source_activation is not None
                src = source_activation.to(target_device)
                if act.shape == src.shape:
                    return src
                out = act.clone()
                if act.ndim == 3 and src.ndim == 3:
                    min_b = min(act.shape[0], src.shape[0])
                    min_s = min(act.shape[1], src.shape[1])
                    min_h = min(act.shape[2], src.shape[2])
                    out[:min_b, :min_s, :min_h] = src[:min_b, :min_s, :min_h]
                    return out
                elif act.ndim == 2 and src.ndim == 2:
                    min_b = min(act.shape[0], src.shape[0])
                    min_h = min(act.shape[1], src.shape[1])
                    out[:min_b, :min_h] = src[:min_b, :min_h]
                    return out
                elif act.ndim == 1 and src.ndim == 1:
                    min_l = min(act.shape[0], src.shape[0])
                    out[:min_l] = src[:min_l]
                    return out
                else:
                    if src.numel() == act.numel():
                        return src.reshape(act.shape)
                    return out
            elif spec.intervention_type == "steer":
                return act * float(spec.steering_scale)
            return act

        self.hook_manager.register_intervention_hook(
            intervention_id, model, spec.target_layer, _intervention_callback
        )

        try:
            with torch.no_grad():
                intervened_out = model(base_inputs)
                intervened_last_logits = intervened_out[:, -1, :].clone()

            kl_div = self._compute_kl_divergence(baseline_last_logits, intervened_last_logits)

            p_base = F.softmax(baseline_last_logits, dim=-1)
            p_int = F.softmax(intervened_last_logits, dim=-1)
            causal_effect = float(torch.norm(p_base - p_int, p=2).item())

            _, top_indices = torch.topk(baseline_last_logits[0], k=min(8, baseline_last_logits.shape[-1]))
            baseline_top = [round(float(v), 4) for v in baseline_last_logits[0][top_indices].tolist()]
            intervened_top = [round(float(v), 4) for v in intervened_last_logits[0][top_indices].tolist()]

            return CausalEffectReport(
                intervention_id=intervention_id,
                baseline_logits=baseline_top,
                intervened_logits=intervened_top,
                kl_divergence=round(kl_div, 4),
                causal_effect_score=round(causal_effect, 4),
            )
        finally:
            self.hook_manager.remove_session_hooks(intervention_id)


_default_intervention_engine: Optional[CausalInterventionEngine] = None


def get_causal_intervention_engine() -> CausalInterventionEngine:
    global _default_intervention_engine
    if _default_intervention_engine is None:
        _default_intervention_engine = CausalInterventionEngine()
    return _default_intervention_engine
