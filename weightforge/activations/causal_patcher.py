import uuid
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field

from weightforge.activations.hook_manager import get_hook_manager
from weightforge.activations.tracer import (
    _get_model_device,
    encode_toy_tokens,
    get_model_registry,
    tokenize_toy_prompt,
)
from weightforge.core.errors import Invalid, NotFound
from weightforge.core.singletons import singleton
from weightforge.hardware.memory_guard import get_memory_guard


class CausalInterventionSpec(BaseModel):
    model_id: str = Field(
        ..., max_length=128, description="Inference model ID; only the explicit toy demo is available"
    )
    base_prompt: str = Field(..., max_length=4096, description="Toy base prompt; whitespace/hash encoding")
    source_prompt: str | None = Field(
        None, max_length=4096, description="Toy donor prompt; requires equal token counts"
    )
    target_layer: str = Field(..., max_length=128, description="Toy module name to intervene upon")
    intervention_type: Literal["patch", "ablate", "steer"] = Field(..., description="Type of causal intervention")
    steering_scale: float = Field(
        1.0, ge=-10, le=10, allow_inf_nan=False, description="Toy activation multiplier; not directional steering"
    )


class CausalEffectReport(BaseModel):
    execution_kind: Literal["toy_demo"] = "toy_demo"
    model_id: Literal["toy"] = "toy"
    intervention_id: str = Field(..., description="Unique intervention identifier")
    baseline_logits: list[float] = Field(
        ..., description="Toy baseline logits at up to eight baseline top-token indices"
    )
    intervened_logits: list[float] = Field(
        ..., description="Toy intervened logits at the same baseline top-token indices"
    )
    kl_divergence: float = Field(
        ..., description="KL divergence between baseline and intervened last-token probability distributions"
    )
    causal_effect_score: float = Field(
        ..., description="L2 distance between last-token probability vectors in the toy demo"
    )


class CausalInterventionEngine:
    """Demonstrates toy activation replacement, ablation and scalar multiplication."""

    def __init__(self):
        self.hook_manager = get_hook_manager()
        self.registry = get_model_registry()
        self.memory_guard = get_memory_guard()

    def _compute_kl_divergence(self, p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
        p_log_probs = F.log_softmax(p_logits, dim=-1)
        q_log_probs = F.log_softmax(q_logits, dim=-1)
        p_probs = F.softmax(p_logits, dim=-1)
        kl = torch.sum(p_probs * (p_log_probs - q_log_probs), dim=-1).mean().item()
        return float(max(0.0, kl))

    async def patch_and_evaluate(self, spec: CausalInterventionSpec) -> CausalEffectReport:
        if not spec.base_prompt or not spec.base_prompt.strip():
            raise Invalid("base_prompt cannot be empty")
        if not spec.target_layer or not spec.target_layer.strip():
            raise Invalid("target_layer cannot be empty")

        model = self.registry.require_demo_model(spec.model_id)
        intervention_id = f"intervene-{uuid.uuid4().hex}"
        device = _get_model_device(model)

        base_tokens = tokenize_toy_prompt(spec.base_prompt)
        base_inputs = encode_toy_tokens(base_tokens).to(device)

        model.eval()
        with torch.no_grad():
            baseline_out = model(base_inputs)
            baseline_last_logits = baseline_out[:, -1, :].clone()

        source_activation: torch.Tensor | None = None
        if spec.intervention_type == "patch":
            if not spec.source_prompt or not spec.source_prompt.strip():
                raise Invalid("source_prompt is required when intervention_type is 'patch'")
            donor_session = f"donor-{uuid.uuid4().hex}"
            try:
                self.hook_manager.register_recording_hook(donor_session, model, spec.target_layer)
                source_tokens = tokenize_toy_prompt(spec.source_prompt)
                if len(source_tokens) != len(base_tokens):
                    raise Invalid(
                        "Toy donor and base prompts must have equal whitespace token counts. Alignment support ships in 1.5."
                    )
                source_inputs = encode_toy_tokens(source_tokens).to(device)
                with torch.no_grad():
                    _ = model(source_inputs)
                captured = self.hook_manager.get_captured_activations(donor_session)
                if spec.target_layer not in captured:
                    raise NotFound(f"Target layer '{spec.target_layer}' could not be hooked on source pass")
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
                raise Invalid("Toy donor activation shape does not match the target.")
            elif spec.intervention_type == "steer":
                return act * float(spec.steering_scale)
            return act

        self.hook_manager.register_intervention_hook(intervention_id, model, spec.target_layer, _intervention_callback)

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


@singleton
def get_causal_intervention_engine() -> CausalInterventionEngine:
    return CausalInterventionEngine()
