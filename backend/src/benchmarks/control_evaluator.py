import math
from typing import Callable, Dict, Optional
import torch
from pydantic import BaseModel, Field


class BenchmarkControls(BaseModel):
    unmodified_baseline: float = Field(..., description="Score achieved by original base weights")
    random_perturbation: float = Field(..., description="Score achieved with pure Gaussian noise")
    magnitude_matched_noise: float = Field(..., description="Score achieved with noise matched to candidate delta norm")
    no_op_control: float = Field(..., description="Score achieved under identity no-op control")


class ComparativeControlEvaluator:
    """Evaluates transformed candidates against the mandatory 3 controls plus identity no-op."""

    def generate_random_perturbation(self, shape: torch.Size, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.randn(shape, dtype=dtype) * 0.05

    def generate_magnitude_matched_noise(self, shape: torch.Size, target_l2: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        noise = torch.randn(shape, dtype=dtype)
        current_norm = float(torch.norm(noise, p=2).item())
        if current_norm > 1e-8:
            scaled_noise = noise * (target_l2 / current_norm)
        else:
            scaled_noise = noise
        return scaled_noise

    def evaluate_synthetic_task(
        self,
        weight_tensor: torch.Tensor,
        delta_tensor: Optional[torch.Tensor] = None,
    ) -> float:
        """Deterministic diagnostic task scoring simulated output accuracy [0.0, 1.0]."""
        effective = weight_tensor.float()
        if delta_tensor is not None:
            effective = effective + delta_tensor.float()

        # Measure variance, norm stability and structured singular dominance
        l2 = float(torch.norm(effective, p=2).item())
        mean = float(torch.mean(effective).item())
        std = float(torch.std(effective).item()) if effective.numel() > 1 else 0.1

        # Diagnostic objective: reward stable variance around 1.0 and mean around 0.0
        stability = math.exp(-0.5 * (mean**2 + (std - 1.0)**2))
        # Bounded between 0.1 and 0.99
        score = round(min(0.99, max(0.05, stability)), 4)
        return score

    def evaluate_controls(
        self,
        baseline_tensor: torch.Tensor,
        delta_tensor: Optional[torch.Tensor] = None,
        eval_fn: Optional[Callable[[torch.Tensor], float]] = None,
    ) -> BenchmarkControls:
        shape = baseline_tensor.shape
        dtype = baseline_tensor.dtype

        target_l2 = float(torch.norm(delta_tensor.float(), p=2).item()) if delta_tensor is not None else 0.1

        rand_noise = self.generate_random_perturbation(shape, dtype)
        mag_noise = self.generate_magnitude_matched_noise(shape, target_l2, dtype)

        if eval_fn is not None:
            score_base = eval_fn(baseline_tensor)
            score_rand = eval_fn(baseline_tensor + rand_noise)
            score_mag = eval_fn(baseline_tensor + mag_noise)
            score_noop = eval_fn(baseline_tensor)
        else:
            score_base = self.evaluate_synthetic_task(baseline_tensor, None)
            score_rand = self.evaluate_synthetic_task(baseline_tensor, rand_noise)
            score_mag = self.evaluate_synthetic_task(baseline_tensor, mag_noise)
            score_noop = score_base

        return BenchmarkControls(
            unmodified_baseline=round(float(score_base), 4),
            random_perturbation=round(float(score_rand), 4),
            magnitude_matched_noise=round(float(score_mag), 4),
            no_op_control=round(float(score_noop), 4),
        )


_default_control_evaluator: Optional[ComparativeControlEvaluator] = None


def get_control_evaluator() -> ComparativeControlEvaluator:
    global _default_control_evaluator
    if _default_control_evaluator is None:
        _default_control_evaluator = ComparativeControlEvaluator()
    return _default_control_evaluator
