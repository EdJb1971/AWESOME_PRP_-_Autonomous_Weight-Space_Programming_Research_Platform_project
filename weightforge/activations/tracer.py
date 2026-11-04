import hashlib
import uuid
from typing import Annotated, Any, Literal

import torch
from pydantic import BaseModel, Field
from torch import nn

from weightforge.activations.hook_manager import get_hook_manager
from weightforge.core.errors import Invalid, NotFound
from weightforge.core.errors import NotImplemented as FeatureUnavailable
from weightforge.core.singletons import singleton
from weightforge.hardware.memory_guard import get_memory_guard


class LayerActivationStats(BaseModel):
    mean: float = Field(..., description="Mean activation value")
    std: float = Field(..., description="Standard deviation of activations")
    l2_norm: float = Field(..., description="L2 Frobenius norm of activation tensor")
    sample_vector: list[float] = Field(
        default_factory=list, description="First up to eight flattened toy activation values, rounded to four decimals"
    )


class TraceResult(BaseModel):
    execution_kind: Literal["toy_demo"] = "toy_demo"
    model_id: Literal["toy"] = "toy"
    trace_id: str = Field(..., description="Unique tracing execution identifier")
    tokens: list[str] = Field(..., description="Token sequence passed to the model")
    activations: dict[str, LayerActivationStats] = Field(
        ..., description="Layer-wise activation statistics and sample vectors"
    )


class TraceRequest(BaseModel):
    model_id: str = Field(
        ..., max_length=128, description="Inference model ID; only the explicit toy demo is available"
    )
    prompt: str = Field(
        ..., max_length=4096, description="Toy demo input; whitespace/hash encoding, not a real tokenizer"
    )
    target_layers: list[Annotated[str, Field(max_length=128)]] = Field(
        ..., max_length=16, description="Toy module names (block outputs, not residual stream)"
    )


class ModelRegistry:
    """In-process module registry; real-model integration ships in Phase 1."""

    def __init__(self):
        self._models: dict[str, nn.Module] = {}
        self._tokenizers: dict[str, Any] = {}

    def register_model(self, model_id: str, module: nn.Module, tokenizer: Any | None = None) -> None:
        self._models[model_id] = module
        if tokenizer is not None:
            self._tokenizers[model_id] = tokenizer

    def get_model(self, model_id: str) -> nn.Module | None:
        return self._models.get(model_id)

    def get_tokenizer(self, model_id: str) -> Any | None:
        return self._tokenizers.get(model_id)

    def require_demo_model(self, model_id: str) -> nn.Module:
        if model_id != "toy":
            if self.get_model(model_id) is None:
                raise NotFound(
                    f"Model '{model_id}' is not registered for inference. Only the explicit 'toy' demo is available."
                )
            raise FeatureUnavailable("Real-model inference and tokenization are unavailable until Phase 1.")
        model = self.get_model("toy")
        if model is None:
            # Preserve the caller's CPU RNG and avoid seeding/initializing CUDA.
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.random.default_generator.manual_seed(0)
                model = ToyResidualMLP().eval()
            self.register_model("toy", model)
        if not isinstance(model, ToyResidualMLP):
            raise Invalid("The reserved 'toy' ID must refer to the toy residual MLP.")
        return model


@singleton
def get_model_registry() -> ModelRegistry:
    return ModelRegistry()


def _get_model_device(model: nn.Module) -> torch.device:
    """Extract device of the registered model parameters with CPU fallback."""
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


class ToyResidualMLP(nn.Module):
    """Seeded demonstration network with residual MLP blocks and no attention or training."""

    def __init__(self, vocab_size: int = 1000, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = x + layer(x)
        x = self.norm(x)
        logits = self.head(x)
        return logits


def tokenize_toy_prompt(prompt: str) -> list[str]:
    tokens = prompt.strip().split()
    return tokens if tokens else ["<pad>"]


def encode_toy_tokens(tokens: list[str], vocab_size: int = 1000) -> torch.Tensor:
    if len(tokens) > 256:
        raise Invalid("The toy demo accepts at most 256 whitespace tokens.")
    ids = []
    for token in tokens:
        h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
        ids.append(h % vocab_size)
    return torch.tensor([ids], dtype=torch.long)


class ResidualStreamTracer:
    """Measures explicit toy module outputs; real residual-stream tracing ships in Phase 1."""

    def __init__(self):
        self.hook_manager = get_hook_manager()
        self.registry = get_model_registry()
        self.memory_guard = get_memory_guard()

    async def trace_residual_stream(self, model_id: str, prompt: str, layers: list[str]) -> TraceResult:
        # Tool dispatch also calls this service directly; it must not bypass caps.
        TraceRequest(model_id=model_id, prompt=prompt, target_layers=layers)
        if not prompt or not prompt.strip():
            raise Invalid("Prompt cannot be empty")
        if not layers:
            raise Invalid("target_layers list cannot be empty")

        model = self.registry.require_demo_model(model_id)
        session_id = f"trace-{uuid.uuid4().hex}"
        tokens = tokenize_toy_prompt(prompt)
        device = _get_model_device(model)
        input_tensor = encode_toy_tokens(tokens).to(device)

        try:
            for layer in layers:
                self.hook_manager.register_recording_hook(session_id, model, layer)

            model.eval()
            with torch.no_grad():
                _ = model(input_tensor)

            captured = self.hook_manager.get_captured_activations(session_id)
            activation_stats: dict[str, LayerActivationStats] = {}

            for layer in layers:
                if layer in captured:
                    act = captured[layer].float()
                    mean_val = float(torch.mean(act).item())
                    std_val = float(torch.std(act).item()) if act.numel() > 1 else 0.0
                    l2_val = float(torch.norm(act, p=2).item())
                    flat = act.flatten().tolist()
                    sample_vec = [round(float(v), 4) for v in flat[:8]]
                    activation_stats[layer] = LayerActivationStats(
                        mean=round(mean_val, 4),
                        std=round(std_val, 4),
                        l2_norm=round(l2_val, 4),
                        sample_vector=sample_vec,
                    )
                else:
                    raise NotFound(f"Layer '{layer}' was not reached during inference pass")

            return TraceResult(
                trace_id=session_id,
                tokens=tokens,
                activations=activation_stats,
            )
        finally:
            self.hook_manager.remove_session_hooks(session_id)


@singleton
def get_residual_stream_tracer() -> ResidualStreamTracer:
    return ResidualStreamTracer()
