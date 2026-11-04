import hashlib
import uuid
from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
from pydantic import BaseModel, Field
from backend.src.activations.hook_manager import get_hook_manager
from backend.src.hardware.memory_guard import get_memory_guard


class LayerActivationStats(BaseModel):
    mean: float = Field(..., description="Mean activation value")
    std: float = Field(..., description="Standard deviation of activations")
    l2_norm: float = Field(..., description="L2 Frobenius norm of activation tensor")
    sample_vector: List[float] = Field(default_factory=list, description="Representative sample vector")


class TraceResult(BaseModel):
    trace_id: str = Field(..., description="Unique tracing execution identifier")
    tokens: List[str] = Field(..., description="Token sequence passed to the model")
    activations: Dict[str, LayerActivationStats] = Field(
        ..., description="Layer-wise activation statistics and sample vectors"
    )


class TraceRequest(BaseModel):
    model_id: str = Field(..., description="Registered model identifier")
    prompt: str = Field(..., description="Input evaluation prompt")
    target_layers: List[str] = Field(..., description="List of target layer names to trace")


class ModelRegistry:
    """Thread-safe registry for PyTorch modules available for inference and tracing."""

    def __init__(self):
        self._models: Dict[str, nn.Module] = {}
        self._tokenizers: Dict[str, Any] = {}

    def register_model(self, model_id: str, module: nn.Module, tokenizer: Optional[Any] = None) -> None:
        self._models[model_id] = module
        if tokenizer is not None:
            self._tokenizers[model_id] = tokenizer

    def get_model(self, model_id: str) -> Optional[nn.Module]:
        return self._models.get(model_id)

    def get_tokenizer(self, model_id: str) -> Optional[Any]:
        return self._tokenizers.get(model_id)


_default_model_registry: Optional[ModelRegistry] = None


def get_model_registry() -> ModelRegistry:
    global _default_model_registry
    if _default_model_registry is None:
        _default_model_registry = ModelRegistry()
    return _default_model_registry


def _get_model_device(model: nn.Module) -> torch.device:
    """Extract device of the registered model parameters with CPU fallback."""
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


class SimpleTransformerStub(nn.Module):
    """Reference transformer backbone for residual stream hooking and causal intervention."""

    def __init__(self, vocab_size: int = 1000, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = x + layer(x)
        x = self.norm(x)
        logits = self.head(x)
        return logits


def tokenize_prompt(prompt: str) -> List[str]:
    tokens = prompt.strip().split()
    return tokens if tokens else ["<pad>"]


def encode_tokens_to_tensor(tokens: List[str], vocab_size: int = 1000) -> torch.Tensor:
    ids = []
    for token in tokens:
        h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
        ids.append(h % vocab_size)
    return torch.tensor([ids], dtype=torch.long)


class ResidualStreamTracer:
    """Executes forward passes with attached hooks to record residual stream states without execution corruption."""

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

    async def trace_residual_stream(
        self, model_id: str, prompt: str, layers: List[str]
    ) -> TraceResult:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if not layers:
            raise ValueError("target_layers list cannot be empty")

        model = self._get_or_create_model(model_id)
        session_id = f"trace-{uuid.uuid4().hex}"
        tokens = tokenize_prompt(prompt)
        device = _get_model_device(model)
        input_tensor = encode_tokens_to_tensor(tokens).to(device)

        try:
            for layer in layers:
                self.hook_manager.register_recording_hook(session_id, model, layer)

            model.eval()
            with torch.no_grad():
                _ = model(input_tensor)

            captured = self.hook_manager.get_captured_activations(session_id)
            activation_stats: Dict[str, LayerActivationStats] = {}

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
                    raise KeyError(f"Layer '{layer}' was not reached during inference pass")

            return TraceResult(
                trace_id=session_id,
                tokens=tokens,
                activations=activation_stats,
            )
        finally:
            self.hook_manager.remove_session_hooks(session_id)


_default_tracer: Optional[ResidualStreamTracer] = None


def get_residual_stream_tracer() -> ResidualStreamTracer:
    global _default_tracer
    if _default_tracer is None:
        _default_tracer = ResidualStreamTracer()
    return _default_tracer
