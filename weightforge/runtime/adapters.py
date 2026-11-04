"""Canonical hook points distinguish block inputs from block outputs."""

from dataclasses import dataclass
from typing import Literal

from weightforge.core.errors import Invalid


@dataclass(frozen=True)
class HookPoint:
    module_path: str
    kind: Literal["pre", "post"] = "post"


@dataclass(frozen=True)
class ArchitectureAdapter:
    model_type: str

    def hook_points(self, config) -> dict[str, HookPoint]:
        gpt = self.model_type == "gpt2"
        points = {
            "embed": HookPoint("transformer.wte" if gpt else "model.embed_tokens"),
            "unembed": HookPoint("lm_head"),
            "ln_final": HookPoint("transformer.ln_f" if gpt else "model.norm"),
        }
        for i in range(config.num_hidden_layers):
            block = f"transformer.h.{i}" if gpt else f"model.layers.{i}"
            points.update(
                {
                    f"blocks[{i}].resid_pre": HookPoint(block, "pre"),
                    f"blocks[{i}].resid_post": HookPoint(block),
                    f"blocks[{i}].attn.out": HookPoint(f"{block}.attn" if gpt else f"{block}.self_attn"),
                    f"blocks[{i}].mlp.out": HookPoint(f"{block}.mlp"),
                }
            )
        return points


def get_adapter(model_type: str) -> ArchitectureAdapter:
    if not isinstance(model_type, str) or model_type not in {"gpt2", "llama", "qwen2"}:
        raise Invalid(f"No adapter registered for model_type {model_type!r}")
    return ArchitectureAdapter(model_type)
