from typing import Literal

from pydantic import BaseModel, Field, model_validator

from weightforge.hardware.schemas import LayerInfo


class LoadModelRequest(BaseModel):
    checkpoint_path: str | None = Field(None, min_length=1, max_length=4096)
    hf_id: str | None = Field(None, pattern=r"^[\w.-]+/[\w.-]+$", max_length=256)
    revision: str = Field("main", pattern=r"^[\w./-]+$", max_length=128)
    allow_pickle: bool = False
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    quantization: Literal["none", "8bit", "4bit"] = "none"
    device: Literal["cpu", "cuda:0", "mps"] | None = None

    @model_validator(mode="after")
    def one_source(self):
        if (self.checkpoint_path is None) == (self.hf_id is None):
            raise ValueError("Provide exactly one checkpoint_path or explicit hf_id")
        return self


class ModelInfo(BaseModel):
    integrity: Literal["verified", "corrupted"] = "verified"
    integrity_error: str | None = None
    model_id: str
    model_type: str
    checkpoint_path: str
    source_revision: str | None
    device: str
    dtype: str
    quantization: Literal["none", "8bit", "4bit"] = "none"
    num_parameters: int
    parameters: list[LayerInfo]
    base_fingerprint: str
    state_id: str
    content_digest: str
    hook_points: dict[str, str]
    hook_kinds: dict[str, Literal["pre", "post"]]
    capabilities: list[str] = Field(
        default_factory=lambda: [
            "forward",
            "tokenization",
            "inspection",
            "weight_edits",
            "baseline_restore",
            "structure",
            "module_trace",
            "token_traces",
            "logit_lens",
            "activation_cache",
            "real_interventions",
            "steering_vectors",
            "patching_sweeps",
            "checkpoint_save",
            "delta_save",
        ]
    )


class UnloadResult(BaseModel):
    model_id: str
    unloaded: Literal[True] = True
