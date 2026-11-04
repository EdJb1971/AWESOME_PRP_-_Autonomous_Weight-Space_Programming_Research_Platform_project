from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from weightforge.activations.real_tracer import PointName, Prompt, TraceInput

Position = Annotated[int, Field(strict=True, ge=0, le=127)]
ReferencePrompts = Annotated[list[Prompt], Field(min_length=1, max_length=4)]


class DirectionFields(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    vector: list[float] | None = Field(None, min_length=1, max_length=8192)
    vector_id: str | None = Field(None, pattern=r"^[0-9a-f]{32}$")
    positive_prompts: ReferencePrompts | None = None
    negative_prompts: ReferencePrompts | None = None

    def check_direction(self):
        means = self.positive_prompts is not None or self.negative_prompts is not None
        if sum((self.vector is not None, self.vector_id is not None, means)) != 1:
            raise ValueError("Choose one provided vector, stored vector_id, or positive/negative prompt pair")
        if means and (not self.positive_prompts or not self.negative_prompts):
            raise ValueError("Difference of means requires positive and negative reference prompts")


class VectorRequest(DirectionFields):
    hook_point: PointName

    @model_validator(mode="after")
    def valid_source(self):
        self.check_direction()
        return self


class InterventionOptions(DirectionFields):
    operation: Literal["zero", "mean", "resample", "patch", "steer", "scale"]
    prompt: Prompt
    donor_prompt: Prompt | None = None
    reference_prompts: ReferencePrompts | None = None
    positions: list[Position] | None = Field(None, min_length=1, max_length=128)
    position_map: list[tuple[Position, Position]] | None = Field(None, min_length=1, max_length=128)
    target_token_id: int | None = Field(None, strict=True, ge=0)
    target_token: str | None = Field(None, min_length=1, max_length=256)
    contrast_token_id: int | None = Field(None, strict=True, ge=0)
    contrast_token: str | None = Field(None, min_length=1, max_length=256)
    output_position: int = Field(-1, strict=True, ge=-1, le=127)
    alpha: float = Field(1.0, ge=-100, le=100)
    scale_factor: float | None = Field(None, ge=-10, le=10)
    seed: int = Field(0, strict=True, ge=0, le=2**32 - 1)
    top_k: int = Field(5, strict=True, ge=1, le=10)

    @model_validator(mode="after")
    def valid_operation(self):
        if (self.target_token_id is None) == (self.target_token is None):
            raise ValueError("Provide exactly one target_token_id or target_token text")
        if self.contrast_token_id is not None and self.contrast_token is not None:
            raise ValueError("Provide one contrast token representation")
        if self.positions and len(set(self.positions)) != len(self.positions):
            raise ValueError("Positions must be unique")
        if self.position_map:
            if self.operation != "patch" or self.positions is not None:
                raise ValueError("position_map is exclusive to patch and cannot be mixed with positions")
            if len({target for _, target in self.position_map}) != len(self.position_map):
                raise ValueError("Position-map recipients must be unique")
        if self.operation == "patch" and self.donor_prompt is None:
            raise ValueError("Activation patching requires a donor_prompt")
        if self.operation != "patch" and self.donor_prompt is not None:
            raise ValueError("donor_prompt is only used by patch")
        if self.operation in {"mean", "resample"} and not self.reference_prompts:
            raise ValueError("Mean/resample ablation requires reference_prompts")
        if self.operation not in {"mean", "resample"} and self.reference_prompts:
            raise ValueError("reference_prompts is only used by mean/resample")
        if self.operation == "steer":
            self.check_direction()
        elif any(
            value is not None for value in (self.vector, self.vector_id, self.positive_prompts, self.negative_prompts)
        ):
            raise ValueError("Direction inputs are only used by steer")
        if self.operation == "scale" and self.scale_factor is None:
            raise ValueError("Scale requires an explicit scale_factor")
        if self.operation != "scale" and self.scale_factor is not None:
            raise ValueError("scale_factor is only used by scale")
        return self


class InterventionRequest(InterventionOptions):
    hook_point: PointName


class SweepRequest(InterventionOptions):
    hook_points: list[PointName] = Field(..., min_length=1, max_length=16)

    @model_validator(mode="after")
    def unique_points(self):
        if len(set(self.hook_points)) != len(self.hook_points):
            raise ValueError("Sweep hook points must be unique")
        return self


class ForwardCounts(BaseModel):
    forward_passes: int = 0
    sequences_processed: int = 0
    input_tokens_processed: int = 0
    padded_tokens_processed: int = 0


class VectorInfo(BaseModel):
    vector_id: str
    model_id: str
    base_fingerprint: str
    state_id: str
    content_digest: str
    config_digest: str
    tokenizer_digest: str
    environment: dict[str, str]
    hook_point: str
    source: Literal["provided", "stored", "difference_of_means"]
    dimension: int = Field(..., ge=1, le=8192)
    l2_norm: float
    direction_digest: str
    positive_inputs: list[TraceInput]
    negative_inputs: list[TraceInput]
    counts: ForwardCounts


class TokenRef(BaseModel):
    token_id: int
    token: str


class TokenMetrics(BaseModel):
    target_logit: float
    target_probability: float
    contrast_logit: float | None
    logit_difference: float | None


class ProbabilityChange(BaseModel):
    token_id: int
    token: str
    baseline_probability: float
    intervened_probability: float
    probability_delta: float


class InterventionResult(BaseModel):
    request: InterventionRequest
    experiment_id: str
    model_id: str
    state_id: str
    content_digest: str
    base_fingerprint: str
    config_digest: str
    tokenizer_digest: str
    environment: dict[str, str]
    operation: str
    hook_point: str
    hook_kind: Literal["pre", "post"]
    input: TraceInput
    donor_input: TraceInput | None
    donor_output_position: int | None
    output_position: int
    positions: list[int]
    position_map: list[tuple[int, int]]
    resample_coordinates: list[tuple[int, int, int]] = Field(
        ..., description="reference input, reference position, recipient position"
    )
    seed: int
    target: TokenRef
    contrast: TokenRef | None
    baseline: TokenMetrics
    intervened: TokenMetrics
    donor: TokenMetrics | None
    delta_target_logit: float
    delta_target_probability: float
    delta_logit_difference: float | None
    kl_baseline_to_intervened: float = Field(..., description="Full-vocabulary KL(baseline || intervened), nats")
    top_probability_changes: list[ProbabilityChange]
    direction_source: str | None
    direction_digest: str | None
    counts: ForwardCounts


class SweepResult(BaseModel):
    request: SweepRequest
    experiment_id: str
    model_id: str
    state_id: str
    content_digest: str
    base_fingerprint: str
    config_digest: str
    tokenizer_digest: str
    environment: dict[str, str]
    operation: str
    hook_points: list[str]
    positions: list[int]
    effect_metric: Literal["delta_logit_difference", "delta_target_logit"]
    effects: list[list[float]]
    direction_digests: dict[str, str]
    baseline: TokenMetrics
    target: TokenRef
    contrast: TokenRef | None
    counts: ForwardCounts
