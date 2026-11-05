from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Metric = Literal["accuracy", "mean_target_logprob", "logit_difference", "perplexity"]
Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MetricRequirement(StrictModel):
    metric: Metric
    direction: Literal["maximize", "minimize", "at_least", "at_most", "describe"] = "describe"
    threshold: float | None = Field(None, strict=True)

    @model_validator(mode="after")
    def check_threshold(self):
        if (self.direction in {"at_least", "at_most"}) != (self.threshold is not None):
            raise ValueError("threshold is required only for at_least/at_most")
        return self


class EvaluationPanel(StrictModel):
    dataset_id: Hash
    split: Literal["dev", "val", "test"] = "dev"
    role: Literal["desired_change", "preservation", "baseline"] = "desired_change"
    requirements: list[MetricRequirement] = Field(
        default_factory=lambda: [MetricRequirement(metric="accuracy")], min_length=1, max_length=4
    )

    @model_validator(mode="after")
    def unique_metrics(self):
        if len({value.metric for value in self.requirements}) != len(self.requirements):
            raise ValueError("duplicate metric requirement")
        return self


class EvaluationProtocol(StrictModel):
    schema_version: Literal[1] = 1
    objective: str = Field("Descriptive model-state evaluation", min_length=1, max_length=1024)
    panels: list[EvaluationPanel] = Field(min_length=1, max_length=4)
    required_controls: list[Literal["baseline", "random_subspace", "shuffle", "no_op"]] = Field(
        default_factory=list, max_length=4
    )
    decision_rule: Literal["descriptive", "requirements"] = "descriptive"
    generation: Literal["greedy"] = "greedy"
    max_new_tokens: int = Field(8, strict=True, ge=1, le=32)
    stop_on_eos: bool = Field(True, strict=True)
    match: Literal["exact", "strip"] = "strip"
    choice_score: Literal["sum_logprob", "mean_logprob"] = "sum_logprob"
    prompt_format: Literal["raw_completion_role_lines_conversation_v1"] = "raw_completion_role_lines_conversation_v1"
    context_policy: Literal["reject", "truncate_left"] = "reject"
    batch_size: int = Field(2, strict=True, ge=1, le=4)

    @field_validator("objective")
    @classmethod
    def valid_objective(cls, value):
        try:
            value.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("Objective must be valid UTF-8 text") from exc
        return value

    @model_validator(mode="before")
    @classmethod
    def strict_version(cls, value):
        if isinstance(value, dict) and "schema_version" in value and type(value["schema_version"]) is not int:
            raise ValueError("schema_version must be an integer")
        return value


class EvaluationRequest(StrictModel):
    model_id: str = Field(min_length=1, max_length=128)
    protocol: EvaluationProtocol
    seed: int = Field(0, strict=True, ge=0, le=2**32 - 1)
    use_cache: bool = Field(True, strict=True)


class ExecutionCounts(StrictModel):
    forward_invocations: int = 0
    sequences: int = 0
    input_tokens: int = 0
    generated_tokens: int = 0


class ExampleScore(StrictModel):
    example_id: str
    group: str
    relation: Literal["direct", "inverse", "paraphrase", "neighbourhood", "multi_hop", "other"] | None = None
    task: Literal["completion", "choice", "lm", "conversation"]
    turn: int | None = None
    challenge: bool = False
    accuracy: float | None = None
    target_logprob_sum: float | None = None
    target_tokens: int = 0
    logit_difference: float | None = None
    lm_nll_sum: float | None = None
    lm_tokens: int = 0
    stop_reason: Literal["eos", "token_limit"] | None = None
    truncated_context_tokens: int = 0


class MetricObservation(StrictModel):
    value: float | None
    examples: int
    tokens: int = 0
    missing_reason: str | None = None


class PanelResult(StrictModel):
    dataset_id: Hash
    split: Literal["dev", "val", "test"]
    role: Literal["desired_change", "preservation", "baseline"]
    status: Literal["completed", "incomplete", "failed"]
    metrics: dict[Metric, MetricObservation]
    examples: list[ExampleScore]
    # Same metrics, grouped by server-assigned group ID, never imported strings.
    groups: dict[str, dict[Metric, MetricObservation]]
    eligible_records: int
    completion_rate: float | None
    token_limit_rate: float | None


class EvaluationResult(StrictModel):
    evaluation_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    cache_key: Hash
    cache_hit: bool = False
    status: Literal["completed", "incomplete", "failed"]
    decision: Literal["descriptive", "inconclusive"]
    limitation: str
    error_code: str | None = None
    model_id: str
    base_fingerprint: Hash
    state_id: Hash
    content_digest: Hash
    config_digest: Hash
    tokenizer_digest: Hash
    protocol_digest: Hash
    protocol: EvaluationProtocol
    environment: dict[str, str]
    source_revision: str | None
    seed: int
    created_at: str
    counts: ExecutionCounts
    request_counts: ExecutionCounts
    panels: list[PanelResult]
