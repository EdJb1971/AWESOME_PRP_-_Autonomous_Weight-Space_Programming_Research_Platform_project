from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from weightforge.evaluation.control_schemas import ComparisonRequest
from weightforge.evaluation.schemas import EvaluationRequest, ExecutionCounts, Hash, Metric, StrictModel

Relation = Literal["direct", "inverse", "paraphrase", "neighbourhood", "multi_hop", "other"]


class RegressionCheck(StrictModel):
    name: str = Field(min_length=1, max_length=80)
    category: Literal["general_lm", "unrelated", "neighbourhood"]
    dataset_id: Hash
    split: Literal["dev", "val", "test"] = "val"
    metric: Metric
    max_absolute_loss: float = Field(strict=True, ge=0)
    max_relative_loss: float | None = Field(None, strict=True, ge=0)
    minimum_value: float | None = Field(None, strict=True)
    maximum_value: float | None = Field(None, strict=True)
    minimum_groups: int = Field(6, strict=True, ge=1, le=4096)
    minimum_examples: int = Field(1, strict=True, ge=1, le=4096)
    required_relations: list[Relation] = Field(default_factory=list, max_length=6)
    minimum_challenges: int = Field(0, strict=True, ge=0, le=4096)
    basis: Literal["confidence_bound", "observed"] = "confidence_bound"

    @field_validator("name")
    @classmethod
    def utf8_name(cls, value):
        try:
            value.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("Check name must be valid UTF-8") from exc
        return value

    @model_validator(mode="after")
    def consistent_check(self):
        if self.category == "general_lm" and self.metric != "perplexity":
            raise ValueError("General-text check requires perplexity")
        if (
            self.minimum_value is not None
            and self.maximum_value is not None
            and self.minimum_value > self.maximum_value
        ):
            raise ValueError("Minimum exceeds maximum")
        if len(set(self.required_relations)) != len(self.required_relations):
            raise ValueError("Duplicate relation requirements")
        return self


class PreservationSuite(StrictModel):
    schema_version: Literal[1] = 1
    checks: list[RegressionCheck] = Field(min_length=4, max_length=5)
    require_semantic_consistency: bool = Field(False, strict=True)

    @model_validator(mode="before")
    @classmethod
    def strict_version(cls, value):
        if isinstance(value, dict) and "schema_version" in value and type(value["schema_version"]) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @model_validator(mode="after")
    def full_suite(self):
        categories = [check.category for check in self.checks]
        if (
            categories.count("general_lm") != 1
            or categories.count("neighbourhood") != 1
            or categories.count("unrelated") not in {2, 3}
        ):
            raise ValueError("Suite requires general LM, neighbourhood, and two or three unrelated tasks")
        if len({check.name for check in self.checks}) != len(self.checks):
            raise ValueError("Check names must be distinct")
        if len({check.dataset_id for check in self.checks}) != len(self.checks):
            raise ValueError("Checks must reference distinct dataset identities")
        return self


class CandidateRegressionRequest(StrictModel):
    mode: Literal["candidate"] = "candidate"
    comparison: ComparisonRequest
    suite: PreservationSuite


class BaselineRegressionRequest(StrictModel):
    mode: Literal["baseline_only"]
    measurement: EvaluationRequest
    suite: PreservationSuite

    @model_validator(mode="after")
    def fresh_measurement(self):
        if self.measurement.use_cache:
            raise ValueError("Baseline audit requires use_cache=false")
        return self


RegressionRequest = Annotated[CandidateRegressionRequest | BaselineRegressionRequest, Field(discriminator="mode")]


class RegressionEvidence(StrictModel):
    check_index: int
    phase: Literal["baseline", "candidate", "no_op", "candidate_repeat"]
    evaluation_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    expected_examples: int
    dataset_tasks_valid: bool


class RegressionCell(StrictModel):
    check_index: int
    name: str
    category: Literal["general_lm", "unrelated", "neighbourhood"]
    dataset_id: Hash
    split: Literal["dev", "val", "test"]
    metric: Metric
    status: Literal["passed", "failed", "inconclusive", "baseline_only"]
    reason: str
    baseline: float | None = None
    candidate: float | None = None
    loss: float | None = None
    relative_loss: float | None = None
    loss_ci95: list[float] | None = None
    adjusted_loss_ci: list[float] | None = None
    groups: int = 0
    expected_examples: int
    scored_examples: int = 0
    relations: dict[str, int] = Field(default_factory=dict)
    challenges: int = 0
    baseline_reference_failures: int | None = None
    candidate_reference_failures: int | None = None
    newly_failed_references: int | None = None
    mixed_reference_groups: int | None = None
    baseline_repeat_exact: bool
    candidate_repeat_exact: bool | None = None


class RegressionReport(StrictModel):
    schema_version: Literal[1] = 1
    regression_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    request_digest: Hash
    policy_digest: Hash
    request: RegressionRequest
    model_id: str
    patch_id: str | None
    base_fingerprint: Hash
    source_state_id: Hash
    source_content_digest: Hash
    baseline_origin: Literal["original_checkpoint", "current_state"]
    source_unchanged: bool
    comparison_id: str | None
    primary_evaluation_id: str | None = None
    target_decision: Literal["supported", "rejected", "inconclusive", "descriptive"] | None
    status: Literal["completed", "incomplete", "failed"]
    decision: Literal["passed", "blocked", "inconclusive", "descriptive"]
    scientific_gate_passed: bool
    catalog_eligible: Literal[False] = False
    preservation_family_size: int
    counts: ExecutionCounts
    evidence: list[RegressionEvidence]
    matrix: list[RegressionCell]
    semantic_contradictions: None = None
    semantic_consistency_status: Literal["unavailable"] = "unavailable"
    limitation: str
