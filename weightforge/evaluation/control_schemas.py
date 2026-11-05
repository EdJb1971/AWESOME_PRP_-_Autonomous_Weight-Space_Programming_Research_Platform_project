from typing import Annotated, Literal

from pydantic import Field, model_validator

from weightforge.evaluation.schemas import EvaluationProtocol, ExecutionCounts, Hash, Metric, StrictModel
from weightforge.transforms.stack_schemas import PatchRecord

PatchUUID = Annotated[str, Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")]


class ComparisonRequest(StrictModel):
    schema_version: Literal[1] = 1
    model_id: str = Field(min_length=1, max_length=128)
    patch_id: PatchUUID | None = None
    candidate_patch_ids: list[PatchUUID] | None = Field(None, min_length=1, max_length=32)
    baseline_patch_ids: list[PatchUUID] = Field(default_factory=list, max_length=32)
    expected_parameter_shapes: dict[str, list[Annotated[int, Field(strict=True, ge=1)]]] | None = None
    protocol: EvaluationProtocol
    random_seeds: list[Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)]] = Field(
        default_factory=lambda: list(range(20)), min_length=19, max_length=256
    )
    statistics_seed: int = Field(0, strict=True, ge=0, le=2**32 - 1)
    resamples: int = Field(1999, strict=True, ge=999, le=9999)
    alpha: float = Field(0.05, strict=True, gt=0, le=0.05)
    candidate_count: int = Field(1, strict=True, ge=1, le=10000)
    feedback_evaluations: int = Field(0, strict=True, ge=0, le=1000000)
    norm_relative_tolerance: float = Field(1e-4, strict=True, ge=0, le=0.05)
    confirmatory: Literal[False] = False

    @model_validator(mode="before")
    @classmethod
    def strict_version(cls, value):
        if isinstance(value, dict) and "schema_version" in value and type(value["schema_version"]) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @model_validator(mode="after")
    def check_seeds(self):
        if (self.patch_id is None) == (self.candidate_patch_ids is None):
            raise ValueError("Provide exactly one of patch_id or candidate_patch_ids")
        if self.candidate_patch_ids is not None and len(set(self.candidate_patch_ids)) != len(self.candidate_patch_ids):
            raise ValueError("candidate_patch_ids must be distinct")
        if len(set(self.baseline_patch_ids)) != len(self.baseline_patch_ids):
            raise ValueError("baseline_patch_ids must be distinct")
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in self.random_seeds):
            raise ValueError("Control seeds must be strict uint32 integers")
        if len(set(self.random_seeds)) != len(self.random_seeds):
            raise ValueError("Control seeds must be distinct")
        return self

    def resolved_candidate_ids(self) -> list[str]:
        return list(self.candidate_patch_ids) if self.candidate_patch_ids is not None else [self.patch_id]  # type: ignore[list-item]


class ControlRun(StrictModel):
    kind: Literal["baseline", "candidate", "candidate_repeat", "no_op", "shuffle", "random"]
    seed: int | None = None
    evaluation_id: str
    state_id: Hash
    content_digest: Hash
    delta_l2: float
    norm_matched: bool
    patch: PatchRecord | None = None
    patches: list[PatchRecord] = Field(default_factory=list)


class StatisticalClaim(StrictModel):
    panel_index: int
    metric: Metric
    direction: str
    threshold: float | None = None
    decision: Literal["supported", "rejected", "inconclusive", "descriptive"]
    reason: str
    independent_groups: int = 0
    baseline: float | None = None
    candidate: float | None = None
    effect: float | None = None
    ci95: list[float] | None = None
    adjusted_ci: list[float] | None = None
    candidate_ci: list[float] | None = None
    p_value: float | None = None
    adjusted_p_value: float | None = None
    random_effects: list[float] = Field(default_factory=list)
    random_percentile95: float | None = None
    random_p_value: float | None = None
    shuffle_effect: float | None = None
    exact_permutations: bool | None = None


class ComparisonResult(StrictModel):
    schema_version: Literal[1] = 1
    sampler: Literal["cpu_float64_gaussian_or_factor_product_v1"] = "cpu_float64_gaussian_or_factor_product_v1"
    statistics_method: Literal["paired_cluster_basic_bootstrap_label_swap_v1"] = (
        "paired_cluster_basic_bootstrap_label_swap_v1"
    )
    comparison_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    protocol_digest: Hash
    request_digest: Hash
    request: ComparisonRequest
    model_id: str
    base_fingerprint: Hash
    source_state_id: Hash
    source_content_digest: Hash
    source_unchanged: bool
    environment: dict[str, str]
    no_op_r1: bool
    no_op_r2: bool
    candidate_r2: bool
    construction_rank: int | None = None
    addressed_elements: int
    status: Literal["completed", "incomplete", "failed"]
    decision: Literal["supported", "rejected", "inconclusive", "descriptive"]
    catalog_eligible: Literal[False] = False
    selection_history_verified: Literal[False] = False
    family_size: int
    counts: ExecutionCounts
    runs: list[ControlRun]
    claims: list[StatisticalClaim]
    limitation: str
    error_code: str | None = None
