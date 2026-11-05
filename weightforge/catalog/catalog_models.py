import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import JSON, Column, DateTime, Float, String, Text

from weightforge.orchestrator.db_models import Base


class CatalogEntryRecord(Base):
    """Catalog entry record: verified artifacts (4.3) or historical unverified legacy entries."""

    __tablename__ = "transformation_catalog"

    catalog_id = Column(String(64), primary_key=True, index=True)
    patch_id = Column(String(64), index=True, nullable=False)
    session_id = Column(String(64), index=True, nullable=False)
    patch_name = Column(String(128), nullable=False)
    target_layer = Column(String(128), index=True, nullable=False)
    hypothesis = Column(Text, nullable=False)
    transform_category = Column(String(64), nullable=False)
    baseline_score = Column(Float, default=0.0)
    candidate_score = Column(Float, default=0.0)
    delta_vs_baseline = Column(Float, default=0.0)
    regression_matrix = Column(JSON, default=dict)
    mathematical_definition = Column(JSON, default=dict)
    affected_tensors = Column(JSON, default=list)
    reproduction_conditions = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class CatalogRegistrationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    regression_id: str | None = Field(
        None, pattern=r"^[0-9a-f]{32}$", description="Passed off-target regression report ID"
    )
    session_id: str | None = Field(None, description="Research session/experiment ID providing hypothesis")
    patch_id: str | None = Field(None, description="Legacy patch identifier")
    hypothesis: str | None = Field(None, description="Optional override; otherwise taken from experiment")
    reproduction_conditions: dict[str, Any] | None = Field(default_factory=dict)


class CatalogEntryItem(BaseModel):
    verification_status: Literal["verified", "legacy_unverified"] = "legacy_unverified"
    catalog_id: str
    patch_name: str
    target_layer: str
    hypothesis: str
    transform_category: str
    baseline_score: float
    candidate_score: float
    base_fingerprint: str | None = None
    state_id: str | None = None
    content_digest: str | None = None
    created_at: str


class CatalogEntriesResponse(BaseModel):
    total: int = Field(..., description="Total matching catalog entries across all pages")
    offset: int = 0
    limit: int = 20
    entries: list[CatalogEntryItem] = Field(default_factory=list, description="Catalog items")


class CatalogRecord(BaseModel):
    verification_status: Literal["verified", "legacy_unverified"] = "legacy_unverified"
    catalog_id: str
    patch_id: str
    session_id: str
    patch_name: str
    target_layer: str
    hypothesis: str
    transform_category: str
    baseline_score: float
    candidate_score: float
    delta_vs_baseline: float
    base_fingerprint: str | None = None
    state_id: str | None = None
    content_digest: str | None = None
    regression_matrix: dict[str, Any] = Field(default_factory=dict)
    mathematical_definition: dict[str, Any] = Field(default_factory=dict)
    affected_tensors: list[str] = Field(default_factory=list)
    reproduction_conditions: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class CatalogReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(min_length=1, max_length=128)
    seed: int | None = Field(None, strict=True, ge=0, le=2**32 - 1)
    simulate_cross_device_logit_delta: float = Field(0.0, strict=True, ge=0.0, le=1.0)


class ReplayMetricDelta(BaseModel):
    panel_index: int
    metric: str
    original_value: float | None
    replay_value: float | None
    abs_delta: float | None
    within_r3_tolerance: bool
    within_r4_ci: bool


class CatalogReplayReport(BaseModel):
    catalog_id: str
    model_id: str
    base_fingerprint: str
    expected_state_id: str
    observed_state_id: str
    expected_content_digest: str
    observed_content_digest: str
    weights_r1: bool
    environment_matched: bool
    seed_matched: bool
    achieved_level: Literal["R1+R2", "R1+R3", "R1+R4", "R1_only"]
    outputs_r2: bool
    outputs_r3: bool
    outputs_r4: bool
    max_abs_metric_delta: float
    r3_tolerance: float
    metric_deltas: list[ReplayMetricDelta]
    evaluation_id: str
    replayed_at: str


class ExperimentArchiveExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=128)
    evaluation_id: str | None = None
    comparison_id: str | None = None
    regression_id: str | None = None
    provenance_history_status: Literal["known", "self_reported", "unavailable"] = "known"


class ExperimentArchiveSummary(BaseModel):
    archive_id: str
    session_id: str
    hypothesis: str
    status: str
    verification_status: Literal["unverified_archive"] = "unverified_archive"
    catalog_eligible: Literal[False] = False
    provenance_history_status: Literal["known", "self_reported", "unavailable"]
    step_count: int
    evaluation_id: str | None = None
    comparison_id: str | None = None
    regression_id: str | None = None
    created_at: str
