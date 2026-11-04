import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from sqlalchemy import JSON, Column, DateTime, Float, String, Text

from backend.src.core.errors import Conflict
from backend.src.orchestrator.db_models import Base


class DuplicateCatalogEntryError(Conflict):
    """Raised when a patch is already registered in the transformation catalog."""
    pass


class CatalogEntryRecord(Base):
    """SQLAlchemy record for verified, regression-tested weight-space transformations."""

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
    created_at = Column(
        DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc)
    )


class CatalogRegistrationRequest(BaseModel):
    patch_id: str = Field(..., description="Identifier of the validated patch")
    session_id: str = Field(..., description="Research session identifier providing provenance")
    hypothesis: str = Field(..., description="Scientific hypothesis motivating this transformation")
    reproduction_conditions: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Reproduction environment, seeds, and hyperparameter specifications",
    )


class CatalogRegistrationResponse(BaseModel):
    catalog_id: str = Field(..., description="Assigned unique catalog identifier")
    registered_at: str = Field(..., description="ISO timestamp of catalog indexing")
    status: str = Field("indexed", description="Registration confirmation status")


class CatalogEntryItem(BaseModel):
    catalog_id: str
    patch_name: str
    target_layer: str
    hypothesis: str
    transform_category: str
    baseline_score: float
    candidate_score: float
    created_at: str


class CatalogEntriesResponse(BaseModel):
    total: int = Field(..., description="Total number of matching catalog entries")
    entries: List[CatalogEntryItem] = Field(default_factory=list, description="Catalog items")


class CatalogRecord(BaseModel):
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
    regression_matrix: Dict[str, Any] = Field(default_factory=dict)
    mathematical_definition: Dict[str, Any] = Field(default_factory=dict)
    affected_tensors: List[str] = Field(default_factory=list)
    reproduction_conditions: Dict[str, Any] = Field(default_factory=dict)
    created_at: str
