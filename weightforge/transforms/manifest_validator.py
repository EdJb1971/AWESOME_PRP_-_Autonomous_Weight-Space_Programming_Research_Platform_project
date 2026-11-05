import uuid
from enum import Enum
from typing import Annotated, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator


class TransformCategory(str, Enum):
    DIRECT_WSP = "DIRECT_WSP"
    HYBRID_WSP = "HYBRID_WSP"
    CONVENTIONAL = "CONVENTIONAL"


class TransformOperation(str, Enum):
    SPARSE_EDIT = "sparse_edit"
    LOW_RANK_UPDATE = "low_rank_update"
    SCALAR_SCALE = "scalar_scale"
    ROW_EDIT = "row_edit"
    COLUMN_EDIT = "column_edit"


class PatchManifest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    patch_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
        description="Server-generated UUID; an existing UUID may identify a retry/replay",
    )
    model_id: str = Field(..., pattern=r"^[a-zA-Z0-9_\-]+$", description="Model identifier")
    patch_name: str | None = Field("patch", max_length=256, description="Descriptive name of the patch")
    target_layer: str = Field(..., min_length=1, max_length=1024, description="Target parameter tensor name")
    operation: TransformOperation = Field(..., description="Mathematical transform operation")
    indices: list[list[Annotated[int, Field(strict=True, ge=0)]]] | None = Field(
        None, max_length=65536, description="N-D sparse coordinates; duplicate coordinates use the last value"
    )
    values: list[float] | None = Field(None, max_length=65536, description="Scalar delta values for sparse edits")
    rank: int | None = Field(None, ge=1, le=8192, description="Rank r for low-rank updates (U @ V)")
    u_matrix: list[list[float]] | None = Field(None, description="Small inline U; at most 4096 factor elements total")
    v_matrix: list[list[float]] | None = Field(
        None, description="Small inline V; use safetensors upload for larger factors"
    )
    factor_id: str | None = Field(None, pattern=r"^[0-9a-f]{64}$", description="Validated uploaded-factor handle")
    axis_indices: list[Annotated[int, Field(strict=True, ge=0)]] | None = Field(
        None,
        max_length=65536,
        description="Rows or columns to edit; values concatenate one delta vector per selected axis index",
    )
    scale_factor: float | None = Field(None, description="Multiplier for scalar scaling")
    max_delta_l2: float | None = Field(None, ge=0, description="Upper bound for L2 norm of parameter delta")
    max_delta_linf: float | None = Field(None, ge=0)
    max_touched_elements: int | None = Field(None, ge=0, strict=True)
    max_relative_norm: float | None = Field(
        None,
        ge=0,
        description="Realised delta L2 / whole pre-edit parameter L2; nonzero delta on zero baseline exceeds any finite limit",
    )
    dry_run: bool = False

    @model_validator(mode="before")
    @classmethod
    def legacy_category(cls, value):
        # Older immutable provenance sidecars contain this field. It never controls taxonomy.
        if isinstance(value, dict):
            value = dict(value)
            value.pop("transform_type", None)
        return value

    @model_validator(mode="after")
    def validate_manifest(self, info: ValidationInfo) -> "PatchManifest":
        if self.operation == TransformOperation.SPARSE_EDIT:
            if not self.indices or not self.values:
                raise ValueError("sparse_edit operation requires non-empty 'indices' and 'values'")
            if len(self.indices) != len(self.values):
                raise ValueError(f"indices length ({len(self.indices)}) must match values length ({len(self.values)})")
        elif self.operation == TransformOperation.LOW_RANK_UPDATE:
            if self.factor_id is not None:
                if self.u_matrix is not None or self.v_matrix is not None:
                    raise ValueError("Choose uploaded factors or inline U/V, not both")
                return self
            if self.u_matrix is None or self.v_matrix is None:
                raise ValueError("low_rank_update operation requires 'u_matrix' and 'v_matrix'")
            if len(self.u_matrix) == 0 or len(self.v_matrix) == 0:
                raise ValueError("u_matrix and v_matrix cannot be empty")
            if (
                not (info.context or {}).get("stored_provenance")
                and sum(map(len, self.u_matrix)) + sum(map(len, self.v_matrix)) > 4096
            ):
                raise ValueError("Inline factors exceed 4096 elements; upload safetensors factors")
            if any(
                not row or len(row) != len(matrix[0]) for matrix in (self.u_matrix, self.v_matrix) for row in matrix
            ):
                raise ValueError("Low-rank matrices must be nonempty and rectangular")
        elif self.operation == TransformOperation.SCALAR_SCALE:
            if self.scale_factor is None and (not self.values or len(self.values) == 0):
                raise ValueError("scalar_scale operation requires 'scale_factor' or single element 'values'")
        elif self.operation in {TransformOperation.ROW_EDIT, TransformOperation.COLUMN_EDIT}:
            if not self.axis_indices or not self.values or len(set(self.axis_indices)) != len(self.axis_indices):
                raise ValueError("Row/column edits require unique axis_indices and nonempty flat delta values")

        if self.operation != TransformOperation.LOW_RANK_UPDATE and self.factor_id is not None:
            raise ValueError("Uploaded factors require low_rank_update")
        if self.indices is not None and any(len(coordinate) > 8 for coordinate in self.indices):
            raise ValueError("Sparse coordinate rank exceeds eight")

        return self


class PatchApplicationResult(BaseModel):
    state_id: str | None = Field(None, description="Current logical state: unchanged for dry-run, post-edit for commit")
    content_digest: str | None = Field(None, description="Current live model digest; unchanged for dry-run")
    patch_id: str | None = Field(..., description="Applied patch UUID; null for dry-run")
    baseline_hash: str = Field(..., description="Bitwise SHA-256 of the checkpoint parameter baseline")
    patched_hash: str = Field(..., description="Candidate parameter SHA-256; live postimage only when committed")
    delta_norm: float = Field(..., description="Realised post-cast delta L2, measured in fp64")
    delta_linf: float
    intended_delta_norm: float
    rounding_l2: float
    rounding_linf: float
    relative_norm: float | None
    baseline_norm: float
    touched_elements: int
    changed_elements: int = Field(
        ..., description="Number of numerically nonzero post-cast deltas; addressed elements also count zero deltas"
    )
    budget_violations: list[str]
    dry_run: bool
    committed: bool
    pre_patch_hash: str
    evaluated_state_id: str | None
    evaluated_content_digest: str | None
    candidate_content_digest: str | None
    requantised: bool = False
    quantisation_error_l2: float = 0.0
    quantisation_warning: str | None = None
    budget_cleared: bool = Field(..., description="Whether all configured post-cast budgets passed")
    category: str = Field(..., description="Categorization of the transformation")


class VerificationReport(BaseModel):
    checked_parameters: list[str] = Field(default_factory=list)
    verification_scope: Literal["full_model", "fast"] = "fast"
    state_id: str | None = Field(None, description="Current logical model state")
    content_digest: str | None = Field(None, description="Recorded model digest, verified to the declared scope")
    restores_original_baseline: bool = False
    success: bool = Field(..., description="Live values match the recorded state after revert/reset/verification")
    model_id: str = Field(..., description="Model identifier")
    verified_hash: str = Field(..., description="Live parameter SHA-256, or model digest for model-wide verification")
    restored_at: str = Field(..., description="ISO timestamp of verification (legacy field name)")


DIRECT_WSP_MAX_FRACTION = 0.05


def categorize_transformation(manifest: PatchManifest, target_tensor_shape: list[int]) -> TransformCategory:
    """Server-side transform taxonomy.

    - ``sparse_edit`` is DIRECT_WSP when it touches at most 5% of the tensor's elements,
      with a minimum allowance of one element, so a single-coordinate edit is always
      direct regardless of tensor size. Denser sparse edits are HYBRID_WSP. Only unique
      coordinates count. Row/column edits use the same rule on their expanded coordinates.
    - ``low_rank_update`` is HYBRID_WSP; ``scalar_scale`` is CONVENTIONAL.
    """
    total_elements = 1
    for dim in target_tensor_shape:
        total_elements *= dim

    if manifest.operation in {
        TransformOperation.SPARSE_EDIT,
        TransformOperation.ROW_EDIT,
        TransformOperation.COLUMN_EDIT,
    }:
        if manifest.operation == TransformOperation.SPARSE_EDIT:
            num_edited = len({tuple(idx) for idx in manifest.indices}) if manifest.indices else 0
        else:
            width = (
                target_tensor_shape[1] if manifest.operation == TransformOperation.ROW_EDIT else target_tensor_shape[0]
            )
            num_edited = len(manifest.axis_indices or []) * width
        allowance = max(1, int(total_elements * DIRECT_WSP_MAX_FRACTION))
        if num_edited <= allowance:
            return TransformCategory.DIRECT_WSP
        return TransformCategory.HYBRID_WSP
    elif manifest.operation == TransformOperation.LOW_RANK_UPDATE:
        return TransformCategory.HYBRID_WSP
    elif manifest.operation == TransformOperation.SCALAR_SCALE:
        return TransformCategory.CONVENTIONAL
    raise ValueError("Unsupported transform operation")


def compute_delta_l2_norm(delta_tensor: torch.Tensor) -> float:
    """Computes Frobenius L2 norm of the delta tensor."""
    return float(torch.norm(delta_tensor.double(), p=2).item())
