import uuid
from enum import Enum
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator


class TransformCategory(str, Enum):
    DIRECT_WSP = "DIRECT_WSP"
    HYBRID_WSP = "HYBRID_WSP"
    CONVENTIONAL = "CONVENTIONAL"


class TransformOperation(str, Enum):
    SPARSE_EDIT = "sparse_edit"
    LOW_RANK_UPDATE = "low_rank_update"
    SCALAR_SCALE = "scalar_scale"


class PatchManifest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    patch_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
        description="Server-generated UUID; an existing UUID may identify a retry/replay",
    )
    model_id: str = Field(..., pattern=r"^[a-zA-Z0-9_\-]+$", description="Model identifier")
    patch_name: str | None = Field("patch", max_length=256, description="Descriptive name of the patch")
    target_layer: str = Field(..., min_length=1, max_length=1024, description="Target parameter tensor name")
    transform_type: TransformCategory = Field(..., description="Methodological categorization")
    operation: TransformOperation = Field(..., description="Mathematical transform operation")
    indices: list[list[int]] | None = Field(None, max_length=65536, description="Coordinate indices for sparse edits")
    values: list[float] | None = Field(None, max_length=65536, description="Scalar delta values for sparse edits")
    rank: int | None = Field(None, ge=1, le=8192, description="Rank r for low-rank updates (U @ V)")
    u_matrix: list[list[float]] | None = Field(None, description="Left low-rank factor U")
    v_matrix: list[list[float]] | None = Field(None, description="Right low-rank factor V")
    scale_factor: float | None = Field(None, description="Multiplier for scalar scaling")
    max_delta_l2: float | None = Field(None, ge=0, description="Upper bound for L2 norm of parameter delta")

    @model_validator(mode="after")
    def validate_manifest(self) -> "PatchManifest":
        if self.operation == TransformOperation.SPARSE_EDIT:
            if not self.indices or not self.values:
                raise ValueError("sparse_edit operation requires non-empty 'indices' and 'values'")
            if len(self.indices) != len(self.values):
                raise ValueError(f"indices length ({len(self.indices)}) must match values length ({len(self.values)})")
        elif self.operation == TransformOperation.LOW_RANK_UPDATE:
            if self.u_matrix is None or self.v_matrix is None:
                raise ValueError("low_rank_update operation requires 'u_matrix' and 'v_matrix'")
            if len(self.u_matrix) == 0 or len(self.v_matrix) == 0:
                raise ValueError("u_matrix and v_matrix cannot be empty")
        elif self.operation == TransformOperation.SCALAR_SCALE:
            if self.scale_factor is None and (not self.values or len(self.values) == 0):
                raise ValueError("scalar_scale operation requires 'scale_factor' or single element 'values'")

        return self


class PatchApplicationResult(BaseModel):
    state_id: str | None = Field(None, description="Logical state after edit, for a loaded inference model")
    content_digest: str | None = Field(None, description="Actual live model contents after edit")
    patch_id: str = Field(..., description="Identifier of applied patch")
    baseline_hash: str = Field(..., description="Bitwise SHA-256 of the checkpoint parameter baseline")
    patched_hash: str = Field(..., description="Bitwise SHA-256 after application")
    delta_norm: float = Field(..., description="Constructed delta L2 norm; realised post-cast reporting ships in 2.3")
    budget_cleared: bool = Field(..., description="Whether modification respected max_delta_l2")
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
      coordinates count.
    - ``low_rank_update`` is HYBRID_WSP; ``scalar_scale`` is CONVENTIONAL.
    """
    total_elements = 1
    for dim in target_tensor_shape:
        total_elements *= dim

    if manifest.operation == TransformOperation.SPARSE_EDIT:
        num_edited = len({tuple(idx) for idx in manifest.indices}) if manifest.indices else 0
        allowance = max(1, int(total_elements * DIRECT_WSP_MAX_FRACTION))
        if num_edited <= allowance:
            return TransformCategory.DIRECT_WSP
        return TransformCategory.HYBRID_WSP
    elif manifest.operation == TransformOperation.LOW_RANK_UPDATE:
        return TransformCategory.HYBRID_WSP
    elif manifest.operation == TransformOperation.SCALAR_SCALE:
        return TransformCategory.CONVENTIONAL
    return manifest.transform_type


def compute_delta_l2_norm(delta_tensor: torch.Tensor) -> float:
    """Computes Frobenius L2 norm of the delta tensor."""
    return float(torch.norm(delta_tensor.float(), p=2).item())
