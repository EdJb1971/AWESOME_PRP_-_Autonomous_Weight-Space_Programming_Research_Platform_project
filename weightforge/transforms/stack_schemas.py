from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class OperationProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    request_digest: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    rank: int | None = Field(None, ge=1, le=8192)
    scale_factor: float | None = None


class PatchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    patch_id: str = Field(..., pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    base_fingerprint: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    target_layer: str = Field(..., min_length=1, max_length=1024)
    patch_name: str = Field(..., max_length=256)
    operation: Literal["sparse_edit", "scalar_scale", "low_rank_update", "row_edit", "column_edit"]
    category: Literal["DIRECT_WSP", "HYBRID_WSP", "CONVENTIONAL"]
    shape: list[Annotated[int, Field(ge=0)]] = Field(..., max_length=8)
    dtype: Literal["torch.float32", "torch.float16", "torch.bfloat16"]
    payload_digest: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    touched_elements: int = Field(..., ge=1)
    storage: Literal["sparse", "dense"]
    before_hash: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    after_hash: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    provenance: OperationProvenance

    def state_manifest(self) -> dict:
        return self.model_dump(exclude={"patch_id", "before_hash", "after_hash", "provenance"})


class PatchStack(BaseModel):
    journal_id: str | None = None
    journal_revision: int | None = None
    model_id: str
    state_id: str | None
    content_digest: str | None
    integrity: Literal["verified", "corrupted", "parameter_container"]
    integrity_error: str | None = None
    patches: list[PatchRecord]


class VerifyRequest(BaseModel):
    mode: Literal["fast", "full"] = "full"


class ResetRequest(BaseModel):
    recover_corruption: bool = False


class RestoreJournalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    journal_id: str = Field(..., pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
