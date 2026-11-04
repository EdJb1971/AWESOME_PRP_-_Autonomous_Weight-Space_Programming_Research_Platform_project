from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES
from weightforge.transforms.manifest_validator import PatchApplicationResult, PatchManifest, VerificationReport
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine

router = APIRouter(
    prefix="/api/v1/transforms",
    tags=["Weight Transforms"],
    dependencies=[Depends(require_token)],
    responses=ERROR_RESPONSES,
)


class RollbackRequest(BaseModel):
    model_id: str = Field(..., pattern="^[a-zA-Z0-9_\\-]+$", description="Model identifier")
    patch_id: str = Field(..., description="Identifier of patch to roll back")


@router.post("/apply", response_model=PatchApplicationResult)
async def apply_transform_patch(manifest: PatchManifest):
    engine = get_weight_transform_engine()
    return await engine.apply_patch(manifest)


@router.post("/rollback", response_model=VerificationReport)
async def rollback_transform_patch(req: RollbackRequest):
    rollback_mgr = get_rollback_manager()
    return await rollback_mgr.rollback_to_baseline(req.model_id, req.patch_id)
