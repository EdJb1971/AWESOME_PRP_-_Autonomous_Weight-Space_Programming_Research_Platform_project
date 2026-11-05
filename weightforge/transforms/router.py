import os
import uuid

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES, Invalid, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.transforms.factors import FactorArtifact, factor_root, finish_upload, target_metadata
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


@router.post(
    "/factors",
    response_model=FactorArtifact,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def upload_factors(
    request: Request,
    model_id: str = Query(..., min_length=1, max_length=128),
    target_layer: str = Query(..., min_length=1, max_length=1024),
):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/octet-stream":
        raise Invalid("Upload raw safetensors with Content-Type application/octet-stream")
    await run_in_threadpool(target_metadata, model_id, target_layer)
    root = factor_root()
    root.mkdir(parents=True, exist_ok=True)
    temporary = safe_path(uuid.uuid4().hex + ".upload", [root], base=root, must_exist=False)
    try:
        with temporary.open("xb") as stream:
            async for chunk in request.stream():
                await run_in_threadpool(stream.write, chunk)
            await run_in_threadpool(stream.flush)
            await run_in_threadpool(os.fsync, stream.fileno())
        return await run_in_threadpool(finish_upload, temporary, model_id, target_layer)
    except ClientDisconnect as exc:
        raise Invalid("Factor upload disconnected before completion") from exc
    except OSError as exc:
        raise StateIntegrityError("Unable to store factor upload") from exc
    finally:
        temporary.unlink(missing_ok=True)


@router.post("/apply", response_model=PatchApplicationResult)
async def apply_transform_patch(manifest: PatchManifest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    engine = get_weight_transform_engine()
    if not engine.__class__.__module__.startswith("weightforge."):
        return await engine.apply_patch(manifest)
    result, _ = await get_experiment_service().apply_patch(manifest, session_id=session_id)
    return result


@router.post("/rollback", response_model=VerificationReport)
async def rollback_transform_patch(req: RollbackRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    rollback_mgr = get_rollback_manager()
    if not rollback_mgr.__class__.__module__.startswith("weightforge."):
        return await rollback_mgr.rollback_to_baseline(req.model_id, req.patch_id)
    result, _ = await get_experiment_service().rollback_patch(req.model_id, req.patch_id, session_id=session_id)
    return result
