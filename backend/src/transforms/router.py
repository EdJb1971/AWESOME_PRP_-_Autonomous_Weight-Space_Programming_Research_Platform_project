import logging
import os
import secrets
from typing import Optional
from fastapi import APIRouter, HTTPException, Header, status
from backend.src.transforms.manifest_validator import (
    PatchApplicationResult,
    PatchManifest,
    VerificationReport,
)
from backend.src.transforms.rollback_manager import get_rollback_manager
from backend.src.transforms.transform_engine import get_weight_transform_engine
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/transforms", tags=["Weight Transforms"])

DEFAULT_LOCAL_SECRET = "valid-secret-key"


def verify_bearer_token(authorization: Optional[str] = Header(None)) -> str:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header. Bearer token required.",
        )
    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
        )
    token = authorization[len("Bearer "):].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Empty bearer token provided.",
        )
    configured_secret = os.environ.get("LOCAL_SECRET_TOKEN", DEFAULT_LOCAL_SECRET)
    if not secrets.compare_digest(token, configured_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )
    return token


class RollbackRequest(BaseModel):
    model_id: str = Field(..., pattern=r"^[a-zA-Z0-9_\-]+$", description="Model identifier")
    patch_id: str = Field(..., description="Identifier of patch to roll back")


@router.post("/apply", response_model=PatchApplicationResult)
async def apply_transform_patch(
    manifest: PatchManifest,
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    engine = get_weight_transform_engine()
    try:
        return await engine.apply_patch(manifest)
    except (IndexError, ValueError) as exc:
        logger.warning("Invalid patch request: %s", exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except KeyError as exc:
        logger.warning("Model/Layer not found for patch: %s", exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error("Transformation conflict or error: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))


@router.post("/rollback", response_model=VerificationReport)
async def rollback_transform_patch(
    req: RollbackRequest,
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    rollback_mgr = get_rollback_manager()
    try:
        return await rollback_mgr.rollback_to_baseline(req.model_id, req.patch_id)
    except KeyError as exc:
        logger.warning("Rollback target not found: %s", exc)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except RuntimeError as exc:
        logger.error("Integrity verification failure during rollback: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    except Exception as exc:
        logger.error("Rollback internal error: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
