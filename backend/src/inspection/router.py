import os
import secrets
from typing import Optional
from fastapi import APIRouter, HTTPException, Header, status
from backend.src.hardware.format_converter import get_format_adapter
from backend.src.hardware.memory_guard import get_memory_guard
from backend.src.hardware.schemas import (
    ExportResult,
    ExportSpec,
    InspectModelRequest,
    InspectTensorRequest,
    ModelArchitectureManifest,
    SystemResourceResponse,
    TensorSpectralSummary,
)
from backend.src.inspection.model_loader import get_model_inspector
from backend.src.inspection.tensor_analyzer import get_tensor_analyzer

router = APIRouter(prefix="/api/v1", tags=["Inspection & Hardware"])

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


@router.get("/system/resources", response_model=SystemResourceResponse)
async def get_system_resources(authorization: Optional[str] = Header(None)):
    verify_bearer_token(authorization)
    try:
        guard = get_memory_guard()
        return guard.get_system_telemetry()
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@router.post("/models/inspect", response_model=ModelArchitectureManifest)
async def inspect_model(req: InspectModelRequest, authorization: Optional[str] = Header(None)):
    verify_bearer_token(authorization)
    try:
        inspector = get_model_inspector()
        return await inspector.inspect_architecture(req.checkpoint_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.post("/models/inspect/tensor", response_model=TensorSpectralSummary)
async def inspect_tensor(req: InspectTensorRequest, authorization: Optional[str] = Header(None)):
    verify_bearer_token(authorization)
    try:
        analyzer = get_tensor_analyzer()
        return await analyzer.analyze_tensor(req.model_id, req.tensor_name, req.max_singular_values)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.post("/models/export", response_model=ExportResult)
async def export_model(req: ExportSpec, authorization: Optional[str] = Header(None)):
    verify_bearer_token(authorization)
    try:
        adapter = get_format_adapter()
        return await adapter.export_checkpoint(req.model_id, req)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
