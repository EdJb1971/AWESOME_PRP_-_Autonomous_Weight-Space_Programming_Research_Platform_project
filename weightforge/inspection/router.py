from fastapi import APIRouter, Depends

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES, ErrorResponse
from weightforge.hardware.format_converter import get_format_adapter
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.hardware.schemas import (
    ExportSpec,
    InspectModelRequest,
    InspectTensorRequest,
    ModelArchitectureManifest,
    SystemResourceResponse,
    TensorSpectralSummary,
)
from weightforge.inspection.model_loader import get_model_inspector
from weightforge.inspection.tensor_analyzer import get_tensor_analyzer

router = APIRouter(
    prefix="/api/v1", tags=["Inspection & Hardware"], dependencies=[Depends(require_token)], responses=ERROR_RESPONSES
)


@router.get("/system/resources", response_model=SystemResourceResponse)
async def get_system_resources():
    guard = get_memory_guard()
    return guard.get_system_telemetry()


@router.post("/models/inspect", response_model=ModelArchitectureManifest)
async def inspect_model(req: InspectModelRequest):
    inspector = get_model_inspector()
    return await inspector.inspect_architecture(req.checkpoint_path, allow_pickle=req.allow_pickle)


@router.post("/models/inspect/tensor", response_model=TensorSpectralSummary)
async def inspect_tensor(req: InspectTensorRequest):
    analyzer = get_tensor_analyzer()
    return await analyzer.analyze_tensor(req.model_id, req.tensor_name, req.max_singular_values)


@router.post(
    "/models/export",
    status_code=501,
    response_model=ErrorResponse,
    summary="Unavailable until real export ships in Phase 8",
)
async def export_model(req: ExportSpec):
    adapter = get_format_adapter()
    return await adapter.export_checkpoint(req.model_id, req)
