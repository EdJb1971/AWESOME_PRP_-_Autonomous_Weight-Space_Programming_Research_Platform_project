from fastapi import APIRouter, Depends

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES
from weightforge.hardware.format_converter import get_format_adapter
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.hardware.schemas import (
    CachedArtifactItem,
    DebugBundleResponse,
    ExportResult,
    ExportSpec,
    InspectModelRequest,
    InspectTensorRequest,
    ModelArchitectureManifest,
    PinArtifactRequest,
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


@router.get("/system/caches", response_model=list[CachedArtifactItem])
async def list_system_caches(kind: str = "activation_cache"):
    return get_memory_guard().list_disk_artifacts(kind)


@router.post("/system/caches/{kind}/{artifact_id}/pin", response_model=CachedArtifactItem)
async def pin_system_cache_artifact(kind: str, artifact_id: str, req: PinArtifactRequest):
    return get_memory_guard().set_artifact_pinned(kind, artifact_id, req.pinned)


@router.delete("/system/caches/{kind}/{artifact_id}")
async def delete_system_cache_artifact(kind: str, artifact_id: str):
    return get_memory_guard().delete_disk_artifact(kind, artifact_id)


@router.get("/system/debug-bundle", response_model=DebugBundleResponse)
async def get_system_debug_bundle():
    import datetime
    import platform

    import torch
    import transformers

    from weightforge.config import get_settings
    from weightforge.core.provenance import get_source_provenance
    from weightforge.runtime.models import get_model_runtime
    from weightforge.services.jobs import get_job_manager
    from weightforge.transforms.rollback_manager import get_rollback_manager

    settings = get_settings()
    telemetry = get_memory_guard().get_system_telemetry()
    models_list = get_model_runtime().list()
    verify_reports: list[dict[str, object]] = []
    for m in models_list:
        try:
            rep = get_rollback_manager().report(m.model_id, mode="fast")
            verify_reports.append(rep.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001
            verify_reports.append({"model_id": m.model_id, "success": False, "error": str(exc)})

    jobs_list = [j.model_dump(mode="json") for j in get_job_manager().list_jobs()]
    raw_settings = settings.model_dump(mode="json")
    for secret_key in ("auth_token", "gemini_api_key"):
        if raw_settings.get(secret_key):
            raw_settings[secret_key] = "***REDACTED***"

    return DebugBundleResponse(
        generated_at=datetime.datetime.now(datetime.UTC).isoformat(),
        versions={
            **get_source_provenance(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        telemetry=telemetry,
        loaded_models=[
            {
                "model_id": m.model_id,
                "model_type": m.model_type,
                "device": m.device,
                "dtype": m.dtype,
                "quantization": m.quantization,
                "base_fingerprint": m.base_fingerprint,
                "state_id": m.state_id,
                "content_digest": m.content_digest,
                "integrity": m.integrity,
            }
            for m in models_list
        ],
        verification_reports=verify_reports,
        background_jobs=jobs_list,
        redacted_settings=raw_settings,
    )


@router.post("/models/inspect", response_model=ModelArchitectureManifest)
async def inspect_model(req: InspectModelRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    svc = get_experiment_service()
    svc_inspector = get_model_inspector()
    if svc_inspector is not get_model_inspector():  # preserve monkeypatch compatibility
        return await svc_inspector.inspect_architecture(req.checkpoint_path, allow_pickle=req.allow_pickle)
    result, _ = await svc.inspect_model(
        req.checkpoint_path,
        model_id=req.model_type,
        allow_pickle=req.allow_pickle,
        session_id=session_id,
    )
    return result


@router.post("/models/inspect/tensor", response_model=TensorSpectralSummary)
async def inspect_tensor(req: InspectTensorRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    analyzer = get_tensor_analyzer()
    if not hasattr(analyzer.__class__, "__module__") or not analyzer.__class__.__module__.startswith("weightforge."):
        return await analyzer.analyze_tensor(req.model_id, req.tensor_name, req.max_singular_values)
    result, _ = await get_experiment_service().inspect_tensor(
        req.model_id,
        req.tensor_name,
        req.max_singular_values,
        exact_svd=req.exact_svd,
        session_id=session_id,
    )
    return result


@router.post(
    "/models/export",
    response_model=ExportResult,
    summary="Export a loaded runtime model to GGUF or Ollama Modelfile with R3 parity check",
)
async def export_model(req: ExportSpec):
    adapter = get_format_adapter()
    return await adapter.export_checkpoint(req.model_id, req)
