from fastapi import APIRouter, Depends, Query

from weightforge.activations.intervention_schemas import (
    InterventionRequest,
    InterventionResult,
    SweepRequest,
    SweepResult,
    VectorInfo,
    VectorRequest,
)
from weightforge.activations.intervention_vectors import load_direction
from weightforge.activations.real_interventions import create_vector
from weightforge.activations.real_tracer import (
    RealTraceRequest,
    RealTraceResult,
    load_cached_activations,
)
from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES, Invalid, NotFound, StateIntegrityError
from weightforge.runtime.checkpoint_saves import SaveCheckpointRequest, SavedCheckpoint, save_checkpoint
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest, ModelInfo, UnloadResult
from weightforge.runtime.structure import (
    ModelStructure,
    ModuleTraceRequest,
    ModuleTraceResult,
    model_structure,
)
from weightforge.transforms.journals import JournalSummary, list_journals
from weightforge.transforms.manifest_validator import VerificationReport
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.stack_schemas import (
    PatchRecord,
    PatchStack,
    ResetRequest,
    RestoreJournalRequest,
    VerifyRequest,
)

router = APIRouter(
    prefix="/api/v1/models", tags=["Model runtime"], dependencies=[Depends(require_token)], responses=ERROR_RESPONSES
)


@router.get("/patch-journals/saved", response_model=list[JournalSummary])
def saved_patch_journals(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0, le=10000)):
    return list_journals(limit, offset)


@router.post("/load", response_model=ModelInfo)
def load_model(request: LoadModelRequest):
    return get_model_runtime().load(request).info()


@router.get("", response_model=list[ModelInfo])
def list_models():
    return get_model_runtime().list()


@router.get("/{model_id}", response_model=ModelInfo)
def model_info(model_id: str):
    return get_model_runtime().get(model_id).info()


@router.delete("/{model_id}", response_model=UnloadResult)
def unload_model(model_id: str):
    get_model_runtime().unload(model_id)
    return UnloadResult(model_id=model_id)


@router.post("/{model_id}/save", response_model=SavedCheckpoint)
def save_edited_checkpoint(model_id: str, request: SaveCheckpointRequest):
    return save_checkpoint(model_id, request)


@router.get("/{model_id}/structure", response_model=ModelStructure)
def get_structure(model_id: str):
    return model_structure(model_id)


@router.post("/{model_id}/trace", response_model=ModuleTraceResult)
async def trace_selected_module(model_id: str, request: ModuleTraceRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().trace_module(model_id, request, session_id=session_id)
    return result


@router.post("/{model_id}/traces", response_model=RealTraceResult)
async def trace_tokens(model_id: str, request: RealTraceRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().trace_tokens(model_id, request, session_id=session_id)
    return result


@router.get("/{model_id}/traces/{trace_id}", response_model=RealTraceResult)
def cached_trace(model_id: str, trace_id: str):
    return load_cached_activations(model_id, trace_id)[0]


@router.post("/{model_id}/interventions", response_model=InterventionResult)
async def run_intervention(model_id: str, request: InterventionRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().intervene(model_id, request, session_id=session_id)
    return result


@router.post("/{model_id}/interventions/sweep", response_model=SweepResult)
async def run_sweep(model_id: str, request: SweepRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().sweep_interventions(model_id, request, session_id=session_id)
    return result


@router.post("/{model_id}/vectors", response_model=VectorInfo)
def save_vector(model_id: str, request: VectorRequest):
    return create_vector(model_id, request)


@router.get("/{model_id}/vectors/{vector_id}", response_model=VectorInfo)
def read_vector(model_id: str, vector_id: str):
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        handle.verify_state()
        return load_direction(handle, vector_id)[0]


@router.get("/{model_id}/vectors", response_model=list[VectorInfo])
def list_vectors(model_id: str):
    from weightforge.activations.intervention_vectors import load_direction

    handle = get_model_runtime().get(model_id)
    root = get_model_runtime()._handles[model_id].checkpoint_path  # verified loaded
    _ = root
    from weightforge.config import get_settings

    vec_root = get_settings().data_dir / "steering-vectors"
    if not vec_root.is_dir():
        return []
    items: list[VectorInfo] = []
    with handle.lock:
        handle.verify_state()
        for meta in sorted(vec_root.glob("*.json")):
            try:
                info, _ = load_direction(handle, meta.stem)
                if info.model_id == model_id:
                    items.append(info)
            except (Invalid, NotFound, StateIntegrityError):
                continue
    return items


@router.delete("/{model_id}/vectors/{vector_id}")
def delete_vector(model_id: str, vector_id: str):
    from weightforge.hardware.memory_guard import get_memory_guard

    handle = get_model_runtime().get(model_id)
    with handle.lock:
        handle.verify_state()
        load_direction(handle, vector_id)
        return get_memory_guard().delete_disk_artifact("steering_vector", vector_id)


@router.delete("/{model_id}/traces/{trace_id}")
def delete_cached_trace(model_id: str, trace_id: str):
    from weightforge.hardware.memory_guard import get_memory_guard

    load_cached_activations(model_id, trace_id)
    return get_memory_guard().delete_disk_artifact("activation_cache", trace_id)


@router.get("/{model_id}/patches", response_model=PatchStack)
def patch_stack(model_id: str):
    return get_rollback_manager().stack(model_id)


@router.post("/{model_id}/patches/{patch_id}/revert", response_model=VerificationReport)
async def revert_patch(model_id: str, patch_id: str, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().revert_patch(model_id, patch_id, session_id=session_id)
    return result


@router.post("/{model_id}/patches/replay", response_model=VerificationReport)
def replay_patch(model_id: str, record: PatchRecord):
    return get_rollback_manager().replay(model_id, record)


@router.post("/{model_id}/patches/restore", response_model=VerificationReport)
def restore_patch_journal(model_id: str, request: RestoreJournalRequest):
    return get_rollback_manager().restore(model_id, request.journal_id)


@router.post("/{model_id}/verify", response_model=VerificationReport)
def verify_model(model_id: str, request: VerifyRequest):
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        return get_rollback_manager().report(model_id, mode=request.mode)


@router.post("/{model_id}/reset", response_model=VerificationReport)
def reset_model(model_id: str, request: ResetRequest):
    return get_rollback_manager().reset(model_id, request.recover_corruption)
