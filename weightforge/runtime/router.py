from fastapi import APIRouter, Depends

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest, ModelInfo, UnloadResult
from weightforge.runtime.structure import (
    ModelStructure,
    ModuleTraceRequest,
    ModuleTraceResult,
    model_structure,
    trace_module,
)

router = APIRouter(
    prefix="/api/v1/models", tags=["Model runtime"], dependencies=[Depends(require_token)], responses=ERROR_RESPONSES
)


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


@router.get("/{model_id}/structure", response_model=ModelStructure)
def get_structure(model_id: str):
    return model_structure(model_id)


@router.post("/{model_id}/trace", response_model=ModuleTraceResult)
def trace_selected_module(model_id: str, request: ModuleTraceRequest):
    return trace_module(model_id, request)
