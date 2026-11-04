from fastapi import APIRouter, Depends

from backend.src.activations.causal_patcher import (
    CausalEffectReport,
    CausalInterventionSpec,
    get_causal_intervention_engine,
)
from backend.src.activations.tracer import TraceRequest, TraceResult, get_residual_stream_tracer
from backend.src.core.auth import require_token
from backend.src.core.errors import ERROR_RESPONSES

router = APIRouter(
    prefix="/api/v1/activations",
    tags=["Activations & Interventions"],
    dependencies=[Depends(require_token)],
    responses=ERROR_RESPONSES,
)


@router.post("/trace", response_model=TraceResult)
async def trace_activations(req: TraceRequest):
    tracer = get_residual_stream_tracer()
    return await tracer.trace_residual_stream(model_id=req.model_id, prompt=req.prompt, layers=req.target_layers)


@router.post("/intervene", response_model=CausalEffectReport)
async def causal_intervene(req: CausalInterventionSpec):
    engine = get_causal_intervention_engine()
    return await engine.patch_and_evaluate(req)
