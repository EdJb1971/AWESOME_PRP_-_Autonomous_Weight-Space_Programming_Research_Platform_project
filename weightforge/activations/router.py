from fastapi import APIRouter, Depends

from weightforge.activations.causal_patcher import (
    CausalEffectReport,
    CausalInterventionSpec,
    get_causal_intervention_engine,
)
from weightforge.activations.tracer import TraceRequest, TraceResult, get_residual_stream_tracer
from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES

router = APIRouter(
    prefix="/api/v1/activations",
    tags=["Activations & Interventions"],
    dependencies=[Depends(require_token)],
    responses=ERROR_RESPONSES,
)


@router.post("/trace", response_model=TraceResult)
async def trace_activations(req: TraceRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    tracer = get_residual_stream_tracer()
    if not tracer.__class__.__module__.startswith("weightforge."):
        return await tracer.trace_residual_stream(model_id=req.model_id, prompt=req.prompt, layers=req.target_layers)
    result, _ = await get_experiment_service().trace_activations(
        req.model_id, req.prompt, req.target_layers, session_id=session_id
    )
    return result


@router.post("/intervene", response_model=CausalEffectReport)
async def causal_intervene(req: CausalInterventionSpec, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    engine = get_causal_intervention_engine()
    if not engine.__class__.__module__.startswith("weightforge."):
        return await engine.patch_and_evaluate(req)
    result, _ = await get_experiment_service().causal_intervene(req, session_id=session_id)
    return result
