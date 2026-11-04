import os
import secrets
from typing import Optional
from fastapi import APIRouter, HTTPException, Header, status
from backend.src.activations.causal_patcher import (
    CausalEffectReport,
    CausalInterventionSpec,
    get_causal_intervention_engine,
)
from backend.src.activations.tracer import TraceRequest, TraceResult, get_residual_stream_tracer

router = APIRouter(prefix="/api/v1/activations", tags=["Activations & Interventions"])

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


@router.post("/trace", response_model=TraceResult)
async def trace_activations(req: TraceRequest, authorization: Optional[str] = Header(None)):
    verify_bearer_token(authorization)
    tracer = get_residual_stream_tracer()
    try:
        return await tracer.trace_residual_stream(
            model_id=req.model_id,
            prompt=req.prompt,
            layers=req.target_layers,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.post("/intervene", response_model=CausalEffectReport)
async def causal_intervene(req: CausalInterventionSpec, authorization: Optional[str] = Header(None)):
    verify_bearer_token(authorization)
    engine = get_causal_intervention_engine()
    try:
        return await engine.patch_and_evaluate(req)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
