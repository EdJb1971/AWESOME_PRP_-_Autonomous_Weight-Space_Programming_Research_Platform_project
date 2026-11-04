import os
import secrets
from typing import Optional
from fastapi import APIRouter, HTTPException, Header, status
from backend.src.benchmarks.benchmark_runner import (
    BenchmarkEvaluationResult,
    BenchmarkRunRequest,
    get_benchmark_runner,
)
from backend.src.benchmarks.leakage_guard import get_leakage_guard

router = APIRouter(prefix="/api/v1/benchmarks", tags=["Benchmarks & Controls"])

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


@router.post("/run", response_model=BenchmarkEvaluationResult)
async def run_benchmark(
    req: BenchmarkRunRequest,
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    if not req.model_id or not req.patch_id or not req.benchmark_suite:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Required parameter missing")
    if req.split not in ["val", "test"]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid split parameter")

    runner = get_benchmark_runner()
    leakage_guard = get_leakage_guard()
    try:
        result = await runner.evaluate_candidate(req)
        # Ensure response payload has no leaked answers or ground truth
        sanitized = leakage_guard.sanitize_agent_payload(result.model_dump())
        return BenchmarkEvaluationResult(**sanitized)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
