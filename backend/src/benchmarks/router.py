from fastapi import APIRouter, Depends

from backend.src.benchmarks.benchmark_runner import BenchmarkEvaluationResult, BenchmarkRunRequest, get_benchmark_runner
from backend.src.benchmarks.leakage_guard import get_leakage_guard
from backend.src.core.auth import require_token
from backend.src.core.errors import ERROR_RESPONSES, Invalid

router = APIRouter(
    prefix="/api/v1/benchmarks",
    tags=["Benchmarks & Controls"],
    dependencies=[Depends(require_token)],
    responses=ERROR_RESPONSES,
)


@router.post("/run", response_model=BenchmarkEvaluationResult)
async def run_benchmark(req: BenchmarkRunRequest):
    if not req.model_id or not req.patch_id or (not req.benchmark_suite):
        raise Invalid("Required parameter missing")
    if req.split not in ["val", "test"]:
        raise Invalid("Invalid split parameter")
    runner = get_benchmark_runner()
    leakage_guard = get_leakage_guard()
    result = await runner.evaluate_candidate(req)
    sanitized = leakage_guard.sanitize_agent_payload(result.model_dump())
    return BenchmarkEvaluationResult(**sanitized)
