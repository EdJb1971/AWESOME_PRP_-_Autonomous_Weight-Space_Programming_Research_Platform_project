from fastapi import APIRouter, Depends

from backend.src.benchmarks.benchmark_runner import BenchmarkRunRequest, get_benchmark_runner
from backend.src.core.auth import require_token
from backend.src.core.errors import ERROR_RESPONSES, ErrorResponse

router = APIRouter(
    prefix="/api/v1/benchmarks",
    tags=["Benchmarks & Controls"],
    dependencies=[Depends(require_token)],
    responses=ERROR_RESPONSES,
)


@router.post(
    "/run", status_code=501, response_model=ErrorResponse, summary="Unavailable until real evaluation ships in Phase 3"
)
async def run_benchmark(req: BenchmarkRunRequest):
    await get_benchmark_runner().evaluate_candidate(req)
