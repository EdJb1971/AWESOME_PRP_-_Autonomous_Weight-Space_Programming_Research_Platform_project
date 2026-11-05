from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES
from weightforge.evaluation.control_schemas import ComparisonRequest, ComparisonResult
from weightforge.evaluation.controls import get_comparison_service
from weightforge.evaluation.engine import get_evaluation_engine
from weightforge.evaluation.regression_matrix import get_regression_service
from weightforge.evaluation.regression_schemas import RegressionReport, RegressionRequest
from weightforge.evaluation.schemas import EvaluationRequest, EvaluationResult

router = APIRouter(
    prefix="/api/v1/evaluations", tags=["Evaluation"], dependencies=[Depends(require_token)], responses=ERROR_RESPONSES
)


@router.post("/run", response_model=EvaluationResult)
async def run_evaluation(request: EvaluationRequest):
    return await run_in_threadpool(get_evaluation_engine().run, request)


@router.post("/comparisons/run", response_model=ComparisonResult)
async def run_comparison(request: ComparisonRequest):
    return await run_in_threadpool(get_comparison_service().run, request)


@router.get("/comparisons/{comparison_id}", response_model=ComparisonResult)
def get_comparison(comparison_id: str):
    return get_comparison_service().read(comparison_id)


@router.post("/regressions/run", response_model=RegressionReport)
async def run_regression(request: RegressionRequest):
    return await run_in_threadpool(get_regression_service().run, request)


@router.get("/regressions/{regression_id}", response_model=RegressionReport)
def get_regression(regression_id: str):
    return get_regression_service().read(regression_id)


@router.get("/{evaluation_id}", response_model=EvaluationResult)
def get_evaluation(evaluation_id: str):
    return get_evaluation_engine().read(evaluation_id)
