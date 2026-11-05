from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES
from weightforge.evaluation.contamination import (
    DatasetSplitLeakage,
    FinalEvaluationReport,
    FinalEvaluationRequest,
    FrozenProtocolInfo,
    FrozenProtocolRequest,
    check_dataset_group_leakage,
    get_contamination_service,
)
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
async def run_evaluation(request: EvaluationRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().evaluate(request, session_id=session_id)
    return result


@router.post("/comparisons/run", response_model=ComparisonResult)
async def run_comparison(request: ComparisonRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().compare(request, session_id=session_id)
    return result


@router.get("/comparisons/{comparison_id}", response_model=ComparisonResult)
def get_comparison(comparison_id: str):
    return get_comparison_service().read(comparison_id)


@router.post("/regressions/run", response_model=RegressionReport)
async def run_regression(request: RegressionRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().run_regression(request, session_id=session_id)
    return result


@router.get("/regressions/{regression_id}", response_model=RegressionReport)
def get_regression(regression_id: str):
    return get_regression_service().read(regression_id)


@router.post("/protocols/freeze", response_model=FrozenProtocolInfo)
async def freeze_protocol(request: FrozenProtocolRequest):
    return await run_in_threadpool(get_contamination_service().freeze_protocol, request)


@router.get("/protocols/{freeze_id}", response_model=FrozenProtocolInfo)
def get_frozen_protocol(freeze_id: str):
    return get_contamination_service().get_frozen_protocol(freeze_id)


@router.get("/split-leakage/{dataset_id}", response_model=DatasetSplitLeakage)
def get_dataset_split_leakage(dataset_id: str):
    return check_dataset_group_leakage(dataset_id)


@router.post("/final/run", response_model=FinalEvaluationReport)
async def run_final_evaluation(request: FinalEvaluationRequest, session_id: str | None = None):
    from weightforge.services import get_experiment_service

    result, _ = await get_experiment_service().run_final_evaluation(request, session_id=session_id)
    return result


@router.get("/final/{final_evaluation_id}", response_model=FinalEvaluationReport)
def get_final_evaluation(final_evaluation_id: str):
    return get_contamination_service().read_final(final_evaluation_id)


@router.get("/{evaluation_id}", response_model=EvaluationResult)
def get_evaluation(evaluation_id: str):
    return get_evaluation_engine().read(evaluation_id)
