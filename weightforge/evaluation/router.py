from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES
from weightforge.evaluation.engine import get_evaluation_engine
from weightforge.evaluation.schemas import EvaluationRequest, EvaluationResult

router = APIRouter(
    prefix="/api/v1/evaluations", tags=["Evaluation"], dependencies=[Depends(require_token)], responses=ERROR_RESPONSES
)


@router.post("/run", response_model=EvaluationResult)
async def run_evaluation(request: EvaluationRequest):
    return await run_in_threadpool(get_evaluation_engine().run, request)


@router.get("/{evaluation_id}", response_model=EvaluationResult)
def get_evaluation(evaluation_id: str):
    return get_evaluation_engine().read(evaluation_id)
