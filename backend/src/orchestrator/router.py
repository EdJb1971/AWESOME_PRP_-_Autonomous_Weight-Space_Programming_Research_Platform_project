import datetime
import logging
import os
import secrets
import uuid
from typing import Optional
from fastapi import APIRouter, HTTPException, Header, status
from backend.src.orchestrator.agent_protocol import (
    CreateSessionRequest,
    CreateSessionResponse,
    ToolCallRequest,
    ToolCallResponse,
    get_agent_protocol,
)
from backend.src.orchestrator.budget_manager import BudgetExceededError
from backend.src.orchestrator.lineage_tracker import ExperimentLineageResponse, get_lineage_tracker

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Agent Orchestrator & Lineage"])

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


@router.post("/agent/session", response_model=CreateSessionResponse)
async def create_agent_session(
    req: CreateSessionRequest,
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    tracker = get_lineage_tracker()
    session_id = f"sess-{uuid.uuid4().hex[:8]}"
    try:
        session = await tracker.create_session(
            session_id=session_id,
            hypothesis=req.hypothesis,
            model_id=req.model_id,
            max_tool_calls=req.max_tool_calls,
            max_token_budget=req.max_token_budget,
        )
        return CreateSessionResponse(
            session_id=session.session_id,
            status=session.status or "active",
            remaining_calls=session.max_tool_calls,
            created_at=session.created_at.isoformat() if session.created_at else datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
    except Exception as exc:
        logger.error("Failed creating agent session: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.post("/agent/tool_call", response_model=ToolCallResponse)
async def execute_agent_tool_call(
    req: ToolCallRequest,
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    orchestrator = get_agent_protocol()
    try:
        return await orchestrator.handle_tool_call(req)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except BudgetExceededError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error("Agent tool execution error: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get("/experiments/{session_id}/lineage", response_model=ExperimentLineageResponse)
async def get_session_lineage(
    session_id: str,
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    tracker = get_lineage_tracker()
    lineage = await tracker.get_experiment_lineage(session_id)
    if not lineage:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment lineage for session '{session_id}' not found",
        )
    return lineage
