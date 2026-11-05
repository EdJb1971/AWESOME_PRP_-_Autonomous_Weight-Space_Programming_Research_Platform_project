import datetime
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Response

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES, NotFound
from weightforge.orchestrator.agent_protocol import (
    CreateSessionRequest,
    CreateSessionResponse,
    ToolCallRequest,
    ToolCallResponse,
    get_agent_protocol,
)
from weightforge.orchestrator.lineage_tracker import ExperimentLineageResponse, get_lineage_tracker
from weightforge.orchestrator.mcp_server import MCPJsonRpcRequest, get_mcp_server
from weightforge.orchestrator.tool_schemas import ToolDefinitionDescriptor, list_tool_definitions
from weightforge.services.experiment_spec import (
    ExperimentSpec,
    ExperimentSpecExecutionReport,
    get_experiment_spec_runner,
)

router = APIRouter(
    prefix="/api/v1",
    tags=["Agent Orchestrator & Lineage"],
    dependencies=[Depends(require_token)],
    responses=ERROR_RESPONSES,
)


@router.get("/agent/tools", response_model=list[ToolDefinitionDescriptor])
async def get_agent_tool_schemas():
    return list_tool_definitions()


@router.post("/mcp", response_model=dict[str, Any])
async def handle_mcp_rpc(rpc: MCPJsonRpcRequest):
    response = await get_mcp_server().handle_rpc_payload(rpc.model_dump(mode="json"))
    if response is None:
        return Response(status_code=202)
    return response


@router.post("/experiments/specs/run", response_model=ExperimentSpecExecutionReport)
async def run_experiment_spec(spec: ExperimentSpec, session_id: str | None = None):
    return await get_experiment_spec_runner().execute(spec, session_id=session_id)


@router.post("/agent/session", response_model=CreateSessionResponse)
async def create_agent_session(req: CreateSessionRequest):
    tracker = get_lineage_tracker()
    session_id = f"sess-{uuid.uuid4().hex[:8]}"
    session = await tracker.create_session(
        session_id=session_id,
        hypothesis=req.hypothesis,
        model_id=req.model_id,
        max_tool_calls=req.max_tool_calls,
        max_token_budget=req.max_token_budget,
        max_forward_passes=req.max_forward_passes,
        max_sequences=req.max_sequences,
        max_input_tokens=req.max_input_tokens,
    )
    return CreateSessionResponse(
        session_id=session.session_id,
        status=session.status or "active",
        remaining_calls=session.max_tool_calls,
        created_at=session.created_at.isoformat()
        if session.created_at
        else datetime.datetime.now(datetime.UTC).isoformat(),
    )


@router.post("/agent/tool_call", response_model=ToolCallResponse)
async def execute_agent_tool_call(req: ToolCallRequest):
    orchestrator = get_agent_protocol()
    return await orchestrator.handle_tool_call(req)


@router.get("/experiments/{session_id}/lineage", response_model=ExperimentLineageResponse)
async def get_session_lineage(session_id: str):
    tracker = get_lineage_tracker()
    lineage = await tracker.get_experiment_lineage(session_id)
    if not lineage and session_id.startswith("scratch-"):
        model_id = session_id.removeprefix("scratch-")
        from weightforge.services import get_experiment_service

        await get_experiment_service().resolve_context(session_id=None, model_id=model_id)
        lineage = await tracker.get_experiment_lineage(session_id)
    if not lineage:
        raise NotFound(f"Experiment lineage for session '{session_id}' not found")
    return lineage
