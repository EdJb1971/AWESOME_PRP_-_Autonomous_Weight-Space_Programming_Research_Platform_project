import datetime
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Response

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES, NotFound
from weightforge.orchestrator.agent_protocol import (
    ApprovalDecisionRequest,
    ApprovalItemResponse,
    BudgetSpentInfo,
    CreateSessionRequest,
    CreateSessionResponse,
    SessionStatusResponse,
    ToolCallRequest,
    ToolCallResponse,
    UpdateSessionStatusRequest,
    get_agent_protocol,
)
from weightforge.orchestrator.budget_manager import get_budget_manager
from weightforge.orchestrator.eval_harness import (
    AgentHarnessTrialRequest,
    AgentHarnessTrialResult,
    AgentLeaderboardEntry,
    PlantedTaskView,
    get_agent_eval_harness,
)
from weightforge.orchestrator.lineage_tracker import ExperimentLineageResponse, get_lineage_tracker
from weightforge.orchestrator.mcp_server import MCPJsonRpcRequest, get_mcp_server
from weightforge.orchestrator.research_agent import (
    AgentRunReport,
    AgentRunRequest,
    RecipeTemplate,
    TranscriptEntry,
    get_research_agent_runner,
    list_recipe_templates,
)
from weightforge.orchestrator.tool_schemas import ToolDefinitionDescriptor, list_tool_definitions
from weightforge.services.experiment_spec import (
    ExperimentSpec,
    ExperimentSpecExecutionReport,
    get_experiment_spec_runner,
)
from weightforge.services.jobs import (
    BackgroundJobStatusResponse,
    BackgroundJobSubmitRequest,
    get_job_manager,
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


@router.get("/agent/recipes", response_model=list[RecipeTemplate])
async def get_agent_recipe_templates():
    return list_recipe_templates()


@router.get("/agent/harness/tasks", response_model=list[PlantedTaskView])
async def list_agent_harness_tasks():
    return get_agent_eval_harness().list_tasks()


@router.post("/agent/harness/run", response_model=AgentHarnessTrialResult)
async def run_agent_harness_trial(req: AgentHarnessTrialRequest):
    return await get_agent_eval_harness().run_trial(req)


@router.get("/agent/harness/leaderboard", response_model=list[AgentLeaderboardEntry])
async def get_agent_harness_leaderboard(agent_config_name: str | None = None):
    return get_agent_eval_harness().get_leaderboard(agent_config_name=agent_config_name)


@router.post("/agent/run", response_model=AgentRunReport)
async def run_research_agent(req: AgentRunRequest):
    return await get_research_agent_runner().run(req)


@router.get("/agent/sessions/{session_id}/transcript", response_model=list[TranscriptEntry])
async def get_agent_session_transcript(session_id: str):
    return await get_research_agent_runner().get_transcript(session_id)


@router.get(
    "/agent/sessions/{session_id}/stream",
    openapi_extra={
        "responses": {
            "200": {
                "description": "Server-Sent Events (SSE) stream of agent thoughts, tool calls, results, and approvals",
                "content": {"text/event-stream": {"schema": {"type": "string"}}},
            }
        }
    },
)
async def stream_agent_session_events(session_id: str, since_id: int = 0):
    payload = await get_research_agent_runner().get_sse_payload(session_id, since_id=since_id)
    return Response(
        content=payload,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/mcp", response_model=dict[str, Any])
async def handle_mcp_rpc(rpc: MCPJsonRpcRequest):
    response = await get_mcp_server().handle_rpc_payload(rpc.model_dump(mode="json"))
    if response is None:
        return Response(status_code=202)
    return response


@router.post("/experiments/specs/run", response_model=ExperimentSpecExecutionReport)
async def run_experiment_spec(spec: ExperimentSpec, session_id: str | None = None):
    return await get_experiment_spec_runner().execute(spec, session_id=session_id)


@router.post("/jobs", response_model=BackgroundJobStatusResponse)
async def submit_background_job(req: BackgroundJobSubmitRequest):
    return get_job_manager().submit(req)


@router.get("/jobs", response_model=list[BackgroundJobStatusResponse])
async def list_background_jobs():
    return get_job_manager().list_jobs()


@router.get("/jobs/{job_id}", response_model=BackgroundJobStatusResponse)
async def get_background_job(job_id: str):
    return get_job_manager().get(job_id)


@router.post("/jobs/{job_id}/cancel", response_model=BackgroundJobStatusResponse)
async def cancel_background_job(job_id: str):
    return get_job_manager().cancel(job_id)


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
        max_wall_clock_seconds=req.max_wall_clock_seconds,
        max_gpu_seconds=req.max_gpu_seconds,
        max_evaluation_calls=req.max_evaluation_calls,
        max_candidate_attempts=req.max_candidate_attempts,
        evidence_policy=req.evidence_policy,
        search_mode=req.search_mode,
        require_approval_for=list(req.require_approval_for),
        publication_permission=req.publication_permission,
    )
    return CreateSessionResponse(
        session_id=session.session_id,
        status=session.status or "active",
        remaining_calls=session.max_tool_calls,
        evidence_policy=session.evidence_policy or "output_access",
        search_mode=session.search_mode or "iterative_search",
        require_approval_for=list(session.require_approval_for or []),
        publication_permission=session.publication_permission or "local_export_only",
        created_at=session.created_at.isoformat()
        if session.created_at
        else datetime.datetime.now(datetime.UTC).isoformat(),
    )


def _format_approval_item(rec) -> ApprovalItemResponse:
    return ApprovalItemResponse(
        approval_id=rec.approval_id,
        session_id=rec.session_id,
        model_id=rec.model_id,
        operation=rec.operation,
        scope=rec.scope,
        state_id_before=rec.state_id_before,
        content_digest_before=rec.content_digest_before,
        action_digest=rec.action_digest,
        tool_arguments=rec.tool_arguments if isinstance(rec.tool_arguments, dict) else {},
        status=rec.status,
        reason=rec.reason,
        created_at=rec.created_at.isoformat()
        if isinstance(rec.created_at, datetime.datetime)
        else str(rec.created_at or ""),
        decided_at=rec.decided_at.isoformat()
        if isinstance(rec.decided_at, datetime.datetime)
        else (str(rec.decided_at) if rec.decided_at else None),
        consumed_at=rec.consumed_at.isoformat()
        if isinstance(rec.consumed_at, datetime.datetime)
        else (str(rec.consumed_at) if rec.consumed_at else None),
    )


@router.get("/agent/sessions/{session_id}", response_model=SessionStatusResponse)
async def get_agent_session_status(session_id: str):
    tracker = get_lineage_tracker()
    session = await tracker.get_session(session_id)
    if not session:
        raise NotFound(f"Session '{session_id}' not found")
    snap = get_budget_manager().format_budget_snapshot(session)
    return SessionStatusResponse(
        session_id=session.session_id,
        model_id=session.model_id,
        status=session.status or "active",
        evidence_policy=session.evidence_policy or "output_access",
        search_mode=session.search_mode or "iterative_search",
        require_approval_for=list(session.require_approval_for or []),
        publication_permission=session.publication_permission or "local_export_only",
        budget_spent=BudgetSpentInfo(**snap),
    )


@router.post("/agent/sessions/{session_id}/status", response_model=SessionStatusResponse)
async def update_agent_session_status(session_id: str, req: UpdateSessionStatusRequest):
    tracker = get_lineage_tracker()
    session = await tracker.update_session_status(session_id, req.status)
    snap = get_budget_manager().format_budget_snapshot(session)
    return SessionStatusResponse(
        session_id=session.session_id,
        model_id=session.model_id,
        status=session.status or "active",
        evidence_policy=session.evidence_policy or "output_access",
        search_mode=session.search_mode or "iterative_search",
        require_approval_for=list(session.require_approval_for or []),
        publication_permission=session.publication_permission or "local_export_only",
        budget_spent=BudgetSpentInfo(**snap),
    )


@router.get("/agent/sessions/{session_id}/approvals", response_model=list[ApprovalItemResponse])
async def list_session_approvals(session_id: str):
    tracker = get_lineage_tracker()
    session = await tracker.get_session(session_id)
    if not session:
        raise NotFound(f"Session '{session_id}' not found")
    approvals = await tracker.list_approvals(session_id)
    return [_format_approval_item(a) for a in approvals]


@router.post("/agent/sessions/{session_id}/approvals/{approval_id}/decide", response_model=ApprovalItemResponse)
async def decide_session_approval(session_id: str, approval_id: str, req: ApprovalDecisionRequest):
    tracker = get_lineage_tracker()
    rec = await tracker.decide_approval(
        session_id=session_id,
        approval_id=approval_id,
        decision=req.decision,
        reason=req.reason,
    )
    return _format_approval_item(rec)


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
