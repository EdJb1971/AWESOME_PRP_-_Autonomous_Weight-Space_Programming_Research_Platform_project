import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from weightforge.activations.causal_patcher import (
    CausalInterventionSpec,
)
from weightforge.benchmarks.benchmark_runner import (
    BenchmarkRunRequest,
)
from weightforge.benchmarks.leakage_guard import get_leakage_guard
from weightforge.core.errors import Invalid, NotFound
from weightforge.core.singletons import singleton
from weightforge.orchestrator.budget_manager import get_budget_manager
from weightforge.orchestrator.lineage_tracker import get_lineage_tracker
from weightforge.transforms.manifest_validator import PatchManifest


class CreateSessionRequest(BaseModel):
    hypothesis: str = Field(..., description="Scientific hypothesis guiding the research session")
    model_id: str = Field(..., description="Target model identifier")
    max_tool_calls: int = Field(20, ge=1, le=100, description="Maximum allowed structured tool invocations")
    max_token_budget: int = Field(
        16000, ge=500, le=128000, description="Estimated transcript budget (serialized characters / 4), not LLM usage"
    )


class CreateSessionResponse(BaseModel):
    session_id: str
    status: str
    remaining_calls: int
    created_at: str


class BudgetSpentInfo(BaseModel):
    tool_calls_remaining: int
    tokens_consumed: int = Field(..., description="Estimated serialized characters / 4; no LLM token usage is measured")


class ToolCallRequest(BaseModel):
    session_id: str
    tool_name: Literal[
        "inspect_model",
        "inspect_tensor",
        "trace_activations",
        "causal_intervene",
        "apply_patch",
        "rollback_patch",
        "run_benchmark",
    ]
    tool_arguments: dict[str, Any]


class ToolCallResponse(BaseModel):
    call_id: str
    tool_name: str
    output: dict[str, Any]
    budget_spent: BudgetSpentInfo


class AgentProtocolOrchestrator:
    """Manually dispatches structured tools through the unified ExperimentService layer."""

    def __init__(self):
        self.tracker = get_lineage_tracker()
        self.budget_mgr = get_budget_manager()
        self.leakage_guard = get_leakage_guard()

    async def handle_tool_call(self, req: ToolCallRequest) -> ToolCallResponse:
        from weightforge.services.experiment_service import get_experiment_service

        session = await self.tracker.get_session(req.session_id)
        if not session:
            raise NotFound(f"Session '{req.session_id}' not found")

        svc = get_experiment_service()
        required_keys = {
            "inspect_tensor": ("tensor_name",),
            "trace_activations": ("prompt", "target_layers"),
            "rollback_patch": ("patch_id",),
        }.get(req.tool_name, ())

        async def _dispatch():
            if any(key not in req.tool_arguments for key in required_keys):
                raise Invalid(f"Tool '{req.tool_name}' requires arguments: {', '.join(required_keys)}")
            if req.tool_name == "inspect_model":
                path = req.tool_arguments.get("checkpoint_path", "model.safetensors")
                model_id = req.tool_arguments.get("model_id", session.model_id)
                return await svc.inspect_model(
                    path,
                    model_id=model_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )
            if req.tool_name == "inspect_tensor":
                model_id = req.tool_arguments.get("model_id", session.model_id)
                tensor_name = req.tool_arguments["tensor_name"]
                max_svd = req.tool_arguments.get("max_singular_values", 8)
                return await svc.inspect_tensor(
                    model_id,
                    tensor_name,
                    max_svd,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )
            if req.tool_name == "trace_activations":
                model_id = req.tool_arguments.get("model_id", session.model_id)
                prompt = req.tool_arguments["prompt"]
                layers = req.tool_arguments["target_layers"]
                return await svc.trace_activations(
                    model_id,
                    prompt,
                    layers,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )
            if req.tool_name == "causal_intervene":
                spec = CausalInterventionSpec(**req.tool_arguments)
                return await svc.causal_intervene(
                    spec,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )
            if req.tool_name == "apply_patch":
                manifest = PatchManifest(**req.tool_arguments)
                return await svc.apply_patch(
                    manifest,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )
            if req.tool_name == "rollback_patch":
                model_id = req.tool_arguments.get("model_id", session.model_id)
                patch_id = req.tool_arguments["patch_id"]
                return await svc.rollback_patch(
                    model_id,
                    patch_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )
            if req.tool_name == "run_benchmark":
                bench_req = BenchmarkRunRequest(**req.tool_arguments)
                return await svc.run_benchmark(
                    bench_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )
            raise Invalid(f"Unsupported tool '{req.tool_name}'")

        try:
            response_model, ctx = await _dispatch()
            safe_output = self.leakage_guard.project_response(response_model)
            budget_info = ctx.budget_info or {"tool_calls_remaining": 0, "tokens_consumed": 0}
            return ToolCallResponse(
                call_id=ctx.step_id,
                tool_name=req.tool_name,
                output=safe_output,
                budget_spent=BudgetSpentInfo(
                    tool_calls_remaining=budget_info["tool_calls_remaining"],
                    tokens_consumed=budget_info["tokens_consumed"],
                ),
            )
        except ValidationError as exc:
            # Validation failed before service dispatch; record step and deduct arg budget
            raw_args_tokens = self.budget_mgr.estimate_tokens_for_payload(req.tool_arguments)
            self.budget_mgr.check_and_deduct_budget(
                session=session,
                estimated_tokens=raw_args_tokens,
                increment_call=True,
            )
            await self.tracker.append_step(
                session_id=session.session_id,
                step_id=f"call-{uuid.uuid4().hex[:8]}",
                phase="failed_execution",
                action=f"{req.tool_name}:error",
                metrics={"error": "ValidationError"},
                tool_arguments=req.tool_arguments,
                output_summary={"error": str(exc)},
                tokens_used=raw_args_tokens,
                tool_calls_used=session.tool_calls_used,
                tokens_consumed=session.tokens_consumed,
            )
            raise Invalid("Invalid tool arguments.") from exc
        except Invalid as exc:
            if any(key not in req.tool_arguments for key in required_keys):
                raw_args_tokens = self.budget_mgr.estimate_tokens_for_payload(req.tool_arguments)
                self.budget_mgr.check_and_deduct_budget(
                    session=session,
                    estimated_tokens=raw_args_tokens,
                    increment_call=True,
                )
                await self.tracker.append_step(
                    session_id=session.session_id,
                    step_id=f"call-{uuid.uuid4().hex[:8]}",
                    phase="failed_execution",
                    action=f"{req.tool_name}:error",
                    metrics={"error": "Invalid"},
                    tool_arguments=req.tool_arguments,
                    output_summary={"error": str(exc)},
                    tokens_used=raw_args_tokens,
                    tool_calls_used=session.tool_calls_used,
                    tokens_consumed=session.tokens_consumed,
                )
            raise


@singleton
def get_agent_protocol() -> AgentProtocolOrchestrator:
    return AgentProtocolOrchestrator()
