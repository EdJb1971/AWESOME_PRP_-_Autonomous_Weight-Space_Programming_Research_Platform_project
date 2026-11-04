import uuid
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from backend.src.activations.causal_patcher import (
    CausalInterventionSpec,
    get_causal_intervention_engine,
)
from backend.src.activations.tracer import get_residual_stream_tracer
from backend.src.benchmarks.benchmark_runner import (
    BenchmarkRunRequest,
    get_benchmark_runner,
)
from backend.src.benchmarks.leakage_guard import get_leakage_guard
from backend.src.core.errors import Invalid, NotFound
from backend.src.core.singletons import singleton
from backend.src.hardware.tensor_loader import get_tensor_loader
from backend.src.inspection.model_loader import get_model_inspector
from backend.src.inspection.tensor_analyzer import get_tensor_analyzer
from backend.src.orchestrator.budget_manager import BudgetExceededError, get_budget_manager
from backend.src.orchestrator.lineage_tracker import get_lineage_tracker
from backend.src.transforms.manifest_validator import PatchManifest
from backend.src.transforms.rollback_manager import get_rollback_manager
from backend.src.transforms.transform_engine import get_weight_transform_engine


class CreateSessionRequest(BaseModel):
    hypothesis: str = Field(..., description="Scientific hypothesis guiding the research session")
    model_id: str = Field(..., description="Target model identifier")
    max_tool_calls: int = Field(20, ge=1, le=100, description="Maximum allowed structured tool invocations")
    max_token_budget: int = Field(16000, ge=500, le=128000, description="Aggregate token budget for transcripts")


class CreateSessionResponse(BaseModel):
    session_id: str
    status: str
    remaining_calls: int
    created_at: str


class BudgetSpentInfo(BaseModel):
    tool_calls_remaining: int
    tokens_consumed: int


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
    tool_arguments: Dict[str, Any]


class ToolCallResponse(BaseModel):
    call_id: str
    tool_name: str
    output: Dict[str, Any]
    budget_spent: BudgetSpentInfo


class AgentProtocolOrchestrator:
    """Executes structured agent tools with rigorous budget validation and lineage recording."""

    def __init__(self):
        self.tracker = get_lineage_tracker()
        self.budget_mgr = get_budget_manager()
        self.leakage_guard = get_leakage_guard()

    async def handle_tool_call(self, req: ToolCallRequest) -> ToolCallResponse:
        session = await self.tracker.get_session(req.session_id)
        if not session:
            raise NotFound(f"Session '{req.session_id}' not found")

        # Preliminary check: compute expected invocation cost
        raw_args_tokens = self.budget_mgr.estimate_tokens_for_payload(req.tool_arguments)
        budget_info = self.budget_mgr.check_and_deduct_budget(
            session=session,
            estimated_tokens=raw_args_tokens,
            increment_call=True,
        )

        call_id = f"call-{uuid.uuid4().hex[:8]}"
        raw_output: Dict[str, Any] = {}
        phase = "exploration"

        try:
            required_keys = {
                "inspect_tensor": ("tensor_name",),
                "trace_activations": ("prompt", "target_layers"),
                "rollback_patch": ("patch_id",),
            }.get(req.tool_name, ())
            if any(key not in req.tool_arguments for key in required_keys):
                raise Invalid(f"Tool '{req.tool_name}' requires arguments: {', '.join(required_keys)}")
            if req.tool_name == "inspect_model":
                phase = "inspection"
                inspector = get_model_inspector()
                path = req.tool_arguments.get("checkpoint_path", "model.safetensors")
                model_id = req.tool_arguments.get("model_id", session.model_id)
                manifest = await inspector.inspect_architecture(checkpoint_path=path, model_id=model_id)
                raw_output = manifest.model_dump()

            elif req.tool_name == "inspect_tensor":
                phase = "spectral_inspection"
                analyzer = get_tensor_analyzer()
                model_id = req.tool_arguments.get("model_id", session.model_id)
                tensor_name = req.tool_arguments["tensor_name"]
                max_svd = req.tool_arguments.get("max_singular_values", 8)
                summary = await analyzer.analyze_tensor(model_id, tensor_name, max_svd)
                raw_output = summary.model_dump()

            elif req.tool_name == "trace_activations":
                phase = "activation_tracing"
                tracer = get_residual_stream_tracer()
                model_id = req.tool_arguments.get("model_id", session.model_id)
                prompt = req.tool_arguments["prompt"]
                layers = req.tool_arguments["target_layers"]
                trace_res = await tracer.trace_residual_stream(model_id, prompt, layers)
                raw_output = trace_res.model_dump()

            elif req.tool_name == "causal_intervene":
                phase = "causal_intervention"
                engine = get_causal_intervention_engine()
                spec = CausalInterventionSpec(**req.tool_arguments)
                report = await engine.patch_and_evaluate(spec)
                raw_output = report.model_dump()

            elif req.tool_name == "apply_patch":
                phase = "weight_transformation"
                engine = get_weight_transform_engine()
                manifest = PatchManifest(**req.tool_arguments)
                result = await engine.apply_patch(manifest)
                raw_output = result.model_dump()

            elif req.tool_name == "rollback_patch":
                phase = "rollback"
                rollback_mgr = get_rollback_manager()
                model_id = req.tool_arguments.get("model_id", session.model_id)
                patch_id = req.tool_arguments["patch_id"]
                report = await rollback_mgr.rollback_to_baseline(model_id, patch_id)
                raw_output = report.model_dump()

            elif req.tool_name == "run_benchmark":
                phase = "benchmarking"
                runner = get_benchmark_runner()
                bench_req = BenchmarkRunRequest(**req.tool_arguments)
                eval_res = await runner.evaluate_candidate(bench_req)
                raw_output = eval_res.model_dump()

            else:
                raise Invalid(f"Unsupported tool '{req.tool_name}'")

            # Anti-contamination sanitization: never expose held-out labels to agent
            safe_output = self.leakage_guard.sanitize_agent_payload(raw_output)

            # Bounded token deduction for the generated tool output
            output_tokens = self.budget_mgr.estimate_tokens_for_payload(safe_output)
            budget_info = self.budget_mgr.check_and_deduct_budget(
                session=session,
                estimated_tokens=output_tokens,
                increment_call=False,
            )

            # Persist DAG lineage node and synchronize updated budget state to SQLite
            total_step_tokens = raw_args_tokens + output_tokens
            await self.tracker.append_step(
                session_id=session.session_id,
                step_id=call_id,
                phase=phase,
                action=f"{req.tool_name}",
                metrics=safe_output.get("metrics", {}) if isinstance(safe_output.get("metrics"), dict) else {},
                tool_arguments=req.tool_arguments,
                output_summary=safe_output,
                tokens_used=total_step_tokens,
                tool_calls_used=session.tool_calls_used,
                tokens_consumed=session.tokens_consumed,
            )

            return ToolCallResponse(
                call_id=call_id,
                tool_name=req.tool_name,
                output=safe_output,
                budget_spent=BudgetSpentInfo(
                    tool_calls_remaining=budget_info["tool_calls_remaining"],
                    tokens_consumed=budget_info["tokens_consumed"],
                ),
            )

        except BudgetExceededError:
            raise
        except Exception as exc:
            # Record failure in lineage for transparency and persist budget consumption
            await self.tracker.append_step(
                session_id=session.session_id,
                step_id=call_id,
                phase="failed_execution",
                action=f"{req.tool_name}:error",
                metrics={"error": str(exc)},
                tool_arguments=req.tool_arguments,
                output_summary={"error": str(exc)},
                tokens_used=raw_args_tokens,
                tool_calls_used=session.tool_calls_used,
                tokens_consumed=session.tokens_consumed,
            )
            if isinstance(exc, ValidationError):
                raise Invalid("Invalid tool arguments.") from exc
            raise


@singleton
def get_agent_protocol() -> AgentProtocolOrchestrator:
    return AgentProtocolOrchestrator()
