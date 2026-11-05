import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from weightforge.activations.causal_patcher import (
    CausalInterventionSpec,
)
from weightforge.activations.intervention_schemas import (
    InterventionRequest,
    SweepRequest,
    VectorRequest,
)
from weightforge.activations.real_tracer import RealTraceRequest
from weightforge.benchmarks.benchmark_runner import (
    BenchmarkRunRequest,
)
from weightforge.benchmarks.leakage_guard import get_leakage_guard
from weightforge.core.errors import Invalid, NotFound
from weightforge.core.singletons import singleton
from weightforge.evaluation.schemas import EvaluationRequest
from weightforge.orchestrator.budget_manager import get_budget_manager
from weightforge.orchestrator.lineage_tracker import get_lineage_tracker
from weightforge.orchestrator.tool_schemas import (
    CreateVectorToolInput,
    GetEvaluationToolInput,
    GetTraceToolInput,
    GetVectorToolInput,
    InspectModelToolInput,
    InspectTensorToolInput,
    InterveneToolInput,
    ListModelsToolInput,
    LoadModelToolInput,
    ModelIdToolInput,
    ModuleTraceToolInput,
    RealTraceToolInput,
    RollbackPatchToolInput,
    SweepInterventionsToolInput,
    TraceActivationsToolInput,
    summarize_tool_output,
)
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.structure import ModuleTraceRequest
from weightforge.transforms.manifest_validator import PatchManifest

ToolNameLiteral = Literal[
    "load_model",
    "list_models",
    "get_model_info",
    "unload_model",
    "get_model_structure",
    "inspect_model",
    "inspect_tensor",
    "trace_module",
    "trace_tokens",
    "get_trace",
    "intervene",
    "sweep_interventions",
    "create_vector",
    "get_vector",
    "evaluate",
    "get_evaluation",
    "trace_activations",
    "causal_intervene",
    "apply_patch",
    "revert_patch",
    "rollback_patch",
    "run_benchmark",
]


class CreateSessionRequest(BaseModel):
    hypothesis: str = Field(..., description="Scientific hypothesis guiding the research session")
    model_id: str = Field(..., description="Target model identifier")
    max_tool_calls: int = Field(20, ge=1, le=100, description="Maximum allowed structured tool invocations")
    max_token_budget: int = Field(
        16000, ge=500, le=128000, description="Estimated transcript budget (serialized characters / 4), not LLM usage"
    )
    max_forward_passes: int = Field(
        512, ge=1, le=10000, description="Maximum model forward passes allowed in this session"
    )
    max_sequences: int = Field(
        1024, ge=1, le=20000, description="Maximum input sequences allowed across forward passes"
    )
    max_input_tokens: int = Field(
        32768, ge=1, le=1000000, description="Maximum input tokens processed across forward passes"
    )


class CreateSessionResponse(BaseModel):
    session_id: str
    status: str
    remaining_calls: int
    created_at: str


class BudgetSpentInfo(BaseModel):
    tool_calls_remaining: int
    tokens_consumed: int = Field(..., description="Estimated serialized characters / 4; no LLM token usage is measured")
    forward_passes_used: int = 0
    forward_passes_remaining: int = 512
    sequences_processed: int = 0
    sequences_remaining: int = 1024
    input_tokens_processed: int = 0
    input_tokens_remaining: int = 32768


class ToolCallRequest(BaseModel):
    session_id: str
    tool_name: ToolNameLiteral
    tool_arguments: dict[str, Any]


class ToolCallResponse(BaseModel):
    call_id: str
    tool_name: str
    output: dict[str, Any]
    summary: dict[str, Any] = Field(default_factory=dict)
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
            "revert_patch": ("patch_id",),
            "load_model": ("model_handle",),
            "trace_module": ("prompt", "hook_point"),
            "trace_tokens": ("prompts", "hook_points"),
            "get_trace": ("trace_id",),
            "intervene": ("operation", "prompt", "hook_point"),
            "sweep_interventions": ("operation", "prompt", "hook_points"),
            "create_vector": ("hook_point",),
            "get_vector": ("vector_id",),
            "evaluate": ("protocol",),
            "get_evaluation": ("evaluation_id",),
        }.get(req.tool_name, ())

        hook_filter: str | None = None

        async def _dispatch():
            nonlocal hook_filter
            if any(key not in req.tool_arguments for key in required_keys):
                raise Invalid(f"Tool '{req.tool_name}' requires arguments: {', '.join(required_keys)}")

            args_with_model = dict(req.tool_arguments)
            if "model_id" not in args_with_model and req.tool_name not in {
                "load_model",
                "list_models",
                "get_evaluation",
            }:
                args_with_model["model_id"] = session.model_id

            if req.tool_name == "load_model":
                parsed = LoadModelToolInput.model_validate(req.tool_arguments)
                return await svc.load_model(
                    parsed.to_service_request(),
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "list_models":
                ListModelsToolInput.model_validate(req.tool_arguments)
                models = get_model_runtime().list()

                class _ModelsListWrapper(BaseModel):
                    models: list[Any]

                return await svc._execute(
                    phase="runtime",
                    action="list_models",
                    model_id=session.model_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                    operation=lambda: _async_val(
                        _ModelsListWrapper(models=[summarize_tool_output("get_model_info", m) for m in models])
                    ),
                )

            if req.tool_name == "get_model_info":
                parsed = ModelIdToolInput.model_validate(args_with_model)
                return await svc.get_model_info(
                    parsed.model_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "unload_model":
                parsed = ModelIdToolInput.model_validate(args_with_model)
                return await svc.unload_model(
                    parsed.model_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "get_model_structure":
                parsed = ModelIdToolInput.model_validate(args_with_model)
                return await svc.get_model_structure(
                    parsed.model_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "inspect_model":
                raw_args = dict(req.tool_arguments)
                if "checkpoint_path" in raw_args and "model_handle" not in raw_args:
                    raw_args["model_handle"] = raw_args.pop("checkpoint_path")
                parsed = InspectModelToolInput.model_validate(raw_args)
                model_id = parsed.model_id or session.model_id
                return await svc.inspect_model(
                    parsed.model_handle,
                    model_id=model_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "inspect_tensor":
                parsed = InspectTensorToolInput.model_validate(args_with_model)
                return await svc.inspect_tensor(
                    parsed.model_id,
                    parsed.tensor_name,
                    parsed.max_singular_values,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "trace_module":
                parsed = ModuleTraceToolInput.model_validate(args_with_model)
                mod_req = ModuleTraceRequest(prompt=parsed.prompt, hook_point=parsed.hook_point)
                return await svc.trace_module(
                    parsed.model_id,
                    mod_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "trace_tokens":
                parsed = RealTraceToolInput.model_validate(args_with_model)
                rt_req = RealTraceRequest(
                    prompts=parsed.prompts,
                    hook_points=parsed.hook_points,
                    include_logit_lens=parsed.include_logit_lens,
                    cache_activations=parsed.cache_activations,
                    top_k=parsed.top_k,
                )
                return await svc.trace_tokens(
                    parsed.model_id,
                    rt_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "get_trace":
                parsed = GetTraceToolInput.model_validate(args_with_model)
                hook_filter = parsed.hook_point
                return await svc.get_trace(
                    parsed.model_id,
                    parsed.trace_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "intervene":
                parsed = InterveneToolInput.model_validate(args_with_model)
                body = parsed.model_dump(exclude={"model_id"})
                int_req = InterventionRequest.model_validate(body)
                return await svc.intervene(
                    parsed.model_id,
                    int_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "sweep_interventions":
                parsed = SweepInterventionsToolInput.model_validate(args_with_model)
                body = parsed.model_dump(exclude={"model_id"})
                sw_req = SweepRequest.model_validate(body)
                return await svc.sweep_interventions(
                    parsed.model_id,
                    sw_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "create_vector":
                parsed = CreateVectorToolInput.model_validate(args_with_model)
                body = parsed.model_dump(exclude={"model_id"})
                vec_req = VectorRequest.model_validate(body)
                return await svc.create_vector(
                    parsed.model_id,
                    vec_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "get_vector":
                parsed = GetVectorToolInput.model_validate(args_with_model)
                return await svc.get_vector(
                    parsed.model_id,
                    parsed.vector_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "evaluate":
                eval_req = EvaluationRequest.model_validate(args_with_model)
                return await svc.evaluate(
                    eval_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "get_evaluation":
                parsed = GetEvaluationToolInput.model_validate(req.tool_arguments)
                return await svc.get_evaluation(
                    parsed.evaluation_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "trace_activations":
                parsed = TraceActivationsToolInput.model_validate(args_with_model)
                return await svc.trace_activations(
                    parsed.model_id,
                    parsed.prompt,
                    parsed.target_layers,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "causal_intervene":
                spec = CausalInterventionSpec(**args_with_model)
                return await svc.causal_intervene(
                    spec,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "apply_patch":
                manifest = PatchManifest(**args_with_model)
                return await svc.apply_patch(
                    manifest,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "revert_patch":
                parsed = RollbackPatchToolInput.model_validate(args_with_model)
                return await svc.revert_patch(
                    parsed.model_id,
                    parsed.patch_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "rollback_patch":
                parsed = RollbackPatchToolInput.model_validate(args_with_model)
                return await svc.rollback_patch(
                    parsed.model_id,
                    parsed.patch_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=req.tool_arguments,
                )

            if req.tool_name == "run_benchmark":
                bench_req = BenchmarkRunRequest(**args_with_model)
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
            summary = summarize_tool_output(req.tool_name, response_model, hook_point_filter=hook_filter)
            budget_info = ctx.budget_info or {
                "tool_calls_remaining": 0,
                "tokens_consumed": 0,
                "forward_passes_used": 0,
                "forward_passes_remaining": 512,
                "sequences_processed": 0,
                "sequences_remaining": 1024,
                "input_tokens_processed": 0,
                "input_tokens_remaining": 32768,
            }
            return ToolCallResponse(
                call_id=ctx.step_id,
                tool_name=req.tool_name,
                output=safe_output,
                summary=summary,
                budget_spent=BudgetSpentInfo(**budget_info),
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


async def _async_val(val: Any) -> Any:
    return val


@singleton
def get_agent_protocol() -> AgentProtocolOrchestrator:
    return AgentProtocolOrchestrator()
