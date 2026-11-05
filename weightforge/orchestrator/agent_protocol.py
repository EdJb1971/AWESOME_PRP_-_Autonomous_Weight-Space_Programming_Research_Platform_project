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
from weightforge.evaluation.contamination import FinalEvaluationRequest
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
    RegisterCatalogToolInput,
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
    "final_evaluation",
    "register_catalog",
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
    max_wall_clock_seconds: float = Field(
        600.0, gt=0.0, le=86400.0, description="Maximum wall-clock execution time in seconds"
    )
    max_gpu_seconds: float = Field(600.0, gt=0.0, le=86400.0, description="Maximum GPU execution time in seconds")
    max_evaluation_calls: int = Field(
        16, ge=1, le=1000, description="Maximum evaluation feedback calls allowed in this session"
    )
    max_candidate_attempts: int = Field(
        16, ge=1, le=1000, description="Maximum committed candidate weight edits allowed in this session"
    )
    evidence_policy: Literal["weights_only", "attention_only", "activation_access", "output_access"] = Field(
        "output_access", description="Permitted model evidence access policy enforced at tool dispatch"
    )
    search_mode: Literal["one_shot", "iterative_search"] = Field(
        "iterative_search", description="One-shot vs iterative candidate search mode"
    )
    require_approval_for: list[Literal["apply_patch", "final_evaluation", "register_catalog"]] = Field(
        default_factory=list, description="Mutating operations that require state-bound human approval"
    )
    publication_permission: Literal["none", "local_export_only", "external_publication"] = Field(
        "local_export_only", description="Permitted artifact export/publication scope"
    )


class CreateSessionResponse(BaseModel):
    session_id: str
    status: str
    remaining_calls: int
    evidence_policy: str = "output_access"
    search_mode: str = "iterative_search"
    require_approval_for: list[str] = Field(default_factory=list)
    publication_permission: str = "local_export_only"
    created_at: str


class UpdateSessionStatusRequest(BaseModel):
    status: Literal["active", "paused", "completed", "aborted"]


class SessionStatusResponse(BaseModel):
    session_id: str
    model_id: str
    status: str
    evidence_policy: str
    search_mode: str
    require_approval_for: list[str]
    publication_permission: str
    budget_spent: "BudgetSpentInfo"


class ApprovalItemResponse(BaseModel):
    approval_id: str
    session_id: str
    model_id: str
    operation: str
    scope: str
    state_id_before: str | None = None
    content_digest_before: str | None = None
    action_digest: str
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    status: str
    reason: str | None = None
    created_at: str
    decided_at: str | None = None
    consumed_at: str | None = None


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approved", "denied"]
    reason: str | None = Field(None, max_length=512)


class BudgetSpentInfo(BaseModel):
    tool_calls_remaining: int
    tokens_consumed: int = Field(..., description="Estimated serialized characters / 4; no LLM token usage is measured")
    forward_passes_used: int = 0
    forward_passes_remaining: int = 512
    sequences_processed: int = 0
    sequences_remaining: int = 1024
    input_tokens_processed: int = 0
    input_tokens_remaining: int = 32768
    evaluation_calls_used: int = 0
    evaluation_calls_remaining: int = 16
    candidate_attempts_used: int = 0
    candidate_attempts_remaining: int = 16
    wall_clock_seconds_used: float = 0.0
    wall_clock_seconds_remaining: float = 600.0
    gpu_seconds_used: float = 0.0
    gpu_seconds_remaining: float = 600.0
    evidence_policy: str = "output_access"
    search_mode: str = "iterative_search"


class ToolCallRequest(BaseModel):
    session_id: str
    tool_name: ToolNameLiteral
    tool_arguments: dict[str, Any]
    approval_id: str | None = Field(
        None, description="Optional human approval token bound to the candidate state, operation, and scope"
    )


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

        self.budget_mgr.validate_session_active(session)

        raw_args = dict(req.tool_arguments)
        embedded_approval_id = raw_args.pop("approval_id", None)
        resolved_approval_id = req.approval_id or (str(embedded_approval_id) if embedded_approval_id else None)

        explicit_target_model = raw_args.get("model_id")
        if explicit_target_model is not None:
            self.budget_mgr.validate_session_model_scope(session, req.tool_name, str(explicit_target_model))
        self.budget_mgr.enforce_evidence_policy(session, req.tool_name, raw_args)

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
            "final_evaluation": ("freeze_id",),
        }.get(req.tool_name, ())

        hook_filter: str | None = None

        async def _dispatch():
            nonlocal hook_filter
            if any(key not in raw_args for key in required_keys):
                raise Invalid(f"Tool '{req.tool_name}' requires arguments: {', '.join(required_keys)}")

            args_with_model = dict(raw_args)
            if "model_id" not in args_with_model and req.tool_name not in {
                "load_model",
                "list_models",
                "get_evaluation",
                "register_catalog",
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
                inspect_args = dict(raw_args)
                if "checkpoint_path" in inspect_args and "model_handle" not in inspect_args:
                    inspect_args["model_handle"] = inspect_args.pop("checkpoint_path")
                parsed = InspectModelToolInput.model_validate(inspect_args)
                model_id = parsed.model_id or session.model_id
                return await svc.inspect_model(
                    parsed.model_handle,
                    model_id=model_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=raw_args,
                )

            if req.tool_name == "inspect_tensor":
                parsed = InspectTensorToolInput.model_validate(args_with_model)
                return await svc.inspect_tensor(
                    parsed.model_id,
                    parsed.tensor_name,
                    parsed.max_singular_values,
                    exact_svd=parsed.exact_svd,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=raw_args,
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
                    tool_arguments=raw_args,
                    approval_id=resolved_approval_id,
                )

            if req.tool_name == "revert_patch":
                parsed = RollbackPatchToolInput.model_validate(args_with_model)
                return await svc.revert_patch(
                    parsed.model_id,
                    parsed.patch_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=raw_args,
                )

            if req.tool_name == "rollback_patch":
                parsed = RollbackPatchToolInput.model_validate(args_with_model)
                return await svc.rollback_patch(
                    parsed.model_id,
                    parsed.patch_id,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=raw_args,
                )

            if req.tool_name == "final_evaluation":
                final_req = FinalEvaluationRequest.model_validate(args_with_model)
                return await svc.run_final_evaluation(
                    final_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=raw_args,
                    approval_id=resolved_approval_id,
                )

            if req.tool_name == "register_catalog":
                cat_parsed = RegisterCatalogToolInput.model_validate(raw_args)
                from weightforge.catalog.catalog_models import CatalogRegistrationRequest

                cat_req = CatalogRegistrationRequest(
                    regression_id=cat_parsed.regression_id,
                    session_id=cat_parsed.session_id or req.session_id,
                    patch_id=cat_parsed.patch_id,
                    hypothesis=cat_parsed.hypothesis,
                )
                return await svc.register_catalog(
                    cat_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=raw_args,
                    approval_id=resolved_approval_id,
                )

            if req.tool_name == "run_benchmark":
                bench_req = BenchmarkRunRequest(**args_with_model)
                return await svc.run_benchmark(
                    bench_req,
                    session_id=req.session_id,
                    enforce_budget=True,
                    tool_arguments=raw_args,
                )

            raise Invalid(f"Unsupported tool '{req.tool_name}'")

        try:
            response_model, ctx = await _dispatch()
            safe_output = self.leakage_guard.project_response(response_model)
            summary = summarize_tool_output(req.tool_name, response_model, hook_point_filter=hook_filter)
            budget_info = ctx.budget_info or self.budget_mgr.format_budget_snapshot(session)
            return ToolCallResponse(
                call_id=ctx.step_id,
                tool_name=req.tool_name,
                output=safe_output,
                summary=summary,
                budget_spent=BudgetSpentInfo(**budget_info),
            )
        except ValidationError as exc:
            # Validation failed before service dispatch; record step and deduct arg budget
            raw_args_tokens = self.budget_mgr.estimate_tokens_for_payload(raw_args)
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
                tool_arguments=raw_args,
                output_summary={"error": str(exc)},
                tokens_used=raw_args_tokens,
                tool_calls_used=session.tool_calls_used,
                tokens_consumed=session.tokens_consumed,
            )
            raise Invalid("Invalid tool arguments.") from exc
        except Invalid as exc:
            if any(key not in raw_args for key in required_keys):
                raw_args_tokens = self.budget_mgr.estimate_tokens_for_payload(raw_args)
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
                    tool_arguments=raw_args,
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
