"""Unified experiment service layer: every operation runs in an Experiment context and writes identical lineage."""

import hashlib
import re
import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from weightforge.activations.causal_patcher import (
    CausalEffectReport,
    CausalInterventionSpec,
    get_causal_intervention_engine,
)
from weightforge.activations.intervention_schemas import (
    InterventionRequest,
    InterventionResult,
    SweepRequest,
    SweepResult,
    VectorInfo,
    VectorRequest,
)
from weightforge.activations.intervention_vectors import load_direction
from weightforge.activations.real_interventions import create_vector as run_create_vector
from weightforge.activations.real_interventions import intervene as run_real_intervene
from weightforge.activations.real_interventions import sweep_interventions as run_real_sweep
from weightforge.activations.real_tracer import (
    RealTraceRequest,
    RealTraceResult,
    load_cached_activations,
    trace_real_model,
)
from weightforge.activations.tracer import TraceResult, get_residual_stream_tracer
from weightforge.benchmarks.benchmark_runner import BenchmarkRunRequest, get_benchmark_runner
from weightforge.benchmarks.leakage_guard import get_leakage_guard
from weightforge.core.errors import NotFound
from weightforge.core.singletons import singleton
from weightforge.evaluation.contamination import (
    FinalEvaluationReport,
    FinalEvaluationRequest,
    get_contamination_service,
)
from weightforge.evaluation.control_schemas import ComparisonRequest, ComparisonResult
from weightforge.evaluation.controls import get_comparison_service
from weightforge.evaluation.engine import get_evaluation_engine
from weightforge.evaluation.regression_matrix import get_regression_service
from weightforge.evaluation.regression_schemas import (
    BaselineRegressionRequest,
    CandidateRegressionRequest,
    RegressionReport,
)
from weightforge.evaluation.schemas import EvaluationRequest, EvaluationResult
from weightforge.hardware.schemas import ModelArchitectureManifest, TensorSpectralSummary
from weightforge.inspection.model_loader import get_model_inspector
from weightforge.inspection.tensor_analyzer import get_tensor_analyzer
from weightforge.orchestrator.budget_manager import BudgetExceededError, get_budget_manager
from weightforge.orchestrator.db_models import SessionRecord
from weightforge.orchestrator.lineage_tracker import get_lineage_tracker
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest, ModelInfo, UnloadResult
from weightforge.runtime.structure import (
    ModelStructure,
    ModuleTraceRequest,
    ModuleTraceResult,
    model_structure,
)
from weightforge.runtime.structure import trace_module as run_module_trace
from weightforge.transforms.manifest_validator import PatchApplicationResult, PatchManifest, VerificationReport
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine


def scratch_session_id(model_id: str | None) -> str:
    raw = (model_id or "global").strip() or "global"
    if re.fullmatch(r"[A-Za-z0-9_\-]{1,48}", raw):
        return f"scratch-{raw}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"scratch-{digest}"


@dataclass
class ExperimentContext:
    session: SessionRecord
    enforce_budget: bool = False
    budget_info: dict[str, int] | None = None
    step_id: str = ""


class ExperimentService:
    """Single execution layer for inspect, trace, intervene, apply, revert and evaluate."""

    def __init__(self):
        self.tracker = get_lineage_tracker()
        self.budget_mgr = get_budget_manager()
        self.leakage_guard = get_leakage_guard()

    async def resolve_context(
        self,
        *,
        session_id: str | None,
        model_id: str | None,
        enforce_budget: bool = False,
    ) -> ExperimentContext:
        if session_id:
            session = await self.tracker.get_session(session_id)
            if not session:
                raise NotFound(f"Session '{session_id}' not found")
            return ExperimentContext(session=session, enforce_budget=enforce_budget)
        sid = scratch_session_id(model_id)
        session = await self.tracker.get_session(sid)
        if not session:
            session = await self.tracker.create_session(
                session_id=sid,
                hypothesis=f"Scratch workbench experiment for {model_id or 'global'}",
                model_id=model_id or "global",
                max_tool_calls=1000000,
                max_token_budget=1000000000,
            )
        return ExperimentContext(session=session, enforce_budget=False)

    def _state_snapshot(self, model_id: str | None) -> tuple[str | None, str | None]:
        if not model_id:
            return None, None
        from weightforge.core.errors import DomainError
        from weightforge.hardware.tensor_loader import get_tensor_loader

        handle = get_tensor_loader().runtime_handle(model_id)
        if handle is None:
            return None, None
        try:
            return handle.state_id, handle.verify_state("fast")
        except (DomainError, RuntimeError, ValueError):
            return handle.state_id, handle.expected_digest

    async def _find_parent_for_state(self, session_id: str, target_state_id: str | None) -> str | None:
        if not target_state_id:
            return None
        lineage = await self.tracker.get_experiment_lineage(session_id)
        if not lineage:
            return None
        for step in reversed(lineage.steps):
            if step.phase != "rollback" and step.state_id_after == target_state_id:
                return step.step_id
        return None

    async def _execute(
        self,
        *,
        phase: str,
        action: str,
        model_id: str | None,
        session_id: str | None,
        enforce_budget: bool,
        tool_arguments: dict[str, Any],
        operation,
    ) -> tuple[BaseModel, ExperimentContext]:
        ctx = await self.resolve_context(session_id=session_id, model_id=model_id, enforce_budget=enforce_budget)
        ctx.step_id = f"call-{uuid.uuid4().hex[:8]}"
        raw_args_tokens = self.budget_mgr.estimate_tokens_for_payload(tool_arguments)
        reservation = self.budget_mgr.estimate_worst_case_execution(action, tool_arguments)
        if ctx.enforce_budget:
            self.budget_mgr.check_preflight_reservation(ctx.session, reservation)
            ctx.budget_info = self.budget_mgr.check_and_deduct_budget(
                session=ctx.session,
                estimated_tokens=raw_args_tokens,
                increment_call=True,
            )
        state_before, digest_before = self._state_snapshot(model_id)
        try:
            response_model = await operation()
            actual_counts = self.budget_mgr.extract_actual_execution_counts(response_model)
            safe_output = self.leakage_guard.project_response(response_model)
            output_tokens = self.budget_mgr.estimate_tokens_for_payload(safe_output)
            if ctx.enforce_budget:
                self.budget_mgr.charge_actual_execution(ctx.session, actual_counts)
                ctx.budget_info = self.budget_mgr.check_and_deduct_budget(
                    session=ctx.session,
                    estimated_tokens=output_tokens,
                    increment_call=False,
                )
            total_tokens = raw_args_tokens + output_tokens
            metrics = safe_output.get("metrics", {}) if isinstance(safe_output.get("metrics"), dict) else {}
            for key in ("delta_norm", "relative_norm", "delta_target_logit", "delta_logit_difference", "decision"):
                if key in safe_output and key not in metrics:
                    metrics[key] = safe_output[key]
            state_after, digest_after = self._state_snapshot(model_id)
            if not state_after:
                state_after = (
                    safe_output.get("state_id")
                    or safe_output.get("source_state_id")
                    or safe_output.get("post_state_id")
                )
            if not digest_after:
                digest_after = (
                    safe_output.get("content_digest")
                    or safe_output.get("source_content_digest")
                    or safe_output.get("post_content_digest")
                )
            if not state_before:
                state_before = safe_output.get("evaluated_state_id") or state_after
            if not digest_before:
                digest_before = safe_output.get("evaluated_content_digest") or digest_after

            next_head = "__auto__"
            if phase == "rollback":
                parent_for_restored = await self._find_parent_for_state(ctx.session.session_id, state_after)
                next_head = parent_for_restored  # may be None if reverted to clean baseline

            await self.tracker.append_step(
                session_id=ctx.session.session_id,
                step_id=ctx.step_id,
                phase=phase,
                action=action,
                metrics=metrics,
                tool_arguments=tool_arguments,
                output_summary=safe_output,
                tokens_used=total_tokens,
                tool_calls_delta=1,
                forward_passes_delta=actual_counts.forward_passes,
                sequences_delta=actual_counts.sequences,
                input_tokens_delta=actual_counts.input_tokens,
                next_head_run_id=next_head,
                state_id_before=state_before,
                state_id_after=state_after,
                content_digest_before=digest_before,
                content_digest_after=digest_after,
                status="completed",
            )
            if action == "apply_patch" and safe_output.get("patch_id"):
                await self.tracker.record_patch(
                    patch_id=str(safe_output["patch_id"]),
                    experiment_id=ctx.session.session_id,
                    run_id=ctx.step_id,
                    model_id=model_id or "global",
                    base_fingerprint=safe_output.get("baseline_hash"),
                    target_layer=str(tool_arguments.get("target_layer", "")),
                    operation=str(tool_arguments.get("operation", "")),
                    category=str(safe_output.get("category", "")),
                    delta_l2=float(safe_output.get("delta_norm", 0.0)),
                    state_id_after=state_after,
                    content_digest_after=digest_after,
                    manifest_json=tool_arguments,
                )
            elif phase in {"evaluation", "controlled_evaluation", "regression_suite", "final_evaluation"}:
                eval_id = (
                    safe_output.get("evaluation_id")
                    or safe_output.get("comparison_id")
                    or safe_output.get("regression_id")
                    or safe_output.get("final_evaluation_id")
                )
                if eval_id:
                    await self.tracker.record_evaluation(
                        evaluation_id=str(eval_id),
                        experiment_id=ctx.session.session_id,
                        run_id=ctx.step_id,
                        kind=phase,
                        model_id=model_id or "global",
                        state_id=state_after,
                        content_digest=digest_after,
                        protocol_digest=safe_output.get("protocol_digest") or safe_output.get("policy_digest"),
                        status=str(safe_output.get("status", "completed")),
                        decision=str(safe_output.get("decision", "descriptive")),
                        summary_json={"decision": safe_output.get("decision"), "status": safe_output.get("status")},
                    )
            return response_model, ctx
        except BudgetExceededError:
            raise
        except Exception as exc:
            state_after, digest_after = self._state_snapshot(model_id)
            await self.tracker.append_step(
                session_id=ctx.session.session_id,
                step_id=ctx.step_id,
                phase="failed_execution",
                action=f"{action}:error",
                metrics={"error": type(exc).__name__},
                tool_arguments=tool_arguments,
                output_summary={"error": str(exc)},
                tokens_used=raw_args_tokens,
                tool_calls_delta=1,
                next_head_run_id=ctx.session.head_run_id,
                state_id_before=state_before,
                state_id_after=state_after,
                content_digest_before=digest_before,
                content_digest_after=digest_after,
                status="failed",
            )
            raise

    async def inspect_model(
        self,
        checkpoint_path: str,
        *,
        model_id: str | None = None,
        allow_pickle: bool = False,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[ModelArchitectureManifest, ExperimentContext]:
        args = (
            tool_arguments
            if tool_arguments is not None
            else {"checkpoint_path": checkpoint_path, "model_id": model_id, "allow_pickle": allow_pickle}
        )

        async def _op():
            return await get_model_inspector().inspect_architecture(
                checkpoint_path=checkpoint_path, model_id=model_id, allow_pickle=allow_pickle
            )

        return await self._execute(
            phase="inspection",
            action="inspect_model",
            model_id=model_id or checkpoint_path,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def inspect_tensor(
        self,
        model_id: str,
        tensor_name: str,
        max_singular_values: int = 8,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[TensorSpectralSummary, ExperimentContext]:
        args = (
            tool_arguments
            if tool_arguments is not None
            else {"model_id": model_id, "tensor_name": tensor_name, "max_singular_values": max_singular_values}
        )

        async def _op():
            return await get_tensor_analyzer().analyze_tensor(model_id, tensor_name, max_singular_values)

        return await self._execute(
            phase="spectral_inspection",
            action="inspect_tensor",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def trace_activations(
        self,
        model_id: str,
        prompt: str,
        target_layers: list[str],
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[TraceResult, ExperimentContext]:
        args = (
            tool_arguments
            if tool_arguments is not None
            else {"model_id": model_id, "prompt": prompt, "target_layers": target_layers}
        )

        async def _op():
            return await get_residual_stream_tracer().trace_residual_stream(model_id, prompt, target_layers)

        return await self._execute(
            phase="activation_tracing",
            action="trace_activations",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def load_model(
        self,
        request: LoadModelRequest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[ModelInfo, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else request.model_dump(mode="json", exclude_none=True)

        async def _op():
            handle = await run_in_threadpool(get_model_runtime().load, request)
            return handle.info()

        return await self._execute(
            phase="runtime",
            action="load_model",
            model_id=request.checkpoint_path or request.hf_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def get_model_info(
        self,
        model_id: str,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[ModelInfo, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else {"model_id": model_id}

        async def _op():
            return await run_in_threadpool(lambda: get_model_runtime().get(model_id).info())

        return await self._execute(
            phase="runtime",
            action="get_model_info",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def unload_model(
        self,
        model_id: str,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[UnloadResult, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else {"model_id": model_id}

        async def _op():
            await run_in_threadpool(get_model_runtime().unload, model_id)
            return UnloadResult(model_id=model_id)

        return await self._execute(
            phase="runtime",
            action="unload_model",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def get_model_structure(
        self,
        model_id: str,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[ModelStructure, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else {"model_id": model_id}

        async def _op():
            return await run_in_threadpool(model_structure, model_id)

        return await self._execute(
            phase="inspection",
            action="get_model_structure",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def trace_module(
        self,
        model_id: str,
        request: ModuleTraceRequest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[ModuleTraceResult, ExperimentContext]:
        args = (
            tool_arguments if tool_arguments is not None else {"model_id": model_id, **request.model_dump(mode="json")}
        )

        async def _op():
            return await run_in_threadpool(run_module_trace, model_id, request)

        return await self._execute(
            phase="activation_tracing",
            action="trace_module",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def trace_tokens(
        self,
        model_id: str,
        request: RealTraceRequest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[RealTraceResult, ExperimentContext]:
        args = (
            tool_arguments if tool_arguments is not None else {"model_id": model_id, **request.model_dump(mode="json")}
        )

        async def _op():
            return await run_in_threadpool(trace_real_model, model_id, request)

        return await self._execute(
            phase="activation_tracing",
            action="trace_tokens",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def get_trace(
        self,
        model_id: str,
        trace_id: str,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[RealTraceResult, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else {"model_id": model_id, "trace_id": trace_id}

        async def _op():
            res, _ = await run_in_threadpool(load_cached_activations, model_id, trace_id)
            return res

        return await self._execute(
            phase="activation_tracing",
            action="get_trace",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def causal_intervene(
        self,
        spec: CausalInterventionSpec,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[CausalEffectReport, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else spec.model_dump(mode="json")

        async def _op():
            return await get_causal_intervention_engine().patch_and_evaluate(spec)

        return await self._execute(
            phase="causal_intervention",
            action="causal_intervene",
            model_id=spec.model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def intervene(
        self,
        model_id: str,
        request: InterventionRequest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[InterventionResult, ExperimentContext]:
        args = (
            tool_arguments if tool_arguments is not None else {"model_id": model_id, **request.model_dump(mode="json")}
        )

        async def _op():
            return await run_in_threadpool(run_real_intervene, model_id, request)

        return await self._execute(
            phase="causal_intervention",
            action="intervene",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def sweep_interventions(
        self,
        model_id: str,
        request: SweepRequest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[SweepResult, ExperimentContext]:
        args = (
            tool_arguments if tool_arguments is not None else {"model_id": model_id, **request.model_dump(mode="json")}
        )

        async def _op():
            return await run_in_threadpool(run_real_sweep, model_id, request)

        return await self._execute(
            phase="causal_intervention",
            action="sweep_interventions",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def create_vector(
        self,
        model_id: str,
        request: VectorRequest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[VectorInfo, ExperimentContext]:
        args = (
            tool_arguments if tool_arguments is not None else {"model_id": model_id, **request.model_dump(mode="json")}
        )

        async def _op():
            return await run_in_threadpool(run_create_vector, model_id, request)

        return await self._execute(
            phase="causal_intervention",
            action="create_vector",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def get_vector(
        self,
        model_id: str,
        vector_id: str,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[VectorInfo, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else {"model_id": model_id, "vector_id": vector_id}

        def _read_sync() -> VectorInfo:
            handle = get_model_runtime().get(model_id)
            with handle.lock:
                handle.verify_state()
                return load_direction(handle, vector_id)[0]

        async def _op():
            return await run_in_threadpool(_read_sync)

        return await self._execute(
            phase="causal_intervention",
            action="get_vector",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def apply_patch(
        self,
        manifest: PatchManifest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[PatchApplicationResult, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else manifest.model_dump(mode="json", exclude_none=True)

        async def _op():
            return await get_weight_transform_engine().apply_patch(manifest)

        if manifest.dry_run:
            result = await _op()
            ctx = await self.resolve_context(session_id=session_id, model_id=manifest.model_id, enforce_budget=False)
            return result, ctx

        return await self._execute(
            phase="weight_transformation",
            action="apply_patch",
            model_id=manifest.model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def rollback_patch(
        self,
        model_id: str,
        patch_id: str,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[VerificationReport, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else {"model_id": model_id, "patch_id": patch_id}

        async def _op():
            return await get_rollback_manager().rollback_to_baseline(model_id, patch_id)

        return await self._execute(
            phase="rollback",
            action="rollback_patch",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def revert_patch(
        self,
        model_id: str,
        patch_id: str,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[VerificationReport, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else {"model_id": model_id, "patch_id": patch_id}

        async def _op():
            return await run_in_threadpool(get_rollback_manager().revert, model_id, patch_id)

        return await self._execute(
            phase="rollback",
            action="revert_patch",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def run_benchmark(
        self,
        req: BenchmarkRunRequest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[BaseModel, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else req.model_dump(mode="json")

        async def _op():
            return await get_benchmark_runner().evaluate_candidate(req)

        return await self._execute(
            phase="benchmarking",
            action="run_benchmark",
            model_id=req.model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def evaluate(
        self,
        request: EvaluationRequest,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[EvaluationResult, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else request.model_dump(mode="json")

        async def _op():
            return await run_in_threadpool(get_evaluation_engine().run, request)

        return await self._execute(
            phase="evaluation",
            action="evaluate",
            model_id=request.model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def get_evaluation(
        self,
        evaluation_id: str,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[EvaluationResult, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else {"evaluation_id": evaluation_id}

        async def _op():
            return await run_in_threadpool(get_evaluation_engine().read, evaluation_id)

        return await self._execute(
            phase="evaluation",
            action="get_evaluation",
            model_id=None,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )

    async def compare(
        self,
        request: ComparisonRequest,
        *,
        session_id: str | None = None,
    ) -> tuple[ComparisonResult, ExperimentContext]:
        async def _op():
            return await run_in_threadpool(get_comparison_service().run, request)

        return await self._execute(
            phase="controlled_evaluation",
            action="compare_candidate",
            model_id=request.model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments=request.model_dump(mode="json"),
            operation=_op,
        )

    async def run_regression(
        self,
        request: CandidateRegressionRequest | BaselineRegressionRequest,
        *,
        session_id: str | None = None,
    ) -> tuple[RegressionReport, ExperimentContext]:
        model_id = (
            request.comparison.model_id
            if isinstance(request, CandidateRegressionRequest)
            else request.measurement.model_id
        )

        async def _op():
            return await run_in_threadpool(get_regression_service().run, request)

        return await self._execute(
            phase="regression_suite",
            action="run_regression",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments=request.model_dump(mode="json"),
            operation=_op,
        )

    async def run_final_evaluation(
        self,
        request: FinalEvaluationRequest,
        *,
        session_id: str | None = None,
    ) -> tuple[FinalEvaluationReport, ExperimentContext]:
        async def _op():
            return await run_in_threadpool(get_contamination_service().run_final, request)

        return await self._execute(
            phase="final_evaluation",
            action="run_final_evaluation",
            model_id=request.model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments=request.model_dump(mode="json"),
            operation=_op,
        )


@singleton
def get_experiment_service() -> ExperimentService:
    return ExperimentService()
