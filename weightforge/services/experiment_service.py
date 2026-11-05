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
)
from weightforge.activations.real_interventions import intervene as run_real_intervene
from weightforge.activations.real_interventions import sweep_interventions as run_real_sweep
from weightforge.activations.real_tracer import RealTraceRequest, RealTraceResult, trace_real_model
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
from weightforge.runtime.structure import ModuleTraceRequest, ModuleTraceResult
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
        if ctx.enforce_budget:
            ctx.budget_info = self.budget_mgr.check_and_deduct_budget(
                session=ctx.session,
                estimated_tokens=raw_args_tokens,
                increment_call=True,
            )
        try:
            response_model = await operation()
            safe_output = self.leakage_guard.project_response(response_model)
            output_tokens = self.budget_mgr.estimate_tokens_for_payload(safe_output)
            if ctx.enforce_budget:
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
            await self.tracker.append_step(
                session_id=ctx.session.session_id,
                step_id=ctx.step_id,
                phase=phase,
                action=action,
                metrics=metrics,
                tool_arguments=tool_arguments,
                output_summary=safe_output,
                tokens_used=total_tokens,
                tool_calls_used=ctx.session.tool_calls_used if ctx.enforce_budget else None,
                tokens_consumed=ctx.session.tokens_consumed if ctx.enforce_budget else None,
            )
            return response_model, ctx
        except BudgetExceededError:
            raise
        except Exception as exc:
            await self.tracker.append_step(
                session_id=ctx.session.session_id,
                step_id=ctx.step_id,
                phase="failed_execution",
                action=f"{action}:error",
                metrics={"error": type(exc).__name__},
                tool_arguments=tool_arguments,
                output_summary={"error": str(exc)},
                tokens_used=raw_args_tokens,
                tool_calls_used=ctx.session.tool_calls_used if ctx.enforce_budget else None,
                tokens_consumed=ctx.session.tokens_consumed if ctx.enforce_budget else None,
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

    async def trace_module(
        self,
        model_id: str,
        request: ModuleTraceRequest,
        *,
        session_id: str | None = None,
    ) -> tuple[ModuleTraceResult, ExperimentContext]:
        async def _op():
            return await run_in_threadpool(run_module_trace, model_id, request)

        return await self._execute(
            phase="activation_tracing",
            action="trace_module",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments={"model_id": model_id, **request.model_dump(mode="json")},
            operation=_op,
        )

    async def trace_tokens(
        self,
        model_id: str,
        request: RealTraceRequest,
        *,
        session_id: str | None = None,
    ) -> tuple[RealTraceResult, ExperimentContext]:
        async def _op():
            return await run_in_threadpool(trace_real_model, model_id, request)

        return await self._execute(
            phase="activation_tracing",
            action="trace_tokens",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments={"model_id": model_id, **request.model_dump(mode="json")},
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
    ) -> tuple[InterventionResult, ExperimentContext]:
        async def _op():
            return await run_in_threadpool(run_real_intervene, model_id, request)

        return await self._execute(
            phase="causal_intervention",
            action="intervene",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments={"model_id": model_id, **request.model_dump(mode="json")},
            operation=_op,
        )

    async def sweep_interventions(
        self,
        model_id: str,
        request: SweepRequest,
        *,
        session_id: str | None = None,
    ) -> tuple[SweepResult, ExperimentContext]:
        async def _op():
            return await run_in_threadpool(run_real_sweep, model_id, request)

        return await self._execute(
            phase="causal_intervention",
            action="sweep_interventions",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments={"model_id": model_id, **request.model_dump(mode="json")},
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
    ) -> tuple[VerificationReport, ExperimentContext]:
        async def _op():
            return await run_in_threadpool(get_rollback_manager().revert, model_id, patch_id)

        return await self._execute(
            phase="rollback",
            action="revert_patch",
            model_id=model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments={"model_id": model_id, "patch_id": patch_id},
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
    ) -> tuple[EvaluationResult, ExperimentContext]:
        async def _op():
            return await run_in_threadpool(get_evaluation_engine().run, request)

        return await self._execute(
            phase="evaluation",
            action="evaluate",
            model_id=request.model_id,
            session_id=session_id,
            enforce_budget=False,
            tool_arguments=request.model_dump(mode="json"),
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
