"""Unified experiment service layer: every operation runs in an Experiment context and writes identical lineage."""

import hashlib
import re
import time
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
from weightforge.orchestrator.budget_manager import (
    BudgetExceededError,
    compute_action_digest,
    get_budget_manager,
    sanitize_tool_arguments_for_lineage,
)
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
    budget_info: dict[str, Any] | None = None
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

    def _is_gpu_model(self, model_id: str | None) -> bool:
        if not model_id:
            return False
        from weightforge.hardware.tensor_loader import get_tensor_loader

        handle = get_tensor_loader().runtime_handle(model_id)
        if handle is None:
            return False
        try:
            param = next(handle.module.parameters())
            return str(param.device) != "cpu"
        except StopIteration:
            return False

    async def _check_and_enforce_approval(
        self,
        *,
        session: SessionRecord,
        action: str,
        model_id: str | None,
        state_before: str | None,
        digest_before: str | None,
        tool_arguments: dict[str, Any],
        approval_id: str | None = None,
    ) -> None:
        required_ops = set(session.require_approval_for or [])
        op_aliases = {action}
        if action == "run_final_evaluation":
            op_aliases.add("final_evaluation")
        elif action == "final_evaluation":
            op_aliases.add("run_final_evaluation")

        pub_scope = str(tool_arguments.get("publication_scope", "local_mutation"))
        if action in {"register_catalog", "export_wfpatch"}:
            perm = session.publication_permission or "local_export_only"
            if perm == "none":
                raise BudgetExceededError(
                    f"Session '{session.session_id}' publication_permission is 'none'; catalog/export operations are forbidden."
                )
            if pub_scope == "external_publication" and perm != "external_publication":
                raise BudgetExceededError(
                    f"Session '{session.session_id}' permits only '{perm}', not 'external_publication'."
                )

        if not (op_aliases & required_ops):
            return

        if action == "apply_patch" and tool_arguments.get("dry_run", False):
            return

        canonical_op = "final_evaluation" if action in {"final_evaluation", "run_final_evaluation"} else action
        target_model = model_id or session.model_id or "global"
        action_digest = compute_action_digest(
            session_id=session.session_id,
            model_id=target_model,
            operation=canonical_op,
            scope=pub_scope,
            state_id_before=state_before,
            content_digest_before=digest_before,
            tool_arguments=tool_arguments,
        )
        if not approval_id:
            pending = await self.tracker.create_approval(
                session_id=session.session_id,
                model_id=target_model,
                operation=canonical_op,
                scope=pub_scope,
                state_id_before=state_before,
                content_digest_before=digest_before,
                action_digest=action_digest,
                tool_arguments=tool_arguments,
            )
            await self.tracker.append_step(
                session_id=session.session_id,
                step_id=f"appr-req-{uuid.uuid4().hex[:8]}",
                phase="approval_gate",
                action=f"{canonical_op}:approval_required",
                metrics={"approval_id": pending.approval_id, "action_digest": action_digest},
                tool_arguments=tool_arguments,
                output_summary={
                    "status": "approval_required",
                    "approval_id": pending.approval_id,
                    "operation": canonical_op,
                    "scope": pub_scope,
                    "state_id_before": state_before,
                    "content_digest_before": digest_before,
                    "action_digest": action_digest,
                },
                tokens_used=0,
                tool_calls_delta=0,
                next_head_run_id=session.head_run_id,
                state_id_before=state_before,
                state_id_after=state_before,
                content_digest_before=digest_before,
                content_digest_after=digest_before,
                status="approval_required",
            )
            raise BudgetExceededError(
                f"Operation '{canonical_op}' requires human approval (approval_id='{pending.approval_id}', "
                f"state_id='{state_before}', action_digest='{action_digest[:16]}')."
            )

        await self.tracker.verify_and_consume_approval(
            approval_id=approval_id,
            session_id=session.session_id,
            model_id=target_model,
            operation=canonical_op,
            scope=pub_scope,
            state_id_before=state_before,
            content_digest_before=digest_before,
            action_digest=action_digest,
        )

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
        approval_id: str | None = None,
    ) -> tuple[BaseModel, ExperimentContext]:
        ctx = await self.resolve_context(session_id=session_id, model_id=model_id, enforce_budget=enforce_budget)
        ctx.step_id = f"call-{uuid.uuid4().hex[:8]}"
        state_before, digest_before = self._state_snapshot(model_id or ctx.session.model_id)
        raw_args_tokens = self.budget_mgr.estimate_tokens_for_payload(tool_arguments)
        reserved_output_tokens = self.budget_mgr.estimate_max_output_tokens(action)
        reserved_total_tokens = raw_args_tokens + reserved_output_tokens
        reservation = self.budget_mgr.estimate_worst_case_execution(action, tool_arguments)

        if ctx.enforce_budget:
            self.budget_mgr.validate_session_active(ctx.session)
            self.budget_mgr.validate_session_model_scope(ctx.session, action, model_id)
            self.budget_mgr.enforce_evidence_policy(ctx.session, action, tool_arguments)
            await self._check_and_enforce_approval(
                session=ctx.session,
                action=action,
                model_id=model_id,
                state_before=state_before,
                digest_before=digest_before,
                tool_arguments=tool_arguments,
                approval_id=approval_id,
            )
            await self.tracker.reserve_budget_atomic(
                session_id=ctx.session.session_id,
                reserved_calls=1,
                reserved_tokens=reserved_total_tokens,
                reservation=reservation,
            )

        t0 = time.perf_counter()
        is_gpu = self._is_gpu_model(model_id or ctx.session.model_id)
        try:
            response_model = await operation()
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            gpu_sec = elapsed_sec if is_gpu else 0.0
            actual_counts = self.budget_mgr.extract_actual_execution_counts(
                response_model,
                action=action,
                dry_run=bool(tool_arguments.get("dry_run", False)),
            )
            safe_output = self.leakage_guard.project_response(response_model)
            output_tokens = self.budget_mgr.estimate_tokens_for_payload(safe_output)
            actual_total_tokens = raw_args_tokens + output_tokens

            if ctx.enforce_budget:
                calls_delta = 0
                tokens_delta = actual_total_tokens - reserved_total_tokens
                fwds_delta = actual_counts.forward_passes - reservation.forward_passes
                seqs_delta = actual_counts.sequences - reservation.sequences
                in_toks_delta = actual_counts.input_tokens - reservation.input_tokens
                evals_delta = actual_counts.evaluation_calls - reservation.evaluation_calls
                cands_delta = actual_counts.candidate_attempts - reservation.candidate_attempts
            else:
                calls_delta = 1
                tokens_delta = actual_total_tokens
                fwds_delta = actual_counts.forward_passes
                seqs_delta = actual_counts.sequences
                in_toks_delta = actual_counts.input_tokens
                evals_delta = actual_counts.evaluation_calls
                cands_delta = actual_counts.candidate_attempts

            metrics = safe_output.get("metrics", {}) if isinstance(safe_output.get("metrics"), dict) else {}
            for key in ("delta_norm", "relative_norm", "delta_target_logit", "delta_logit_difference", "decision"):
                if key in safe_output and key not in metrics:
                    metrics[key] = safe_output[key]
            state_after, digest_after = self._state_snapshot(model_id or ctx.session.model_id)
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
                tokens_used=tokens_delta,
                tool_calls_delta=calls_delta,
                forward_passes_delta=fwds_delta,
                sequences_delta=seqs_delta,
                input_tokens_delta=in_toks_delta,
                evaluation_calls_delta=evals_delta,
                candidate_attempts_delta=cands_delta,
                wall_clock_seconds_delta=elapsed_sec,
                gpu_seconds_delta=gpu_sec,
                next_head_run_id=next_head,
                state_id_before=state_before,
                state_id_after=state_after,
                content_digest_before=digest_before,
                content_digest_after=digest_after,
                status="completed",
            )
            if ctx.enforce_budget:
                refreshed = await self.tracker.get_session(ctx.session.session_id)
                if refreshed is not None:
                    ctx.session = refreshed
                    ctx.budget_info = self.budget_mgr.format_budget_snapshot(refreshed)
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
                    manifest_json=sanitize_tool_arguments_for_lineage(tool_arguments),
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
            elapsed_sec = max(0.0, time.perf_counter() - t0)
            gpu_sec = elapsed_sec if is_gpu else 0.0
            state_after, digest_after = self._state_snapshot(model_id or ctx.session.model_id)
            if ctx.enforce_budget:
                calls_delta = 0
                tokens_delta = raw_args_tokens - reserved_total_tokens
                fwds_delta = -reservation.forward_passes
                seqs_delta = -reservation.sequences
                in_toks_delta = -reservation.input_tokens
                evals_delta = -reservation.evaluation_calls
                cands_delta = (
                    0
                    if (action == "apply_patch" and not tool_arguments.get("dry_run", False))
                    else -reservation.candidate_attempts
                )
            else:
                calls_delta = 1
                tokens_delta = raw_args_tokens
                fwds_delta = 0
                seqs_delta = 0
                in_toks_delta = 0
                evals_delta = 0
                cands_delta = 0
            await self.tracker.append_step(
                session_id=ctx.session.session_id,
                step_id=ctx.step_id,
                phase="failed_execution",
                action=f"{action}:error",
                metrics={"error": type(exc).__name__},
                tool_arguments=tool_arguments,
                output_summary={"error": str(exc)},
                tokens_used=tokens_delta,
                tool_calls_delta=calls_delta,
                forward_passes_delta=fwds_delta,
                sequences_delta=seqs_delta,
                input_tokens_delta=in_toks_delta,
                evaluation_calls_delta=evals_delta,
                candidate_attempts_delta=cands_delta,
                wall_clock_seconds_delta=elapsed_sec,
                gpu_seconds_delta=gpu_sec,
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
        exact_svd: bool = False,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
    ) -> tuple[TensorSpectralSummary, ExperimentContext]:
        args = (
            tool_arguments
            if tool_arguments is not None
            else {
                "model_id": model_id,
                "tensor_name": tensor_name,
                "max_singular_values": max_singular_values,
                "exact_svd": exact_svd,
            }
        )

        async def _op():
            return await get_tensor_analyzer().analyze_tensor(
                model_id, tensor_name, max_singular_values, exact_svd=exact_svd
            )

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

        res, ctx = await self._execute(
            phase="runtime",
            action="load_model",
            model_id=request.checkpoint_path or request.hf_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
        )
        if session_id and getattr(res, "model_id", None):
            await self.tracker.bind_session_model(session_id, res.model_id)
        return res, ctx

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
        approval_id: str | None = None,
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
            approval_id=approval_id,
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
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
        approval_id: str | None = None,
    ) -> tuple[FinalEvaluationReport, ExperimentContext]:
        args = tool_arguments if tool_arguments is not None else request.model_dump(mode="json")

        async def _op():
            return await run_in_threadpool(get_contamination_service().run_final, request)

        return await self._execute(
            phase="final_evaluation",
            action="final_evaluation",
            model_id=request.model_id,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
            approval_id=approval_id,
        )

    async def register_catalog(
        self,
        request,
        *,
        session_id: str | None = None,
        enforce_budget: bool = False,
        tool_arguments: dict[str, Any] | None = None,
        approval_id: str | None = None,
    ):
        from weightforge.catalog.catalog_service import get_catalog_service

        args = tool_arguments if tool_arguments is not None else request.model_dump(mode="json", exclude_none=True)

        async def _op():
            return await get_catalog_service().register_patch(request)

        return await self._execute(
            phase="catalog_registration",
            action="register_catalog",
            model_id=None,
            session_id=session_id,
            enforce_budget=enforce_budget,
            tool_arguments=args,
            operation=_op,
            approval_id=approval_id,
        )


@singleton
def get_experiment_service() -> ExperimentService:
    return ExperimentService()
