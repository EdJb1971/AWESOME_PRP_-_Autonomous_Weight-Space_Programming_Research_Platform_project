"""Versioned experiment specifications and bounded cross-model/method/entity/seed experiment matrices (Slice 4.2)."""

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from weightforge.core.errors import DomainError, Invalid, NotFound
from weightforge.core.singletons import singleton
from weightforge.evaluation.control_schemas import ComparisonRequest
from weightforge.evaluation.engine import hashed
from weightforge.evaluation.schemas import EvaluationProtocol, EvaluationRequest, ExecutionCounts, Hash, StrictModel
from weightforge.runtime.models import get_model_runtime
from weightforge.services.experiment_service import get_experiment_service
from weightforge.transforms.manifest_validator import PatchManifest


class CandidatePatchSpec(StrictModel):
    target_layer: str = Field(min_length=1, max_length=256)
    operation: Literal["sparse_edit", "scalar_scale", "low_rank_update", "row_edit", "column_edit"]
    indices: list[list[Annotated[int, Field(strict=True, ge=0)]]] | None = None
    axis_indices: list[Annotated[int, Field(strict=True, ge=0)]] | None = None
    values: list[float] | None = None
    scale_factor: float | None = None
    rank: int | None = Field(None, strict=True, ge=1, le=64)
    u_matrix: list[list[float]] | None = None
    v_matrix: list[list[float]] | None = None
    max_delta_l2: float | None = Field(None, strict=True, gt=0)


class CandidateMethodSpec(StrictModel):
    name: str = Field(min_length=1, max_length=80)
    kind: Literal["analysis_only", "sparse_edit", "scalar_scale", "low_rank_update"]
    supported_families: list[Literal["gpt2", "llama", "qwen2"]] = Field(
        default_factory=lambda: ["gpt2", "llama", "qwen2"], min_length=1, max_length=3
    )
    patches: list[CandidatePatchSpec] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def validate_method(self):
        if self.kind == "analysis_only" and self.patches:
            raise ValueError("analysis_only method cannot declare weight patches")
        if self.kind != "analysis_only" and not self.patches:
            raise ValueError("mutating candidate method must declare at least one patch")
        return self


class ModelTargetSpec(StrictModel):
    model_id: str | None = Field(None, min_length=1, max_length=128)
    family: str = Field("gpt2", min_length=1, max_length=64)
    expected_base_fingerprint: Hash | None = None


class ExperimentConstraintsSpec(StrictModel):
    permitted_operations: list[
        Literal[
            "inspect",
            "trace",
            "intervene",
            "sparse_edit",
            "scalar_scale",
            "low_rank_update",
            "row_edit",
            "column_edit",
            "evaluate",
            "compare",
        ]
    ] = Field(
        default_factory=lambda: [
            "inspect",
            "trace",
            "intervene",
            "sparse_edit",
            "scalar_scale",
            "low_rank_update",
            "evaluate",
            "compare",
        ],
        min_length=1,
        max_length=12,
    )
    max_delta_l2: float = Field(10.0, strict=True, gt=0, le=1000.0)
    max_touched_elements: int = Field(16384, strict=True, ge=1, le=65536)
    max_forward_invocations: int = Field(8192, strict=True, ge=1, le=262144)


class ExperimentSpec(StrictModel):
    schema_version: Literal[1] = 1
    hypothesis: str = Field(min_length=1, max_length=1024)
    objective: str = Field("Evaluate declared behavioural hypothesis", min_length=1, max_length=1024)
    protocol: EvaluationProtocol
    models: list[ModelTargetSpec] = Field(min_length=1, max_length=8)
    methods: list[CandidateMethodSpec] = Field(min_length=1, max_length=8)
    entity_pairs: list[str] = Field(default_factory=lambda: ["default"], min_length=1, max_length=16)
    seeds: list[Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)]] = Field(
        default_factory=lambda: [0], min_length=1, max_length=16
    )
    constraints: ExperimentConstraintsSpec = Field(default_factory=ExperimentConstraintsSpec)
    evidence_policy: Literal["descriptive", "controlled"] = "descriptive"
    approval_policy: Literal["human_supervised", "pre_approved_bounded"] = "human_supervised"

    @model_validator(mode="before")
    @classmethod
    def strict_version(cls, value):
        if isinstance(value, dict) and "schema_version" in value and type(value["schema_version"]) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @field_validator("hypothesis", "objective")
    @classmethod
    def utf8_text(cls, value: str) -> str:
        try:
            value.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("Text fields must be valid UTF-8") from exc
        return value

    @model_validator(mode="after")
    def check_bounds(self):
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Experiment seeds must be distinct")
        if len(set(self.entity_pairs)) != len(self.entity_pairs):
            raise ValueError("Entity pairs must be distinct")
        if len({m.name for m in self.methods}) != len(self.methods):
            raise ValueError("Method names must be distinct")
        if len(self.models) * len(self.methods) * len(self.entity_pairs) * len(self.seeds) > 64:
            raise ValueError("Experiment matrix exceeds maximum of 64 cells")
        return self

    def spec_digest(self) -> str:
        # Exclude runtime model_ids so equivalent specifications share canonical identity across sessions
        canonical = self.model_dump()
        for m in canonical["models"]:
            m.pop("model_id", None)
        return hashed(canonical)


class MatrixTrialCell(StrictModel):
    cell_index: int
    model_family: str
    model_id: str | None = None
    method_name: str
    method_kind: str
    entity_pair: str
    seed: int
    status: Literal["completed", "failed", "skipped_unsupported"]
    decision: str | None = None
    reason: str
    run_ids: list[str] = Field(default_factory=list)
    patch_ids: list[str] = Field(default_factory=list)
    evaluation_id: str | None = None
    comparison_id: str | None = None
    state_id_before: str | None = None
    state_id_after: str | None = None
    content_digest_before: str | None = None
    content_digest_after: str | None = None
    counts: ExecutionCounts = Field(default_factory=ExecutionCounts)


class ExperimentSpecExecutionReport(StrictModel):
    schema_version: Literal[1] = 1
    experiment_id: str
    spec_digest: Hash
    spec: ExperimentSpec
    status: Literal["completed", "partial", "failed"]
    total_cells: int
    completed_cells: int
    failed_cells: int
    skipped_cells: int
    counts: ExecutionCounts
    trials: list[MatrixTrialCell]
    created_at: str


class ExperimentSpecRunner:
    async def execute(
        self, raw_spec: ExperimentSpec | dict[str, Any], *, session_id: str | None = None
    ) -> ExperimentSpecExecutionReport:
        spec = ExperimentSpec.model_validate(raw_spec)
        svc = get_experiment_service()
        exp_id = session_id or f"exp-{uuid.uuid4().hex[:12]}"
        first_model_id = next((m.model_id for m in spec.models if m.model_id), "matrix")
        digest = spec.spec_digest()
        existing = await svc.tracker.get_session(exp_id)
        if not existing:
            await svc.tracker.create_session(
                session_id=exp_id,
                hypothesis=spec.hypothesis,
                model_id=first_model_id,
                max_tool_calls=100000,
                max_token_budget=100000000,
                spec_json=spec.model_dump(mode="json"),
                spec_digest=digest,
            )

        trials: list[MatrixTrialCell] = []
        total_counts = ExecutionCounts()
        cell_index = 0
        runtime = get_model_runtime()

        for model_spec in spec.models:
            for method in spec.methods:
                for entity_pair in spec.entity_pairs:
                    for seed in spec.seeds:
                        cell_index += 1
                        if (
                            model_spec.family not in {"gpt2", "llama", "qwen2"}
                            or model_spec.family not in method.supported_families
                        ):
                            trials.append(
                                MatrixTrialCell(
                                    cell_index=cell_index,
                                    model_family=model_spec.family,
                                    model_id=model_spec.model_id,
                                    method_name=method.name,
                                    method_kind=method.kind,
                                    entity_pair=entity_pair,
                                    seed=seed,
                                    status="skipped_unsupported",
                                    decision="unsupported",
                                    reason=f"Adapter/method combination ({model_spec.family}, {method.name}) is not supported",
                                )
                            )
                            continue
                        if not model_spec.model_id:
                            trials.append(
                                MatrixTrialCell(
                                    cell_index=cell_index,
                                    model_family=model_spec.family,
                                    model_id=None,
                                    method_name=method.name,
                                    method_kind=method.kind,
                                    entity_pair=entity_pair,
                                    seed=seed,
                                    status="skipped_unsupported",
                                    decision="unsupported",
                                    reason="No loaded model_id provided for this target cell",
                                )
                            )
                            continue
                        try:
                            handle = runtime.get(model_spec.model_id)
                        except NotFound:
                            trials.append(
                                MatrixTrialCell(
                                    cell_index=cell_index,
                                    model_family=model_spec.family,
                                    model_id=model_spec.model_id,
                                    method_name=method.name,
                                    method_kind=method.kind,
                                    entity_pair=entity_pair,
                                    seed=seed,
                                    status="failed",
                                    decision="inconclusive",
                                    reason="Referenced model_id is not loaded",
                                )
                            )
                            continue

                        if handle.adapter.model_type != model_spec.family:
                            trials.append(
                                MatrixTrialCell(
                                    cell_index=cell_index,
                                    model_family=model_spec.family,
                                    model_id=model_spec.model_id,
                                    method_name=method.name,
                                    method_kind=method.kind,
                                    entity_pair=entity_pair,
                                    seed=seed,
                                    status="skipped_unsupported",
                                    decision="unsupported",
                                    reason=f"Loaded model is {handle.adapter.model_type}, not {model_spec.family}",
                                )
                            )
                            continue

                        if (
                            model_spec.expected_base_fingerprint
                            and handle.base_fingerprint != model_spec.expected_base_fingerprint
                        ):
                            trials.append(
                                MatrixTrialCell(
                                    cell_index=cell_index,
                                    model_family=model_spec.family,
                                    model_id=model_spec.model_id,
                                    method_name=method.name,
                                    method_kind=method.kind,
                                    entity_pair=entity_pair,
                                    seed=seed,
                                    status="failed",
                                    decision="inconclusive",
                                    reason="Loaded model base_fingerprint does not match expected_base_fingerprint",
                                )
                            )
                            continue

                        state_before = handle.state_id
                        digest_before = handle.verify_state("full")
                        run_ids: list[str] = []
                        applied_patch_ids: list[str] = []
                        cell_counts = ExecutionCounts()

                        try:
                            if method.kind == "analysis_only":
                                eval_req = EvaluationRequest(
                                    model_id=handle.model_id,
                                    protocol=spec.protocol,
                                    seed=seed,
                                    use_cache=False,
                                )
                                eval_res, ctx = await svc.evaluate(eval_req, session_id=exp_id)
                                run_ids.append(ctx.step_id)
                                for f in ExecutionCounts.model_fields:
                                    setattr(
                                        cell_counts, f, getattr(cell_counts, f) + getattr(eval_res.request_counts, f)
                                    )
                                    setattr(
                                        total_counts, f, getattr(total_counts, f) + getattr(eval_res.request_counts, f)
                                    )
                                state_after = handle.state_id
                                digest_after = handle.verify_state("full")
                                trials.append(
                                    MatrixTrialCell(
                                        cell_index=cell_index,
                                        model_family=model_spec.family,
                                        model_id=handle.model_id,
                                        method_name=method.name,
                                        method_kind=method.kind,
                                        entity_pair=entity_pair,
                                        seed=seed,
                                        status="completed" if eval_res.status == "completed" else "failed",
                                        decision=eval_res.decision,
                                        reason="Analysis-only evaluation completed without weight mutation",
                                        run_ids=run_ids,
                                        patch_ids=[],
                                        evaluation_id=eval_res.evaluation_id,
                                        state_id_before=state_before,
                                        state_id_after=state_after,
                                        content_digest_before=digest_before,
                                        content_digest_after=digest_after,
                                        counts=cell_counts,
                                    )
                                )
                            else:
                                for p_spec in method.patches:
                                    if p_spec.operation not in spec.constraints.permitted_operations:
                                        raise Invalid(
                                            f"Operation {p_spec.operation!r} is not permitted by experiment constraints"
                                        )
                                    manifest = PatchManifest(
                                        model_id=handle.model_id,
                                        patch_name=f"{method.name}-{entity_pair}-{seed}",
                                        target_layer=p_spec.target_layer,
                                        operation=p_spec.operation,
                                        indices=p_spec.indices,
                                        axis_indices=p_spec.axis_indices,
                                        values=p_spec.values,
                                        scale_factor=p_spec.scale_factor,
                                        rank=p_spec.rank,
                                        u_matrix=p_spec.u_matrix,
                                        v_matrix=p_spec.v_matrix,
                                        max_delta_l2=p_spec.max_delta_l2 or spec.constraints.max_delta_l2,
                                        max_touched_elements=spec.constraints.max_touched_elements,
                                    )
                                    app_res, p_ctx = await svc.apply_patch(manifest, session_id=exp_id)
                                    run_ids.append(p_ctx.step_id)
                                    if app_res.patch_id:
                                        applied_patch_ids.append(app_res.patch_id)

                                state_after = handle.state_id
                                digest_after = handle.verify_state("full")

                                if spec.evidence_policy == "controlled":
                                    comp_req = ComparisonRequest(
                                        model_id=handle.model_id,
                                        candidate_patch_ids=applied_patch_ids,
                                        statistics_seed=seed,
                                        resamples=999,
                                        protocol=spec.protocol,
                                    )
                                    comp_res, c_ctx = await svc.compare(comp_req, session_id=exp_id)
                                    run_ids.append(c_ctx.step_id)
                                    for f in ExecutionCounts.model_fields:
                                        setattr(cell_counts, f, getattr(cell_counts, f) + getattr(comp_res.counts, f))
                                        setattr(total_counts, f, getattr(total_counts, f) + getattr(comp_res.counts, f))
                                    trials.append(
                                        MatrixTrialCell(
                                            cell_index=cell_index,
                                            model_family=model_spec.family,
                                            model_id=handle.model_id,
                                            method_name=method.name,
                                            method_kind=method.kind,
                                            entity_pair=entity_pair,
                                            seed=seed,
                                            status="completed" if comp_res.status == "completed" else "failed",
                                            decision=comp_res.decision,
                                            reason=f"Controlled comparison ({comp_res.decision})",
                                            run_ids=run_ids,
                                            patch_ids=list(applied_patch_ids),
                                            comparison_id=comp_res.comparison_id,
                                            state_id_before=state_before,
                                            state_id_after=state_after,
                                            content_digest_before=digest_before,
                                            content_digest_after=digest_after,
                                            counts=cell_counts,
                                        )
                                    )
                                else:
                                    eval_req = EvaluationRequest(
                                        model_id=handle.model_id,
                                        protocol=spec.protocol,
                                        seed=seed,
                                        use_cache=False,
                                    )
                                    eval_res, e_ctx = await svc.evaluate(eval_req, session_id=exp_id)
                                    run_ids.append(e_ctx.step_id)
                                    for f in ExecutionCounts.model_fields:
                                        setattr(
                                            cell_counts,
                                            f,
                                            getattr(cell_counts, f) + getattr(eval_res.request_counts, f),
                                        )
                                        setattr(
                                            total_counts,
                                            f,
                                            getattr(total_counts, f) + getattr(eval_res.request_counts, f),
                                        )
                                    trials.append(
                                        MatrixTrialCell(
                                            cell_index=cell_index,
                                            model_family=model_spec.family,
                                            model_id=handle.model_id,
                                            method_name=method.name,
                                            method_kind=method.kind,
                                            entity_pair=entity_pair,
                                            seed=seed,
                                            status="completed" if eval_res.status == "completed" else "failed",
                                            decision=eval_res.decision,
                                            reason=f"Descriptive evaluation ({eval_res.decision})",
                                            run_ids=run_ids,
                                            patch_ids=list(applied_patch_ids),
                                            evaluation_id=eval_res.evaluation_id,
                                            state_id_before=state_before,
                                            state_id_after=state_after,
                                            content_digest_before=digest_before,
                                            content_digest_after=digest_after,
                                            counts=cell_counts,
                                        )
                                    )
                        except (DomainError, ValidationError, RuntimeError, ValueError) as exc:
                            state_err = handle.state_id
                            digest_err = handle.verify_state("full")
                            trials.append(
                                MatrixTrialCell(
                                    cell_index=cell_index,
                                    model_family=model_spec.family,
                                    model_id=handle.model_id,
                                    method_name=method.name,
                                    method_kind=method.kind,
                                    entity_pair=entity_pair,
                                    seed=seed,
                                    status="failed",
                                    decision="inconclusive",
                                    reason=f"{type(exc).__name__}: {exc}",
                                    run_ids=run_ids,
                                    patch_ids=list(applied_patch_ids),
                                    state_id_before=state_before,
                                    state_id_after=state_err,
                                    content_digest_before=digest_before,
                                    content_digest_after=digest_err,
                                    counts=cell_counts,
                                )
                            )
                        finally:
                            for pid in reversed(applied_patch_ids):
                                _, r_ctx = await svc.revert_patch(handle.model_id, pid, session_id=exp_id)
                                run_ids.append(r_ctx.step_id)

        completed = sum(t.status == "completed" for t in trials)
        failed = sum(t.status == "failed" for t in trials)
        skipped = sum(t.status == "skipped_unsupported" for t in trials)
        overall_status: Literal["completed", "partial", "failed"] = (
            "completed" if failed == 0 and completed > 0 else "partial" if completed > 0 or skipped > 0 else "failed"
        )
        return ExperimentSpecExecutionReport(
            experiment_id=exp_id,
            spec_digest=digest,
            spec=spec,
            status=overall_status,
            total_cells=len(trials),
            completed_cells=completed,
            failed_cells=failed,
            skipped_cells=skipped,
            counts=total_counts,
            trials=trials,
            created_at=datetime.now(UTC).isoformat(),
        )


@singleton
def get_experiment_spec_runner() -> ExperimentSpecRunner:
    return ExperimentSpecRunner()
