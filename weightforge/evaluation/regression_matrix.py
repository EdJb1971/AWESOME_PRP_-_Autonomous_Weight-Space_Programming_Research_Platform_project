"""Declared observed losses/confidence bounds; never substitute target success for preservation."""

import re
import uuid

from weightforge.config import get_settings
from weightforge.core.errors import BudgetExceeded, Conflict, Invalid, StateIntegrityError
from weightforge.core.singletons import singleton
from weightforge.datasets.registry import get_dataset_registry, strict_json
from weightforge.evaluation.controls import forward_bound, get_comparison_service
from weightforge.evaluation.engine import evaluation_root, evidence, get_evaluation_engine, hashed
from weightforge.evaluation.regression_schemas import (
    BaselineRegressionRequest,
    CandidateRegressionRequest,
    RegressionCell,
    RegressionEvidence,
    RegressionReport,
    RegressionRequest,
)
from weightforge.evaluation.schemas import (
    EvaluationPanel,
    EvaluationProtocol,
    EvaluationRequest,
    ExecutionCounts,
    MetricRequirement,
)
from weightforge.evaluation.statistics import paired_groups, paired_statistics
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.payloads import load_payload
from weightforge.transforms.rollback_manager import get_rollback_manager


def valid_score(example, metric):
    if metric == "mean_target_logprob":
        return example.target_tokens > 0 and example.target_logprob_sum is not None
    if metric == "perplexity":
        return example.lm_tokens > 0 and example.lm_nll_sum is not None
    return getattr(example, metric) is not None


def make_cell(check, index, entries, results, *, baseline_only, seed, resamples, alpha, family):
    refs = {entry.phase: entry for entry in entries if entry.check_index == index}
    first = results[refs["baseline"].evaluation_id] if "baseline" in refs else None
    candidate = results[refs["candidate"].evaluation_id] if "candidate" in refs else None
    panel = first.panels[0] if first is not None and first.panels else None
    other = candidate.panels[0] if candidate is not None and candidate.panels else None
    score = panel.metrics[check.metric].value if panel is not None else None
    actual = other.metrics[check.metric].value if other is not None else None
    baseline_repeat = (
        first is not None
        and "no_op" in refs
        and first.status == "completed"
        and results[refs["no_op"].evaluation_id].status == "completed"
        and first.panels == results[refs["no_op"].evaluation_id].panels
    )
    candidate_repeat = (
        (
            candidate is not None
            and "candidate_repeat" in refs
            and candidate.status == "completed"
            and results[refs["candidate_repeat"].evaluation_id].status == "completed"
            and candidate.panels == results[refs["candidate_repeat"].evaluation_id].panels
        )
        if not baseline_only
        else None
    )
    examples = other.examples if other is not None else panel.examples if panel is not None else []
    valid = [example for example in examples if valid_score(example, check.metric)]
    relations = {}
    for example in valid:
        key = example.relation or "unspecified"
        relations[key] = relations.get(key, 0) + 1
    challenges = sum(example.challenge for example in valid)
    groups = len({example.group for example in valid})
    expected = refs["baseline"].expected_examples if "baseline" in refs else 0
    baseline_matches = [example for example in panel.examples if example.accuracy is not None] if panel else []
    candidate_matches = [example for example in other.examples if example.accuracy is not None] if other else []
    first_matches = {(example.example_id, example.turn): example.accuracy for example in baseline_matches}
    new_failures = (
        sum(first_matches.get((e.example_id, e.turn)) == 1 and e.accuracy == 0 for e in candidate_matches)
        if candidate_matches
        else None
    )
    match_groups = {}
    for example in candidate_matches:
        match_groups.setdefault(example.group, set()).add(example.accuracy)
    cell = RegressionCell(
        check_index=index,
        name=check.name,
        category=check.category,
        dataset_id=check.dataset_id,
        split=check.split,
        metric=check.metric,
        status="baseline_only" if baseline_only else "inconclusive",
        reason="Baseline observations only" if baseline_only else "Required paired evidence unavailable",
        baseline=score,
        candidate=actual,
        expected_examples=expected,
        scored_examples=len(valid),
        groups=groups,
        relations=relations,
        challenges=challenges,
        baseline_repeat_exact=baseline_repeat,
        candidate_repeat_exact=candidate_repeat,
        baseline_reference_failures=sum(e.accuracy == 0 for e in baseline_matches) if baseline_matches else None,
        candidate_reference_failures=sum(e.accuracy == 0 for e in candidate_matches) if candidate_matches else None,
        newly_failed_references=new_failures,
        mixed_reference_groups=sum(len(values) > 1 for values in match_groups.values()) if match_groups else None,
    )
    coverage = (
        score is not None
        and len(valid) == expected
        and len(valid) >= check.minimum_examples
        and groups >= check.minimum_groups
        and all(relations.get(relation, 0) > 0 for relation in check.required_relations)
        and challenges >= check.minimum_challenges
        and all(entry.dataset_tasks_valid for entry in refs.values())
    )
    if not coverage or not baseline_repeat:
        cell.status, cell.reason = (
            "inconclusive",
            "Missing metric/task/relation/challenge coverage or stable baseline repeat",
        )
        return cell
    if baseline_only:
        return cell
    if actual is None or not candidate_repeat:
        return cell
    sign = 1 if check.metric == "perplexity" else -1
    cell.loss = sign * (actual - score)
    cell.relative_loss = cell.loss / abs(score) if score else 0.0 if cell.loss == 0 else None
    statistics = None
    try:
        a, b = paired_groups(panel, other, check.metric)
        if len(a) >= 2:
            statistics = paired_statistics(
                a, b, check.metric, seed=seed, resamples=resamples, alpha=alpha, family=family
            )
            cell.loss_ci95 = statistics["ci95"] if sign == 1 else [-statistics["ci95"][1], -statistics["ci95"][0]]
            cell.adjusted_loss_ci = (
                statistics["adjusted_ci"]
                if sign == 1
                else [-statistics["adjusted_ci"][1], -statistics["adjusted_ci"][0]]
            )
    except Invalid:
        statistics = None
    relative_failed = (
        check.max_relative_loss is not None
        and cell.relative_loss is not None
        and cell.relative_loss > check.max_relative_loss
    )
    absolute_failed = (
        cell.loss > check.max_absolute_loss
        or relative_failed
        or (check.minimum_value is not None and actual < check.minimum_value)
        or (check.maximum_value is not None and actual > check.maximum_value)
    )
    if absolute_failed:
        cell.status, cell.reason = "failed", "Observed candidate exceeds a declared loss/performance threshold"
        return cell
    if check.max_relative_loss is not None and cell.relative_loss is None:
        cell.reason = "Relative loss is undefined on a zero baseline"
        return cell
    if check.basis == "confidence_bound":
        if statistics is None or not statistics["bootstrap_resolution_sufficient"]:
            cell.reason = "Confidence-bound evidence/resampling resolution unavailable"
            return cell
        candidate_lo, candidate_hi = statistics["candidate_ci"]
        if (
            cell.adjusted_loss_ci[1] > check.max_absolute_loss
            or (
                check.max_relative_loss is not None
                and (score == 0 or cell.adjusted_loss_ci[1] / abs(score) > check.max_relative_loss)
            )
            or (check.minimum_value is not None and candidate_lo < check.minimum_value)
            or (check.maximum_value is not None and candidate_hi > check.maximum_value)
        ):
            cell.reason = "Observed values pass, but adjusted bounds do not establish the declared preservation limits"
            return cell
    cell.status, cell.reason = (
        "passed",
        "Declared measured preservation bounds met; no claim about unmeasured behaviour",
    )
    return cell


def regression_policy_digest(request: CandidateRegressionRequest | BaselineRegressionRequest) -> str:
    payload = (
        {
            "mode": "candidate",
            "comparison": request.comparison.model_dump(exclude={"model_id", "patch_id"}),
            "suite": request.suite.model_dump(),
        }
        if isinstance(request, CandidateRegressionRequest)
        else {
            "mode": "baseline_only",
            "measurement": request.measurement.model_dump(exclude={"model_id"}),
            "suite": request.suite.model_dump(),
        }
    )
    return hashed(
        {
            "policy": payload,
            "statistics": "paired_cluster_basic_bootstrap_label_swap_v1",
            "semantic_consistency": "unavailable",
        }
    )


def _check_protocol(base: EvaluationProtocol, check) -> EvaluationProtocol:
    return EvaluationProtocol(
        schema_version=1,
        objective=f"Preservation check: {check.name}",
        panels=[
            EvaluationPanel(
                dataset_id=check.dataset_id,
                split=check.split,
                role="preservation",
                requirements=[MetricRequirement(metric=check.metric, direction="describe")],
            )
        ],
        required_controls=[],
        decision_rule="descriptive",
        generation=base.generation,
        max_new_tokens=base.max_new_tokens,
        stop_on_eos=base.stop_on_eos,
        match=base.match,
        choice_score=base.choice_score,
        prompt_format=base.prompt_format,
        context_policy=base.context_policy,
        batch_size=base.batch_size,
    )


def _validate_suite_datasets(suite, base_protocol: EvaluationProtocol):
    prepared = []
    for check in suite.checks:
        _, records = get_dataset_registry().read_verified(check.dataset_id)
        selected = [record for record in records if record.split == check.split]
        if not selected:
            raise Invalid(f"Preservation check {check.name!r} split is empty")
        expected = sum(len(record.turns) if record.task == "conversation" else 1 for record in selected)
        if expected > get_settings().max_evaluation_examples:
            raise Invalid("Preservation check exceeds the evaluation example/turn limit")
        valid_tasks = (
            all(record.task == "lm" for record in selected)
            if check.category == "general_lm" or check.metric == "perplexity"
            else all(record.task != "lm" for record in selected)
        )
        protocol = _check_protocol(base_protocol, check)
        bound = forward_bound(protocol)
        prepared.append((check, protocol, expected, valid_tasks, bound))
    return prepared


class RegressionService:
    def read(self, regression_id: str) -> RegressionReport:
        if not re.fullmatch(r"[0-9a-f]{32}", regression_id):
            raise Invalid("Invalid regression ID")
        engine = get_evaluation_engine()
        path = engine._path("regression-" + regression_id + ".json", must_exist=True)
        try:
            if not path.is_file():
                raise ValueError("not a regular file")
            with path.open("rb") as stream:
                raw = stream.read(4 * 1024**2 + 1)
            if len(raw) > 4 * 1024**2:
                raise ValueError("oversize report")
            wrapper = strict_json(raw)
            if set(wrapper) != {"sha256", "report"} or hashed(wrapper["report"]) != wrapper["sha256"]:
                raise ValueError("checksum mismatch")
            report = RegressionReport.model_validate(wrapper["report"])
            if (
                report.regression_id != regression_id
                or report.request_digest != hashed(report.request.model_dump())
                or report.policy_digest != regression_policy_digest(report.request)
            ):
                raise ValueError("identity mismatch")
            return report
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            raise StateIntegrityError("Regression report is damaged") from exc

    def run(self, raw_request, *, _allow_test: bool = False) -> RegressionReport:
        from pydantic import TypeAdapter

        request = TypeAdapter(RegressionRequest).validate_python(raw_request)
        if not _allow_test and any(check.split == "test" for check in request.suite.checks):
            raise BudgetExceeded("Locked-test regression panels require the explicit final-evaluation action")
        if isinstance(request, CandidateRegressionRequest):
            if not _allow_test and any(panel.split == "test" for panel in request.comparison.protocol.panels):
                raise BudgetExceeded("Locked-test comparisons require the explicit final-evaluation action")
            target_datasets = {panel.dataset_id for panel in request.comparison.protocol.panels}
            if target_datasets & {check.dataset_id for check in request.suite.checks}:
                raise Invalid("Off-target preservation checks must use datasets distinct from target panels")
            runtime = get_model_runtime()
            with runtime._lock:
                source = runtime.get(request.comparison.model_id)
                with source.lock:
                    return self._run_candidate(source, request, _allow_test=_allow_test)
        if not _allow_test and any(panel.split == "test" for panel in request.measurement.protocol.panels):
            raise BudgetExceeded("Locked-test evaluations require the explicit final-evaluation action")
        runtime = get_model_runtime()
        with runtime._lock:
            source = runtime.get(request.measurement.model_id)
            with source.lock:
                return self._run_baseline(source, request, _allow_test=_allow_test)

    def _check_report_capacity(self, evaluations_needed: int, comparisons_needed: int = 0):
        root = evaluation_root()
        if not root.exists():
            return
        cap = get_settings().max_evaluation_reports
        if sum(bool(re.fullmatch(r"[0-9a-f]{32}\.json", p.name)) for p in root.iterdir()) + evaluations_needed > cap:
            raise Conflict("Insufficient evaluation report capacity for this regression suite")
        if comparisons_needed and len(list(root.glob("comparison-*.json"))) + comparisons_needed > cap:
            raise Conflict("Comparison report capacity reached")
        if len(list(root.glob("regression-*.json"))) >= cap:
            raise Conflict("Regression report capacity reached")

    def _run_baseline(
        self, source, request: BaselineRegressionRequest, *, _allow_test: bool = False
    ) -> RegressionReport:
        source_digest = source.verify_state("full")
        manager = get_rollback_manager()
        stack = manager.stack(source.model_id).model_copy(deep=True)
        if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in source.module.modules()):
            raise Invalid("Regression suite requires an eval-mode source without external hooks")
        prepared = _validate_suite_datasets(request.suite, request.measurement.protocol)
        primary_bound = forward_bound(request.measurement.protocol)
        total_bound = primary_bound + 2 * sum(item[4] for item in prepared)
        if total_bound > get_settings().max_control_forward_invocations:
            raise Invalid(
                "Regression suite reserved forward bound exceeds budget; reduce examples or generation length"
            )
        self._check_report_capacity(1 + 2 * len(prepared))
        engine = get_evaluation_engine()
        counts = ExecutionCounts()
        primary = engine.run(request.measurement, _allow_test=_allow_test)
        for field in ExecutionCounts.model_fields:
            setattr(counts, field, getattr(counts, field) + getattr(primary.request_counts, field))
        entries: list[RegressionEvidence] = []
        results = {}
        for phase in ("baseline", "no_op"):
            for index, (_, protocol, expected, valid_tasks, _) in enumerate(prepared):
                measured = engine.run(
                    EvaluationRequest(
                        model_id=source.model_id, protocol=protocol, seed=request.measurement.seed, use_cache=False
                    ),
                    _allow_test=_allow_test,
                )
                for field in ExecutionCounts.model_fields:
                    setattr(counts, field, getattr(counts, field) + getattr(measured.request_counts, field))
                results[measured.evaluation_id] = measured
                entries.append(
                    RegressionEvidence(
                        check_index=index,
                        phase=phase,
                        evaluation_id=measured.evaluation_id,
                        expected_examples=expected,
                        dataset_tasks_valid=valid_tasks,
                    )
                )
        if source.verify_state("full") != source_digest or manager.stack(source.model_id) != stack:
            raise StateIntegrityError("Source state or journal changed during baseline regression audit")
        family = len(request.suite.checks)
        matrix = [
            make_cell(
                check,
                index,
                entries,
                results,
                baseline_only=True,
                seed=request.measurement.seed,
                resamples=1999,
                alpha=0.05,
                family=family,
            )
            for index, (check, *_) in enumerate(prepared)
        ]
        all_baseline_ok = primary.status == "completed" and all(cell.status == "baseline_only" for cell in matrix)
        decision = (
            "descriptive" if all_baseline_ok and not request.suite.require_semantic_consistency else "inconclusive"
        )
        status = "completed" if all_baseline_ok else "incomplete"
        report = RegressionReport(
            regression_id=uuid.uuid4().hex,
            request_digest=hashed(request.model_dump()),
            policy_digest=regression_policy_digest(request),
            request=request,
            model_id=source.model_id,
            patch_id=None,
            base_fingerprint=source.base_fingerprint,
            source_state_id=source.state_id,
            source_content_digest=source_digest,
            baseline_origin="current_state",
            source_unchanged=True,
            comparison_id=None,
            primary_evaluation_id=primary.evaluation_id,
            target_decision=primary.decision,
            status=status,
            decision=decision,
            scientific_gate_passed=False,
            preservation_family_size=family,
            counts=counts,
            evidence=entries,
            matrix=matrix,
            limitation=(
                "Baseline-only off-target observations on the current state; no candidate patch was evaluated and no preservation gate can pass. "
                "Finite panels never establish that all unmeasured capabilities or unrelated facts are preserved; general semantic contradiction detection is unavailable."
            ),
        )
        payload = report.model_dump()
        engine._atomic("regression-" + report.regression_id + ".json", {"sha256": hashed(payload), "report": payload})
        return report

    def _run_candidate(
        self, source, request: CandidateRegressionRequest, *, _allow_test: bool = False
    ) -> RegressionReport:
        manager = get_rollback_manager()
        source_digest = source.verify_state("full")
        stack = manager.stack(source.model_id).model_copy(deep=True)
        cand_ids = request.comparison.resolved_candidate_ids()
        base_ids = list(request.comparison.baseline_patch_ids)
        expected_ids = base_ids + cand_ids
        actual_ids = [record.patch_id for record in stack.patches]
        if actual_ids != expected_ids:
            raise Conflict("Active patch stack does not match declared baseline_patch_ids + candidate_patch_ids")
        base_records = stack.patches[: len(base_ids)]
        cand_records = stack.patches[len(base_ids) :]
        total_elements = sum(record.touched_elements for record in cand_records)
        if total_elements > get_settings().max_control_elements:
            raise Invalid("Candidate exceeds the control element budget")
        staged_bytes = 0
        for record in cand_records:
            load_payload(record)
            parameter = source.module.get_parameter(record.target_layer)
            staged_bytes += parameter.numel() * parameter.element_size() * 6
        if staged_bytes > get_settings().max_control_staging_bytes:
            raise Invalid("Control parameter staging exceeds the configured byte budget")
        if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in source.module.modules()):
            raise Invalid("Regression suite requires an eval-mode source without external hooks")
        prepared = _validate_suite_datasets(request.suite, request.comparison.protocol)
        comp_evals = len(request.comparison.random_seeds) + 5
        suite_evals = 4 * len(prepared)
        total_bound = forward_bound(request.comparison.protocol) * comp_evals + 4 * sum(item[4] for item in prepared)
        if total_bound > get_settings().max_control_forward_invocations:
            raise Invalid(
                "Regression suite reserved forward bound exceeds budget; reduce examples or generation length"
            )
        self._check_report_capacity(comp_evals + suite_evals, comparisons_needed=1)
        comparison = get_comparison_service()._run(source, request.comparison, _allow_test=_allow_test)
        counts = comparison.counts.model_copy(deep=True)
        engine = get_evaluation_engine()
        source_evidence = evidence(source, 0)
        state_id = source.state_id
        entries: list[RegressionEvidence] = []
        results = {}
        first_record = cand_records[0]
        first_param = source.module.get_parameter(first_record.target_layer)
        worker = None
        failed = comparison.status == "failed"
        try:
            if not failed:
                worker = get_model_runtime().load(
                    LoadModelRequest(
                        checkpoint_path=str(source.checkpoint_path),
                        dtype=first_record.dtype.removeprefix("torch."),
                        device="mps" if first_param.device.type == "mps" else str(first_param.device),
                    )
                )
                if worker.base_fingerprint != source.base_fingerprint:
                    raise StateIntegrityError("Checkpoint no longer matches the source's original baseline")
                worker_evidence = evidence(worker, 0)
                if any(worker_evidence[key] != source_evidence[key] for key in ("config_digest", "tokenizer_digest")):
                    raise StateIntegrityError("Source functional config/tokenizer differs from the original checkpoint")

                for base_rec in base_records:
                    manager.replay(worker.model_id, base_rec)
                baseline_digest = worker.verify_state("full")

                def measure_phase(phase):
                    for index, (_, protocol, expected, valid_tasks, _) in enumerate(prepared):
                        measured = engine.run(
                            EvaluationRequest(model_id=worker.model_id, protocol=protocol, seed=0, use_cache=False),
                            _allow_test=_allow_test,
                        )
                        for field in ExecutionCounts.model_fields:
                            setattr(counts, field, getattr(counts, field) + getattr(measured.request_counts, field))
                        results[measured.evaluation_id] = measured
                        entries.append(
                            RegressionEvidence(
                                check_index=index,
                                phase=phase,
                                evaluation_id=measured.evaluation_id,
                                expected_examples=expected,
                                dataset_tasks_valid=valid_tasks,
                            )
                        )

                measure_phase("baseline")
                for record in cand_records:
                    manager.replay(worker.model_id, record)
                if worker.verify_state() != source_digest or worker.state_id != state_id:
                    raise StateIntegrityError("Isolated candidate does not match the source state")
                measure_phase("candidate")
                for record in reversed(cand_records):
                    manager.revert(worker.model_id, record.patch_id)
                if worker.verify_state("full") != baseline_digest:
                    raise StateIntegrityError("Revert did not restore the declared baseline")
                measure_phase("no_op")
                for record in cand_records:
                    manager.replay(worker.model_id, record)
                if worker.verify_state() != source_digest or worker.state_id != state_id:
                    raise StateIntegrityError("Isolated candidate repeat does not match the source state")
                measure_phase("candidate_repeat")
                for record in reversed(cand_records):
                    manager.revert(worker.model_id, record.patch_id)
                if worker.verify_state("full") != baseline_digest:
                    raise StateIntegrityError("Revert after candidate repeat did not restore the declared baseline")
        except Invalid:
            failed = True
        finally:
            if worker is not None:
                get_model_runtime().unload(worker.model_id)
            if source.verify_state("full") != source_digest or manager.stack(source.model_id) != stack:
                raise StateIntegrityError("Source state or journal changed during isolated regression suite")
        family = request.comparison.candidate_count * len(request.suite.checks)
        matrix = [
            make_cell(
                check,
                index,
                entries,
                results,
                baseline_only=False,
                seed=request.comparison.statistics_seed,
                resamples=request.comparison.resamples,
                alpha=request.comparison.alpha,
                family=family,
            )
            for index, (check, *_) in enumerate(prepared)
        ]
        cell_statuses = [cell.status for cell in matrix]
        if any(status == "failed" for status in cell_statuses) or comparison.decision == "rejected":
            decision = "blocked"
        elif (
            failed
            or any(status != "passed" for status in cell_statuses)
            or request.suite.require_semantic_consistency
            or comparison.decision == "inconclusive"
            or comparison.status != "completed"
        ):
            decision = "inconclusive"
        elif comparison.decision == "supported":
            decision = "passed"
        else:
            decision = "descriptive"
        status = (
            "failed"
            if failed
            else "completed"
            if comparison.status == "completed"
            and len(entries) == suite_evals
            and all(r.status == "completed" for r in results.values())
            else "incomplete"
        )
        report = RegressionReport(
            regression_id=uuid.uuid4().hex,
            request_digest=hashed(request.model_dump()),
            policy_digest=regression_policy_digest(request),
            request=request,
            model_id=source.model_id,
            patch_id=cand_records[-1].patch_id,
            base_fingerprint=source.base_fingerprint,
            source_state_id=state_id,
            source_content_digest=source_digest,
            baseline_origin="original_checkpoint",
            source_unchanged=True,
            comparison_id=comparison.comparison_id,
            primary_evaluation_id=None,
            target_decision=comparison.decision,
            status=status,
            decision=decision,
            scientific_gate_passed=decision == "passed",
            preservation_family_size=family,
            counts=counts,
            evidence=entries,
            matrix=matrix,
            limitation=(
                "Exploratory target + off-target preservation gate only. Passing declared checks never proves that all unrelated knowledge or capabilities are preserved; "
                "general semantic contradiction detection is unavailable, and catalog registration remains disabled until 3.5/4.3."
            ),
        )
        payload = report.model_dump()
        engine._atomic("regression-" + report.regression_id + ".json", {"sha256": hashed(payload), "report": payload})
        return report


@singleton
def get_regression_service() -> RegressionService:
    return RegressionService()
