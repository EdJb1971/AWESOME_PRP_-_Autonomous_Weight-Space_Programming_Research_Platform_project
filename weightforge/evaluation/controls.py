"""Isolated original/candidate/control trials using real runtime, patch and eval services."""

import math
import re
import uuid

import numpy as np
import torch

from weightforge.config import get_settings
from weightforge.core.errors import BudgetExceeded, Conflict, Invalid, StateIntegrityError
from weightforge.core.singletons import singleton
from weightforge.datasets.registry import get_dataset_registry
from weightforge.evaluation.control_schemas import ComparisonRequest, ComparisonResult, ControlRun, StatisticalClaim
from weightforge.evaluation.engine import evaluation_root, evidence, get_evaluation_engine, hashed
from weightforge.evaluation.schemas import EvaluationRequest, ExecutionCounts
from weightforge.evaluation.statistics import metric_value, paired_groups, paired_statistics
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.payloads import load_payload, load_provenance
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine


def random_direction(delta, shape, seed, rank=None):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if rank is None:
        value = torch.randn(delta.shape, dtype=torch.float64, generator=generator)
    else:
        left = torch.randn((shape[0], rank), dtype=torch.float64, generator=generator)
        right = torch.randn((rank, shape[1]), dtype=torch.float64, generator=generator)
        value = (left @ right).reshape(delta.shape)
    norm = float(delta.double().norm())
    return value * (norm / float(value.norm())) if norm else torch.zeros_like(value)


def norm_matches(actual, intended, tolerance):
    return actual == 0 if intended == 0 else abs(actual - intended) <= intended * tolerance + 8 * math.ulp(intended)


def comparison_protocol_digest(request):
    # State/model/patch identity is separate from the experimental decision policy.
    policy = request.model_dump(
        exclude={"model_id", "patch_id"},
        exclude_defaults=True,
    )
    # Always include explicit defaults that were part of the 3.3 policy dict
    for key in (
        "schema_version",
        "protocol",
        "random_seeds",
        "statistics_seed",
        "resamples",
        "alpha",
        "candidate_count",
        "feedback_evaluations",
        "norm_relative_tolerance",
        "confirmatory",
    ):
        policy[key] = getattr(request, key) if key != "protocol" else request.protocol.model_dump()
    return hashed(
        {
            "policy": policy,
            "sampler": "cpu_float64_gaussian_or_factor_product_v1",
            "statistics": "paired_cluster_basic_bootstrap_label_swap_v1",
            "minimum_groups": 6,
        }
    )


def forward_bound(protocol):
    bound, examples = 0, 0
    for panel in protocol.panels:
        _, records = get_dataset_registry().read_verified(panel.dataset_id)
        jobs = completions = 0
        selected = [record for record in records if record.split == panel.split]
        if not selected:
            raise Invalid("Comparison split is empty")
        for record in selected:
            examples += len(record.turns) if record.task == "conversation" else 1
            if record.task == "conversation":
                bound += len(record.turns) * (1 + protocol.max_new_tokens)
            else:
                jobs += len(record.choices) if record.task == "choice" else 1 + int(record.contrast is not None)
                completions += record.task == "completion"
        bound += (
            math.ceil(jobs / protocol.batch_size)
            + math.ceil(completions / protocol.batch_size) * protocol.max_new_tokens
        )
    if examples > get_settings().max_evaluation_examples:
        raise Invalid("Comparison exceeds the evaluation example/turn limit")
    return bound


def decide_claim(request, panel_index, requirement, evaluations, runs, prerequisites):
    panel = request.protocol.panels[panel_index]
    metric = requirement.metric
    base = {
        "panel_index": panel_index,
        "metric": metric,
        "direction": requirement.direction,
        "threshold": requirement.threshold,
    }
    if requirement.direction == "describe" or request.protocol.decision_rule == "descriptive":
        return StatisticalClaim(**base, decision="descriptive", reason="No acceptance claim requested")
    baseline, candidate = evaluations[0].panels[panel_index], evaluations[1].panels[panel_index]
    if any(evaluation.status != "completed" for evaluation in evaluations):
        return StatisticalClaim(**base, decision="inconclusive", reason="An evaluation is incomplete or failed")
    a, b = paired_groups(baseline, candidate, metric)
    if len(a) < 2:
        return StatisticalClaim(
            **base,
            decision="inconclusive",
            reason="Fewer than two groups; no resampled interval available",
            independent_groups=len(a),
        )
    family = request.candidate_count * sum(
        r.direction != "describe" for p in request.protocol.panels for r in p.requirements
    )
    try:
        stats = paired_statistics(
            a, b, metric, seed=request.statistics_seed, resamples=request.resamples, alpha=request.alpha, family=family
        )
    except Invalid:
        return StatisticalClaim(
            **base,
            decision="inconclusive",
            reason="Resampled metric is unavailable or non-finite",
            independent_groups=len(a),
        )
    sign = -1 if requirement.direction in {"minimize", "at_most"} else 1
    effects = []
    shuffle_effect = None
    for evaluation, run in zip(evaluations, runs):
        if run.kind not in {"random", "shuffle"}:
            continue
        other_a, other_b = paired_groups(baseline, evaluation.panels[panel_index], metric)
        if len(other_a) != len(a):
            return StatisticalClaim(**base, decision="inconclusive", reason="Control metric coverage differs")
        effect = sign * float(metric_value(other_b.sum(0), metric) - metric_value(other_a.sum(0), metric))
        if run.kind == "shuffle":
            shuffle_effect = effect
        else:
            effects.append(effect)
    favorable = sign * stats["effect"]
    q95 = float(np.quantile(effects, 0.95, method="higher")) if effects else None
    random_p = (
        (1 + sum(value >= favorable - abs(favorable) * 1e-12 for value in effects)) / (1 + len(effects))
        if effects
        else None
    )
    fields = {
        "independent_groups": len(a),
        "baseline": stats["baseline"],
        "candidate": stats["candidate"],
        "effect": stats["effect"],
        "ci95": stats["ci95"],
        "adjusted_ci": stats["adjusted_ci"],
        "candidate_ci": stats["candidate_ci"],
        "p_value": stats["p_value"],
        "adjusted_p_value": stats["adjusted_p_value"],
        "random_effects": effects,
        "random_percentile95": q95,
        "random_p_value": random_p,
        "shuffle_effect": shuffle_effect,
        "exact_permutations": stats["exact_permutations"],
    }
    if len(a) < 6:
        return StatisticalClaim(
            **base, **fields, decision="inconclusive", reason="Fewer than six independent declared groups"
        )
    if not prerequisites or not stats["bootstrap_resolution_sufficient"]:
        return StatisticalClaim(
            **base,
            **fields,
            decision="inconclusive",
            reason="No-op/repeat/norm checks or resampling resolution insufficient",
        )
    bound_ok = (
        stats["candidate_ci"][0] >= requirement.threshold
        if requirement.direction == "at_least"
        else stats["candidate_ci"][1] <= requirement.threshold
        if requirement.direction == "at_most"
        else True
    )
    if panel.role == "preservation":
        supported = bound_ok
        reason = "Declared absolute preservation bound"  # No claim about unmeasured capabilities.
    else:
        alpha = request.alpha / family
        if not effects or 1 / (len(effects) + 1) > alpha:
            return StatisticalClaim(
                **base,
                **fields,
                decision="inconclusive",
                reason="Too few random controls for the declared selection family",
            )
        favorable_ci = stats["adjusted_ci"][0] if sign == 1 else -stats["adjusted_ci"][1]
        supported = (
            favorable > 0
            and favorable_ci > 0
            and stats["adjusted_p_value"] <= request.alpha
            and favorable > q95
            and random_p <= alpha
            and bound_ok
        )
        reason = "Directional effect, adjusted CI/paired test, random-control rank and declared threshold"
    return StatisticalClaim(**base, **fields, decision="supported" if supported else "rejected", reason=reason)


class ComparisonService:
    def read(self, comparison_id):
        if not re.fullmatch(r"[0-9a-f]{32}", comparison_id):
            raise Invalid("Invalid comparison ID")
        engine = get_evaluation_engine()
        from weightforge.datasets.registry import strict_json

        path = engine._path("comparison-" + comparison_id + ".json", must_exist=True)
        try:
            if not path.is_file():
                raise ValueError("not a file")
            with path.open("rb") as stream:
                raw = stream.read(4 * 1024**2 + 1)
            if len(raw) > 4 * 1024**2:
                raise ValueError("oversized report")
            wrapper = strict_json(raw)
            if set(wrapper) != {"sha256", "report"} or hashed(wrapper["report"]) != wrapper["sha256"]:
                raise ValueError("checksum mismatch")
            result = ComparisonResult.model_validate(wrapper["report"])
            if (
                result.comparison_id != comparison_id
                or result.request_digest != hashed(result.request.model_dump())
                or result.protocol_digest != comparison_protocol_digest(result.request)
            ):
                raise ValueError("identity mismatch")
            return result
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            raise StateIntegrityError("Comparison report is damaged") from exc

    def run(self, request, *, _allow_test: bool = False):
        request = ComparisonRequest.model_validate(request)
        if not _allow_test and any(panel.split == "test" for panel in request.protocol.panels):
            raise BudgetExceeded("Locked-test comparisons require the explicit final-evaluation action")
        for panel in request.protocol.panels:
            if panel.role == "preservation" and any(
                r.direction not in {"at_least", "at_most", "describe"} for r in panel.requirements
            ):
                raise Invalid("Preservation panels need explicit absolute bounds or descriptive metrics")
        runtime = get_model_runtime()
        with runtime._lock:
            source = runtime.get(request.model_id)
            with source.lock:
                return self._run(source, request, _allow_test=_allow_test)

    def _run(self, source, request, *, _allow_test: bool = False):
        manager = get_rollback_manager()
        source_digest = source.verify_state("full")
        stack = manager.stack(source.model_id).model_copy(deep=True)
        cand_ids = request.resolved_candidate_ids()
        base_ids = list(request.baseline_patch_ids)
        expected_ids = base_ids + cand_ids
        actual_ids = [record.patch_id for record in stack.patches]
        if actual_ids != expected_ids:
            raise Conflict(
                "Active patch stack does not match declared baseline_patch_ids + candidate_patch_ids; "
                "refusing ambiguous baseline or partial-stack comparison"
            )
        base_records = stack.patches[: len(base_ids)]
        cand_records = stack.patches[len(base_ids) :]

        if request.expected_parameter_shapes:
            for layer_name, expected_shape in request.expected_parameter_shapes.items():
                try:
                    param = source.module.get_parameter(layer_name)
                except AttributeError as exc:
                    raise Invalid(f"Expected parameter {layer_name!r} does not exist on this model") from exc
                if list(param.shape) != list(expected_shape):
                    raise Invalid(f"Mismatched subspace/shape for parameter {layer_name!r}")

        total_elements = sum(record.touched_elements for record in cand_records)
        if total_elements > get_settings().max_control_elements:
            raise Invalid("Candidate exceeds the control element budget")

        staged_bytes = 0
        cand_specs = []
        ranks = set()
        for idx, record in enumerate(cand_records):
            values, provenance = load_payload(record), load_provenance(record)
            delta = values["after"].double() - values["before"].double()
            parameter = source.module.get_parameter(record.target_layer)
            staged_bytes += parameter.numel() * parameter.element_size() * 6
            rank = None
            if record.operation == "low_rank_update":
                if provenance.factor_id:
                    from weightforge.transforms.factors import load_factors

                    u, _ = load_factors(provenance.factor_id, source.model_id, record.target_layer)
                    rank = u.shape[1]
                else:
                    rank = len(provenance.u_matrix[0])
                if len(record.shape) != 2 or not 1 <= rank <= min(64, *record.shape):
                    raise Invalid("Control low-rank construction supports rank <=64 and the matrix dimensions")
                ranks.add(rank)
            indices = values["indices"] if "indices" in values else torch.arange(parameter.numel(), dtype=torch.int64)
            coordinates = (
                np.stack(np.unravel_index(indices.numpy(), record.shape), axis=1).tolist() if record.shape else [[]]
            )
            cand_specs.append((idx, record, delta, rank, coordinates, float(delta.norm())))

        if staged_bytes > get_settings().max_control_staging_bytes:
            raise Invalid("Control parameter staging exceeds the configured byte budget")
        evaluations_required = len(request.random_seeds) + 5
        upper = forward_bound(request.protocol)
        if upper * evaluations_required > get_settings().max_control_forward_invocations:
            raise Invalid("Comparison's reserved forward bound exceeds budget; reduce examples or generation length")
        engine = get_evaluation_engine()
        root = evaluation_root()
        if root.exists():
            if (
                sum(bool(re.fullmatch(r"[0-9a-f]{32}\.json", p.name)) for p in root.iterdir()) + evaluations_required
                > get_settings().max_evaluation_reports
            ):
                raise Conflict("Insufficient evaluation report capacity for this comparison")
            if len(list(root.glob("comparison-*.json"))) >= get_settings().max_evaluation_reports:
                raise Conflict("Comparison report capacity reached")
        if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in source.module.modules()):
            raise Invalid("Comparison requires an eval-mode source without external hooks")
        source_evidence = evidence(source, 0)
        state_id = source.state_id
        runs, evaluations = [], []
        counts = ExecutionCounts()
        norm = math.sqrt(sum(spec[5] ** 2 for spec in cand_specs))
        first_record = cand_records[0]
        first_param = source.module.get_parameter(first_record.target_layer)
        worker = None
        no_op_r1 = no_op_r2 = candidate_r2 = False
        error_code = None
        try:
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

            def evaluate(kind, patches=None, seed=None, actual=0.0, matched=True):
                measured = engine.run(
                    EvaluationRequest(model_id=worker.model_id, protocol=request.protocol, use_cache=False, seed=0),
                    _allow_test=_allow_test,
                )
                for field in ExecutionCounts.model_fields:
                    setattr(counts, field, getattr(counts, field) + getattr(measured.request_counts, field))
                patch_list = list(patches) if patches else []
                runs.append(
                    ControlRun(
                        kind=kind,
                        seed=seed,
                        evaluation_id=measured.evaluation_id,
                        state_id=measured.state_id,
                        content_digest=measured.content_digest,
                        delta_l2=actual,
                        norm_matched=matched,
                        patch=patch_list[0] if len(patch_list) == 1 else (patch_list[-1] if patch_list else None),
                        patches=patch_list,
                    )
                )
                evaluations.append(measured)

            evaluate("baseline")
            for record in cand_records:
                manager.replay(worker.model_id, record)
            if worker.verify_state() != source_digest or worker.state_id != state_id:
                raise StateIntegrityError("Isolated candidate does not match the source state")
            evaluate("candidate", cand_records, actual=norm, matched=True)
            for record in reversed(cand_records):
                manager.revert(worker.model_id, record.patch_id)
            no_op_r1 = worker.verify_state("full") == baseline_digest
            evaluate("no_op")
            no_op_r2 = (
                evaluations[0].status == evaluations[2].status == "completed"
                and evaluations[0].panels == evaluations[2].panels
            )
            for record in cand_records:
                manager.replay(worker.model_id, record)
            evaluate("candidate_repeat", cand_records, actual=norm, matched=True)
            candidate_r2 = (
                evaluations[1].status == evaluations[3].status == "completed"
                and evaluations[1].panels == evaluations[3].panels
            )
            for record in reversed(cand_records):
                manager.revert(worker.model_id, record.patch_id)

            def trial(kind, directions, seed):
                applied_records = []
                sq_sum = 0.0
                all_matched = True
                try:
                    for (_, record, _, _, coordinates, intended_norm), direction in zip(cand_specs, directions):
                        manifest = PatchManifest(
                            model_id=worker.model_id,
                            target_layer=record.target_layer,
                            patch_name=f"control-{kind}-{seed}",
                            operation="sparse_edit",
                            indices=coordinates,
                            values=direction.reshape(-1).tolist(),
                        )
                        applied = get_weight_transform_engine()._apply_locked(manifest)
                        active = manager.stack(worker.model_id).patches[-1]
                        applied_records.append(active)
                        sq_sum += applied.delta_norm**2
                        if not norm_matches(applied.delta_norm, intended_norm, request.norm_relative_tolerance):
                            all_matched = False
                    agg_norm = math.sqrt(sq_sum)
                    if not norm_matches(agg_norm, norm, request.norm_relative_tolerance):
                        all_matched = False
                    evaluate(kind, applied_records, seed, agg_norm, matched=all_matched)
                finally:
                    for active in reversed(applied_records):
                        manager.revert(worker.model_id, active.patch_id)
                if worker.verify_state("full") != baseline_digest:
                    raise StateIntegrityError("Control did not restore the declared baseline")

            shuffle_dirs = []
            for idx, _, delta, _, _, _ in cand_specs:
                gen = torch.Generator(device="cpu").manual_seed(request.statistics_seed + idx * 100003)
                shuffle_dirs.append(
                    delta.reshape(-1)[torch.randperm(delta.numel(), generator=gen)].reshape(delta.shape)
                )
            trial("shuffle", shuffle_dirs, request.statistics_seed)
            for seed in request.random_seeds:
                rand_dirs = [
                    random_direction(delta, record.shape, seed + idx * 100003, rank)
                    for idx, record, delta, rank, _, _ in cand_specs
                ]
                trial("random", rand_dirs, seed)
        except Invalid:
            error_code = "control_execution_rejected"
        finally:
            if worker is not None:
                get_model_runtime().unload(worker.model_id)
            if source.verify_state("full") != source_digest or manager.stack(source.model_id) != stack:
                raise StateIntegrityError("Source state or journal changed during isolated comparison")
        ready = (
            no_op_r1
            and no_op_r2
            and candidate_r2
            and all(run.norm_matched for run in runs)
            and all(evaluation.status == "completed" for evaluation in evaluations)
            and len(evaluations) == evaluations_required
            and error_code is None
        )
        claims = [
            decide_claim(request, index, requirement, evaluations, runs, ready)
            if len(evaluations) == evaluations_required
            else StatisticalClaim(
                panel_index=index,
                metric=requirement.metric,
                direction=requirement.direction,
                threshold=requirement.threshold,
                decision="inconclusive",
                reason="Control execution did not complete",
            )
            for index, panel in enumerate(request.protocol.panels)
            for requirement in panel.requirements
        ]
        decisions = [claim.decision for claim in claims if claim.decision != "descriptive"]
        decision = (
            "inconclusive"
            if "inconclusive" in decisions or not ready
            else "rejected"
            if "rejected" in decisions
            else "supported"
            if decisions
            else "descriptive"
        )
        family = request.candidate_count * max(
            1, sum(r.direction != "describe" for p in request.protocol.panels for r in p.requirements)
        )
        result = ComparisonResult(
            comparison_id=uuid.uuid4().hex,
            protocol_digest=comparison_protocol_digest(request),
            request_digest=hashed(request.model_dump()),
            request=request,
            model_id=source.model_id,
            base_fingerprint=source.base_fingerprint,
            source_state_id=state_id,
            source_content_digest=source_digest,
            source_unchanged=True,
            environment={
                **source_evidence["environment"],
                "numpy": np.__version__,
                "comparison_impl": "weightforge-comparison-v1",
            },
            no_op_r1=no_op_r1,
            no_op_r2=no_op_r2,
            candidate_r2=candidate_r2,
            construction_rank=next(iter(ranks)) if len(ranks) == 1 else None,
            addressed_elements=sum(spec[2].numel() for spec in cand_specs),
            status="failed" if error_code else "completed" if ready else "incomplete",
            decision=decision,
            family_size=family,
            counts=counts,
            runs=runs,
            claims=claims,
            limitation="Exploratory statistical support only. Selection counts are self-reported; independent confirmation/test exposure and off-target preservation gates remain 3.4–3.5. No catalog verification. Bootstrap and label-swap inference assume independent declared groups/exchangeability; coverage is approximate.",
            error_code=error_code,
        )
        payload = result.model_dump()
        engine._atomic("comparison-" + result.comparison_id + ".json", {"sha256": hashed(payload), "report": payload})
        return result


@singleton
def get_comparison_service() -> ComparisonService:
    return ComparisonService()
