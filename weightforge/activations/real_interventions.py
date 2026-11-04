"""Causal activation experiments on the same verified module used by inspection and edits."""

import uuid
from dataclasses import dataclass, field

import torch

from weightforge.activations.intervention_metrics import (
    compare_logits,
    resolve_token,
    selected_logits,
    token_metrics,
    token_ref,
)
from weightforge.activations.intervention_schemas import (
    ForwardCounts,
    InterventionRequest,
    InterventionResult,
    SweepRequest,
    SweepResult,
    VectorRequest,
)
from weightforge.activations.intervention_vectors import (
    direction_digest,
    load_direction,
    store_direction,
    validate_direction,
)
from weightforge.activations.real_tracer import TraceInput, capture_forward, model_evidence, prepare_batch
from weightforge.core.errors import Invalid, NotFound
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.structure import activation_tensor


def _count(counts, ids, mask):
    counts.forward_passes += 1
    counts.sequences_processed += ids.shape[0]
    counts.input_tokens_processed += int(mask.sum().item())
    counts.padded_tokens_processed += ids.numel()


def _input(handle, ids):
    values = ids.tolist()
    return TraceInput(token_ids=values, tokens=handle.tokenizer.convert_ids_to_tokens(values))


def _capture(handle, prompts, points, counts):
    ids, mask, lengths = prepare_batch(handle, prompts)
    captured, logits = capture_forward(handle, ids, mask, points)
    _count(counts, ids, mask)
    return ids, mask, lengths, captured, logits


def _pool(captured, lengths):
    return {
        name: torch.cat([tensor[i, :length] for i, length in enumerate(lengths)], dim=0)
        for name, tensor in captured.items()
    }


def _directions(handle, spec, points, counts):
    widths = {handle.config.vocab_size if point == "unembed" else handle.config.hidden_size for point in points}
    if len(widths) != 1:
        raise Invalid("A steering sweep requires hooks with the same activation width")
    width = widths.pop()
    if width > 8192:
        raise Invalid("Direction dimension exceeds 8192; choose a hidden-state hook")
    if spec.vector is not None:
        value = validate_direction(torch.tensor(spec.vector, dtype=torch.float32, device="cpu"), width)
        return {name: value for name in points}, "provided", [], []
    if spec.vector_id is not None:
        info, value = load_direction(handle, spec.vector_id)
        if any(name != info.hook_point for name in points):
            raise Invalid("Stored direction belongs to a different canonical hook")
        return (
            {name: validate_direction(value, width) for name in points},
            "stored",
            info.positive_inputs,
            info.negative_inputs,
        )
    positive_ids, _, positive_lengths, positive, _ = _capture(handle, spec.positive_prompts, points, counts)
    negative_ids, _, negative_lengths, negative, _ = _capture(handle, spec.negative_prompts, points, counts)
    positive, negative = _pool(positive, positive_lengths), _pool(negative, negative_lengths)
    directions = {
        name: validate_direction(
            (positive[name].double().mean(dim=0) - negative[name].double().mean(dim=0)).float(), width
        )
        for name in points
    }
    return (
        directions,
        "difference_of_means",
        [_input(handle, positive_ids[i, :length]) for i, length in enumerate(positive_lengths)],
        [_input(handle, negative_ids[i, :length]) for i, length in enumerate(negative_lengths)],
    )


def create_vector(model_id, request: VectorRequest):
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        handle.verify_state()
        if request.hook_point not in handle.adapter.hook_points(handle.config):
            raise NotFound("Canonical hook point not found")
        counts = ForwardCounts()
        vectors, source, positive, negative = _directions(handle, request, [request.hook_point], counts)
        return store_direction(
            handle, request.hook_point, vectors[request.hook_point], source, positive, negative, counts
        )


@dataclass
class ExperimentContext:
    handle: object
    request: object
    points: list[str]
    ids: torch.Tensor
    mask: torch.Tensor
    length: int
    positions: list[int]
    alignment: list[tuple[int, int]]
    output_position: int
    target: int
    contrast: int | None
    baseline: torch.Tensor
    counts: ForwardCounts
    donor_input: TraceInput | None = None
    donor_output_position: int | None = None
    donor_logits: torch.Tensor | None = None
    donor: dict = field(default_factory=dict)
    references: dict = field(default_factory=dict)
    reference_coordinates: list = field(default_factory=list)
    resamples: dict = field(default_factory=dict)
    directions: dict = field(default_factory=dict)
    direction_source: str | None = None


def _prepare(handle, request, points):
    points = list(dict.fromkeys(points))
    if any(point not in handle.adapter.hook_points(handle.config) for point in points):
        raise NotFound("Canonical hook point not found")
    target = resolve_token(handle, request.target_token_id, request.target_token, required=True)
    contrast = resolve_token(handle, request.contrast_token_id, request.contrast_token)
    if target == contrast:
        raise Invalid("Target and contrast must be different tokens")
    ids, mask, lengths = prepare_batch(handle, [request.prompt])
    length = lengths[0]
    output_position = length - 1 if request.output_position == -1 else request.output_position
    if output_position >= length:
        raise Invalid("Metric output position is outside the prompt")
    positions = request.positions or list(range(length))
    if any(position >= length for position in positions):
        raise Invalid("Intervention position is outside the prompt")
    donor_prepared = None
    alignment = []
    if request.operation == "patch":
        donor_prepared = prepare_batch(handle, [request.donor_prompt])
        donor_length = donor_prepared[2][0]
        if request.position_map is None and donor_length != length:
            raise Invalid("Different prompt lengths require an explicit position_map; no truncation is performed")
        alignment = request.position_map or [(position, position) for position in positions]
        if any(source >= donor_length or target_pos >= length for source, target_pos in alignment):
            raise Invalid("Patch position map is outside donor/recipient token bounds")
        positions = [target_pos for _, target_pos in alignment]
    counts = ForwardCounts()
    early_direction = (
        _directions(handle, request, points, counts)
        if request.operation == "steer" and (request.vector is not None or request.vector_id is not None)
        else None
    )
    captured, logits = capture_forward(handle, ids, mask, points)
    _count(counts, ids, mask)
    context = ExperimentContext(
        handle,
        request,
        points,
        ids,
        mask,
        length,
        positions,
        alignment,
        output_position,
        target,
        contrast,
        selected_logits(logits, output_position),
        counts,
    )
    if donor_prepared is not None:
        donor_ids, donor_mask, donor_lengths = donor_prepared
        context.donor, donor_logits = capture_forward(handle, donor_ids, donor_mask, points)
        _count(counts, donor_ids, donor_mask)
        context.donor_input = _input(handle, donor_ids[0, : donor_lengths[0]])
        source_position = (
            donor_lengths[0] - 1
            if request.output_position == -1
            else next((source for source, recipient in alignment if recipient == output_position), None)
        )
        context.donor_output_position = source_position
        if source_position is not None:
            context.donor_logits = selected_logits(donor_logits, source_position)
    if request.operation in {"mean", "resample"}:
        _, _, ref_lengths, references, _ = _capture(handle, request.reference_prompts, points, counts)
        context.references = _pool(references, ref_lengths)
        context.reference_coordinates = [(b, t) for b, size in enumerate(ref_lengths) for t in range(size)]
        generator = torch.Generator(device="cpu").manual_seed(request.seed)
        samples = torch.randint(len(context.reference_coordinates), (len(positions),), generator=generator).tolist()
        context.resamples = dict(zip(positions, samples))
    if request.operation == "steer":
        context.directions, context.direction_source, _, _ = early_direction or _directions(
            handle, request, points, counts
        )
    # The baseline captures establish shape/resource admission, but no second parameter world is retained.
    del captured
    return context


def _replacement(value, tensor):
    if isinstance(value, torch.Tensor):
        return tensor
    if isinstance(value, tuple):
        return (tensor, *value[1:])
    if isinstance(value, list):
        return [tensor, *value[1:]]
    raise Invalid("Unsupported hook output structure")


def _run(context, point_name, positions):
    handle, request = context.handle, context.request
    point = handle.adapter.hook_points(handle.config)[point_name]
    module = handle.module.get_submodule(point.module_path)
    calls = 0

    def change(value):
        nonlocal calls
        calls += 1
        if calls != 1:
            raise Invalid("Intervention hook executed more than once")
        original = activation_tensor(value)
        if original.ndim != 3 or original.shape[:2] != context.ids.shape:
            raise Invalid("Unsupported intervention activation shape")
        changed = original.clone()
        for position in positions:
            if request.operation == "zero":
                changed[0, position].zero_()
            elif request.operation == "scale":
                changed[0, position] = original[0, position] * request.scale_factor
            elif request.operation == "steer":
                direction = context.directions[point_name].to(device=original.device, dtype=torch.float32)
                changed[0, position] = (original[0, position].float() + request.alpha * direction).to(original.dtype)
            elif request.operation == "mean":
                changed[0, position] = context.references[point_name].double().mean(dim=0).to(original)
            elif request.operation == "resample":
                changed[0, position] = context.references[point_name][context.resamples[position]].to(original)
            elif request.operation == "patch":
                source = next(source for source, recipient in context.alignment if recipient == position)
                changed[0, position] = context.donor[point_name][0, source].to(original)
        if not torch.isfinite(changed).all():
            raise Invalid("Intervention produced non-finite activations")
        return _replacement(value, changed)

    hook = (
        module.register_forward_pre_hook(lambda _module, inputs: change(inputs))
        if point.kind == "pre"
        else module.register_forward_hook(lambda _module, _inputs, output: change(output))
    )
    try:
        with torch.inference_mode():
            logits = handle.module(input_ids=context.ids, attention_mask=context.mask, use_cache=False).logits
        _count(context.counts, context.ids, context.mask)
        if calls != 1:
            raise Invalid("Intervention hook did not execute")
        return selected_logits(logits, context.output_position)
    finally:
        hook.remove()


def intervene(model_id: str, request: InterventionRequest):
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        context = _prepare(handle, request, [request.hook_point])
        logits = _run(context, request.hook_point, context.positions)
        baseline = token_metrics(context.baseline, context.target, context.contrast)
        changed = token_metrics(logits, context.target, context.contrast)
        donor = (
            token_metrics(context.donor_logits, context.target, context.contrast)
            if context.donor_logits is not None
            else None
        )
        kl, top_changes = compare_logits(handle, context.baseline, logits, request.top_k)
        handle.verify_state()
        return InterventionResult(
            request=request,
            experiment_id=uuid.uuid4().hex,
            model_id=model_id,
            state_id=handle.state_id,
            content_digest=digest,
            base_fingerprint=handle.base_fingerprint,
            operation=request.operation,
            hook_point=request.hook_point,
            hook_kind=handle.adapter.hook_points(handle.config)[request.hook_point].kind,
            input=_input(handle, context.ids[0]),
            donor_input=context.donor_input,
            donor_output_position=context.donor_output_position,
            output_position=context.output_position,
            positions=context.positions,
            position_map=context.alignment,
            seed=request.seed,
            resample_coordinates=[(*context.reference_coordinates[context.resamples[p]], p) for p in context.positions]
            if request.operation == "resample"
            else [],
            target=token_ref(handle, context.target),
            contrast=token_ref(handle, context.contrast) if context.contrast is not None else None,
            baseline=baseline,
            intervened=changed,
            donor=donor,
            delta_target_logit=changed.target_logit - baseline.target_logit,
            delta_target_probability=changed.target_probability - baseline.target_probability,
            delta_logit_difference=changed.logit_difference - baseline.logit_difference
            if context.contrast is not None
            else None,
            kl_baseline_to_intervened=kl,
            top_probability_changes=top_changes,
            direction_source=context.direction_source,
            direction_digest=direction_digest(context.directions[request.hook_point])
            if context.direction_source
            else None,
            counts=context.counts,
            **model_evidence(handle),
        )


def sweep_interventions(model_id: str, request: SweepRequest):
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        # Admit the cell budget before any model forward.
        _, _, lengths = prepare_batch(handle, [request.prompt])
        column_count = len(request.position_map or request.positions or range(lengths[0]))
        if len(request.hook_points) * column_count > 256:
            raise Invalid("Sweep exceeds the 256-cell budget")
        context = _prepare(handle, request, request.hook_points)
        baseline = token_metrics(context.baseline, context.target, context.contrast)
        effects = []
        for point in context.points:
            row = []
            for position in context.positions:
                metrics = token_metrics(_run(context, point, [position]), context.target, context.contrast)
                row.append(
                    metrics.logit_difference - baseline.logit_difference
                    if context.contrast is not None
                    else metrics.target_logit - baseline.target_logit
                )
            effects.append(row)
        handle.verify_state()
        return SweepResult(
            request=request,
            experiment_id=uuid.uuid4().hex,
            model_id=model_id,
            state_id=handle.state_id,
            content_digest=digest,
            base_fingerprint=handle.base_fingerprint,
            operation=request.operation,
            hook_points=context.points,
            positions=context.positions,
            effect_metric="delta_logit_difference" if context.contrast is not None else "delta_target_logit",
            effects=effects,
            direction_digests={point: direction_digest(vector) for point, vector in context.directions.items()},
            baseline=baseline,
            target=token_ref(handle, context.target),
            contrast=token_ref(handle, context.contrast) if context.contrast is not None else None,
            counts=context.counts,
            **model_evidence(handle),
        )
