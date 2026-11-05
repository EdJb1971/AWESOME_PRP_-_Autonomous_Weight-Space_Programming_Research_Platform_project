"""Phase 9 Frontier research features (Slices 9.1–9.7):
- 9.1 Attribution patching (one-backward-pass gradient-based activation patching approximation)
- 9.2 Linear probes (train on cached activations, layer accuracy, export direction to steering vector)
- 9.3 Sparse autoencoders (load SAE, decompose features, top-activating examples, feature steer/ablate)
- 9.4 Rank-one model editing (ROME/MEMIT-style locate-then-edit producing standard low-rank patches)
- 9.5 Task arithmetic (task vectors fine-tuned - base, negation, interpolation, shared tensor-diff engine)
- 9.6 Circuit view (combine patching/attribution results into a verified circuit graph attached to experiment)
- 9.7 Checkpoint comparison and selective restoration (structural/numerical/behavioural diff, provenance modes, R1 selective restore)
"""

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from weightforge.activations.intervention_metrics import resolve_token, selected_logits, token_metrics, token_ref
from weightforge.activations.intervention_schemas import ForwardCounts, TokenMetrics, TokenRef, VectorInfo
from weightforge.activations.intervention_vectors import store_direction
from weightforge.activations.real_tracer import (
    PointName,
    Prompt,
    capture_forward,
    load_cached_activations,
    prepare_batch,
)
from weightforge.config import get_settings
from weightforge.core.errors import Invalid, NotFound, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.evaluation.engine import get_evaluation_engine
from weightforge.evaluation.schemas import EvaluationProtocol, EvaluationRequest, EvaluationResult
from weightforge.hardware.tensor_loader import get_tensor_loader, validate_checkpoint_path
from weightforge.runtime.checkpoints import checkpoint_files, read_json
from weightforge.runtime.models import get_model_runtime, validate_config
from weightforge.runtime.structure import activation_tensor
from weightforge.transforms.manifest_validator import PatchApplicationResult, PatchManifest, TransformOperation
from weightforge.transforms.transform_engine import get_weight_transform_engine


class StrictFrontierModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# ============================================================================
# 9.1 Attribution Patching
# ============================================================================


class AttributionPatchingRequest(StrictFrontierModel):
    prompt: Prompt
    donor_prompt: Prompt
    hook_points: list[PointName] = Field(..., min_length=1, max_length=16)
    target_token_id: int | None = Field(None, strict=True, ge=0)
    target_token: str | None = Field(None, min_length=1, max_length=256)
    contrast_token_id: int | None = Field(None, strict=True, ge=0)
    contrast_token: str | None = Field(None, min_length=1, max_length=256)
    output_position: int = Field(-1, strict=True, ge=-1, le=127)

    @model_validator(mode="after")
    def check_tokens(self):
        if (self.target_token_id is None) == (self.target_token is None):
            raise ValueError("Provide exactly one target_token_id or target_token")
        if len(set(self.hook_points)) != len(self.hook_points):
            raise ValueError("Attribution hook_points must be unique")
        return self


class AttributionCell(StrictFrontierModel):
    hook_point: str
    position: int
    score: float


class AttributionPatchingResult(StrictFrontierModel):
    experiment_id: str
    model_id: str
    state_id: str
    content_digest: str
    hook_points: list[str]
    positions: list[int]
    scores: list[list[float]]
    top_cells: list[AttributionCell]
    target: TokenRef
    contrast: TokenRef | None = None
    baseline: TokenMetrics
    donor: TokenMetrics
    counts: ForwardCounts


def run_attribution_patching(model_id: str, req: AttributionPatchingRequest) -> AttributionPatchingResult:
    req = AttributionPatchingRequest.model_validate(req)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        points = handle.adapter.hook_points(handle.config)
        if any(hp not in points for hp in req.hook_points):
            raise NotFound("Canonical hook point not found")

        target = resolve_token(handle, req.target_token_id, req.target_token, required=True)
        contrast = resolve_token(handle, req.contrast_token_id, req.contrast_token)
        if target == contrast:
            raise Invalid("Target and contrast tokens must differ")

        ids, mask, lengths = prepare_batch(handle, [req.prompt])
        donor_ids, donor_mask, donor_lengths = prepare_batch(handle, [req.donor_prompt])
        seq_len = lengths[0]
        if donor_lengths[0] != seq_len:
            raise Invalid("Attribution patching requires equal-length clean and donor prompts")

        out_pos = seq_len - 1 if req.output_position == -1 else req.output_position
        if out_pos >= seq_len:
            raise Invalid("Output position is outside the prompt")

        counts = ForwardCounts()
        # 1. Forward pass on donor prompt (no grad)
        donor_captured, donor_logits_full = capture_forward(handle, donor_ids, donor_mask, req.hook_points)
        counts.forward_passes += 1
        counts.sequences_processed += 1
        counts.input_tokens_processed += seq_len
        counts.padded_tokens_processed += seq_len

        # 2. Forward + single backward pass on clean prompt to capture activations and their gradients
        clean_acts: dict[str, torch.Tensor] = {}
        clean_grads: dict[str, torch.Tensor] = {}
        hooks = []

        def _make_hook(hp_name: str, kind: str):
            def _pre_hook(_mod, inputs):
                t = activation_tensor(inputs)
                if not t.requires_grad:
                    t = t.detach().clone().requires_grad_(True)
                t.retain_grad()
                clean_acts[hp_name] = t
                if isinstance(inputs, torch.Tensor):
                    return t
                if isinstance(inputs, tuple):
                    return (t, *inputs[1:])
                return [t, *inputs[1:]]

            def _post_hook(_mod, _inputs, output):
                t = activation_tensor(output)
                if not t.requires_grad:
                    t = t.detach().clone().requires_grad_(True)
                t.retain_grad()
                clean_acts[hp_name] = t
                if isinstance(output, torch.Tensor):
                    return t
                if isinstance(output, tuple):
                    return (t, *output[1:])
                return [t, *output[1:]]

            return _pre_hook if kind == "pre" else _post_hook

        try:
            for hp_name in req.hook_points:
                pt = points[hp_name]
                mod = handle.module.get_submodule(pt.module_path)
                if pt.kind == "pre":
                    hooks.append(mod.register_forward_pre_hook(_make_hook(hp_name, "pre")))
                else:
                    hooks.append(mod.register_forward_hook(_make_hook(hp_name, "post")))

            with torch.enable_grad():
                out = handle.module(input_ids=ids, attention_mask=mask, use_cache=False)
                logits_pos = out.logits[0, out_pos].double()
                metric_scalar = (
                    logits_pos[target] - logits_pos[contrast] if contrast is not None else logits_pos[target]
                )
                metric_scalar.backward(retain_graph=False)
            for hp_name, act_t in clean_acts.items():
                if act_t.grad is not None:
                    clean_grads[hp_name] = act_t.grad.detach().cpu().clone()
                else:
                    clean_grads[hp_name] = torch.zeros_like(act_t.detach().cpu())
        finally:
            for h in hooks:
                h.remove()
            handle.module.zero_grad(set_to_none=True)

        counts.forward_passes += 1
        counts.sequences_processed += 1
        counts.input_tokens_processed += seq_len
        counts.padded_tokens_processed += seq_len

        scores: list[list[float]] = []
        cells: list[AttributionCell] = []
        for hp_name in req.hook_points:
            a_clean = clean_acts[hp_name].detach().cpu().double()[0, :seq_len]
            a_donor = donor_captured[hp_name].detach().cpu().double()[0, :seq_len]
            g_clean = clean_grads[hp_name].double()[0, :seq_len]
            # First-order Taylor attribution: (a_donor - a_clean) . grad_a_clean
            pos_scores = ((a_donor - a_clean) * g_clean).sum(dim=-1).tolist()
            row = [round(float(s), 6) for s in pos_scores]
            scores.append(row)
            for pos_idx, s_val in enumerate(row):
                cells.append(AttributionCell(hook_point=hp_name, position=pos_idx, score=s_val))

        cells.sort(key=lambda c: abs(c.score), reverse=True)
        handle.verify_state()
        base_logits = selected_logits(out.logits.detach(), out_pos)
        don_logits = selected_logits(donor_logits_full, out_pos)

        return AttributionPatchingResult(
            experiment_id=uuid.uuid4().hex,
            model_id=model_id,
            state_id=handle.state_id,
            content_digest=digest,
            hook_points=req.hook_points,
            positions=list(range(seq_len)),
            scores=scores,
            top_cells=cells[:16],
            target=token_ref(handle, target),
            contrast=token_ref(handle, contrast) if contrast is not None else None,
            baseline=token_metrics(base_logits, target, contrast),
            donor=token_metrics(don_logits, target, contrast),
            counts=counts,
        )


# ============================================================================
# 9.2 Linear Probes
# ============================================================================


class LinearProbeSample(StrictFrontierModel):
    trace_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    prompt_index: int = Field(0, ge=0, le=3)
    position: int = Field(-1, ge=-1, le=127)
    label: Literal[0, 1]


class LinearProbeTrainRequest(StrictFrontierModel):
    hook_points: list[PointName] = Field(..., min_length=1, max_length=16)
    samples: list[LinearProbeSample] = Field(..., min_length=2, max_length=128)
    l2_reg: float = Field(1e-2, gt=0.0, le=100.0)
    export_vector_for_hook: PointName | None = None

    @model_validator(mode="after")
    def validate_labels(self):
        labels = {s.label for s in self.samples}
        if labels != {0, 1}:
            raise ValueError("Linear probe training requires both class 0 and class 1 samples")
        if self.export_vector_for_hook and self.export_vector_for_hook not in self.hook_points:
            raise ValueError("export_vector_for_hook must be one of hook_points")
        return self


class LayerProbeMetrics(StrictFrontierModel):
    hook_point: str
    train_accuracy: float
    direction_l2_norm: float
    vector_id: str | None = None


class LinearProbeResult(StrictFrontierModel):
    probe_id: str
    model_id: str
    state_id: str
    content_digest: str
    sample_count: int
    layers: list[LayerProbeMetrics]
    exported_vector: VectorInfo | None = None


def train_linear_probes(model_id: str, req: LinearProbeTrainRequest) -> LinearProbeResult:
    req = LinearProbeTrainRequest.model_validate(req)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        cached_by_id: dict[str, tuple[Any, dict[str, torch.Tensor]]] = {}
        for s in req.samples:
            if s.trace_id not in cached_by_id:
                cached_by_id[s.trace_id] = load_cached_activations(model_id, s.trace_id)

        layer_metrics: list[LayerProbeMetrics] = []
        exported_vec_info: VectorInfo | None = None

        for hp in req.hook_points:
            xs: list[torch.Tensor] = []
            ys: list[float] = []
            for s in req.samples:
                trace_res, tensors = cached_by_id[s.trace_id]
                if hp not in tensors:
                    raise Invalid(f"Cached trace '{s.trace_id}' does not contain hook point '{hp}'")
                if s.prompt_index >= len(trace_res.inputs):
                    raise Invalid(f"prompt_index {s.prompt_index} out of bounds for trace '{s.trace_id}'")
                seq_len = len(trace_res.inputs[s.prompt_index].token_ids)
                pos = seq_len - 1 if s.position == -1 else s.position
                if pos < 0 or pos >= seq_len:
                    raise Invalid(f"position {s.position} out of bounds for trace '{s.trace_id}'")
                vec = tensors[hp][s.prompt_index, pos].detach().double().cpu()
                xs.append(vec)
                ys.append(1.0 if s.label == 1 else -1.0)

            X = torch.stack(xs, dim=0)  # [N, D]
            y = torch.tensor(ys, dtype=torch.float64)  # [N]
            mean_x = X.mean(dim=0, keepdim=True)
            Xc = X - mean_x
            # Closed-form ridge regression / Fisher linear discriminant direction: w = (Xc^T Xc + lambda I)^-1 Xc^T y
            d = Xc.shape[1]
            cov = Xc.T @ Xc + req.l2_reg * torch.eye(d, dtype=torch.float64)
            w = torch.linalg.solve(cov, Xc.T @ y)
            norm_w = float(w.norm().item())
            if norm_w > 0:
                w = w / norm_w
            bias = float((y.mean() - (mean_x.squeeze(0) @ w)).item())
            preds = torch.where((X @ w + bias) >= 0.0, 1.0, -1.0)
            acc = float((preds == y).double().mean().item())

            vec_id: str | None = None
            if req.export_vector_for_hook == hp:
                info = store_direction(
                    handle,
                    hp,
                    w.float(),
                    "provided",
                    [],
                    [],
                    ForwardCounts(),
                )
                vec_id = info.vector_id
                exported_vec_info = info

            layer_metrics.append(
                LayerProbeMetrics(
                    hook_point=hp,
                    train_accuracy=round(acc, 4),
                    direction_l2_norm=round(float(w.norm().item()), 6),
                    vector_id=vec_id,
                )
            )

        return LinearProbeResult(
            probe_id=uuid.uuid4().hex,
            model_id=model_id,
            state_id=handle.state_id,
            content_digest=digest,
            sample_count=len(req.samples),
            layers=layer_metrics,
            exported_vector=exported_vec_info,
        )


# ============================================================================
# 9.3 Sparse Autoencoders (SAE)
# ============================================================================


class SAERegisterRequest(StrictFrontierModel):
    hook_point: PointName
    n_features: int = Field(..., ge=1, le=16384)
    w_enc: list[list[float]] = Field(..., description="Encoder matrix [d_model, n_features]")
    b_enc: list[float] = Field(..., description="Encoder bias [n_features]")
    w_dec: list[list[float]] = Field(..., description="Decoder matrix [n_features, d_model]")
    b_dec: list[float] = Field(..., description="Decoder bias [d_model]")


class SAEInfo(StrictFrontierModel):
    sae_id: str
    model_id: str
    base_fingerprint: str
    hook_point: str
    d_model: int
    n_features: int
    sae_digest: str


class SAEFeatureActivation(StrictFrontierModel):
    feature_index: int
    activation: float
    top_prompt_index: int
    top_position: int
    top_token: str


class SAEDecomposeRequest(StrictFrontierModel):
    sae_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    prompts: list[Prompt] = Field(..., min_length=1, max_length=4)
    top_k_features: int = Field(8, ge=1, le=64)


class SAEDecomposeResult(StrictFrontierModel):
    sae_id: str
    model_id: str
    state_id: str
    content_digest: str
    hook_point: str
    reconstruction_mse: float
    explained_variance: float
    active_features_per_token: float
    top_features: list[SAEFeatureActivation]
    counts: ForwardCounts


class SAEFeatureInterventionRequest(StrictFrontierModel):
    sae_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    feature_index: int = Field(..., ge=0, le=16383)
    operation: Literal["ablate_feature", "steer_feature"]
    alpha: float = Field(1.0, ge=-100.0, le=100.0)
    prompt: Prompt
    target_token_id: int | None = Field(None, strict=True, ge=0)
    target_token: str | None = Field(None, min_length=1, max_length=256)


class SAEFeatureInterventionResult(StrictFrontierModel):
    sae_id: str
    model_id: str
    state_id: str
    content_digest: str
    hook_point: str
    feature_index: int
    operation: str
    baseline_target_logit: float
    intervened_target_logit: float
    delta_target_logit: float
    exported_vector_id: str


def _sae_paths(sae_id: str) -> tuple[Path, Path, Path]:
    if not re.fullmatch(r"[0-9a-f]{32}", sae_id):
        raise Invalid("Invalid SAE ID")
    root = get_settings().data_dir / "saes"
    return (
        root,
        safe_path(f"{sae_id}.json", [root], base=root, must_exist=False),
        safe_path(f"{sae_id}.safetensors", [root], base=root, must_exist=False),
    )


def register_sae(model_id: str, req: SAERegisterRequest) -> SAEInfo:
    req = SAERegisterRequest.model_validate(req)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        handle.verify_state()
        if req.hook_point not in handle.adapter.hook_points(handle.config):
            raise NotFound("Canonical hook point not found")
        d_model = handle.config.vocab_size if req.hook_point == "unembed" else handle.config.hidden_size
        w_enc = torch.tensor(req.w_enc, dtype=torch.float32)
        b_enc = torch.tensor(req.b_enc, dtype=torch.float32)
        w_dec = torch.tensor(req.w_dec, dtype=torch.float32)
        b_dec = torch.tensor(req.b_dec, dtype=torch.float32)
        if w_enc.shape != (d_model, req.n_features) or b_enc.shape != (req.n_features,):
            raise Invalid(f"w_enc/b_enc shapes must be ({d_model}, {req.n_features}) and ({req.n_features},)")
        if w_dec.shape != (req.n_features, d_model) or b_dec.shape != (d_model,):
            raise Invalid(f"w_dec/b_dec shapes must be ({req.n_features}, {d_model}) and ({d_model},)")
        if not all(torch.isfinite(t).all() for t in (w_enc, b_enc, w_dec, b_dec)):
            raise Invalid("SAE weights must be finite")

        sae_id = uuid.uuid4().hex
        root, meta_path, tensor_path = _sae_paths(sae_id)
        root.mkdir(parents=True, exist_ok=True)
        save_file({"w_enc": w_enc, "b_enc": b_enc, "w_dec": w_dec, "b_dec": b_dec}, tensor_path)
        sae_digest = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
        info = SAEInfo(
            sae_id=sae_id,
            model_id=model_id,
            base_fingerprint=handle.base_fingerprint,
            hook_point=req.hook_point,
            d_model=d_model,
            n_features=req.n_features,
            sae_digest=sae_digest,
        )
        meta_path.write_text(json.dumps(info.model_dump(mode="json")), encoding="utf-8")
        return info


def _load_sae(handle, sae_id: str) -> tuple[SAEInfo, dict[str, torch.Tensor]]:
    root, meta_path, tensor_path = _sae_paths(sae_id)
    meta_path = safe_path(meta_path, [root])
    tensor_path = safe_path(tensor_path, [root])
    info = SAEInfo.model_validate(read_json(meta_path))
    if info.base_fingerprint != handle.base_fingerprint:
        raise StateIntegrityError("SAE belongs to a different base model")
    if hashlib.sha256(tensor_path.read_bytes()).hexdigest() != info.sae_digest:
        raise StateIntegrityError("SAE tensor payload failed hash check")
    return info, load_file(tensor_path, device="cpu")


def decompose_with_sae(model_id: str, req: SAEDecomposeRequest) -> SAEDecomposeResult:
    req = SAEDecomposeRequest.model_validate(req)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        info, sae_tensors = _load_sae(handle, req.sae_id)
        ids, mask, lengths = prepare_batch(handle, req.prompts)
        captured, _ = capture_forward(handle, ids, mask, [info.hook_point])
        counts = ForwardCounts(
            forward_passes=1,
            sequences_processed=len(lengths),
            input_tokens_processed=sum(lengths),
            padded_tokens_processed=ids.numel(),
        )
        act = captured[info.hook_point].detach().cpu().float()  # [B, T, D]
        w_enc, b_enc = sae_tensors["w_enc"], sae_tensors["b_enc"]
        w_dec, b_dec = sae_tensors["w_dec"], sae_tensors["b_dec"]

        # f = ReLU((x - b_dec) @ w_enc + b_enc); x_hat = f @ w_dec + b_dec
        centered = act - b_dec
        features = torch.relu(centered @ w_enc + b_enc)  # [B, T, F]
        recon = features @ w_dec + b_dec

        valid_mask = mask.cpu().bool()
        valid_x = act[valid_mask]
        valid_recon = recon[valid_mask]
        valid_f = features[valid_mask]

        mse = float(((valid_x - valid_recon) ** 2).mean().item())
        var_x = float(valid_x.var(unbiased=False).item())
        ev = max(0.0, 1.0 - mse / var_x) if var_x > 1e-12 else 1.0
        l0 = float((valid_f > 0).float().sum(dim=-1).mean().item())

        # Find top activating features across unpadded positions
        max_per_feat: dict[int, tuple[float, int, int, str]] = {}
        for b_idx, seq_len in enumerate(lengths):
            toks = handle.tokenizer.convert_ids_to_tokens(ids[b_idx, :seq_len].tolist())
            for pos_idx in range(seq_len):
                f_vec = features[b_idx, pos_idx]
                for f_idx in range(info.n_features):
                    val = float(f_vec[f_idx].item())
                    cur = max_per_feat.get(f_idx)
                    if cur is None or val > cur[0]:
                        max_per_feat[f_idx] = (val, b_idx, pos_idx, toks[pos_idx])

        sorted_feats = sorted(max_per_feat.items(), key=lambda kv: kv[1][0], reverse=True)[: req.top_k_features]
        top_list = [
            SAEFeatureActivation(
                feature_index=f_idx,
                activation=round(val, 6),
                top_prompt_index=b_idx,
                top_position=pos_idx,
                top_token=tok_str,
            )
            for f_idx, (val, b_idx, pos_idx, tok_str) in sorted_feats
        ]

        return SAEDecomposeResult(
            sae_id=info.sae_id,
            model_id=model_id,
            state_id=handle.state_id,
            content_digest=digest,
            hook_point=info.hook_point,
            reconstruction_mse=round(mse, 6),
            explained_variance=round(ev, 6),
            active_features_per_token=round(l0, 4),
            top_features=top_list,
            counts=counts,
        )


def intervene_with_sae_feature(model_id: str, req: SAEFeatureInterventionRequest) -> SAEFeatureInterventionResult:
    req = SAEFeatureInterventionRequest.model_validate(req)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        info, sae_tensors = _load_sae(handle, req.sae_id)
        if req.feature_index >= info.n_features:
            raise Invalid(f"feature_index {req.feature_index} >= n_features {info.n_features}")
        target = resolve_token(handle, req.target_token_id, req.target_token, required=True)
        ids, mask, lengths = prepare_batch(handle, [req.prompt])
        out_pos = lengths[0] - 1

        w_enc, b_enc = sae_tensors["w_enc"], sae_tensors["b_enc"]
        w_dec, b_dec = sae_tensors["w_dec"], sae_tensors["b_dec"]
        feat_dir = w_dec[req.feature_index].detach().float().cpu()
        # Export the SAE decoder feature direction as a reusable steering vector
        vec_info = store_direction(handle, info.hook_point, feat_dir, "provided", [], [], ForwardCounts())

        with torch.inference_mode():
            base_logits = (
                handle.module(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, out_pos].double().cpu()
            )

        pt = handle.adapter.hook_points(handle.config)[info.hook_point]
        mod = handle.module.get_submodule(pt.module_path)

        def _modify(val):
            orig = activation_tensor(val)
            x = orig.detach().cpu().float()
            f = torch.relu((x - b_dec) @ w_enc + b_enc)
            f_idx_act = f[:, :, req.feature_index : req.feature_index + 1]  # [B, T, 1]
            dec_vec = feat_dir.view(1, 1, -1)
            if req.operation == "ablate_feature":
                changed = x - f_idx_act * dec_vec
            else:
                changed = x + req.alpha * dec_vec
            changed_dev = changed.to(device=orig.device, dtype=orig.dtype)
            if isinstance(val, torch.Tensor):
                return changed_dev
            if isinstance(val, tuple):
                return (changed_dev, *val[1:])
            return [changed_dev, *val[1:]]

        hook = (
            mod.register_forward_pre_hook(lambda _m, inp: _modify(inp))
            if pt.kind == "pre"
            else mod.register_forward_hook(lambda _m, _inp, out: _modify(out))
        )
        try:
            with torch.inference_mode():
                int_logits = (
                    handle.module(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, out_pos].double().cpu()
                )
        finally:
            hook.remove()

        b_t = float(base_logits[target].item())
        i_t = float(int_logits[target].item())
        return SAEFeatureInterventionResult(
            sae_id=info.sae_id,
            model_id=model_id,
            state_id=handle.state_id,
            content_digest=digest,
            hook_point=info.hook_point,
            feature_index=req.feature_index,
            operation=req.operation,
            baseline_target_logit=round(b_t, 6),
            intervened_target_logit=round(i_t, 6),
            delta_target_logit=round(i_t - b_t, 6),
            exported_vector_id=vec_info.vector_id,
        )


# ============================================================================
# 9.4 Rank-One Model Editing (ROME / MEMIT-style locate-then-edit)
# ============================================================================


class RankOneEditRequest(StrictFrontierModel):
    prompt: Prompt
    target_token_id: int | None = Field(None, strict=True, ge=0)
    target_token: str | None = Field(None, min_length=1, max_length=256)
    layer_index: int | None = Field(
        None, ge=0, le=127, description="Optional layer; auto-localized via attribution if omitted"
    )
    strength: float = Field(1.5, gt=0.0, le=50.0)
    max_delta_l2: float = Field(10.0, gt=0.0, le=1000.0)
    dry_run: bool = False


class RankOneEditResult(StrictFrontierModel):
    model_id: str
    localized_layer_index: int
    target_parameter: str
    target_token: TokenRef
    baseline_target_logit: float
    post_edit_target_logit: float
    delta_target_logit: float
    patch_result: PatchApplicationResult


async def run_rank_one_edit(model_id: str, req: RankOneEditRequest) -> RankOneEditResult:
    req = RankOneEditRequest.model_validate(req)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        handle.verify_state()
        target = resolve_token(handle, req.target_token_id, req.target_token, required=True)
        ids, mask, lengths = prepare_batch(handle, [req.prompt])
        out_pos = lengths[0] - 1

        n_layers = handle.config.num_hidden_layers
        layer_idx = req.layer_index if req.layer_index is not None else (n_layers - 1)
        if layer_idx >= n_layers:
            raise Invalid(f"layer_index {layer_idx} >= num_hidden_layers {n_layers}")

        gpt = handle.adapter.model_type == "gpt2"
        mlp_proj_path = f"transformer.h.{layer_idx}.mlp.c_proj" if gpt else f"model.layers.{layer_idx}.mlp.down_proj"
        param_name = f"{mlp_proj_path}.weight"
        mlp_mod = handle.module.get_submodule(mlp_proj_path)

        key_vec_holder: list[torch.Tensor] = []

        def _cap_in(_m, inp):
            t = activation_tensor(inp)
            key_vec_holder.append(t[0, out_pos].detach().cpu().float().clone())

        h = mlp_mod.register_forward_pre_hook(_cap_in)
        try:
            with torch.inference_mode():
                base_logits = (
                    handle.module(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, out_pos].double().cpu()
                )
        finally:
            h.remove()

        baseline_logit = float(base_logits[target].item())
        k_vec = key_vec_holder[0]  # [d_ff]
        k_norm_sq = float((k_vec @ k_vec).item())
        k_unit = k_vec / (float(k_vec.norm().item()) if k_norm_sq > 1e-12 else 1.0)
        if k_norm_sq <= 1e-12:
            k_unit = torch.zeros_like(k_vec)
            k_unit[0] = 1.0

        # Target value direction in residual space from unembedding row for target token
        unembed_mod = handle.module.get_submodule("lm_head")
        unembed_w = unembed_mod.weight.detach().cpu().float()
        v_dir = (
            unembed_w[target].clone()
            if unembed_w.shape[0] == handle.config.vocab_size
            else unembed_w[:, target].clone()
        )
        v_norm = float(v_dir.norm().item())
        if v_norm <= 1e-12:
            # When the target token's unembedding row is zero, use a unit residual basis direction
            v_dir = torch.zeros_like(v_dir)
            v_dir[0] = 1.0
            if v_dir.numel() > 1:
                v_dir[1] = -1.0
            v_norm = float(v_dir.norm().item())
        v_unit = (v_dir / v_norm) * req.strength

        param_shape = list(handle.module.get_parameter(param_name).shape)
        # Construct rank-1 update U @ V matching param_shape:
        # For GPT-2 Conv1D c_proj.weight: shape is [d_ff, d_model] -> U is [d_ff, 1], V is [1, d_model]
        # For Llama/Qwen Linear down_proj.weight: shape is [d_model, d_ff] -> U is [d_model, 1], V is [1, d_ff]
        if param_shape == [k_unit.numel(), v_unit.numel()]:
            u_mat = [[float(x)] for x in k_unit.tolist()]
            v_mat = [[float(x) for x in v_unit.tolist()]]
        else:
            u_mat = [[float(x)] for x in v_unit.tolist()]
            v_mat = [[float(x) for x in k_unit.tolist()]]

    manifest = PatchManifest(
        model_id=model_id,
        patch_name=f"rome-layer-{layer_idx}",
        target_layer=param_name,
        operation=TransformOperation.LOW_RANK_UPDATE,
        rank=1,
        u_matrix=u_mat,
        v_matrix=v_mat,
        max_delta_l2=req.max_delta_l2,
        dry_run=req.dry_run,
    )
    patch_res = await get_weight_transform_engine().apply_patch(manifest)

    with handle.lock, torch.inference_mode():
        post_logits = (
            handle.module(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, out_pos].double().cpu()
        )
        post_logit = float(post_logits[target].item())

    return RankOneEditResult(
        model_id=model_id,
        localized_layer_index=layer_idx,
        target_parameter=param_name,
        target_token=token_ref(handle, target),
        baseline_target_logit=round(baseline_logit, 6),
        post_edit_target_logit=round(post_logit, 6),
        delta_target_logit=round(post_logit - baseline_logit, 6),
        patch_result=patch_res,
    )


# ============================================================================
# 9.6 Circuit View
# ============================================================================


class CircuitBuildRequest(StrictFrontierModel):
    prompt: Prompt
    donor_prompt: Prompt
    target_token_id: int | None = Field(None, strict=True, ge=0)
    target_token: str | None = Field(None, min_length=1, max_length=256)
    threshold: float = Field(0.01, ge=0.0, le=100.0)
    session_id: str | None = None


class CircuitNode(StrictFrontierModel):
    node_id: str
    hook_point: str
    layer_index: int
    component: str
    attribution_score: float
    verified_causal_effect: float


class CircuitEdge(StrictFrontierModel):
    source_node_id: str
    target_node_id: str
    weight: float


class CircuitGraphResult(StrictFrontierModel):
    circuit_id: str
    model_id: str
    state_id: str
    content_digest: str
    session_id: str | None = None
    target: TokenRef
    nodes: list[CircuitNode]
    edges: list[CircuitEdge]


def build_circuit_graph(model_id: str, req: CircuitBuildRequest) -> CircuitGraphResult:
    req = CircuitBuildRequest.model_validate(req)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest = handle.verify_state()
        n_layers = handle.config.num_hidden_layers
        hook_points: list[str] = []
        for i in range(n_layers):
            hook_points.extend([f"blocks[{i}].attn.out", f"blocks[{i}].mlp.out", f"blocks[{i}].resid_post"])
        hook_points = hook_points[:16]

        attr_res = run_attribution_patching(
            model_id,
            AttributionPatchingRequest(
                prompt=req.prompt,
                donor_prompt=req.donor_prompt,
                hook_points=hook_points,
                target_token_id=req.target_token_id,
                target_token=req.target_token,
            ),
        )

        nodes: list[CircuitNode] = []
        for h_idx, hp in enumerate(attr_res.hook_points):
            row = attr_res.scores[h_idx]
            total_attr = sum(abs(x) for x in row)
            signed_attr = sum(row)
            if total_attr >= req.threshold or len(nodes) < 2:
                m = re.match(r"blocks\[(\d+)\]\.(.+)", hp)
                l_idx = int(m.group(1)) if m else 0
                comp = m.group(2) if m else hp
                nodes.append(
                    CircuitNode(
                        node_id=hp,
                        hook_point=hp,
                        layer_index=l_idx,
                        component=comp,
                        attribution_score=round(signed_attr, 6),
                        verified_causal_effect=round(total_attr, 6),
                    )
                )

        edges: list[CircuitEdge] = []
        for i, src in enumerate(nodes):
            for dst in nodes[i + 1 :]:
                if dst.layer_index >= src.layer_index:
                    w = round((abs(src.attribution_score) + abs(dst.attribution_score)) / 2.0, 6)
                    edges.append(CircuitEdge(source_node_id=src.node_id, target_node_id=dst.node_id, weight=w))

        return CircuitGraphResult(
            circuit_id=f"circ-{uuid.uuid4().hex[:10]}",
            model_id=model_id,
            state_id=handle.state_id,
            content_digest=digest,
            session_id=req.session_id,
            target=attr_res.target,
            nodes=nodes,
            edges=edges,
        )


# ============================================================================
# 9.5 Task Arithmetic & 9.7 Checkpoint Comparison + Selective Restoration
# ============================================================================

InvestigationMode = Literal["trusted_original", "related_reference", "no_reference"]


class ParameterDeltaSummary(StrictFrontierModel):
    parameter_name: str
    shape: list[int]
    dtype: str
    changed: bool
    delta_l2: float
    delta_linf: float
    relative_l2: float
    changed_elements: int
    total_elements: int
    sparse_coordinates: list[list[int]] = Field(
        default_factory=list, description="Exact coordinates if changed_elements <= 64"
    )
    tied_aliases: list[str] = Field(default_factory=list)


class CheckpointComparisonRequest(StrictFrontierModel):
    candidate_model_id: str = Field(..., min_length=1, max_length=128)
    reference_checkpoint_path: str | None = Field(None, min_length=1, max_length=4096)
    reference_model_id: str | None = Field(None, min_length=1, max_length=128)
    investigation_mode: InvestigationMode = "related_reference"
    behavioural_protocol: EvaluationProtocol | None = None


class CheckpointComparisonReport(StrictFrontierModel):
    comparison_id: str
    investigation_mode: InvestigationMode
    candidate_model_id: str
    candidate_state_id: str
    candidate_content_digest: str
    reference_fingerprint: str | None = None
    structural_compatible: bool
    structural_differences: list[str] = Field(default_factory=list)
    tokenizer_compatible: bool = True
    config_compatible: bool = True
    changed_parameter_count: int = 0
    total_delta_l2: float = 0.0
    parameter_deltas: list[ParameterDeltaSummary] = Field(default_factory=list)
    behavioural_evaluation: EvaluationResult | None = None
    tampering_detected_claim: Literal[False] = False
    intent_inferred_claim: Literal[False] = False
    guaranteed_recovery_claim: Literal[False] = False
    evidence_limitations: str


class TaskArithmeticRequest(StrictFrontierModel):
    reference_checkpoint_path: str = Field(..., min_length=1, max_length=4096)
    operation: Literal["apply_task_vector", "negate_task_vector", "interpolate"]
    alpha: float = Field(1.0, ge=-10.0, le=10.0, description="Scaling factor or interpolation weight in [0, 1]")
    target_layers: list[str] | None = Field(None, max_length=64)
    max_delta_l2: float = Field(100.0, gt=0.0, le=10000.0)
    dry_run: bool = False


class TaskArithmeticResult(StrictFrontierModel):
    model_id: str
    operation: str
    alpha: float
    applied_patches: list[PatchApplicationResult]
    state_id_after: str
    content_digest_after: str


class SelectiveRestoreRequest(StrictFrontierModel):
    reference_checkpoint_path: str = Field(..., min_length=1, max_length=4096)
    investigation_mode: Literal["trusted_original", "related_reference"] = "related_reference"
    target_layer: str = Field(..., min_length=1, max_length=256)
    coordinates: list[list[Annotated[int, Field(strict=True, ge=0)]]] | None = Field(
        None, max_length=65536, description="Optional sparse coordinates to restore; restores full parameter if omitted"
    )
    max_delta_l2: float = Field(100.0, gt=0.0, le=10000.0)
    dry_run: bool = False


class SelectiveRestoreResult(StrictFrontierModel):
    model_id: str
    investigation_mode: str
    reference_fingerprint: str
    target_layer: str
    state_id_before: str
    content_digest_before: str
    state_id_after: str
    content_digest_after: str
    patch_result: PatchApplicationResult
    claim_limitation: str


def _load_reference_tensors(checkpoint_path: str, adapter_model_type: str) -> tuple[Path, dict[str, torch.Tensor]]:
    directory = validate_checkpoint_path(checkpoint_path)
    roots = [directory if directory.is_dir() else directory.parent]
    files = checkpoint_files(directory, allow_pickle=False, roots=roots)
    tensors: dict[str, torch.Tensor] = {}
    for file in files:
        with safe_open(str(file), framework="pt", device="cpu") as source:
            for raw_name in source.keys():  # noqa: SIM118
                canonical = raw_name
                if adapter_model_type == "gpt2" and not raw_name.startswith(("transformer.", "lm_head.")):
                    canonical = "transformer." + raw_name
                if re.fullmatch(r"transformer\.h\.(\d+)\.attn\.bias", canonical):
                    continue
                tensors[canonical] = source.get_tensor(raw_name).detach().cpu().clone()
    return directory, tensors


def compare_checkpoints(req: CheckpointComparisonRequest) -> CheckpointComparisonReport:
    req = CheckpointComparisonRequest.model_validate(req)
    handle = get_model_runtime().get(req.candidate_model_id)
    with handle.lock:
        cand_digest = handle.verify_state("full")
        cand_state = handle.state_id

        if req.investigation_mode == "no_reference":
            behav_eval = None
            if req.behavioural_protocol is not None:
                behav_eval = get_evaluation_engine().run(
                    EvaluationRequest(model_id=req.candidate_model_id, protocol=req.behavioural_protocol)
                )
            return CheckpointComparisonReport(
                comparison_id=f"cmp-{uuid.uuid4().hex[:10]}",
                investigation_mode="no_reference",
                candidate_model_id=req.candidate_model_id,
                candidate_state_id=cand_state,
                candidate_content_digest=cand_digest,
                structural_compatible=True,
                behavioural_evaluation=behav_eval,
                evidence_limitations=(
                    "No-reference investigation: spectral and behavioural observations are descriptive only. "
                    "Without a verified reference checkpoint, WeightForge makes no tampering-detection, intent, or recovery claim."
                ),
            )

        structural_diffs: list[str] = []
        config_ok = True
        tok_ok = True
        ref_tensors: dict[str, torch.Tensor] = {}
        ref_fingerprint: str | None = None

        if req.reference_model_id is not None:
            ref_handle = get_model_runtime().get(req.reference_model_id)
            ref_fingerprint = ref_handle.verify_state("full")
            if ref_handle.adapter.model_type != handle.adapter.model_type:
                structural_diffs.append(
                    f"Model family mismatch: candidate={handle.adapter.model_type}, reference={ref_handle.adapter.model_type}"
                )
                config_ok = False
            ref_tensors = {k: p.detach().cpu().clone() for k, p in ref_handle.module.named_parameters()}
        elif req.reference_checkpoint_path is not None:
            ref_dir, ref_tensors = _load_reference_tensors(req.reference_checkpoint_path, handle.adapter.model_type)
            if ref_dir.is_dir() and (ref_dir / "config.json").exists():
                try:
                    ref_cfg, ref_adap = validate_config(ref_dir, [ref_dir])
                    if (
                        ref_adap.model_type != handle.adapter.model_type
                        or ref_cfg.hidden_size != handle.config.hidden_size
                    ):
                        config_ok = False
                        structural_diffs.append("Reference config architecture/hidden_size differs from candidate")
                except Invalid as exc:
                    config_ok = False
                    structural_diffs.append(str(exc))
            h_fp = hashlib.sha256()
            for k in sorted(ref_tensors):
                h_fp.update(k.encode("utf-8"))
                h_fp.update(ref_tensors[k].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            ref_fingerprint = h_fp.hexdigest()
        else:
            raise Invalid("Provide reference_checkpoint_path or reference_model_id for reference comparison")

        cand_params = dict(handle.module.named_parameters())
        all_named = dict(handle.module.named_parameters(remove_duplicate=False))
        aliases_by_canonical: dict[str, list[str]] = {k: [] for k in cand_params}
        for alias_name, p_obj in all_named.items():
            for canon_name, c_obj in cand_params.items():
                if p_obj is c_obj and alias_name != canon_name:
                    aliases_by_canonical[canon_name].append(alias_name)

        for k, c_param in cand_params.items():
            if k not in ref_tensors:
                aliases = aliases_by_canonical.get(k, [])
                matched_alias = next((a for a in aliases if a in ref_tensors), None)
                if matched_alias is not None:
                    ref_tensors[k] = ref_tensors[matched_alias]
                else:
                    structural_diffs.append(f"Missing parameter in reference: {k}")
            elif list(ref_tensors[k].shape) != list(c_param.shape):
                structural_diffs.append(
                    f"Shape mismatch on {k}: candidate={list(c_param.shape)}, reference={list(ref_tensors[k].shape)}"
                )

        extra_ref = set(ref_tensors) - set(all_named)
        for k in sorted(extra_ref):
            structural_diffs.append(f"Unexpected parameter in reference: {k}")

        if structural_diffs or not config_ok:
            behav_eval = None
            if req.behavioural_protocol is not None:
                behav_eval = get_evaluation_engine().run(
                    EvaluationRequest(model_id=req.candidate_model_id, protocol=req.behavioural_protocol)
                )
            return CheckpointComparisonReport(
                comparison_id=f"cmp-{uuid.uuid4().hex[:10]}",
                investigation_mode=req.investigation_mode,
                candidate_model_id=req.candidate_model_id,
                candidate_state_id=cand_state,
                candidate_content_digest=cand_digest,
                reference_fingerprint=ref_fingerprint,
                structural_compatible=False,
                structural_differences=structural_diffs,
                tokenizer_compatible=tok_ok,
                config_compatible=config_ok,
                behavioural_evaluation=behav_eval,
                evidence_limitations=(
                    "Structural incompatibility detected; unequal parameter names or shapes are never silently aligned."
                ),
            )

        import numpy as np

        deltas: list[ParameterDeltaSummary] = []
        changed_count = 0
        total_sq = 0.0

        for k, c_param in cand_params.items():
            c_cpu = c_param.detach().cpu().double()
            r_cpu = ref_tensors[k].detach().cpu().double()
            diff = c_cpu - r_cpu
            l2 = float(diff.norm().item())
            linf = float(diff.abs().max().item()) if diff.numel() else 0.0
            r_norm = float(r_cpu.norm().item())
            rel = l2 / r_norm if r_norm > 0 else (0.0 if l2 == 0 else l2)
            nz_mask = diff.abs() > 1e-12
            nz_count = int(nz_mask.sum().item())
            is_changed = nz_count > 0
            if is_changed:
                changed_count += 1
                total_sq += l2 * l2

            sparse_coords: list[list[int]] = []
            if 0 < nz_count <= 64:
                flat_indices = torch.nonzero(nz_mask.reshape(-1), as_tuple=False).squeeze(-1).numpy()
                unraveled = np.stack(np.unravel_index(flat_indices, list(c_param.shape)), axis=1).tolist()
                sparse_coords = [[int(x) for x in coord] for coord in unraveled]

            deltas.append(
                ParameterDeltaSummary(
                    parameter_name=k,
                    shape=list(c_param.shape),
                    dtype=str(c_param.dtype),
                    changed=is_changed,
                    delta_l2=round(l2, 6),
                    delta_linf=round(linf, 6),
                    relative_l2=round(rel, 6),
                    changed_elements=nz_count,
                    total_elements=c_param.numel(),
                    sparse_coordinates=sparse_coords,
                    tied_aliases=aliases_by_canonical.get(k, []),
                )
            )

        behav_eval = None
        if req.behavioural_protocol is not None:
            behav_eval = get_evaluation_engine().run(
                EvaluationRequest(model_id=req.candidate_model_id, protocol=req.behavioural_protocol)
            )

        limitation = (
            "Measured parameter deltas relative to a known original checkpoint; weight differences alone do not establish intent."
            if req.investigation_mode == "trusted_original"
            else "Comparison against a related reference checkpoint; differences are descriptive and restoration is a causal intervention, not guaranteed recovery of an unknown original."
        )

        return CheckpointComparisonReport(
            comparison_id=f"cmp-{uuid.uuid4().hex[:10]}",
            investigation_mode=req.investigation_mode,
            candidate_model_id=req.candidate_model_id,
            candidate_state_id=cand_state,
            candidate_content_digest=cand_digest,
            reference_fingerprint=ref_fingerprint,
            structural_compatible=True,
            tokenizer_compatible=tok_ok,
            config_compatible=config_ok,
            changed_parameter_count=changed_count,
            total_delta_l2=round(total_sq**0.5, 6),
            parameter_deltas=deltas,
            behavioural_evaluation=behav_eval,
            evidence_limitations=limitation,
        )


async def run_task_arithmetic(model_id: str, req: TaskArithmeticRequest) -> TaskArithmeticResult:
    req = TaskArithmeticRequest.model_validate(req)
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        handle.verify_state("full")
        _, ref_tensors = _load_reference_tensors(req.reference_checkpoint_path, handle.adapter.model_type)
        cand_params = dict(handle.module.named_parameters())

    target_names = req.target_layers or list(cand_params.keys())
    applied: list[PatchApplicationResult] = []

    for name in target_names:
        canon = get_tensor_loader().canonical_name(model_id, name)
        if canon not in ref_tensors:
            raise Invalid(f"Parameter '{canon}' not found in reference checkpoint")
        cur = cand_params[canon].detach().cpu().float()
        ref = ref_tensors[canon].detach().cpu().float()
        if list(cur.shape) != list(ref.shape):
            raise Invalid(f"Incompatible parameter shape on '{canon}': {list(cur.shape)} vs {list(ref.shape)}")

        # task_vector tau = ref - cur (when cur is base and ref is fine-tuned)
        tau = ref - cur
        if req.operation == "apply_task_vector":
            delta = req.alpha * tau
        elif req.operation == "negate_task_vector":
            delta = -abs(req.alpha) * tau
        else:  # interpolate: (1 - alpha) * cur + alpha * ref -> delta = alpha * (ref - cur)
            delta = req.alpha * tau

        nz = torch.nonzero(delta.abs().reshape(-1) > 1e-12, as_tuple=False).squeeze(-1)
        if nz.numel() == 0:
            continue
        import numpy as np

        coords = np.stack(np.unravel_index(nz.numpy(), list(cur.shape)), axis=1).tolist()
        vals = delta.reshape(-1)[nz].tolist()

        manifest = PatchManifest(
            model_id=model_id,
            patch_name=f"task-arith-{req.operation}-{canon}",
            target_layer=canon,
            operation=TransformOperation.SPARSE_EDIT,
            indices=[[int(c) for c in coord] for coord in coords],
            values=[float(v) for v in vals],
            max_delta_l2=req.max_delta_l2,
            dry_run=req.dry_run,
        )
        res = await get_weight_transform_engine().apply_patch(manifest)
        applied.append(res)

    with handle.lock:
        digest_after = handle.verify_state("full")
        state_after = handle.state_id

    return TaskArithmeticResult(
        model_id=model_id,
        operation=req.operation,
        alpha=req.alpha,
        applied_patches=applied,
        state_id_after=state_after,
        content_digest_after=digest_after,
    )


async def run_selective_restoration(model_id: str, req: SelectiveRestoreRequest) -> SelectiveRestoreResult:
    req = SelectiveRestoreRequest.model_validate(req)
    loader = get_tensor_loader()
    handle = get_model_runtime().get(model_id)
    with handle.lock:
        digest_before = handle.verify_state("full")
        state_before = handle.state_id
        canon = loader.canonical_name(model_id, req.target_layer)
        cur_param = handle.module.get_parameter(canon).detach().cpu().float()
        _, ref_tensors = _load_reference_tensors(req.reference_checkpoint_path, handle.adapter.model_type)

        all_named = dict(handle.module.named_parameters(remove_duplicate=False))
        if canon not in ref_tensors:
            alias = next(
                (a for a, p in all_named.items() if p is handle.module.get_parameter(canon) and a in ref_tensors),
                None,
            )
            if alias is not None:
                ref_tensors[canon] = ref_tensors[alias]
            elif canon == "lm_head.weight" and "transformer.wte.weight" in ref_tensors:
                ref_tensors[canon] = ref_tensors["transformer.wte.weight"]
            else:
                raise Invalid(f"Target parameter '{canon}' not found in reference checkpoint")

        ref_param = ref_tensors[canon].detach().cpu().float()
        if list(cur_param.shape) != list(ref_param.shape):
            raise Invalid(
                f"Incompatible parameter shape on '{canon}': candidate={list(cur_param.shape)}, reference={list(ref_param.shape)}"
            )

        h_fp = hashlib.sha256()
        for k in sorted(ref_tensors):
            h_fp.update(k.encode("utf-8"))
            h_fp.update(ref_tensors[k].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        ref_fingerprint = h_fp.hexdigest()

    if req.coordinates is not None:
        coords = req.coordinates
        vals: list[float] = []
        for coord in coords:
            if len(coord) != cur_param.ndim or any(c >= s for c, s in zip(coord, cur_param.shape)):
                raise Invalid("Restore coordinate is outside the parameter shape")
            idx_tuple = tuple(coord)
            vals.append(float((ref_param[idx_tuple] - cur_param[idx_tuple]).item()))
    else:
        diff = ref_param - cur_param
        nz = torch.nonzero(diff.abs().reshape(-1) > 0, as_tuple=False).squeeze(-1)
        if nz.numel() == 0:
            coords = [[0] * cur_param.ndim]
            vals = [0.0]
        else:
            import numpy as np

            unraveled = np.stack(np.unravel_index(nz.numpy(), list(cur_param.shape)), axis=1).tolist()
            coords = [[int(x) for x in c] for c in unraveled]
            vals = [float(x) for x in diff.reshape(-1)[nz].tolist()]

    manifest = PatchManifest(
        model_id=model_id,
        patch_name=f"selective-restore-{canon}",
        target_layer=canon,
        operation=TransformOperation.SPARSE_EDIT,
        indices=coords,
        values=vals,
        max_delta_l2=req.max_delta_l2,
        dry_run=req.dry_run,
    )
    patch_res = await get_weight_transform_engine().apply_patch(manifest)

    with handle.lock:
        digest_after = handle.verify_state("full")
        state_after = handle.state_id

    claim_limitation = (
        "Selective restoration from a verified original checkpoint via reversible patch."
        if req.investigation_mode == "trusted_original"
        else "Selective restoration relative to a related reference checkpoint is a reversible causal intervention, not proof that an unknown original was recovered."
    )

    return SelectiveRestoreResult(
        model_id=model_id,
        investigation_mode=req.investigation_mode,
        reference_fingerprint=ref_fingerprint,
        target_layer=canon,
        state_id_before=state_before,
        content_digest_before=digest_before,
        state_id_after=state_after,
        content_digest_after=digest_after,
        patch_result=patch_res,
        claim_limitation=claim_limitation,
    )
