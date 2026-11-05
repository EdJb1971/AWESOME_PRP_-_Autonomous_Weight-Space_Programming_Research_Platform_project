"""CPU fp32 edit preparation, post-cast budgets and transactional publication."""

import torch
from starlette.concurrency import run_in_threadpool

from weightforge.config import get_settings
from weightforge.core.errors import Invalid
from weightforge.core.singletons import singleton
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.runtime.digests import combine_leaves, parameter_digest
from weightforge.transforms.manifest_validator import (
    PatchApplicationResult,
    PatchManifest,
    TransformOperation,
    categorize_transformation,
)
from weightforge.transforms.rollback_manager import get_rollback_manager


class WeightTransformEngine:
    def __init__(self):
        self.loader = get_tensor_loader()
        self.rollback_manager = get_rollback_manager()

    def _construct_delta_tensor(self, manifest, current):
        """Small inline factors stay supported; larger factors use verified upload handles."""
        if manifest.factor_id:
            from weightforge.transforms.factors import load_factors

            u, v = load_factors(manifest.factor_id, manifest.model_id, manifest.target_layer)
        else:
            u_values, v_values = manifest.u_matrix, manifest.v_matrix
            if len(u_values[0]) != len(v_values):
                raise Invalid("Inner dimension mismatch for low-rank matrices")
            if current.ndim != 2 or (len(u_values), len(v_values[0])) != tuple(current.shape):
                raise Invalid("Low-rank product shape differs from target parameter")
            if manifest.rank is not None and len(v_values) != manifest.rank:
                raise Invalid("Rank mismatch for low-rank matrices")
            u = torch.tensor(u_values, dtype=torch.float32, device="cpu")
            v = torch.tensor(v_values, dtype=torch.float32, device="cpu")
        if manifest.rank is not None and u.shape[1] != manifest.rank:
            raise Invalid("Rank mismatch for uploaded factors")
        if not torch.isfinite(u).all() or not torch.isfinite(v).all():
            raise Invalid("Non-finite low-rank factors")
        return u.float() @ v.float()

    def _prepare_candidate(self, manifest, current):
        indices = None
        if manifest.operation == TransformOperation.SPARSE_EDIT:
            updates = {}
            for coordinate, value in zip(manifest.indices, manifest.values):
                if len(coordinate) != current.ndim or any(c >= size for c, size in zip(coordinate, current.shape)):
                    raise Invalid("Sparse coordinate is outside the parameter shape")
                flat = 0
                for coordinate_value, size in zip(coordinate, current.shape):
                    flat = flat * size + coordinate_value
                updates[flat] = value
            indices = torch.tensor(sorted(updates), dtype=torch.int64, device="cpu")
            delta = torch.tensor([updates[i] for i in sorted(updates)], dtype=torch.float32, device="cpu")
        elif manifest.operation in {TransformOperation.ROW_EDIT, TransformOperation.COLUMN_EDIT}:
            if current.ndim != 2:
                raise Invalid("Row/column edits require a matrix parameter")
            rows, columns = current.shape
            row_edit = manifest.operation == TransformOperation.ROW_EDIT
            bound, width = (rows, columns) if row_edit else (columns, rows)
            if any(index >= bound for index in manifest.axis_indices):
                raise Invalid("Row/column index is outside the parameter shape")
            count = len(manifest.axis_indices) * width
            if count > 65536:
                raise Invalid("Row/column edit exceeds the 65536 addressed-element cap")
            if len(manifest.values) not in {1, count}:
                raise Invalid(f"Row/column edit requires one broadcast delta or {count} flat delta values")
            flat = [
                row * columns + col
                for index in manifest.axis_indices
                for row, col in (
                    [(index, j) for j in range(columns)] if row_edit else [(j, index) for j in range(rows)]
                )
            ]
            indices = torch.tensor(flat, dtype=torch.int64, device="cpu")
            delta_values = manifest.values * count if len(manifest.values) == 1 else manifest.values
            delta = torch.tensor(delta_values, dtype=torch.float32, device="cpu")
        if indices is not None:
            if indices.numel() * (8 + 2 * current.element_size()) > get_settings().max_patch_blob_bytes:
                raise Invalid("Sparse patch exceeds its stored-value byte budget")
            before = current.reshape(-1)[indices]
            intended = before.float() + delta
            after = intended.to(current.dtype)
            candidate = current.clone()
            candidate.reshape(-1)[indices] = after
        else:
            if current.numel() * current.element_size() * 2 > get_settings().max_patch_blob_bytes:
                raise Invalid("Dense patch exceeds its stored-value byte budget")
            before = current
            if manifest.operation == TransformOperation.LOW_RANK_UPDATE:
                intended = current.float() + self._construct_delta_tensor(manifest, current)
            elif manifest.operation == TransformOperation.SCALAR_SCALE:
                scale = manifest.scale_factor if manifest.scale_factor is not None else manifest.values[0]
                intended = current.float() * scale
            else:
                raise Invalid("Unsupported transform operation")
            after = intended.to(current.dtype)
            candidate = after
        if not torch.isfinite(intended).all() or not torch.isfinite(after).all():
            raise Invalid("Transform produced non-finite values")
        realised = after.double() - before.double()
        rounding = after.double() - intended.double()
        l2 = float(realised.norm())
        baseline_norm = float(current.double().norm())
        relative = l2 / baseline_norm if baseline_norm else (0.0 if l2 == 0 else None)
        stats = {
            "delta_norm": l2,
            "delta_linf": float(realised.abs().max()),
            "intended_delta_norm": float((intended.double() - before.double()).norm()),
            "rounding_l2": float(rounding.norm()),
            "rounding_linf": float(rounding.abs().max()),
            "relative_norm": relative,
            "baseline_norm": baseline_norm,
            "touched_elements": before.numel(),
            "changed_elements": int(torch.count_nonzero(realised)),
        }
        violations = []
        for limit_name, metric_name in [
            ("max_delta_l2", "delta_norm"),
            ("max_delta_linf", "delta_linf"),
            ("max_touched_elements", "touched_elements"),
            ("max_relative_norm", "relative_norm"),
        ]:
            limit = getattr(manifest, limit_name)
            if limit is not None and (stats[metric_name] is None or stats[metric_name] > limit):
                violations.append(limit_name)
        return candidate, indices, stats, violations

    async def apply_patch(self, manifest: PatchManifest) -> PatchApplicationResult:
        return await run_in_threadpool(self._apply_locked, manifest)

    def _apply_locked(self, manifest):
        if not torch.are_deterministic_algorithms_enabled():
            raise Invalid("Weight edits require torch.use_deterministic_algorithms(True)")
        with (
            self.loader.model_lock(manifest.model_id),
            self.loader.parameter_lock(manifest.model_id, manifest.target_layer),
        ):
            current = self.loader.load_tensor_slice(manifest.model_id, manifest.target_layer)
            name = self.loader.canonical_name(manifest.model_id, manifest.target_layer)
            self.rollback_manager._verify(manifest.model_id, name, current)
            if current.ndim > 8:
                raise Invalid("Weight edits support parameters with at most eight dimensions")
            if current.dtype not in {torch.float32, torch.float16, torch.bfloat16} or not torch.isfinite(current).all():
                raise Invalid("Weight edits require finite fp32, fp16 or bf16 parameters")
            handle = self.loader.runtime_handle(manifest.model_id)
            state_id = handle.state_id if handle else None
            digest = handle.expected_digest if handle else None
            try:
                candidate, indices, stats, violations = self._prepare_candidate(manifest, current)
            except (RuntimeError, TypeError, IndexError, OverflowError) as exc:
                raise Invalid("Invalid edit dimensions or values") from exc

            q_bits = getattr(current, "_wf_q_bits", None)
            requantised = False
            quantisation_error_l2 = 0.0
            quantisation_warning: str | None = None
            if q_bits in {"8bit", "4bit"}:
                from weightforge.runtime.quantization import attach_quantized_metadata, quantize_tensor_representation

                unquantised_candidate = candidate.clone()
                q_packed, q_scales, q_deq = quantize_tensor_representation(unquantised_candidate, q_bits)
                quantisation_error_l2 = float((q_deq.double() - unquantised_candidate.double()).norm().item())
                candidate = q_deq
                attach_quantized_metadata(candidate, q_packed, q_scales, q_bits)
                # Store full dense pre/post quantized representations so revert restores packed weights + scales bit-identically (R1)
                indices = None
                requantised = True
                quantisation_warning = (
                    f"Edit applied to dequantised copy and re-quantised to {q_bits} "
                    f"(quantisation_error_l2={quantisation_error_l2:.6f}); R1 covers re-quantised packed weights and scales."
                )
            category = categorize_transformation(manifest, list(current.shape)).value
            projected = None
            if handle:
                leaves = dict(handle.parameter_hashes)
                target = handle.module.get_parameter(name)
                leaf = parameter_digest(candidate)
                for alias, parameter in handle.module.named_parameters(remove_duplicate=False):
                    if parameter is target:
                        leaves[alias] = leaf
                projected = combine_leaves(leaves)
            if violations and not manifest.dry_run:
                raise Invalid("Realised edit exceeds budget limit: " + ", ".join(violations))
            baseline = self.loader.load_baseline_tensor(manifest.model_id, name)
            raw_hash = self.loader.compute_tensor_sha256
            patch_id = None
            if not manifest.dry_run:
                record, _ = self.rollback_manager.apply_values(manifest, candidate, indices, category)
                patch_id = record.patch_id
            return PatchApplicationResult(
                patch_id=patch_id,
                baseline_hash=raw_hash(baseline),
                patched_hash=raw_hash(candidate),
                category=category,
                budget_cleared=not violations,
                budget_violations=violations,
                dry_run=manifest.dry_run,
                committed=not manifest.dry_run,
                pre_patch_hash=raw_hash(current),
                evaluated_state_id=state_id,
                evaluated_content_digest=digest,
                state_id=handle.state_id if handle else None,
                content_digest=handle.expected_digest if handle else None,
                candidate_content_digest=projected,
                requantised=requantised,
                quantisation_error_l2=quantisation_error_l2,
                quantisation_warning=quantisation_warning,
                **stats,
            )


@singleton
def get_weight_transform_engine() -> WeightTransformEngine:
    return WeightTransformEngine()
