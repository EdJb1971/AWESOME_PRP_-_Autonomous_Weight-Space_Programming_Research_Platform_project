import logging
import math

import torch
from starlette.concurrency import run_in_threadpool

from weightforge.config import get_settings
from weightforge.core.errors import Invalid
from weightforge.core.singletons import singleton
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.transforms.manifest_validator import (
    PatchApplicationResult,
    PatchManifest,
    TransformOperation,
    categorize_transformation,
)
from weightforge.transforms.rollback_manager import get_rollback_manager

logger = logging.getLogger(__name__)


class WeightTransformEngine:
    """In-memory declarative weight modifications with SHA-256 verification and rollback registration."""

    def __init__(self):
        self.loader = get_tensor_loader()
        self.guard = get_memory_guard()
        self.rollback_manager = get_rollback_manager()

    def _construct_delta_tensor(self, manifest: PatchManifest, current_tensor: torch.Tensor) -> torch.Tensor:
        target_shape = current_tensor.shape
        dtype = current_tensor.dtype
        delta = torch.zeros(target_shape, dtype=dtype, device="cpu")

        if manifest.operation == TransformOperation.SPARSE_EDIT:
            assert manifest.indices is not None and manifest.values is not None
            for idx, val in zip(manifest.indices, manifest.values):
                if len(idx) != len(target_shape):
                    raise Invalid(f"Index dimension {len(idx)} does not match tensor rank {len(target_shape)}")
                for d, i in enumerate(idx):
                    if i < 0 or i >= target_shape[d]:
                        raise Invalid(f"Index {idx} out of bounds for shape {list(target_shape)}")
                tup_idx = tuple(idx)
                delta[tup_idx] = float(val)

        elif manifest.operation == TransformOperation.LOW_RANK_UPDATE:
            assert manifest.u_matrix is not None and manifest.v_matrix is not None
            u_cols = len(manifest.u_matrix[0]) if manifest.u_matrix else 0
            v_rows = len(manifest.v_matrix)
            if u_cols != v_rows:
                raise Invalid(f"Inner dimension mismatch for low-rank matrices: U cols ({u_cols}) != V rows ({v_rows})")
            if manifest.rank is not None and (u_cols != manifest.rank or v_rows != manifest.rank):
                raise Invalid(f"Rank mismatch: declared {manifest.rank} but U cols is {u_cols} and V rows is {v_rows}")

            u = torch.tensor(manifest.u_matrix, dtype=dtype, device="cpu")
            v = torch.tensor(manifest.v_matrix, dtype=dtype, device="cpu")
            mat_delta = torch.matmul(u, v)
            if mat_delta.shape != target_shape:
                if mat_delta.numel() == delta.numel():
                    mat_delta = mat_delta.reshape(target_shape)
                else:
                    raise Invalid(
                        f"Low-rank product shape {list(mat_delta.shape)} incompatible with target {list(target_shape)}"
                    )
            delta = mat_delta

        elif manifest.operation == TransformOperation.SCALAR_SCALE:
            scale = manifest.scale_factor
            if scale is None and manifest.values and len(manifest.values) > 0:
                scale = manifest.values[0]
            if scale is None:
                scale = 1.0
            delta = current_tensor * (scale - 1.0)

        return delta

    async def apply_patch(self, manifest: PatchManifest) -> PatchApplicationResult:
        return await run_in_threadpool(self._apply_locked, manifest)

    def _apply_locked(self, manifest: PatchManifest) -> PatchApplicationResult:
        if not torch.are_deterministic_algorithms_enabled():
            raise Invalid("Weight edits require torch.use_deterministic_algorithms(True)")
        with (
            self.loader.model_lock(manifest.model_id),
            self.loader.parameter_lock(manifest.model_id, manifest.target_layer),
        ):
            current = self.loader.load_tensor_slice(manifest.model_id, manifest.target_layer)
            if current.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
                raise Invalid("Weight edits support fp32, fp16 and bf16 parameters")
            indices = None
            try:
                if manifest.operation == TransformOperation.SPARSE_EDIT:
                    updates = {}
                    for coordinate, value in zip(manifest.indices, manifest.values):
                        if len(coordinate) != current.ndim or any(
                            c < 0 or c >= size for c, size in zip(coordinate, current.shape)
                        ):
                            raise Invalid("Sparse coordinate is outside the parameter shape")
                        flat = 0
                        for c, size in zip(coordinate, current.shape):
                            flat = flat * size + c
                        updates[flat] = value
                    indices = torch.tensor(sorted(updates), dtype=torch.int64, device="cpu")
                    delta = torch.tensor([updates[i] for i in sorted(updates)], dtype=torch.float32, device="cpu")
                    values = current.reshape(-1)[indices].float() + delta
                    candidate = current.clone()
                    candidate.reshape(-1)[indices] = values.to(current.dtype)
                else:
                    if current.numel() * current.element_size() * 2 > get_settings().max_patch_blob_bytes:
                        raise Invalid("Dense patch exceeds its stored-value byte budget")
                    fp32 = current.float()
                    if manifest.operation == TransformOperation.LOW_RANK_UPDATE:
                        rows = len(manifest.u_matrix)
                        cols = len(manifest.v_matrix[0])
                        if rows * cols != current.numel():
                            raise Invalid("Low-rank product size differs from target parameter")
                    delta = self._construct_delta_tensor(manifest, fp32)
                    values = fp32 + delta
                    if manifest.operation == TransformOperation.SCALAR_SCALE:
                        scale = manifest.scale_factor if manifest.scale_factor is not None else manifest.values[0]
                        values = fp32 * scale
                        delta = values - fp32
                    candidate = values.to(current.dtype)
            except (ValueError, RuntimeError, TypeError, IndexError) as exc:
                if isinstance(exc, Invalid):
                    raise
                raise Invalid("Invalid edit dimensions or values") from exc
            delta_norm = float(delta.double().norm().item())
            if not math.isfinite(delta_norm) or not torch.isfinite(candidate).all():
                raise Invalid("Transform produced non-finite values")
            if manifest.max_delta_l2 is not None and delta_norm > manifest.max_delta_l2:
                raise Invalid(
                    f"Parameter delta L2 norm {delta_norm:.6f} exceeds budget limit {manifest.max_delta_l2:.6f}"
                )
            category = categorize_transformation(manifest, list(current.shape)).value
            record, baseline_hash = self.rollback_manager.apply_values(manifest, candidate, indices, category)
            handle = self.loader.runtime_handle(manifest.model_id)
            return PatchApplicationResult(
                patch_id=record.patch_id,
                baseline_hash=baseline_hash,
                patched_hash=record.after_hash,
                delta_norm=delta_norm,
                budget_cleared=True,
                category=category,
                state_id=handle.state_id if handle else None,
                content_digest=handle.expected_digest if handle else None,
            )


@singleton
def get_weight_transform_engine() -> WeightTransformEngine:
    return WeightTransformEngine()
