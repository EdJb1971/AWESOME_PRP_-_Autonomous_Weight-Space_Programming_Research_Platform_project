import logging
from typing import Optional
import torch
from backend.src.hardware.memory_guard import get_memory_guard
from backend.src.hardware.tensor_loader import get_tensor_loader
from backend.src.transforms.manifest_validator import (
    PatchApplicationResult,
    PatchManifest,
    TransformCategory,
    TransformOperation,
    categorize_transformation,
    compute_delta_l2_norm,
)
from backend.src.transforms.rollback_manager import get_rollback_manager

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
        delta = torch.zeros(target_shape, dtype=dtype)

        if manifest.operation == TransformOperation.SPARSE_EDIT:
            assert manifest.indices is not None and manifest.values is not None
            for idx, val in zip(manifest.indices, manifest.values):
                if len(idx) != len(target_shape):
                    raise ValueError(f"Index dimension {len(idx)} does not match tensor rank {len(target_shape)}")
                for d, i in enumerate(idx):
                    if i < 0 or i >= target_shape[d]:
                        raise IndexError(f"Index {idx} out of bounds for shape {list(target_shape)}")
                tup_idx = tuple(idx)
                delta[tup_idx] = float(val)

        elif manifest.operation == TransformOperation.LOW_RANK_UPDATE:
            assert manifest.u_matrix is not None and manifest.v_matrix is not None
            u_cols = len(manifest.u_matrix[0]) if manifest.u_matrix else 0
            v_rows = len(manifest.v_matrix)
            if u_cols != v_rows:
                raise ValueError(f"Inner dimension mismatch for low-rank matrices: U cols ({u_cols}) != V rows ({v_rows})")
            if manifest.rank is not None and (u_cols != manifest.rank or v_rows != manifest.rank):
                raise ValueError(f"Rank mismatch: declared {manifest.rank} but U cols is {u_cols} and V rows is {v_rows}")

            u = torch.tensor(manifest.u_matrix, dtype=dtype)
            v = torch.tensor(manifest.v_matrix, dtype=dtype)
            mat_delta = torch.matmul(u, v)
            if mat_delta.shape != target_shape:
                if mat_delta.numel() == delta.numel():
                    mat_delta = mat_delta.reshape(target_shape)
                else:
                    raise ValueError(f"Low-rank product shape {list(mat_delta.shape)} incompatible with target {list(target_shape)}")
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
        lock = self.rollback_manager.get_layer_lock(manifest.model_id, manifest.target_layer)
        async with lock:
            current_tensor = self.loader.load_tensor_slice(manifest.model_id, manifest.target_layer)
            current_shape = current_tensor.shape
            current_dtype = current_tensor.dtype

            # Compute delta tensor and validate dimension boundaries
            delta_tensor = self._construct_delta_tensor(manifest, current_tensor)
            delta_norm = compute_delta_l2_norm(delta_tensor)

            # Check L2 budget limits before committing or storing rollback state
            if manifest.max_delta_l2 is not None and delta_norm > manifest.max_delta_l2:
                raise ValueError(
                    f"Parameter delta L2 norm {delta_norm:.6f} exceeds budget limit {manifest.max_delta_l2:.6f}"
                )

            # Categorization check
            resolved_cat = categorize_transformation(manifest, list(current_shape))

            # Compute modified tensor
            patched_tensor = (current_tensor + delta_tensor).to(current_dtype)
            patched_hash = self.rollback_manager.compute_sha256(patched_tensor)

            # Save pre-patch state and establish immutable baseline hash only after all validations succeed
            baseline_hash = self.rollback_manager.save_patch_backup(
                patch_id=manifest.patch_id,  # type: ignore
                model_id=manifest.model_id,
                target_layer=manifest.target_layer,
                tensor_before_patch=current_tensor,
            )

            # Commit updated tensor in loader and memory guard
            self.loader.override_active_tensor(manifest.model_id, manifest.target_layer, patched_tensor)
            await self.guard.allocate_tensor_slice(manifest.target_layer, patched_tensor, device="cpu")

            logger.info(
                "Applied patch %s on %s/%s. Delta norm: %.4f. Baseline: %s -> Patched: %s",
                manifest.patch_id,
                manifest.model_id,
                manifest.target_layer,
                delta_norm,
                baseline_hash,
                patched_hash,
            )

            return PatchApplicationResult(
                patch_id=manifest.patch_id,  # type: ignore
                baseline_hash=baseline_hash,
                patched_hash=patched_hash,
                delta_norm=round(delta_norm, 6),
                budget_cleared=True,
                category=resolved_cat.value,
            )


_default_engine: Optional[WeightTransformEngine] = None


def get_weight_transform_engine() -> WeightTransformEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = WeightTransformEngine()
    return _default_engine
