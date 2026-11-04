import logging
import math

import torch
from starlette.concurrency import run_in_threadpool

from weightforge.core.errors import Invalid, StateIntegrityError
from weightforge.core.singletons import singleton
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.transforms.manifest_validator import (
    PatchApplicationResult,
    PatchManifest,
    TransformOperation,
    categorize_transformation,
    compute_delta_l2_norm,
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
        delta = torch.zeros(target_shape, dtype=dtype)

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

            u = torch.tensor(manifest.u_matrix, dtype=dtype)
            v = torch.tensor(manifest.v_matrix, dtype=dtype)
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
        with (
            self.loader.model_lock(manifest.model_id),
            self.loader.parameter_lock(manifest.model_id, manifest.target_layer),
        ):
            handle = self.loader.runtime_handle(manifest.model_id)
            if handle is not None:
                handle.verify_state()
            current_tensor = self.loader.load_tensor_slice(manifest.model_id, manifest.target_layer)
            current_shape = current_tensor.shape
            current_dtype = current_tensor.dtype

            # Compute delta tensor and validate dimension boundaries
            try:
                delta_tensor = self._construct_delta_tensor(manifest, current_tensor)
            except (ValueError, RuntimeError, TypeError) as exc:
                if isinstance(exc, Invalid):
                    raise
                raise Invalid("Invalid edit dimensions or values") from exc
            delta_norm = compute_delta_l2_norm(delta_tensor)
            if not math.isfinite(delta_norm):
                raise Invalid("Transform delta exceeds finite numeric limits")

            # Check L2 budget limits before committing or storing rollback state
            if manifest.max_delta_l2 is not None and delta_norm > manifest.max_delta_l2:
                raise Invalid(
                    f"Parameter delta L2 norm {delta_norm:.6f} exceeds budget limit {manifest.max_delta_l2:.6f}"
                )

            # Categorization check
            resolved_cat = categorize_transformation(manifest, list(current_shape))

            # Compute modified tensor
            patched_tensor = (current_tensor + delta_tensor).to(current_dtype)
            if not torch.isfinite(patched_tensor).all() or not torch.isfinite(delta_tensor).all():
                raise Invalid("Transform produced non-finite parameter values")
            patched_hash = self.rollback_manager.compute_sha256(patched_tensor)

            # Save pre-patch state and establish immutable baseline hash only after all validations succeed
            baseline_hash = self.rollback_manager.save_patch_backup(
                patch_id=manifest.patch_id,  # type: ignore
                model_id=manifest.model_id,
                target_layer=manifest.target_layer,
                tensor_before_patch=current_tensor,
            )

            # Commit updated tensor in loader and memory guard
            self.loader.write_parameter(manifest.model_id, manifest.target_layer, patched_tensor)
            live_hash = self.rollback_manager.compute_sha256(
                self.loader.load_tensor_slice(manifest.model_id, manifest.target_layer)
            )
            if live_hash != patched_hash:
                raise StateIntegrityError("Live parameter write differs from the computed patch")
            self.guard.cache_cpu_tensor(manifest.target_layer, patched_tensor)

            logger.info(
                "Applied patch %s on %s/%s. Delta norm: %.4f. Baseline: %s -> Patched: %s",
                manifest.patch_id,
                manifest.model_id,
                manifest.target_layer,
                delta_norm,
                baseline_hash,
                patched_hash,
            )

            state_id = None
            digest = None
            handle = self.loader.runtime_handle(manifest.model_id)
            if handle is not None:
                from weightforge.runtime.models import content_digest

                handle.record_patch({**manifest.model_dump(mode="json"), "transform_type": resolved_cat.value})
                state_id, digest = handle.state_id, content_digest(handle.module)
            return PatchApplicationResult(
                patch_id=manifest.patch_id,  # type: ignore
                baseline_hash=baseline_hash,
                patched_hash=patched_hash,
                delta_norm=round(delta_norm, 6),
                budget_cleared=True,
                category=resolved_cat.value,
                state_id=state_id,
                content_digest=digest,
            )


@singleton
def get_weight_transform_engine() -> WeightTransformEngine:
    return WeightTransformEngine()
