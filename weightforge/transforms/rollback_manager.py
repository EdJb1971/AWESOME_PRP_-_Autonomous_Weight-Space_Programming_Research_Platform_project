import datetime
import hashlib
import logging
import threading

import torch
from starlette.concurrency import run_in_threadpool

from weightforge.core.errors import Conflict, Invalid, NotFound
from weightforge.core.singletons import singleton
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.transforms.manifest_validator import VerificationReport

logger = logging.getLogger(__name__)


class RollbackManager:
    """Thread-safe coordinator for bitwise SHA-256 checkpoints and atomic rollbacks."""

    def __init__(self):
        # model_id -> target_layer -> baseline_hash
        self._baseline_hashes: dict[str, dict[str, str]] = {}
        # model_id -> target_layer -> baseline_tensor (CPU clone)
        self._baseline_tensors: dict[str, dict[str, torch.Tensor]] = {}
        # patch_id -> (model_id, target_layer, backup_tensor_before_patch, prior_hash)
        self._patch_backups: dict[str, tuple[str, str, torch.Tensor, str]] = {}
        self._records_lock = threading.RLock()

    def compute_sha256(self, tensor: torch.Tensor) -> str:
        cpu_t = tensor.detach().cpu().contiguous()
        raw_bytes = cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw_bytes).hexdigest()

    def register_baseline_if_absent(self, model_id: str, target_layer: str, current_tensor: torch.Tensor) -> str:
        if model_id not in self._baseline_hashes:
            self._baseline_hashes[model_id] = {}
            self._baseline_tensors[model_id] = {}

        if target_layer not in self._baseline_hashes[model_id]:
            baseline = get_tensor_loader().load_baseline_tensor(model_id, target_layer)
            b_hash = self.compute_sha256(baseline)
            self._baseline_hashes[model_id][target_layer] = b_hash
            self._baseline_tensors[model_id][target_layer] = baseline
            logger.info("Registered baseline for %s/%s: %s", model_id, target_layer, b_hash)
            return b_hash
        return self._baseline_hashes[model_id][target_layer]

    def save_patch_backup(
        self,
        patch_id: str,
        model_id: str,
        target_layer: str,
        tensor_before_patch: torch.Tensor,
    ) -> str:
        b_hash = self.register_baseline_if_absent(model_id, target_layer, tensor_before_patch)
        prior_hash = self.compute_sha256(tensor_before_patch)
        backup = tensor_before_patch.detach().cpu().clone()
        with self._records_lock:
            if patch_id in self._patch_backups:
                raise Conflict("Patch ID is already active; use a new patch ID")
            self._patch_backups[patch_id] = (model_id, target_layer, backup, prior_hash)
        return b_hash

    def has_patch(self, patch_id: str) -> bool:
        with self._records_lock:
            return patch_id in self._patch_backups

    def forget_model(self, model_id: str) -> None:
        self._baseline_hashes.pop(model_id, None)
        self._baseline_tensors.pop(model_id, None)
        with self._records_lock:
            self._patch_backups = {key: value for key, value in self._patch_backups.items() if value[0] != model_id}

    async def rollback_to_baseline(self, model_id: str, patch_id: str) -> VerificationReport:
        return await run_in_threadpool(self._rollback_sync, model_id, patch_id)

    def _rollback_sync(self, model_id: str, patch_id: str) -> VerificationReport:
        with self._records_lock:
            if patch_id not in self._patch_backups:
                raise NotFound(f"Patch ID '{patch_id}' not found in active rollback state")
            target_model, target_layer, backup_tensor, prior_hash = self._patch_backups[patch_id]
        if target_model != model_id:
            raise Invalid(f"Patch '{patch_id}' belongs to model '{target_model}', not '{model_id}'")

        loader = get_tensor_loader()
        with loader.model_lock(model_id), loader.parameter_lock(model_id, target_layer):
            if not self.has_patch(patch_id):
                raise NotFound("Patch was already restored or its model was unloaded")
            return self._restore_baseline(model_id, patch_id, target_layer, backup_tensor, prior_hash)

    def _restore_baseline(self, model_id, patch_id, target_layer, backup_tensor, prior_hash):
        loader = get_tensor_loader()
        with loader.model_lock(model_id), loader.parameter_lock(model_id, target_layer):
            handle = loader.runtime_handle(model_id)
            if handle is not None:
                handle.verify_state()
            # Restore baseline or pre-patch tensor
            if model_id in self._baseline_tensors and target_layer in self._baseline_tensors[model_id]:
                canonical_baseline = self._baseline_tensors[model_id][target_layer]
                expected_hash = self._baseline_hashes[model_id][target_layer]
            else:
                canonical_baseline = backup_tensor
                expected_hash = prior_hash

            restored_tensor = canonical_baseline.detach().cpu().clone()
            if self.compute_sha256(restored_tensor) != expected_hash:
                raise Conflict("Stored checkpoint baseline failed its integrity check")
            loader.write_parameter(model_id, target_layer, restored_tensor)

            # Keep HardwareMemoryGuard synchronized with the restored tensor slice
            from weightforge.hardware.memory_guard import get_memory_guard

            guard = get_memory_guard()
            guard.cache_cpu_tensor(target_layer, restored_tensor)

            restored_hash = self.compute_sha256(loader.load_tensor_slice(model_id, target_layer))
            if restored_hash != expected_hash:
                raise RuntimeError(
                    f"Bitwise rollback integrity verification failed! Expected: {expected_hash}, Actual: {restored_hash}"
                )

            with self._records_lock:
                del self._patch_backups[patch_id]
            state_id = None
            digest = None
            handle = loader.runtime_handle(model_id)
            if handle is not None:
                from weightforge.runtime.models import content_digest

                canonical = loader.canonical_name(model_id, target_layer)
                handle.applied_manifests = [
                    m
                    for m in handle.applied_manifests
                    if loader.canonical_name(model_id, m["target_layer"]) != canonical
                ]
                handle.refresh_state_id()
                state_id = handle.state_id
                digest = content_digest(handle.module)
            iso_now = datetime.datetime.now(datetime.UTC).isoformat()
            return VerificationReport(
                success=True,
                model_id=model_id,
                verified_hash=restored_hash,
                restored_at=iso_now,
                state_id=state_id,
                content_digest=digest,
            )


@singleton
def get_rollback_manager() -> RollbackManager:
    return RollbackManager()
