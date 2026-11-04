import asyncio
import datetime
import hashlib
import logging
from typing import Dict, Optional, Tuple
import torch
from backend.src.hardware.tensor_loader import get_tensor_loader
from backend.src.transforms.manifest_validator import VerificationReport

logger = logging.getLogger(__name__)


class RollbackManager:
    """Thread-safe coordinator for bitwise SHA-256 checkpoints and atomic rollbacks."""

    def __init__(self):
        # model_id -> target_layer -> baseline_hash
        self._baseline_hashes: Dict[str, Dict[str, str]] = {}
        # model_id -> target_layer -> baseline_tensor (CPU clone)
        self._baseline_tensors: Dict[str, Dict[str, torch.Tensor]] = {}
        # patch_id -> (model_id, target_layer, backup_tensor_before_patch, prior_hash)
        self._patch_backups: Dict[str, Tuple[str, str, torch.Tensor, str]] = {}
        # Mutex per model_id:target_layer to serialize concurrent transformations
        self._layer_locks: Dict[str, asyncio.Lock] = {}

    def get_layer_lock(self, model_id: str, target_layer: str) -> asyncio.Lock:
        key = f"{model_id}:{target_layer}"
        if key not in self._layer_locks:
            self._layer_locks[key] = asyncio.Lock()
        return self._layer_locks[key]

    def compute_sha256(self, tensor: torch.Tensor) -> str:
        cpu_t = tensor.detach().cpu().contiguous()
        raw_bytes = cpu_t.numpy().tobytes()
        return hashlib.sha256(raw_bytes).hexdigest()

    def register_baseline_if_absent(self, model_id: str, target_layer: str, current_tensor: torch.Tensor) -> str:
        if model_id not in self._baseline_hashes:
            self._baseline_hashes[model_id] = {}
            self._baseline_tensors[model_id] = {}

        if target_layer not in self._baseline_hashes[model_id]:
            b_hash = self.compute_sha256(current_tensor)
            self._baseline_hashes[model_id][target_layer] = b_hash
            self._baseline_tensors[model_id][target_layer] = current_tensor.detach().cpu().clone()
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
        self._patch_backups[patch_id] = (
            model_id,
            target_layer,
            tensor_before_patch.detach().cpu().clone(),
            prior_hash,
        )
        return b_hash

    def has_patch(self, patch_id: str) -> bool:
        return patch_id in self._patch_backups

    async def rollback_to_baseline(self, model_id: str, patch_id: str) -> VerificationReport:
        if patch_id not in self._patch_backups:
            raise KeyError(f"Patch ID '{patch_id}' not found in active rollback state")

        target_model, target_layer, backup_tensor, prior_hash = self._patch_backups[patch_id]
        if target_model != model_id:
            raise ValueError(f"Patch '{patch_id}' belongs to model '{target_model}', not '{model_id}'")

        lock = self.get_layer_lock(model_id, target_layer)
        async with lock:
            loader = get_tensor_loader()
            # Restore baseline or pre-patch tensor
            if model_id in self._baseline_tensors and target_layer in self._baseline_tensors[model_id]:
                canonical_baseline = self._baseline_tensors[model_id][target_layer]
                expected_hash = self._baseline_hashes[model_id][target_layer]
            else:
                canonical_baseline = backup_tensor
                expected_hash = prior_hash

            restored_tensor = canonical_baseline.detach().cpu().clone()
            loader.override_active_tensor(model_id, target_layer, restored_tensor)

            # Keep HardwareMemoryGuard synchronized with the restored tensor slice
            from backend.src.hardware.memory_guard import get_memory_guard
            guard = get_memory_guard()
            await guard.allocate_tensor_slice(target_layer, restored_tensor, device="cpu")

            restored_hash = self.compute_sha256(restored_tensor)
            if restored_hash != expected_hash:
                raise RuntimeError(
                    f"Bitwise rollback integrity verification failed! Expected: {expected_hash}, Actual: {restored_hash}"
                )

            del self._patch_backups[patch_id]
            iso_now = datetime.datetime.now(datetime.timezone.utc).isoformat()
            return VerificationReport(
                success=True,
                model_id=model_id,
                verified_hash=restored_hash,
                restored_at=iso_now,
            )


_default_rollback_manager: Optional[RollbackManager] = None


def get_rollback_manager() -> RollbackManager:
    global _default_rollback_manager
    if _default_rollback_manager is None:
        _default_rollback_manager = RollbackManager()
    return _default_rollback_manager
