"""Real memory manager (Slice 7.1): (model_id, tensor) LRU accounting, VRAM/RAM ceilings, and on-disk artifact retention."""

import gc
import json
import logging
import sqlite3
from collections import OrderedDict

import psutil
import torch

from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.hardware.schemas import CachedArtifactItem, SystemResourceResponse
from weightforge.hardware.tensor_loader import TensorLoader, get_tensor_loader

logger = logging.getLogger(__name__)


def _referenced_artifact_ids_from_db() -> set[str]:
    """Return trace_ids and vector_ids referenced in SQLite experiment runs/steps."""
    settings = get_settings()
    db_path = settings.data_dir / "weightforge.db"
    if not db_path.exists():
        return set()
    referenced: set[str] = set()
    try:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            for row in conn.execute("SELECT inputs, outputs FROM runs"):
                for blob in row:
                    if not blob:
                        continue
                    try:
                        data = json.loads(blob) if isinstance(blob, str) else blob
                        if isinstance(data, dict):
                            for k in ("trace_id", "vector_id"):
                                val = data.get(k)
                                if isinstance(val, str) and len(val) == 32:
                                    referenced.add(val)
                    except (ValueError, TypeError):
                        pass
        finally:
            conn.close()
    except sqlite3.Error:
        pass
    return referenced


class IHardwareMemoryGuard:
    """Authoritative interface contract for Hardware Memory Guard."""

    async def allocate_tensor_slice(self, layer_name: str, device: str) -> torch.Tensor:
        raise NotImplementedError


class HardwareMemoryGuard(IHardwareMemoryGuard):
    """Enforces VRAM/RAM ceilings, (model_id, tensor) LRU cache eviction, and on-disk artifact retention."""

    def __init__(
        self,
        max_vram_mb: float | None = None,
        max_ram_mb: float | None = None,
        max_tensor_cache_mb: float | None = None,
        preferred_device: str | None = None,
        tensor_loader: TensorLoader | None = None,
    ):
        settings = get_settings()
        self._tensor_loader = tensor_loader
        self.max_vram_mb = max_vram_mb if max_vram_mb is not None else settings.max_vram_mb
        self.max_ram_mb = max_ram_mb if max_ram_mb is not None else settings.max_ram_mb
        self.max_tensor_cache_mb = (
            max_tensor_cache_mb if max_tensor_cache_mb is not None else settings.max_tensor_cache_mb
        )
        self._active_device = self._detect_device(preferred_device or settings.device)
        self._allocated_slices: OrderedDict[tuple[str, str], torch.Tensor] = OrderedDict()

    def _detect_device(self, preferred: str | None) -> str:
        if preferred:
            return preferred
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def _normalize_key(key: tuple[str, str] | str, default_model_id: str = "default") -> tuple[str, str]:
        if isinstance(key, tuple) and len(key) == 2:
            return (str(key[0]), str(key[1]))
        return (default_model_id, str(key))

    def has_cached_slice(self, model_id: str, tensor_name: str) -> bool:
        return (model_id, tensor_name) in self._allocated_slices

    def cached_slice_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._allocated_slices.values())

    def model_ram_bytes(self) -> int:
        try:
            from weightforge.runtime.models import get_model_runtime

            total = 0
            for handle in get_model_runtime()._handles.values():
                total += sum(p.numel() * p.element_size() for p in handle.module.parameters())
            return total
        except (RuntimeError, AttributeError):
            return 0

    def _disk_dir_stats(self, subdir: str) -> tuple[int, int]:
        root = get_settings().data_dir / subdir
        if not root.is_dir():
            return 0, 0
        json_files = list(root.glob("*.json"))
        total_bytes = sum(f.stat().st_size for f in root.iterdir() if f.is_file())
        return len(json_files), total_bytes

    def get_system_telemetry(self) -> SystemResourceResponse:
        settings = get_settings()
        eff_vram_max = min(self.max_vram_mb, settings.max_vram_mb)
        eff_ram_max = min(self.max_ram_mb, settings.max_ram_mb)

        vram_alloc = 0.0
        vram_res = 0.0
        if torch.cuda.is_available():
            vram_alloc = float(torch.cuda.memory_allocated() / (1024 * 1024))
            vram_res = float(torch.cuda.memory_reserved() / (1024 * 1024))

        process = psutil.Process()
        ram_alloc = float(process.memory_info().rss / (1024 * 1024))
        model_mb = float(self.model_ram_bytes() / (1024 * 1024))
        cache_mb = float(self.cached_slice_bytes() / (1024 * 1024))
        act_count, act_bytes = self._disk_dir_stats("activation-cache")
        vec_count, vec_bytes = self._disk_dir_stats("steering-vectors")

        threshold_exceeded = vram_alloc > eff_vram_max or (model_mb + cache_mb) > eff_ram_max or ram_alloc > eff_ram_max

        return SystemResourceResponse(
            vram_allocated_mb=round(vram_alloc, 2),
            vram_reserved_mb=round(vram_res, 2),
            vram_ceiling_mb=round(eff_vram_max, 2),
            ram_allocated_mb=round(ram_alloc, 2),
            ram_ceiling_mb=round(eff_ram_max, 2),
            model_ram_mb=round(model_mb, 4),
            tensor_cache_mb=round(cache_mb, 4),
            tensor_cache_entries=len(self._allocated_slices),
            activation_cache_mb=round(act_bytes / (1024 * 1024), 4),
            activation_cache_count=act_count,
            steering_vectors_mb=round(vec_bytes / (1024 * 1024), 4),
            steering_vectors_count=vec_count,
            active_device=self._active_device,
            threshold_exceeded=threshold_exceeded,
        )

    def admit_allocation(self, required_bytes: int, *, device: str = "cpu", context: str = "allocation") -> None:
        """Enforce VRAM/RAM ceilings with LRU cache eviction before allocation; raise 409 Conflict with estimate."""
        settings = get_settings()
        req_mb = required_bytes / (1024 * 1024)
        eff_ram_max = min(self.max_ram_mb, settings.max_ram_mb)
        eff_vram_max = min(self.max_vram_mb, settings.max_vram_mb)

        if device.startswith("cuda") and torch.cuda.is_available():
            used_vram = float(torch.cuda.memory_allocated() / (1024 * 1024))
            if used_vram + req_mb > eff_vram_max:
                self.evict_inactive_tensors()
                used_vram = float(torch.cuda.memory_allocated() / (1024 * 1024))
                if used_vram + req_mb > eff_vram_max:
                    raise Conflict(
                        f"Admission control refused {context}: estimated {req_mb:.2f} MB VRAM + "
                        f"allocated {used_vram:.2f} MB exceeds ceiling {eff_vram_max:.2f} MB."
                    )

        used_managed_mb = (self.model_ram_bytes() + self.cached_slice_bytes()) / (1024 * 1024)
        if used_managed_mb + req_mb > eff_ram_max:
            self._evict_lru_until(max(0, int(eff_ram_max * 1024 * 1024) - self.model_ram_bytes() - required_bytes))
            used_managed_mb = (self.model_ram_bytes() + self.cached_slice_bytes()) / (1024 * 1024)
            if used_managed_mb + req_mb > eff_ram_max:
                raise Conflict(
                    f"Admission control refused {context}: estimated {req_mb:.2f} MB RAM + "
                    f"active {used_managed_mb:.2f} MB exceeds ceiling {eff_ram_max:.2f} MB."
                )

    def _evict_lru_until(self, target_bytes: int) -> int:
        evicted = 0
        while self._allocated_slices and self.cached_slice_bytes() > max(0, target_bytes):
            self._allocated_slices.popitem(last=False)
            evicted += 1
        if evicted:
            gc.collect()
        return evicted

    def evict_inactive_tensors(self) -> int:
        evicted_count = len(self._allocated_slices)
        self._allocated_slices.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return evicted_count

    def cache_cpu_tensor(self, name: str, tensor: torch.Tensor, *, model_id: str = "default") -> None:
        """Refresh a CPU inspection cache after an atomic parameter write, keyed by (model_id, tensor)."""
        key = (model_id, name)
        cloned = tensor.detach().cpu().clone()
        item_bytes = cloned.numel() * cloned.element_size()
        cap_bytes = int(min(self.max_tensor_cache_mb, get_settings().max_tensor_cache_mb) * 1024 * 1024)
        self._evict_lru_until(max(0, cap_bytes - item_bytes))
        self._allocated_slices[key] = cloned
        self._allocated_slices.move_to_end(key)

    def forget_tensors(self, names: list[str], *, model_id: str | None = None) -> None:
        name_set = set(names)
        to_remove = [k for k in self._allocated_slices if k[1] in name_set and (model_id is None or k[0] == model_id)]
        for k in to_remove:
            self._allocated_slices.pop(k, None)

    async def allocate_tensor_slice(
        self,
        layer_name: str | tuple[str, str],
        tensor_or_device: torch.Tensor | str | None = None,
        device: str | None = None,
        tensor: torch.Tensor | None = None,
        *,
        model_id: str | None = None,
    ) -> torch.Tensor:
        actual_tensor: torch.Tensor | None = None
        target_device: str | None = None

        if isinstance(tensor_or_device, str):
            target_device = tensor_or_device
        elif isinstance(tensor_or_device, torch.Tensor):
            actual_tensor = tensor_or_device

        if tensor is not None:
            actual_tensor = tensor
        if device is not None:
            target_device = device

        if target_device is None:
            target_device = self._active_device

        if isinstance(layer_name, tuple) and len(layer_name) == 2:
            resolved_model_id, resolved_tensor_name = str(layer_name[0]), str(layer_name[1])
        else:
            resolved_tensor_name = str(layer_name)
            resolved_model_id = model_id or "default"

        loader = self._tensor_loader or get_tensor_loader()
        if actual_tensor is None:
            if resolved_model_id != "default" and (resolved_model_id, resolved_tensor_name) in self._allocated_slices:
                key = (resolved_model_id, resolved_tensor_name)
                self._allocated_slices.move_to_end(key)
                actual_tensor = self._allocated_slices[key]
            elif ("default", resolved_tensor_name) in self._allocated_slices and resolved_model_id == "default":
                key = ("default", resolved_tensor_name)
                self._allocated_slices.move_to_end(key)
                actual_tensor = self._allocated_slices[key]
            else:
                found = False
                if (
                    resolved_model_id != "default"
                    and resolved_model_id in loader._registered_models
                    and resolved_tensor_name in loader._registered_models[resolved_model_id]
                ):
                    actual_tensor = loader.load_tensor_slice(resolved_model_id, resolved_tensor_name)
                    found = True
                if not found:
                    for m_id, locs in loader._registered_models.items():
                        if resolved_tensor_name in locs:
                            resolved_model_id = m_id
                            actual_tensor = loader.load_tensor_slice(m_id, resolved_tensor_name)
                            found = True
                            break
                if not found:
                    raise NotFound(
                        f"Tensor for layer '{resolved_tensor_name}' not found in memory guard or registered models."
                    )

        key = (resolved_model_id, resolved_tensor_name)
        item_bytes = actual_tensor.numel() * actual_tensor.element_size()
        eff_vram_max = min(self.max_vram_mb, get_settings().max_vram_mb)
        eff_ram_max = min(self.max_ram_mb, get_settings().max_ram_mb)
        eff_cache_bytes = int(
            min(self.max_tensor_cache_mb, get_settings().max_tensor_cache_mb, eff_ram_max) * 1024 * 1024
        )

        if item_bytes > eff_ram_max * 1024 * 1024:
            raise Conflict(
                f"Tensor '{resolved_tensor_name}' ({item_bytes / (1024 * 1024):.2f} MB) exceeds RAM ceiling ({eff_ram_max:.2f} MB)."
            )

        self._evict_lru_until(max(0, eff_cache_bytes - item_bytes))

        telemetry = self.get_system_telemetry()
        if target_device.startswith("cuda") and torch.cuda.is_available():
            estimated_mb = item_bytes / (1024 * 1024)
            if (telemetry.vram_allocated_mb + estimated_mb) > eff_vram_max:
                self.evict_inactive_tensors()
                telemetry = self.get_system_telemetry()
                if (telemetry.vram_allocated_mb + estimated_mb) > eff_vram_max:
                    target_device = "cpu"
        elif target_device.startswith("cuda") and not torch.cuda.is_available():
            target_device = "cpu"

        moved_tensor = actual_tensor.to(torch.device(target_device))
        self._allocated_slices[key] = moved_tensor
        self._allocated_slices.move_to_end(key)
        return moved_tensor

    # --- On-disk retention & management for activation snapshots & steering vectors ---

    def list_disk_artifacts(self, kind: str) -> list[CachedArtifactItem]:
        if kind not in {"activation_cache", "steering_vector"}:
            raise Invalid(f"Unsupported artifact kind: {kind}")
        subdir = "activation-cache" if kind == "activation_cache" else "steering-vectors"
        root = get_settings().data_dir / subdir
        if not root.is_dir():
            return []
        referenced = _referenced_artifact_ids_from_db()
        items: list[CachedArtifactItem] = []
        for meta_path in sorted(root.glob("*.json")):
            art_id = meta_path.stem
            payload_path = root / f"{art_id}.safetensors"
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                inner = raw.get("result") if kind == "activation_cache" else raw.get("vector")
                if not isinstance(inner, dict):
                    continue
                size_bytes = meta_path.stat().st_size + (payload_path.stat().st_size if payload_path.exists() else 0)
                mtime_ns = meta_path.stat().st_mtime_ns
                pinned = bool(raw.get("pinned", False))
                items.append(
                    CachedArtifactItem(
                        artifact_id=art_id,
                        kind=kind,
                        model_id=str(inner.get("model_id", "")),
                        state_id=str(inner.get("state_id", "")),
                        size_bytes=size_bytes,
                        pinned=pinned,
                        referenced_by_experiment=art_id in referenced,
                        created_or_modified_ns=mtime_ns,
                    )
                )
            except (OSError, ValueError, TypeError):
                continue
        items.sort(key=lambda x: x.created_or_modified_ns, reverse=True)
        return items

    def set_artifact_pinned(self, kind: str, artifact_id: str, pinned: bool) -> CachedArtifactItem:
        if kind not in {"activation_cache", "steering_vector"}:
            raise Invalid(f"Unsupported artifact kind: {kind}")
        subdir = "activation-cache" if kind == "activation_cache" else "steering-vectors"
        root = get_settings().data_dir / subdir
        meta_path = safe_path(f"{artifact_id}.json", [root], base=root, must_exist=True)
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        raw["pinned"] = bool(pinned)
        meta_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        for item in self.list_disk_artifacts(kind):
            if item.artifact_id == artifact_id:
                return item
        raise NotFound(f"Artifact '{artifact_id}' not found")

    def delete_disk_artifact(self, kind: str, artifact_id: str) -> dict[str, object]:
        if kind not in {"activation_cache", "steering_vector"}:
            raise Invalid(f"Unsupported artifact kind: {kind}")
        subdir = "activation-cache" if kind == "activation_cache" else "steering-vectors"
        root = get_settings().data_dir / subdir
        meta_path = safe_path(f"{artifact_id}.json", [root], base=root, must_exist=True)
        payload_path = safe_path(f"{artifact_id}.safetensors", [root], base=root, must_exist=False)
        meta_path.unlink(missing_ok=True)
        payload_path.unlink(missing_ok=True)
        return {"artifact_id": artifact_id, "kind": kind, "deleted": True}

    def enforce_disk_retention(self, kind: str) -> list[str]:
        """Evict oldest unpinned, unreferenced artifacts when count exceeds settings limit."""
        settings = get_settings()
        max_files = (
            settings.max_activation_cache_files if kind == "activation_cache" else settings.max_steering_vector_files
        )
        items = self.list_disk_artifacts(kind)
        if len(items) <= max_files:
            return []
        # Oldest first
        oldest_first = list(reversed(items))
        evicted_ids: list[str] = []
        excess = len(items) - max_files
        for item in oldest_first:
            if excess <= 0:
                break
            if item.pinned or item.referenced_by_experiment:
                continue
            self.delete_disk_artifact(kind, item.artifact_id)
            evicted_ids.append(item.artifact_id)
            excess -= 1
        return evicted_ids


@singleton
def get_memory_guard() -> HardwareMemoryGuard:
    settings = get_settings()
    return HardwareMemoryGuard(
        max_vram_mb=settings.max_vram_mb,
        max_ram_mb=settings.max_ram_mb,
        max_tensor_cache_mb=settings.max_tensor_cache_mb,
        preferred_device=settings.device,
    )
