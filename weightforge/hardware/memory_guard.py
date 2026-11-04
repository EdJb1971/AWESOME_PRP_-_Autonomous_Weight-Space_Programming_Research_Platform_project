import gc
import logging

import psutil
import torch

from weightforge.config import get_settings
from weightforge.core.errors import NotFound
from weightforge.core.singletons import singleton
from weightforge.hardware.schemas import SystemResourceResponse
from weightforge.hardware.tensor_loader import TensorLoader, get_tensor_loader

logger = logging.getLogger(__name__)


class IHardwareMemoryGuard:
    """Authoritative interface contract for Hardware Memory Guard."""

    async def allocate_tensor_slice(self, layer_name: str, device: str) -> torch.Tensor:
        raise NotImplementedError


class HardwareMemoryGuard(IHardwareMemoryGuard):
    """Reports resource pressure and caches tensors; host-RAM admission/offload ships in Phase 7."""

    def __init__(
        self,
        max_vram_mb: float = 7680.0,
        max_ram_mb: float = 15360.0,
        preferred_device: str | None = None,
        tensor_loader: TensorLoader | None = None,
    ):
        self._tensor_loader = tensor_loader
        self.max_vram_mb = max_vram_mb
        self.max_ram_mb = max_ram_mb
        self._active_device = self._detect_device(preferred_device)
        self._allocated_slices: dict[str, torch.Tensor] = {}

    def _detect_device(self, preferred: str | None) -> str:
        if preferred:
            return preferred
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def get_system_telemetry(self) -> SystemResourceResponse:
        vram_alloc = 0.0
        vram_res = 0.0
        if torch.cuda.is_available():
            vram_alloc = float(torch.cuda.memory_allocated() / (1024 * 1024))
            vram_res = float(torch.cuda.memory_reserved() / (1024 * 1024))

        process = psutil.Process()
        ram_alloc = float(process.memory_info().rss / (1024 * 1024))

        threshold_exceeded = vram_alloc > self.max_vram_mb or ram_alloc > self.max_ram_mb

        return SystemResourceResponse(
            vram_allocated_mb=round(vram_alloc, 2),
            vram_reserved_mb=round(vram_res, 2),
            ram_allocated_mb=round(ram_alloc, 2),
            active_device=self._active_device,
            threshold_exceeded=threshold_exceeded,
        )

    def evict_inactive_tensors(self) -> int:
        evicted_count = len(self._allocated_slices)
        for name in list(self._allocated_slices.keys()):
            tensor = self._allocated_slices.pop(name, None)
            if tensor is not None:
                del tensor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return evicted_count

    def cache_cpu_tensor(self, name: str, tensor: torch.Tensor) -> None:
        """Refresh a CPU inspection cache after an atomic parameter write."""
        self._allocated_slices[name] = tensor.detach().cpu().clone()

    def forget_tensors(self, names: list[str]) -> None:
        for name in names:
            self._allocated_slices.pop(name, None)

    async def allocate_tensor_slice(
        self,
        layer_name: str,
        tensor_or_device: torch.Tensor | str | None = None,
        device: str | None = None,
        tensor: torch.Tensor | None = None,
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

        if actual_tensor is None:
            if layer_name in self._allocated_slices:
                actual_tensor = self._allocated_slices[layer_name]
            else:
                loader = self._tensor_loader or get_tensor_loader()
                found = False
                for m_id, locs in loader._registered_models.items():
                    if layer_name in locs:
                        actual_tensor = loader.load_tensor_slice(m_id, layer_name)
                        found = True
                        break
                if not found:
                    raise NotFound(f"Tensor for layer '{layer_name}' not found in memory guard or registered models.")

        telemetry = self.get_system_telemetry()
        if target_device.startswith("cuda") and torch.cuda.is_available():
            estimated_mb = (actual_tensor.numel() * actual_tensor.element_size()) / (1024 * 1024)
            if (telemetry.vram_allocated_mb + estimated_mb) > self.max_vram_mb:
                logger.warning(
                    f"Memory pressure threshold hit: {telemetry.vram_allocated_mb:.1f} MB + {estimated_mb:.1f} MB exceeds {self.max_vram_mb} MB. Evicting inactive layers."
                )
                self.evict_inactive_tensors()
                telemetry = self.get_system_telemetry()
                if (telemetry.vram_allocated_mb + estimated_mb) > self.max_vram_mb:
                    logger.warning("VRAM limit still exceeded. Falling back to CPU for layer %s", layer_name)
                    target_device = "cpu"
        elif target_device.startswith("cuda") and not torch.cuda.is_available():
            target_device = "cpu"

        moved_tensor = actual_tensor.to(torch.device(target_device))
        self._allocated_slices[layer_name] = moved_tensor
        return moved_tensor


@singleton
def get_memory_guard() -> HardwareMemoryGuard:
    settings = get_settings()
    return HardwareMemoryGuard(
        max_vram_mb=settings.max_vram_mb,
        max_ram_mb=settings.max_ram_mb,
        preferred_device=settings.device,
    )
