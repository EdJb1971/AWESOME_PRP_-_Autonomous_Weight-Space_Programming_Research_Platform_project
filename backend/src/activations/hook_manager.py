import logging
from typing import Any, Callable, Dict, List, Optional
import torch
import torch.nn as nn
from backend.src.hardware.memory_guard import get_memory_guard

logger = logging.getLogger(__name__)


class HookHandle:
    """Lifecycle container for PyTorch forward hook handles."""

    def __init__(self, hook_ref: torch.utils.hooks.RemovableHandle):
        self._hook_ref = hook_ref
        self.is_active = True

    def remove(self) -> None:
        if self.is_active:
            self._hook_ref.remove()
            self.is_active = False


class ActivationHookManager:
    """Manages non-invasive forward hook lifecycles and records residual stream activations."""

    def __init__(self):
        self._active_hooks: Dict[str, List[HookHandle]] = {}
        self._captured_activations: Dict[str, Dict[str, torch.Tensor]] = {}
        self._memory_guard = get_memory_guard()

    def _resolve_module(self, model: nn.Module, target_name: str) -> Optional[nn.Module]:
        if not target_name or target_name in ("root", "model"):
            return model
        named_modules = dict(model.named_modules())
        if target_name in named_modules:
            return named_modules[target_name]
        curr = model
        for part in target_name.split("."):
            if hasattr(curr, part):
                curr = getattr(curr, part)
            elif part.isdigit() and isinstance(curr, (nn.Sequential, nn.ModuleList)):
                curr = curr[int(part)]
            else:
                return None
        return curr

    def register_recording_hook(
        self,
        session_id: str,
        model: nn.Module,
        layer_name: str,
    ) -> HookHandle:
        target_module = self._resolve_module(model, layer_name)
        if target_module is None:
            raise KeyError(f"Target layer '{layer_name}' not found in module hierarchy")

        if session_id not in self._captured_activations:
            self._captured_activations[session_id] = {}

        def _hook_fn(module: nn.Module, inputs: Any, output: Any):
            tensor_val: Optional[torch.Tensor] = None
            if isinstance(output, torch.Tensor):
                tensor_val = output
            elif isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
                tensor_val = output[0]

            if tensor_val is not None:
                self._captured_activations[session_id][layer_name] = tensor_val.detach().clone().cpu()

        raw_handle = target_module.register_forward_hook(_hook_fn)
        handle = HookHandle(raw_handle)
        self._active_hooks.setdefault(session_id, []).append(handle)
        return handle

    def register_intervention_hook(
        self,
        session_id: str,
        model: nn.Module,
        layer_name: str,
        intervention_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> HookHandle:
        target_module = self._resolve_module(model, layer_name)
        if target_module is None:
            raise KeyError(f"Target layer '{layer_name}' not found in module hierarchy")

        def _hook_fn(module: nn.Module, inputs: Any, output: Any):
            if isinstance(output, torch.Tensor):
                return intervention_fn(output)
            elif isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
                modified_first = intervention_fn(output[0])
                return (modified_first, *output[1:]) if isinstance(output, tuple) else [modified_first, *output[1:]]
            return output

        raw_handle = target_module.register_forward_hook(_hook_fn)
        handle = HookHandle(raw_handle)
        self._active_hooks.setdefault(session_id, []).append(handle)
        return handle

    def get_captured_activations(self, session_id: str) -> Dict[str, torch.Tensor]:
        return self._captured_activations.get(session_id, {})

    def remove_session_hooks(self, session_id: str) -> int:
        handles = self._active_hooks.pop(session_id, [])
        for handle in handles:
            handle.remove()
        self._captured_activations.pop(session_id, None)
        self._memory_guard.evict_inactive_tensors()
        return len(handles)


_default_hook_manager: Optional[ActivationHookManager] = None


def get_hook_manager() -> ActivationHookManager:
    global _default_hook_manager
    if _default_hook_manager is None:
        _default_hook_manager = ActivationHookManager()
    return _default_hook_manager
