"""Lazy checkpoint discovery and live parameter access, with one parameter store per ID."""

import hashlib
import pickle
import threading
import uuid
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.hardware.schemas import LayerInfo, ModelArchitectureManifest
from weightforge.runtime.checkpoints import checkpoint_files, safetensor_metadata, verify_shard_index


def get_allowed_storage_roots() -> list[Path]:
    settings = get_settings()
    return [settings.models_dir, *settings.allowed_model_dirs]


def validate_checkpoint_path(checkpoint_path: str) -> Path:
    return safe_path(checkpoint_path, get_allowed_storage_roots(), base=get_settings().models_dir)


class TensorLoader:
    """Header-only IDs own lazy parameter containers; runtime IDs share the actual HF module.

    A parameter container has no tokenizer or forward implementation. Registering a header-only
    checkpoint never invents an inference model. Runtime publication attaches its real module.
    """

    def __init__(self):
        self._registered_models: dict[str, dict[str, Path]] = {}
        self._checkpoint_keys: dict[str, dict[str, str]] = {}
        self._source_roots: dict[str, list[Path]] = {}
        self._modules: dict[str, torch.nn.Module] = {}
        self._runtime_handles: dict[str, object] = {}
        self._base_hashes: dict[str, dict[str, str]] = {}
        self._pickle_cache: dict[Path, tuple[tuple[int, int], dict]] = {}
        self._locks: dict[tuple[str, str], threading.RLock] = {}
        self._registry_lock = threading.RLock()

    def _pickle_state(self, path: Path) -> dict:
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        cached = self._pickle_cache.get(path)
        if cached is None or cached[0] != signature:
            try:
                state = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
            except (OSError, ValueError, RuntimeError, pickle.UnpicklingError) as exc:
                raise Invalid("Invalid weights-only pickle checkpoint") from exc
            if not isinstance(state, dict) or not all(
                isinstance(k, str) and len(k) <= 1024 and isinstance(v, torch.Tensor) for k, v in state.items()
            ):
                raise Invalid("Expected a tensor-only checkpoint state dict")
            self._pickle_cache[path] = (signature, state)
        return self._pickle_cache[path][1]

    def register_model_checkpoint(
        self, model_id: str, checkpoint_path: str, *, allow_pickle: bool = False
    ) -> ModelArchitectureManifest:
        if model_id == "toy":
            raise Invalid("The model ID toy is reserved for the explicit activation demo.")
        if model_id in self._runtime_handles:
            raise Conflict("Unload the live runtime model before registering its ID again")
        path = validate_checkpoint_path(checkpoint_path)
        files = checkpoint_files(path, allow_pickle=allow_pickle)
        locations = {}
        layers = []
        all_metadata = {}
        for file in files:
            if file.suffix == ".safetensors":
                metadata, _ = safetensor_metadata([file])
                all_metadata.update(metadata)
                entries = [(name, shape, dtype) for name, (shape, dtype, _) in metadata.items()]
            else:
                entries = [
                    (name, list(value.shape), str(value.dtype)) for name, value in self._pickle_state(file).items()
                ]
            for name, shape, dtype in entries:
                if name in locations:
                    raise Invalid(f"Duplicate checkpoint tensor: {name}")
                locations[name] = file
                numel = 1
                for dimension in shape:
                    numel *= dimension
                layers.append(LayerInfo(name=name, shape=shape, dtype=dtype, device="cpu (mmap)", numel=numel))
        if path.is_dir() and all_metadata:
            verify_shard_index(path, all_metadata, [path])
        with self._registry_lock:
            self.forget_model(model_id)
            self._registered_models[model_id] = locations
            self._checkpoint_keys[model_id] = {name: name for name in locations}
            self._source_roots[model_id] = [path if path.is_dir() else path.parent]
            self._modules[model_id] = torch.nn.Module()
            self._base_hashes[model_id] = {}
        return ModelArchitectureManifest(
            model_id=model_id, total_parameters=sum(t.numel for t in layers), layers=layers
        )

    def register_live_model(self, handle, *, roots: list[Path], allow_pickle: bool = False) -> None:
        """Attach validated checkpoint provenance to exactly the module owned by the runtime."""
        model_id = handle.model_id
        files = checkpoint_files(handle.checkpoint_path, roots=roots, allow_pickle=allow_pickle)
        locations = {}
        keys = {}
        for file in files:
            names = safetensor_metadata([file])[0] if file.suffix == ".safetensors" else self._pickle_state(file)
            for source_name in names:
                name = source_name
                if handle.adapter.model_type == "gpt2" and not name.startswith(("transformer.", "lm_head.")):
                    name = "transformer." + name
                locations[name], keys[name] = file, source_name
        parameters = dict(handle.module.named_parameters(remove_duplicate=False))
        for name, parameter in parameters.items():
            if name not in locations:
                alias = next(
                    (other for other, tensor in parameters.items() if tensor is parameter and other in locations), None
                )
                if alias is None:
                    raise Invalid(f"No checkpoint source for parameter: {name}")
                locations[name], keys[name] = locations[alias], keys[alias]
        with self._registry_lock:
            self._registered_models[model_id] = {name: locations[name] for name in parameters}
            self._checkpoint_keys[model_id] = {name: keys[name] for name in parameters}
            self._source_roots[model_id] = roots
            self._modules[model_id] = handle.module
            self._runtime_handles[model_id] = handle
            self._base_hashes[model_id] = {name: self.compute_tensor_sha256(p) for name, p in parameters.items()}

    def register_in_memory_model(self, model_id: str, state_dict: dict[str, torch.Tensor]) -> ModelArchitectureManifest:
        """Persist an immutable source, then expose a lazy parameter-only module (no inference)."""
        if model_id == "toy":
            raise Invalid("The model ID toy is reserved for the explicit activation demo.")
        directory = get_settings().models_dir / "parameter-snapshots"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{uuid.uuid4().hex}.safetensors"
        save_file({name: tensor.detach().cpu().contiguous().clone() for name, tensor in state_dict.items()}, path)
        return self.register_model_checkpoint(model_id, str(path))

    def forget_model(self, model_id: str) -> None:
        with self._registry_lock:
            names = list(self._registered_models.get(model_id, {}))
            self._registered_models.pop(model_id, None)
            self._checkpoint_keys.pop(model_id, None)
            self._source_roots.pop(model_id, None)
            self._modules.pop(model_id, None)
            self._runtime_handles.pop(model_id, None)
            self._base_hashes.pop(model_id, None)
            self._locks = {key: value for key, value in self._locks.items() if key[0] != model_id}
            from weightforge.transforms.rollback_manager import get_rollback_manager

            get_rollback_manager().forget_model(model_id)
            from weightforge.hardware.memory_guard import get_memory_guard

            get_memory_guard().forget_tensors(names, model_id=model_id)

    def runtime_handle(self, model_id: str):
        return self._runtime_handles.get(model_id)

    def load_baseline_tensor(self, model_id: str, name: str) -> torch.Tensor:
        if model_id not in self._registered_models or name not in self._registered_models[model_id]:
            raise NotFound(f"Checkpoint parameter {name!r} for model {model_id!r} not found")
        path = safe_path(self._registered_models[model_id][name], self._source_roots[model_id])
        key = self._checkpoint_keys[model_id][name]
        if path.suffix == ".safetensors":
            with safe_open(str(path), framework="pt", device="cpu") as source:
                tensor = source.get_tensor(key).clone()
        else:
            tensor = self._pickle_state(path)[key].detach().cpu().clone()
        try:
            parameter = self._modules[model_id].get_parameter(name)
            if tensor.shape != parameter.shape:
                raise Conflict("Checkpoint baseline shape changed since registration")
            tensor = tensor.to(parameter.dtype)
            q_bits = getattr(parameter, "_wf_q_bits", None)
            if q_bits in {"8bit", "4bit"}:
                from weightforge.runtime.quantization import attach_quantized_metadata, quantize_tensor_representation

                packed, scales, deq = quantize_tensor_representation(tensor, q_bits)
                tensor = deq
                attach_quantized_metadata(tensor, packed, scales, q_bits)
        except AttributeError:
            pass
        expected_hash = self._base_hashes[model_id].get(name)
        actual_hash = self.compute_tensor_sha256(tensor)
        if expected_hash is not None and actual_hash != expected_hash:
            raise Conflict("Checkpoint baseline changed since model registration")
        self._base_hashes[model_id][name] = actual_hash
        return tensor

    def parameter(self, model_id: str, name: str) -> torch.nn.Parameter:
        if model_id not in self._modules:
            raise NotFound(f"Model {model_id!r} is not registered in loader")
        module = self._modules[model_id]
        try:
            return module.get_parameter(name)
        except AttributeError:
            if model_id in self._runtime_handles:
                raise NotFound(f"Parameter {name!r} not found in model {model_id!r}") from None
        source = self.load_baseline_tensor(model_id, name)
        parts = name.split(".")
        if not all(parts):
            raise Invalid("Invalid parameter name")
        owner = module
        for part in parts[:-1]:
            if part not in owner._modules:
                if hasattr(owner, part):
                    raise Invalid("Checkpoint parameter namespace collides with a module attribute")
                owner.add_module(part, torch.nn.Module())
            owner = owner.get_submodule(part)
        if hasattr(owner, parts[-1]):
            raise Invalid("Checkpoint parameter namespace collides with a module attribute")
        owner.register_parameter(parts[-1], torch.nn.Parameter(source, requires_grad=False))
        return module.get_parameter(name)

    def canonical_name(self, model_id: str, name: str) -> str:
        parameter = self.parameter(model_id, name)
        return next(key for key, tensor in self._modules[model_id].named_parameters() if tensor is parameter)

    def parameter_lock(self, model_id: str, name: str):
        with self._registry_lock:
            canonical = self.canonical_name(model_id, name)
            return self._locks.setdefault((model_id, canonical), threading.RLock())

    def model_lock(self, model_id: str):
        handle = self.runtime_handle(model_id)
        return handle.lock if handle is not None else self._registry_lock

    def write_parameter(self, model_id: str, name: str, tensor: torch.Tensor) -> None:
        with self.parameter_lock(model_id, name), torch.no_grad():
            parameter = self.parameter(model_id, name)
            if parameter.shape != tensor.shape:
                raise Invalid("Parameter write shape mismatch")
            parameter.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))
            for attr in ("_wf_q_packed", "_wf_q_scales", "_wf_q_bits"):
                if hasattr(tensor, attr):
                    setattr(parameter, attr, getattr(tensor, attr))

    def load_tensor_slice(self, model_id: str, tensor_name: str) -> torch.Tensor:
        with self.model_lock(model_id), self.parameter_lock(model_id, tensor_name):
            param = self.parameter(model_id, tensor_name)
            cloned = param.detach().cpu().clone(memory_format=torch.contiguous_format)
            for attr in ("_wf_q_packed", "_wf_q_scales", "_wf_q_bits"):
                if hasattr(param, attr):
                    val = getattr(param, attr)
                    setattr(cloned, attr, val.detach().cpu().clone() if isinstance(val, torch.Tensor) else val)
            return cloned

    def get_all_tensor_names(self, model_id: str) -> list[str]:
        return sorted(self._registered_models.get(model_id, {}))

    def compute_tensor_sha256(self, tensor: torch.Tensor) -> str:
        q_packed = getattr(tensor, "_wf_q_packed", None)
        q_scales = getattr(tensor, "_wf_q_scales", None)
        if isinstance(q_packed, torch.Tensor) and isinstance(q_scales, torch.Tensor):
            h = hashlib.sha256()
            h.update(q_packed.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            h.update(q_scales.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            return h.hexdigest()
        tensor_cpu = tensor.detach().cpu().contiguous()
        return hashlib.sha256(tensor_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


@singleton
def get_tensor_loader() -> TensorLoader:
    return TensorLoader()
