import hashlib
import pickle
from pathlib import Path

import torch
from safetensors import safe_open

from weightforge.config import get_settings
from weightforge.core.errors import Invalid, NotFound
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.hardware.schemas import LayerInfo, ModelArchitectureManifest
from weightforge.runtime.checkpoints import checkpoint_files, safetensor_metadata, verify_shard_index


def get_allowed_storage_roots() -> list[Path]:
    settings = get_settings()
    return [settings.models_dir, *settings.allowed_model_dirs]


def validate_checkpoint_path(checkpoint_path: str) -> Path:
    """Relative paths are resolved against the data dir's ``models/`` folder."""
    return safe_path(checkpoint_path, get_allowed_storage_roots(), base=get_settings().models_dir)


class TensorLoader:
    """Zero-copy parameter discovery using safetensors mmap and in-memory override tracking."""

    def __init__(self):
        self._registered_models: dict[str, dict[str, Path]] = {}
        self._pickle_cache: dict[Path, tuple[tuple[int, int], dict]] = {}
        self._active_overrides: dict[str, dict[str, torch.Tensor]] = {}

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
        valid_path = validate_checkpoint_path(checkpoint_path)
        files = checkpoint_files(valid_path, allow_pickle=allow_pickle)
        tensor_locations: dict[str, Path] = {}
        layers: list[LayerInfo] = []
        all_metadata = {}
        for path in files:
            if path.suffix == ".safetensors":
                metadata, _ = safetensor_metadata([path])
                all_metadata.update(metadata)
                entries = [(name, shape, dtype) for name, (shape, dtype, _) in metadata.items()]
            else:
                entries = [
                    (name, list(value.shape), str(value.dtype)) for name, value in self._pickle_state(path).items()
                ]
            for name, shape, dtype in entries:
                if name in tensor_locations:
                    raise Invalid(f"Duplicate checkpoint tensor: {name}")
                tensor_locations[name] = path
                numel = 1
                for dimension in shape:
                    numel *= dimension
                layers.append(LayerInfo(name=name, shape=shape, dtype=dtype, device="cpu (mmap)", numel=numel))
        if valid_path.is_dir() and all_metadata:
            verify_shard_index(valid_path, all_metadata, [valid_path])
        self._registered_models[model_id] = tensor_locations
        self._active_overrides.pop(model_id, None)
        return ModelArchitectureManifest(
            model_id=model_id, total_parameters=sum(t.numel for t in layers), layers=layers
        )

    def register_in_memory_model(self, model_id: str, state_dict: dict[str, torch.Tensor]) -> ModelArchitectureManifest:
        """Allows registering in-memory tensor state directly."""
        if model_id == "toy":
            raise Invalid("The model ID toy is reserved for the explicit activation demo.")
        layers: list[LayerInfo] = []
        total_params = 0
        self._registered_models[model_id] = {}
        self._active_overrides[model_id] = {}

        for key, tensor in state_dict.items():
            self._active_overrides[model_id][key] = tensor.detach().cpu().clone()
            shape = list(tensor.shape)
            numel = tensor.numel()
            total_params += numel
            layers.append(
                LayerInfo(
                    name=key,
                    shape=shape,
                    dtype=str(tensor.dtype),
                    device="cpu",
                    numel=numel,
                )
            )
        return ModelArchitectureManifest(
            model_id=model_id,
            total_parameters=total_params,
            layers=layers,
        )

    def override_active_tensor(self, model_id: str, tensor_name: str, tensor: torch.Tensor) -> None:
        if model_id not in self._active_overrides:
            self._active_overrides[model_id] = {}
        self._active_overrides[model_id][tensor_name] = tensor.detach().cpu().clone()

    def load_tensor_slice(self, model_id: str, tensor_name: str) -> torch.Tensor:
        if model_id in self._active_overrides and tensor_name in self._active_overrides[model_id]:
            return self._active_overrides[model_id][tensor_name].clone()

        if model_id not in self._registered_models:
            raise NotFound(f"Model '{model_id}' is not registered in loader")
        locations = self._registered_models[model_id]
        if tensor_name not in locations:
            raise NotFound(f"Tensor '{tensor_name}' not found in model '{model_id}'")

        fpath = locations[tensor_name]
        if fpath.name.endswith(".safetensors"):
            with safe_open(str(fpath), framework="pt", device="cpu") as f:
                return f.get_tensor(tensor_name)
        else:
            weights = self._pickle_state(fpath)
            return weights[tensor_name]

    def get_all_tensor_names(self, model_id: str) -> list[str]:
        names = set()
        if model_id in self._registered_models:
            names.update(self._registered_models[model_id].keys())
        if model_id in self._active_overrides:
            names.update(self._active_overrides[model_id].keys())
        return list(names)

    def compute_tensor_sha256(self, tensor: torch.Tensor) -> str:
        tensor_cpu = tensor.detach().cpu().contiguous()
        raw_bytes = tensor_cpu.numpy().tobytes()
        return hashlib.sha256(raw_bytes).hexdigest()


@singleton
def get_tensor_loader() -> TensorLoader:
    return TensorLoader()
