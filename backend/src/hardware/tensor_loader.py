import hashlib
import json
from pathlib import Path
import tempfile
from typing import Dict, List, Optional
import torch
from safetensors import safe_open
from backend.src.config import get_settings
from backend.src.hardware.schemas import LayerInfo, ModelArchitectureManifest


def get_allowed_storage_roots() -> List[Path]:
    settings = get_settings()
    # CWD and the temp dir stay allowed until Slice 0.2 moves tests onto configured roots.
    roots = [
        settings.models_dir.resolve(),
        Path.cwd().resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    roots.extend(Path(d).resolve() for d in settings.allowed_model_dirs)
    return roots


def validate_checkpoint_path(checkpoint_path: str) -> Path:
    if not checkpoint_path or not checkpoint_path.strip():
        raise ValueError("checkpoint_path cannot be empty")

    if "\x00" in checkpoint_path:
        raise ValueError("Invalid checkpoint path format")

    raw_path = Path(checkpoint_path)
    resolved_path = (Path.cwd() / raw_path).resolve() if not raw_path.is_absolute() else raw_path.resolve()

    allowed_roots = get_allowed_storage_roots()
    is_allowed = False
    for root in allowed_roots:
        try:
            resolved_path.relative_to(root)
            is_allowed = True
            break
        except ValueError:
            continue

    if not is_allowed:
        raise ValueError(f"Access denied: checkpoint path '{checkpoint_path}' is outside permitted workspace directories.")

    if not resolved_path.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {resolved_path}")

    return resolved_path


class TensorLoader:
    """Zero-copy parameter discovery using safetensors mmap and in-memory override tracking."""

    def __init__(self):
        self._registered_models: Dict[str, Dict[str, Path]] = {}
        self._active_overrides: Dict[str, Dict[str, torch.Tensor]] = {}

    def register_model_checkpoint(self, model_id: str, checkpoint_path: str) -> ModelArchitectureManifest:
        valid_path = validate_checkpoint_path(checkpoint_path)

        tensor_locations: Dict[str, Path] = {}
        layers: List[LayerInfo] = []
        total_params = 0

        if valid_path.is_file():
            file_list = [valid_path]
        else:
            file_list = list(valid_path.glob("*.safetensors")) + list(valid_path.glob("*.bin")) + list(valid_path.glob("*.pt"))
            if not file_list:
                index_file = valid_path / "model.safetensors.index.json"
                if index_file.exists():
                    with open(index_file, "r", encoding="utf-8") as f:
                        idx_data = json.load(f)
                    weight_map = idx_data.get("weight_map", {})
                    for t_name, shard_file in weight_map.items():
                        shard_path = valid_path / shard_file
                        tensor_locations[t_name] = shard_path

        for fpath in file_list:
            if fpath.name.endswith(".safetensors"):
                with safe_open(str(fpath), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        tensor_locations[key] = fpath
                        shape = list(f.get_slice(key).get_shape())
                        numel = 1
                        for dim in shape:
                            numel *= dim
                        total_params += numel
                        layers.append(
                            LayerInfo(
                                name=key,
                                shape=shape,
                                dtype=str(f.get_slice(key).get_dtype()),
                                device="cpu (mmap)",
                                numel=numel,
                            )
                        )
            elif fpath.name.endswith((".bin", ".pt", ".pth")):
                weights = torch.load(str(fpath), map_location="cpu", mmap=True, weights_only=True)
                for key, val in weights.items():
                    if isinstance(val, torch.Tensor):
                        tensor_locations[key] = fpath
                        shape = list(val.shape)
                        numel = val.numel()
                        total_params += numel
                        layers.append(
                            LayerInfo(
                                name=key,
                                shape=shape,
                                dtype=str(val.dtype),
                                device="cpu (mmap)",
                                numel=numel,
                            )
                        )

        self._registered_models[model_id] = tensor_locations
        return ModelArchitectureManifest(
            model_id=model_id,
            total_parameters=total_params,
            layers=layers,
        )

    def register_in_memory_model(self, model_id: str, state_dict: Dict[str, torch.Tensor]) -> ModelArchitectureManifest:
        """Allows registering in-memory tensor state directly."""
        layers: List[LayerInfo] = []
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
            raise KeyError(f"Model '{model_id}' is not registered in loader")
        locations = self._registered_models[model_id]
        if tensor_name not in locations:
            raise KeyError(f"Tensor '{tensor_name}' not found in model '{model_id}'")

        fpath = locations[tensor_name]
        if fpath.name.endswith(".safetensors"):
            with safe_open(str(fpath), framework="pt", device="cpu") as f:
                return f.get_tensor(tensor_name)
        else:
            weights = torch.load(str(fpath), map_location="cpu", mmap=True, weights_only=True)
            return weights[tensor_name]

    def get_all_tensor_names(self, model_id: str) -> List[str]:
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


def get_tensor_loader() -> TensorLoader:
    global _default_loader
    if "_default_loader" not in globals():
        _default_loader = TensorLoader()
    return _default_loader
