"""Bounded metadata parsing and safe checkpoint discovery, without tensor allocation."""

import hashlib
import json
import math
import struct
from pathlib import Path, PureWindowsPath

from safetensors import SafetensorError, safe_open

from weightforge.core.errors import Invalid
from weightforge.core.paths import safe_path


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Invalid(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise Invalid(f"Non-finite JSON number: {value}")


def read_json(path: Path, cap: int = 4 * 1024 * 1024) -> dict:
    try:
        with path.open("rb") as stream:
            payload = stream.read(cap + 1)
        if len(payload) > cap:
            raise Invalid(f"Metadata exceeds size limit: {path.name}")
        data = json.loads(payload, object_pairs_hook=_unique, parse_constant=_reject_constant)
        if not isinstance(data, dict):
            raise Invalid(f"Expected a JSON object: {path.name}")
        return data
    except (OSError, ValueError, RecursionError) as exc:
        raise Invalid(f"Invalid metadata: {path.name}") from exc


def checkpoint_files(path: Path, *, allow_pickle: bool = False, roots: list[Path] | None = None) -> list[Path]:
    roots = roots or [path if path.is_dir() else path.parent]
    if path.is_file():
        files = [path]
    else:
        index = next(
            (
                path / name
                for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
                if (path / name).exists()
            ),
            None,
        )
        if index is not None:
            index = safe_path(index, roots)
            mapping = read_json(index).get("weight_map")
            if not isinstance(mapping, dict) or not mapping or len(mapping) > 100_000:
                raise Invalid("Invalid checkpoint weight_map")
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
                raise Invalid("Invalid checkpoint shard names")
            for name in mapping.values():
                if Path(name).name != name or PureWindowsPath(name).drive or "\\" in name or name in {".", ".."}:
                    raise Invalid("Shard path is outside permitted directories")
            files = [safe_path(name, roots, base=path) for name in sorted(set(mapping.values()))]
        else:
            files = sorted(path.glob("*.safetensors"))
            if not files:
                files = sorted(p for p in path.iterdir() if p.suffix in {".bin", ".pt", ".pth"})
        files = [safe_path(p, roots) for p in files]
    if not files or len(files) > 1024:
        raise Invalid("No supported checkpoint files (or too many shards)")
    for file in files:
        if file.suffix not in {".safetensors", ".bin", ".pt", ".pth"}:
            raise Invalid("Unsupported checkpoint format")
        if file.suffix != ".safetensors" and not allow_pickle:
            raise Invalid("Pickle checkpoints require explicit allow_pickle=true")
    return files


def safetensor_metadata(files: list[Path]) -> tuple[dict, list[dict]]:
    tensors = {}
    signatures = []
    try:
        for path in files:
            with path.open("rb") as stream:
                size_bytes = stream.read(8)
                if len(size_bytes) != 8:
                    raise Invalid("Truncated safetensors header")
                length = struct.unpack("<Q", size_bytes)[0]
                if length > 16 * 1024 * 1024:
                    raise Invalid("Safetensors header exceeds size limit")
                header = stream.read(length)
            stat = path.stat()
            signatures.append(
                {
                    "path": str(path),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "header_hash": hashlib.sha256(header).hexdigest(),
                }
            )
            with safe_open(str(path), framework="pt", device="cpu") as source:
                for name in source.keys():  # noqa: SIM118 -- safe_open has keys(), but is not iterable.
                    if name in tensors:
                        raise Invalid(f"Duplicate tensor across shards: {name}")
                    view = source.get_slice(name)
                    shape = list(view.get_shape())
                    if len(shape) > 8 or math.prod(shape) > 8_000_000_000:
                        raise Invalid("Checkpoint tensor exceeds dimension limits")
                    tensors[name] = (shape, view.get_dtype(), path)
        return tensors, signatures
    except (OSError, RuntimeError, SafetensorError) as exc:
        raise Invalid("Invalid safetensors checkpoint") from exc


def verify_shard_index(directory: Path, metadata: dict, roots: list[Path]) -> None:
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return
    mapping = read_json(safe_path(index, roots)).get("weight_map", {})
    if set(mapping) != set(metadata):
        raise Invalid("Shard index does not match checkpoint tensor names")
    for name, (_, _, path) in metadata.items():
        if safe_path(mapping[name], roots, base=directory) != path:
            raise Invalid("Shard index points to the wrong tensor file")
