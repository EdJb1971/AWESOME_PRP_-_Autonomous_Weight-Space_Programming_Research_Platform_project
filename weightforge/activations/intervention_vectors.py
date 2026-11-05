"""Small, hash-checked direction artifacts. Payloads contain fp32 values, never Python objects."""

import hashlib
import json
import re
import uuid

import torch
from pydantic import ValidationError
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from weightforge.activations.intervention_schemas import VectorInfo
from weightforge.activations.real_tracer import _file_hash, model_evidence
from weightforge.config import get_settings
from weightforge.core.errors import Invalid, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.runtime.checkpoints import read_json


def vector_paths(vector_id):
    if not re.fullmatch(r"[0-9a-f]{32}", vector_id):
        raise Invalid("Invalid vector ID")
    root = get_settings().data_dir / "steering-vectors"
    return (
        root,
        safe_path(f"{vector_id}.json", [root], base=root, must_exist=False),
        safe_path(f"{vector_id}.safetensors", [root], base=root, must_exist=False),
    )


def validate_direction(tensor, width):
    if tensor.ndim != 1 or tensor.numel() != width or width > 8192:
        raise Invalid(f"Direction must have exactly {width} elements (at most 8192)")
    tensor = tensor.detach().float().cpu().contiguous()
    if not torch.isfinite(tensor).all():
        raise Invalid("Direction must be finite in fp32")
    return tensor


def direction_digest(tensor):
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def store_direction(handle, hook_point, tensor, source, positive_inputs, negative_inputs, counts):
    tensor = validate_direction(tensor, tensor.numel())
    info = VectorInfo(
        vector_id=uuid.uuid4().hex,
        model_id=handle.model_id,
        base_fingerprint=handle.base_fingerprint,
        state_id=handle.state_id,
        content_digest=handle.verify_state(),
        hook_point=hook_point,
        source=source,
        dimension=tensor.numel(),
        l2_norm=tensor.double().norm().item(),
        direction_digest=direction_digest(tensor),
        positive_inputs=positive_inputs,
        negative_inputs=negative_inputs,
        counts=counts,
        **model_evidence(handle),
    )
    root, metadata, payload = vector_paths(info.vector_id)
    root.mkdir(parents=True, exist_ok=True)
    save_file({"direction": tensor.clone()}, payload)
    metadata.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pinned": False,
                "vector": info.model_dump(mode="json"),
                "tensor_sha256": _file_hash(payload),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    from weightforge.hardware.memory_guard import get_memory_guard

    get_memory_guard().enforce_disk_retention("steering_vector")
    return info


def load_direction(handle, vector_id, hook_point=None):
    root, metadata_path, payload_path = vector_paths(vector_id)
    metadata = read_json(safe_path(metadata_path, [root]), 1024**2)
    try:
        if metadata.get("schema_version") != 1:
            raise Invalid("Unsupported vector schema version")
        info = VectorInfo.model_validate(metadata["vector"])
        if info.vector_id != vector_id or info.base_fingerprint != handle.base_fingerprint:
            raise StateIntegrityError("Stored direction belongs to a different base model")
        if info.config_digest != model_evidence(handle)["config_digest"]:
            raise StateIntegrityError("Stored direction configuration differs from this model")
        if hook_point is not None and hook_point != info.hook_point:
            raise Invalid("Stored direction belongs to a different canonical hook")
        payload_path = safe_path(payload_path, [root])
        if payload_path.stat().st_size > 1024**2 or _file_hash(payload_path) != metadata["tensor_sha256"]:
            raise StateIntegrityError("Stored direction payload failed its size/hash check")
        tensors = load_file(payload_path, device="cpu")
        if set(tensors) != {"direction"} or tensors["direction"].dtype != torch.float32:
            raise StateIntegrityError("Invalid direction tensor payload")
        tensor = validate_direction(tensors["direction"], info.dimension)
        if direction_digest(tensor) != info.direction_digest:
            raise StateIntegrityError("Direction contents differ from recorded metadata")
        return info, tensor
    except (KeyError, ValidationError) as exc:
        raise Invalid("Malformed direction metadata") from exc
    except (OSError, SafetensorError) as exc:
        raise StateIntegrityError("Invalid direction artifact") from exc
