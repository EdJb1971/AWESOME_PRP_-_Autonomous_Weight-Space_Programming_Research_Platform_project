"""Size-bounded safetensors factor artifacts, bound to a real base and parameter."""

import hashlib
import json
import math
import re
import struct
import uuid

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file

from weightforge.config import get_settings
from weightforge.core.errors import Invalid, NotFound, PayloadTooLarge, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.transforms.journals import canonical, unique_keys
from weightforge.transforms.payloads import file_digest


class FactorArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: int = Field(1, ge=1, le=1)
    factor_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_layer: str = Field(min_length=1, max_length=1024)
    target_shape: list[int] = Field(min_length=2, max_length=2)
    u_shape: list[int] = Field(min_length=2, max_length=2)
    v_shape: list[int] = Field(min_length=2, max_length=2)


def factor_root():
    data = get_settings().data_dir
    return safe_path("patch-factors", [data], base=data, must_exist=False)


def factor_path(digest, suffix):
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise Invalid("Invalid factor artifact handle")
    root = factor_root()
    return safe_path(digest + suffix, [root], base=root, must_exist=False)


def target_metadata(model_id, target_layer):
    loader = get_tensor_loader()
    handle = loader.runtime_handle(model_id)
    if handle is None:
        raise NotFound("Factor uploads require a loaded inference model")
    with handle.lock:
        handle.verify_state()
        name = loader.canonical_name(model_id, target_layer)
        shape = list(loader.parameter(model_id, name).shape)
        if len(shape) != 2:
            raise Invalid("Uploaded low-rank factors require a matrix parameter")
        return handle.base_fingerprint, name, shape


def factor_header(path, target_shape):
    if path.stat().st_size > get_settings().max_factor_upload_bytes:
        raise PayloadTooLarge("Factor upload exceeds its byte budget")
    try:
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise Invalid("Truncated safetensors factor header")
            length = struct.unpack("<Q", prefix)[0]
            if length > 65536:
                raise Invalid("Factor header exceeds 64 KiB")
            header = json.loads(stream.read(length), object_pairs_hook=unique_keys)
            if not isinstance(header, dict) or set(header) - {"__metadata__"} != {"U", "V"}:
                raise Invalid("Factor safetensors must contain exactly U and V")
        with safe_open(path, framework="pt", device="cpu") as source:
            shapes = []
            for name in ("U", "V"):
                view = source.get_slice(name)
                shape = view.get_shape()
                if len(shape) != 2 or any(d <= 0 for d in shape) or view.get_dtype() not in {"F32", "F16", "BF16"}:
                    raise Invalid("Factors must be nonempty fp32/fp16/bf16 matrices")
                if math.prod(shape) * 4 > get_settings().max_factor_upload_bytes * 4:
                    raise Invalid("Factor dimensions exceed the element budget")
                shapes.append(shape)
            u, v = shapes
            if u[1] != v[0] or not 1 <= u[1] <= 8192:
                raise Invalid("Inner dimension mismatch or unsupported factor rank")
            if [u[0], v[1]] != target_shape:
                raise Invalid("Factor product shape differs from target parameter")
        # Validate numeric payloads in bounded raw-byte chunks before any Torch allocation.
        with path.open("rb") as stream:
            for name in ("U", "V"):
                tensor_header = header[name]
                start, end = tensor_header["data_offsets"]
                stream.seek(8 + length + start)
                remaining = end - start
                while remaining:
                    chunk = stream.read(min(1024**2, remaining))
                    if not chunk:
                        raise Invalid("Truncated factor data")
                    dtype = tensor_header["dtype"]
                    view = np.frombuffer(chunk, dtype={"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[dtype])
                    nonfinite = np.any((view & 0x7F80) == 0x7F80) if dtype == "BF16" else not np.isfinite(view).all()
                    if nonfinite:
                        raise Invalid("Factor upload contains non-finite values")
                    remaining -= len(chunk)
        return u, v
    except (SafetensorError, ValueError, TypeError, KeyError, OverflowError) as exc:
        if isinstance(exc, Invalid):
            raise
        raise Invalid("Malformed safetensors factor upload") from exc


def finish_upload(path, model_id, target_layer):
    base, name, shape = target_metadata(model_id, target_layer)
    u_shape, v_shape = factor_header(path, shape)
    payload_digest = file_digest(path)
    body = {
        "schema_version": 1,
        "payload_digest": payload_digest,
        "base_fingerprint": base,
        "target_layer": name,
        "target_shape": shape,
        "u_shape": u_shape,
        "v_shape": v_shape,
    }
    factor_id = hashlib.sha256(canonical(body)).hexdigest()
    artifact = FactorArtifact(factor_id=factor_id, **body)
    payload = factor_path(payload_digest, ".safetensors")
    if payload.exists() and file_digest(payload) != payload_digest:
        raise StateIntegrityError("Stored factor payload is corrupt")
    if not payload.exists():
        path.replace(payload)
    metadata = factor_path(factor_id, ".json")
    data = canonical(artifact.model_dump(mode="json"))
    if metadata.exists() and metadata.read_bytes() != data:
        raise StateIntegrityError("Stored factor metadata is corrupt")
    root = factor_root()
    temporary = safe_path(uuid.uuid4().hex + ".tmp", [root], base=root, must_exist=False)
    try:
        import os

        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(metadata)
    finally:
        temporary.unlink(missing_ok=True)
    return artifact


def read_factor_reference(factor_id):
    path = factor_path(factor_id, ".json")
    if not path.is_file():
        raise NotFound("Uploaded factor artifact not found")
    if path.stat().st_size > 65536:
        raise StateIntegrityError("Factor metadata exceeds its byte budget")
    try:
        with path.open("rb") as stream:
            data = stream.read(65537)
        artifact = FactorArtifact.model_validate(json.loads(data, object_pairs_hook=unique_keys))
        body = artifact.model_dump(mode="json", exclude={"factor_id"})
        if artifact.factor_id != factor_id or hashlib.sha256(canonical(body)).hexdigest() != factor_id:
            raise StateIntegrityError("Factor metadata failed its hash check")
        payload = factor_path(artifact.payload_digest, ".safetensors")
        if not payload.is_file():
            raise NotFound("Uploaded factor payload not found")
        if payload.stat().st_size > get_settings().max_factor_upload_bytes:
            raise PayloadTooLarge("Factor payload exceeds its byte budget")
        if file_digest(payload) != artifact.payload_digest:
            raise StateIntegrityError("Factor payload failed its hash check")
        u, v = factor_header(payload, artifact.target_shape)
        if u != artifact.u_shape or v != artifact.v_shape:
            raise StateIntegrityError("Factor shapes differ from saved metadata")
        return artifact, payload
    except (ValueError, TypeError, KeyError) as exc:
        if isinstance(exc, (Invalid, StateIntegrityError)):
            raise
        raise StateIntegrityError("Invalid stored factor metadata") from exc


def load_factors(factor_id, model_id, target_layer):
    artifact, path = read_factor_reference(factor_id)
    base, name, shape = target_metadata(model_id, target_layer)
    if (artifact.base_fingerprint, artifact.target_layer, artifact.target_shape) != (base, name, shape):
        raise Invalid("Uploaded factors belong to a different base or parameter")
    tensors = load_file(path)
    return tensors["U"], tensors["V"]
