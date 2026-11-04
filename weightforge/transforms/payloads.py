"""Content-addressed safetensors values: no user-controlled paths or pickle payloads."""

import hashlib
import math
import re
import uuid

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file

from weightforge.config import get_settings
from weightforge.core.errors import Invalid, StateIntegrityError
from weightforge.core.paths import safe_path


def blob_root():
    data = get_settings().data_dir
    return safe_path("patch-blobs", [data], base=data, must_exist=False)


def payload_path(digest):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise Invalid("Invalid patch payload digest")
    root = blob_root()
    return safe_path(f"{digest}.safetensors", [root], base=root, must_exist=False)


def file_digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def store_payload(before, after, indices=None):
    tensors = {"before": before.contiguous(), "after": after.contiguous()}
    if indices is not None:
        tensors["indices"] = indices.contiguous()
    if sum(t.numel() * t.element_size() for t in tensors.values()) > get_settings().max_patch_blob_bytes:
        raise Invalid("Patch payload exceeds its byte budget")
    root = blob_root()
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f"{uuid.uuid4().hex}.tmp"
    try:
        from safetensors.torch import save_file

        save_file(dict(sorted(tensors.items())), temporary)
        digest = file_digest(temporary)
        target = payload_path(digest)
        if target.exists():
            if file_digest(target) != digest:
                raise StateIntegrityError("Existing patch payload is corrupt")
        else:
            temporary.replace(target)
        return digest
    finally:
        temporary.unlink(missing_ok=True)


def load_payload(record):
    if record.storage == "dense" and record.touched_elements != math.prod(record.shape):
        raise StateIntegrityError("Dense payload element count differs from its manifest")
    path = payload_path(record.payload_digest)
    path = safe_path(path, [blob_root()])
    if path.stat().st_size > get_settings().max_patch_blob_bytes + 1024**2:
        raise Invalid("Patch payload exceeds its byte budget")
    if file_digest(path) != record.payload_digest:
        raise StateIntegrityError("Patch payload failed its hash check")
    try:
        with safe_open(path, framework="pt", device="cpu") as source:
            keys = set(source.keys())
            expected = {"before", "after", "indices"} if record.storage == "sparse" else {"before", "after"}
            if keys != expected:
                raise StateIntegrityError("Invalid patch payload tensor names")
            shape = [record.touched_elements] if record.storage == "sparse" else record.shape
            dtype = record.dtype.removeprefix("torch.")
            expected_dtype = {"float32": "F32", "float16": "F16", "bfloat16": "BF16"}[dtype]
            for name in ("before", "after"):
                if source.get_slice(name).get_shape() != shape or source.get_slice(name).get_dtype() != expected_dtype:
                    raise StateIntegrityError("Patch payload shape/dtype differs from its manifest")
            if record.storage == "sparse" and (
                source.get_slice("indices").get_dtype() != "I64" or source.get_slice("indices").get_shape() != shape
            ):
                raise StateIntegrityError("Invalid sparse payload index header")
        tensors = load_file(path)
        if any(not torch.isfinite(tensors[name]).all() for name in ("before", "after")):
            raise StateIntegrityError("Non-finite patch payload values")
        if record.storage == "sparse":
            indices = tensors["indices"]
            count = 1
            for dimension in record.shape:
                count *= dimension
            if indices.numel() != indices.unique().numel() or (indices < 0).any() or (indices >= count).any():
                raise StateIntegrityError("Invalid sparse payload coordinates")
        return tensors
    except (SafetensorError, OSError) as exc:
        raise StateIntegrityError("Invalid safetensors patch payload") from exc
