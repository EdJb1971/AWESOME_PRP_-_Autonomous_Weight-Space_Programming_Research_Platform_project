"""Content-addressed safetensors values: no user-controlled paths or pickle payloads."""

import hashlib
import json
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


def load_provenance(record):
    from weightforge.transforms.journals import unique_keys
    from weightforge.transforms.manifest_validator import PatchManifest

    digest = record.provenance.request_digest
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise StateIntegrityError("Patch is missing its operation provenance digest")
    root = blob_root()
    path = safe_path(digest + ".json", [root], base=root)
    cap = get_settings().max_request_body_bytes
    if not path.is_file() or path.stat().st_size > cap:
        raise StateIntegrityError("Patch provenance exceeds its byte budget or is not a file")
    with path.open("rb") as stream:
        data = stream.read(cap + 1)
    if len(data) > cap or hashlib.sha256(data).hexdigest() != digest:
        raise StateIntegrityError("Patch operation provenance failed its hash check")
    try:
        values = json.loads(data, object_pairs_hook=unique_keys)
        manifest = PatchManifest.model_validate(
            {**values, "model_id": "provenance", "patch_id": record.patch_id}, context={"stored_provenance": True}
        )
        if manifest.operation.value != record.operation:
            raise ValueError("Operation differs")
        if manifest.factor_id:
            from weightforge.transforms.factors import read_factor_reference

            artifact, _ = read_factor_reference(manifest.factor_id)
            if artifact.base_fingerprint != record.base_fingerprint or artifact.target_layer != record.target_layer:
                raise StateIntegrityError("Factor provenance belongs to a different base or parameter")
        return manifest
    except (ValueError, TypeError) as exc:
        raise StateIntegrityError("Invalid patch operation provenance") from exc


def store_provenance(data):
    if len(data) > get_settings().max_request_body_bytes:
        raise Invalid("Patch operation provenance exceeds its byte budget")
    digest = hashlib.sha256(data).hexdigest()
    root = blob_root()
    root.mkdir(parents=True, exist_ok=True)
    path = safe_path(digest + ".json", [root], base=root, must_exist=False)
    if path.exists():
        if path.stat().st_size != len(data) or file_digest(path) != digest:
            raise StateIntegrityError("Stored patch operation provenance is corrupt")
        return digest
    temporary = safe_path(uuid.uuid4().hex + ".tmp", [root], base=root, must_exist=False)
    try:
        import os

        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except OSError as exc:
        raise StateIntegrityError("Unable to store patch operation provenance") from exc
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def store_payload(before, after, indices=None):
    tensors = {"before": before.contiguous(), "after": after.contiguous()}
    if indices is not None:
        tensors["indices"] = indices.contiguous()
    for prefix, obj in (("before", before), ("after", after)):
        q_packed = getattr(obj, "_wf_q_packed", None)
        q_scales = getattr(obj, "_wf_q_scales", None)
        q_bits = getattr(obj, "_wf_q_bits", None)
        if isinstance(q_packed, torch.Tensor) and isinstance(q_scales, torch.Tensor) and q_bits in {"8bit", "4bit"}:
            tensors[f"{prefix}_q_packed"] = q_packed.detach().cpu().contiguous()
            tensors[f"{prefix}_q_scales"] = q_scales.detach().cpu().contiguous()
            tensors[f"{prefix}_q_bits"] = torch.tensor([8 if q_bits == "8bit" else 4], dtype=torch.uint8)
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
            q_optional = {
                "before_q_packed",
                "before_q_scales",
                "before_q_bits",
                "after_q_packed",
                "after_q_scales",
                "after_q_bits",
            }
            if not expected.issubset(keys) or (keys - expected - q_optional):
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
        for prefix in ("before", "after"):
            if f"{prefix}_q_packed" in tensors and f"{prefix}_q_scales" in tensors and f"{prefix}_q_bits" in tensors:
                from weightforge.runtime.quantization import attach_quantized_metadata

                b_val = int(tensors[f"{prefix}_q_bits"][0].item())
                bits_str = "8bit" if b_val == 8 else "4bit"
                attach_quantized_metadata(
                    tensors[prefix],
                    tensors[f"{prefix}_q_packed"],
                    tensors[f"{prefix}_q_scales"],
                    bits_str,  # type: ignore[arg-type]
                )
        return tensors
    except (SafetensorError, OSError) as exc:
        raise StateIntegrityError("Invalid safetensors patch payload") from exc
