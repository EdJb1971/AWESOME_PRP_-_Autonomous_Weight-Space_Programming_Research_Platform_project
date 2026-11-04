"""Verified safetensors snapshots, staged before directory publication."""

import copy
import hashlib
import os
import shutil
import tempfile
import uuid
from pathlib import Path, PureWindowsPath
from typing import Literal

import torch
from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field
from safetensors import safe_open
from safetensors.torch import save_file

from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.runtime.checkpoints import safetensor_metadata, verify_shard_index
from weightforge.runtime.digests import combine_leaves, logical_state_id, parameter_digest
from weightforge.runtime.models import get_model_runtime, validate_config
from weightforge.transforms.journals import canonical, timestamp
from weightforge.transforms.payloads import file_digest
from weightforge.transforms.rollback_manager import get_rollback_manager


class SaveCheckpointRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    output_path: str = Field(
        min_length=1, max_length=4096, description="Directory under data_dir/models/saved; relative paths resolve there"
    )
    mode: Literal["merged", "delta"] = "merged"
    overwrite: bool = Field(
        False, strict=True, description="Explicitly replace an existing output, retaining its previous directory"
    )


class SavedCheckpoint(BaseModel):
    model_id: str
    output_path: str
    mode: Literal["merged", "delta"]
    base_fingerprint: str
    state_id: str = Field(
        description="Source logical state, retained in weightforge.json; a merged reload is a new base"
    )
    content_digest: str = Field(
        description="Source whole-model digest; independently verified from merged serialized parameters"
    )
    saved_parameters: list[str]
    files: dict[str, str] = Field(description="Artifact filename to SHA-256, excluding the manifest itself")
    manifest_sha256: str
    size_bytes: int
    previous_output_path: str | None
    verification: Literal["merged_model_r1", "parameter_postimages_r1"]


def save_root():
    data = get_settings().data_dir
    return safe_path("models/saved", [data], base=data, must_exist=False)


def output_path(raw):
    root = save_root()
    reserved = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
        prefix + number for prefix in ("COM", "LPT") for number in "123456789¹²³"
    }

    def unsafe_name(part):
        return (
            len(part.encode("utf-8")) > 255
            or part.endswith((".", " "))
            or any(ord(char) < 32 or char in '<>:"|?*\\/' for char in part)
            or part.split(".")[0].rstrip(" ").upper() in reserved
        )

    # Validate raw names before Windows can canonicalize existing trailing-dot/space
    # aliases or interpret device/alternate-stream syntax during resolution.
    raw_tail = raw[len(PureWindowsPath(raw).drive) :]
    if any(unsafe_name(part) for part in raw_tail.replace("\\", "/").split("/") if part not in {"", ".", ".."}):
        raise Invalid("Checkpoint output contains an unsafe or ambiguous folder name")
    try:
        target = safe_path(raw, [root], base=root, must_exist=False)
    except (OSError, RuntimeError) as exc:
        raise Invalid("Unable to resolve checkpoint output path") from exc
    parts = target.relative_to(root).parts
    if target == root or any(part.startswith(".") for part in parts):
        raise Invalid("Choose a named output directory; checkpoint-save internal directories are reserved")
    if any(unsafe_name(part) for part in parts):
        raise Invalid(
            "Checkpoint folder names must avoid reserved devices, alternate streams and ambiguous trailing characters"
        )
    return root, target


def _snapshot(module, selected):
    result, physical = {}, {}
    for name, tensor in module.state_dict().items():
        if selected is not None and name not in selected:
            continue
        key = (
            str(tensor.device),
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
        )
        if key not in physical:
            physical[key] = tensor.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        result[name] = physical[key]
    return result


def _verify_serialized(stage, snapshot, parameters, aliases, mode, expected_digest):
    weights = sorted(stage.glob("*.safetensors"))
    metadata, _ = safetensor_metadata(weights)
    if mode == "merged":
        verify_shard_index(stage, metadata, [stage])
    if set(metadata) - set(snapshot):
        raise StateIntegrityError("Saved checkpoint contains unexpected tensors")
    observed = {}
    # Read one tensor at a time, not another complete model. A shard may contain any alias
    # chosen by HF's tied-weight serializer; all aliases must resolve to identical bytes.
    for name, (_, _, path) in metadata.items():
        with safe_open(path, framework="pt", device="cpu") as source:
            value = source.get_tensor(name)
            if parameter_digest(value) != parameter_digest(snapshot[name]):
                raise StateIntegrityError(f"Serialized tensor differs from the live snapshot: {name}")
            observed[name] = parameter_digest(value)
    leaves = {}
    for canonical_name, names in aliases.items():
        if canonical_name not in parameters:
            continue
        saved = [name for name in names if name in observed]
        if not saved or len({observed[name] for name in saved}) != 1:
            raise StateIntegrityError(f"Saved checkpoint lost a parameter or tied alias: {canonical_name}")
        leaves.update({name: observed[saved[0]] for name in names})
    if mode == "merged" and combine_leaves(leaves) != expected_digest:
        raise StateIntegrityError("Serialized model digest differs from the live edited model")
    if mode == "delta" and set(metadata) != set(parameters):
        raise StateIntegrityError("Delta output differs from the active touched-parameter set")
    # Persistent non-parameter buffers must be present as well.
    missing = set(snapshot) - set(metadata)
    known_aliases = {name for names in aliases.values() for name in names}
    if missing - known_aliases:
        raise StateIntegrityError("Saved checkpoint lost persistent buffers")


def _publish(stage, target, root, overwrite):
    # All moves stay within the configured save root. Keep old output instead of recursively
    # deleting it; readers in this process are serialized by the runtime lock.
    safe_path(stage, [root])
    safe_path(target, [root], must_exist=False)
    previous = None
    if target.exists():
        if not overwrite:
            raise Conflict("Output directory already exists; overwrite=true is required")
        if not target.is_dir():
            raise Invalid("Checkpoint output must be a directory")
        previous = safe_path(root / (".previous-" + uuid.uuid4().hex), [root], must_exist=False)
        target.rename(previous)
    try:
        stage.rename(target)
    except BaseException:
        if previous is not None:
            previous.rename(target)
        raise
    return previous


def save_checkpoint(model_id, request):
    runtime = get_model_runtime()
    root, target = output_path(request.output_path)
    # This order matches load/unload. It also prevents overwriting a source that another
    # loaded model depends on, or loading a half-published output inside this process.
    with runtime._lock:
        handle = runtime.get(model_id)
        with handle.lock:
            for loaded in runtime._handles.values():
                source = loaded.checkpoint_path.resolve()
                if target == source or target.is_relative_to(source) or source.is_relative_to(target):
                    raise Conflict("Output overlaps a loaded checkpoint source")
            digest = handle.verify_state()
            stack = get_rollback_manager().stack(model_id)
            if stack.integrity != "verified":
                raise StateIntegrityError("Cannot save an unverified model state")
            manifests = [record.state_manifest() for record in stack.patches]
            if (
                logical_state_id(handle.base_fingerprint, manifests) != handle.state_id
                or manifests != handle.applied_manifests
            ):
                raise StateIntegrityError("Live patch journal does not match the logical state being saved")
            unique = dict(handle.module.named_parameters())
            parameters_by_id = {id(parameter): name for name, parameter in unique.items()}
            aliases = {name: [] for name in unique}
            for name, parameter in handle.module.named_parameters(remove_duplicate=False):
                aliases[parameters_by_id[id(parameter)]].append(name)
            selected = None if request.mode == "merged" else {record.target_layer for record in stack.patches}
            if selected == set():
                raise Invalid("There are no active touched parameters to save as a delta")
            saved_parameters = sorted(unique if selected is None else selected)
            state = handle.module.state_dict()
            selected_state = state if selected is None else {name: state[name] for name in selected}
            physical = {
                (
                    str(t.device),
                    t.untyped_storage().data_ptr(),
                    t.storage_offset(),
                    tuple(t.shape),
                    tuple(t.stride()),
                    t.dtype,
                ): t
                for t in selected_state.values()
            }
            if sum(t.numel() * t.element_size() for t in physical.values()) > get_settings().max_checkpoint_save_bytes:
                raise Invalid("Checkpoint snapshot exceeds its byte budget")
            root.mkdir(parents=True, exist_ok=True)
            lock_dir = safe_path(".locks", [root], base=root, must_exist=False)
            lock_dir.mkdir(exist_ok=True)
            # One root-wide lock also coordinates parent/child output paths across processes.
            lock_path = safe_path("checkpoint-save.lock", [lock_dir], base=lock_dir, must_exist=False)
            stage = None
            try:
                with FileLock(lock_path, timeout=5):
                    if target.exists() and not request.overwrite:
                        raise Conflict("Output directory already exists; overwrite=true is required")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    stage = safe_path(Path(tempfile.mkdtemp(prefix=".wf-save-", dir=target.parent)), [root])
                    snapshot = _snapshot(handle.module, selected)
                    if request.mode == "merged":
                        # HF normalizes config fields while saving; use a shallow model view and
                        # deep-copied configuration so no live config/tokenizer state is changed.
                        view = copy.copy(handle.module)
                        view.config = copy.deepcopy(handle.module.config)
                        view.generation_config = copy.deepcopy(handle.module.generation_config)
                        view.save_pretrained(
                            stage,
                            state_dict=dict(snapshot),
                            max_shard_size=get_settings().checkpoint_shard_bytes,
                            save_original_format=False,
                            push_to_hub=False,
                        )
                        tokenizer = copy.deepcopy(handle.tokenizer)
                        tokenizer.save_pretrained(stage, push_to_hub=False, save_jinja_files=False)
                        validate_config(stage, [stage])
                    else:
                        save_file(snapshot, stage / "delta.safetensors", metadata={"format": "pt"})
                    _verify_serialized(stage, snapshot, saved_parameters, aliases, request.mode, digest)
                    if handle.verify_state() != digest:
                        raise StateIntegrityError("Live model changed while saving")
                    entries = list(stage.rglob("*"))
                    if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in entries):
                        raise StateIntegrityError("Checkpoint serializer produced a link or non-regular file")
                    paths = [safe_path(path, [stage]) for path in sorted(entries) if path.is_file()]
                    if len(paths) + 1 > 1024:  # include weightforge.json
                        raise Invalid("Checkpoint output exceeds its file-count budget")
                    size = sum(path.stat().st_size for path in paths)
                    hashes = {path.relative_to(stage).as_posix(): file_digest(path) for path in paths}
                    saved_aliases = {name: aliases[name] for name in saved_parameters}
                    manifest = {
                        "schema_version": 1,
                        "mode": request.mode,
                        "created_at": timestamp(),
                        "base_fingerprint": handle.base_fingerprint,
                        "source_state_id": handle.state_id,
                        "source_content_digest": digest,
                        "source_checkpoint": str(handle.checkpoint_path),
                        "saved_parameters": saved_parameters,
                        "parameter_aliases": saved_aliases,
                        "parameter_hashes": {
                            name: handle.parameter_hashes[name] for names in saved_aliases.values() for name in names
                        },
                        "patches": [record.model_dump(mode="json") for record in stack.patches],
                        "files": hashes,
                        "delta_semantics": "parameter_postimages" if selected is not None else None,
                        "verification": "merged_model_r1" if selected is None else "parameter_postimages_r1",
                    }
                    data = canonical(manifest)
                    if len(data) > 8 * 1024**2 or size + len(data) > get_settings().max_checkpoint_save_bytes:
                        raise Invalid("Checkpoint output exceeds its byte or sidecar budget")
                    (stage / "weightforge.json").write_bytes(data)
                    for path in [*paths, stage / "weightforge.json"]:
                        # Windows FlushFileBuffers requires a writable handle.
                        with path.open("r+b") as stream:
                            os.fsync(stream.fileno())
                    previous = _publish(stage, target, root, request.overwrite)
                    stage = None  # Ownership transferred; cleanup must never remove a published directory.
                    return SavedCheckpoint(
                        model_id=model_id,
                        output_path=str(target),
                        mode=request.mode,
                        base_fingerprint=handle.base_fingerprint,
                        state_id=handle.state_id,
                        content_digest=digest,
                        saved_parameters=saved_parameters,
                        files=hashes,
                        manifest_sha256=hashlib.sha256(data).hexdigest(),
                        size_bytes=size + len(data),
                        previous_output_path=str(previous) if previous else None,
                        verification=manifest["verification"],
                    )
            except Timeout as exc:
                raise Conflict("Checkpoint destination is busy; retry save") from exc
            except (OSError, RuntimeError) as exc:
                raise StateIntegrityError(
                    "Unable to save and verify checkpoint; previous output was preserved"
                ) from exc
            finally:
                if stage is not None and stage.exists():
                    checked = safe_path(stage, [root])
                    shutil.rmtree(checked)
