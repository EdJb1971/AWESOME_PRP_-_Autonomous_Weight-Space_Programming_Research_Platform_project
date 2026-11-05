"""Ordered live patch stacks with atomic, revisioned durable journals."""

import datetime
import hashlib
import json
import threading
import uuid

import torch
from starlette.concurrency import run_in_threadpool

from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound, StateIntegrityError
from weightforge.core.singletons import singleton
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.runtime.digests import combine_leaves, parameter_digest
from weightforge.transforms.journals import JournalDocument, journal_lock, read_journal, save_journal, timestamp
from weightforge.transforms.manifest_validator import VerificationReport
from weightforge.transforms.payloads import load_payload, load_provenance, store_payload, store_provenance
from weightforge.transforms.stack_schemas import PatchRecord, PatchStack


class RollbackManager:
    def __init__(self):
        self._records: dict[str, list[PatchRecord]] = {}
        self._expected: dict[tuple[str, str], str] = {}
        self._used_ids: set[str] = set()
        self._identities: dict[str, dict] = {}
        self._bindings: dict[str, tuple[str, int]] = {}
        self._history: dict[str, dict[str, PatchRecord]] = {}
        self._records_lock = threading.RLock()

    def compute_sha256(self, tensor):
        q_packed = getattr(tensor, "_wf_q_packed", None)
        q_scales = getattr(tensor, "_wf_q_scales", None)
        if isinstance(q_packed, torch.Tensor) and isinstance(q_scales, torch.Tensor):
            h = hashlib.sha256()
            h.update(q_packed.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            h.update(q_scales.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            return h.hexdigest()
        value = tensor.detach().cpu().contiguous()
        return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

    def forget_model(self, model_id):
        with self._records_lock:
            self._records.pop(model_id, None)
            self._bindings.pop(model_id, None)
            self._history.pop(model_id, None)
            self._expected = {key: value for key, value in self._expected.items() if key[0] != model_id}

    def has_patch(self, patch_id):
        with self._records_lock:
            return any(record.patch_id == patch_id for records in self._records.values() for record in records)

    def _verify(self, model_id, name, current):
        loader = get_tensor_loader()
        handle = loader.runtime_handle(model_id)
        if handle is not None:
            handle.verify_state("fast", [name])
        expected = self._expected.get((model_id, name))
        if expected is not None and expected != self.compute_sha256(current):
            raise StateIntegrityError(f"Corrupted live parameter: {name}")

    def _publish(self, model_id, name, current, candidate, records):
        loader = get_tensor_loader()
        handle = loader.runtime_handle(model_id)
        expected_hash = self.compute_sha256(candidate)
        snapshot = handle.ledger_snapshot() if handle else None
        try:
            loader.write_parameter(model_id, name, candidate)
            observed = loader.load_tensor_slice(model_id, name)
            if self.compute_sha256(observed) != expected_hash:
                raise StateIntegrityError(f"Live write differs from stored values: {name}")
            get_memory_guard().cache_cpu_tensor(name, candidate, model_id=model_id)
            if handle is not None:
                handle.commit_state([record.state_manifest() for record in records], {name: candidate})
                self._persist(model_id, records)
        except BaseException:
            # Restore directly even if the writer itself failed or partially wrote. Metadata is unpublished.
            with torch.no_grad():
                parameter = loader.parameter(model_id, name)
                parameter.copy_(current.to(parameter))
            if handle:
                handle.restore_ledger(snapshot)
            get_memory_guard().forget_tensors([name], model_id=model_id)
            raise
        self._records[model_id] = records
        self._expected[model_id, name] = expected_hash

    def _persist(self, model_id, records):
        handle = get_tensor_loader().runtime_handle(model_id)
        if handle is None:
            return
        history = dict(self._history.get(model_id, {}))
        for record in records:
            if record.patch_id not in history:
                load_provenance(record)
                history[record.patch_id] = record
        if len(history) > 4096 or len(handle.state_records) > 16384:
            raise Invalid("Patch journal history/state-record budget is exhausted")
        journal_id, revision = self._bindings.get(model_id, (str(uuid.uuid4()), 0))
        document = JournalDocument(
            journal_id=journal_id,
            revision=revision + 1,
            updated_at=timestamp(),
            checkpoint_path=str(handle.checkpoint_path),
            dtype=str(next(handle.module.parameters()).dtype).removeprefix("torch."),
            base_fingerprint=handle.base_fingerprint,
            state_id=handle.state_id,
            content_digest=handle.expected_digest,
            patches=records,
            history=list(history.values()),
            state_records=handle.state_records,
        )
        save_journal(document, revision)
        self._bindings[model_id] = journal_id, document.revision
        self._history[model_id] = history

    def apply_values(self, manifest, candidate, indices, category):
        loader = get_tensor_loader()
        model_id = manifest.model_id
        name = loader.canonical_name(model_id, manifest.target_layer)
        with (
            loader.model_lock(model_id),
            loader._registry_lock,
            loader.parameter_lock(model_id, name),
            self._records_lock,
        ):
            records = list(self._records.get(model_id, []))
            if manifest.patch_id in self._used_ids:
                raise Conflict("Patch UUID has already been used")
            if len(records) >= get_settings().max_active_patches:
                raise Conflict("Model active-patch budget is exhausted")
            current = loader.load_tensor_slice(model_id, name)
            self._verify(model_id, name, current)
            baseline = loader.load_baseline_tensor(model_id, name)
            before = current.reshape(-1)[indices].clone() if indices is not None else current
            after = candidate.reshape(-1)[indices].clone() if indices is not None else candidate
            digest = store_payload(before, after, indices)
            handle = loader.runtime_handle(model_id)
            base = handle.base_fingerprint if handle else self.compute_sha256(baseline)
            provenance = manifest.model_dump(mode="json")
            provenance.pop("model_id", None)
            provenance.pop("patch_id", None)
            # Full operation parameters retained in a bounded JSON sidecar, not multiplied into stack responses.
            data = json.dumps(provenance, sort_keys=True, separators=(",", ":")).encode()
            request_hash = store_provenance(data)
            record = PatchRecord(
                patch_id=manifest.patch_id,
                base_fingerprint=base,
                target_layer=name,
                patch_name=manifest.patch_name or "patch",
                operation=manifest.operation.value,
                category=category,
                shape=list(current.shape),
                dtype=str(current.dtype),
                payload_digest=digest,
                touched_elements=before.numel(),
                storage="sparse" if indices is not None else "dense",
                before_hash=self.compute_sha256(current),
                after_hash=self.compute_sha256(candidate),
                provenance={
                    "request_digest": request_hash,
                    "rank": manifest.rank,
                    "scale_factor": manifest.scale_factor,
                },
            )
            self._publish(model_id, name, current, candidate, [*records, record])
            self._used_ids.add(record.patch_id)
            self._identities[record.patch_id] = record.state_manifest()
            return record, self.compute_sha256(baseline)

    async def rollback_to_baseline(self, model_id, patch_id):
        """Compatibility name; now reverts only the requested patch, never wipes a stack."""
        return await run_in_threadpool(self.revert, model_id, patch_id)

    def revert(self, model_id, patch_id):
        loader = get_tensor_loader()
        with loader.model_lock(model_id), loader._registry_lock, self._records_lock:
            records = list(self._records.get(model_id, []))
            index = next((i for i, record in enumerate(records) if record.patch_id == patch_id), None)
            if index is None:
                if self.has_patch(patch_id):
                    raise Invalid("Patch belongs to a different model")
                raise NotFound("Patch is not active for this model")
            record = records[index]
            name = record.target_layer
            with loader.parameter_lock(model_id, name):
                current = loader.load_tensor_slice(model_id, name)
                self._verify(model_id, name, current)
                values = load_payload(record)
                for later in records[index + 1 :]:
                    if later.target_layer != name:
                        continue
                    if record.storage != "sparse" or later.storage != "sparse":
                        raise Conflict("Non-commuting middle patch: revert overlapping patches from the top down")
                    other = load_payload(later)["indices"]
                    if torch.isin(values["indices"], other).any():
                        raise Conflict("Non-commuting middle patch: edited coordinates overlap")
                candidate = current.clone()
                selected = candidate.reshape(-1)[values["indices"]] if record.storage == "sparse" else candidate
                if not torch.equal(
                    selected.reshape(-1).view(torch.uint8), values["after"].reshape(-1).view(torch.uint8)
                ):
                    raise StateIntegrityError(f"Live patch postimage differs: {name}")
                if record.storage == "sparse":
                    candidate.reshape(-1)[values["indices"]] = values["before"]
                else:
                    candidate.copy_(values["before"])
                    for attr in ("_wf_q_packed", "_wf_q_scales", "_wf_q_bits"):
                        if hasattr(values["before"], attr):
                            setattr(candidate, attr, getattr(values["before"], attr))
                records.pop(index)
                self._publish(model_id, name, current, candidate, records)
                return self.report(model_id, name)

    def replay(self, model_id, record):
        loader = get_tensor_loader()
        name = loader.canonical_name(model_id, record.target_layer)
        with (
            loader.model_lock(model_id),
            loader._registry_lock,
            loader.parameter_lock(model_id, name),
            self._records_lock,
        ):
            records = list(self._records.get(model_id, []))
            known = self._identities.get(record.patch_id)
            if known is not None and known != record.state_manifest():
                raise Conflict("Patch UUID identifies a different stored manifest")
            if any(item.patch_id == record.patch_id for item in records):
                raise Conflict("Patch UUID is already active")
            if len(records) >= get_settings().max_active_patches:
                raise Conflict("Model active-patch budget is exhausted")
            current = loader.load_tensor_slice(model_id, name)
            self._verify(model_id, name, current)
            handle = loader.runtime_handle(model_id)
            if handle is None or record.base_fingerprint != handle.base_fingerprint:
                raise StateIntegrityError("Replay requires the recorded base model")
            if record.target_layer != name or record.shape != list(current.shape) or record.dtype != str(current.dtype):
                raise StateIntegrityError("Replay parameter metadata differs from the live model")
            handle.verify_state()
            values = load_payload(record)
            candidate = current.clone()
            selected = candidate.reshape(-1)[values["indices"]] if record.storage == "sparse" else candidate
            if not torch.equal(selected.reshape(-1).view(torch.uint8), values["before"].reshape(-1).view(torch.uint8)):
                raise StateIntegrityError("Replay preimage does not match the current state")
            if record.storage == "sparse":
                candidate.reshape(-1)[values["indices"]] = values["after"]
            else:
                candidate.copy_(values["after"])
                for attr in ("_wf_q_packed", "_wf_q_scales", "_wf_q_bits"):
                    if hasattr(values["after"], attr):
                        setattr(candidate, attr, getattr(values["after"], attr))
            self._publish(model_id, name, current, candidate, [*records, record])
            self._used_ids.add(record.patch_id)
            self._identities[record.patch_id] = record.state_manifest()
            return self.report(model_id, name, mode="full")

    def report(self, model_id, name=None, mode="fast"):
        loader = get_tensor_loader()
        handle = loader.runtime_handle(model_id)
        names = [name] if name else [target for owner, target in self._expected if owner == model_id]
        if mode == "full" and handle:
            names = list(handle.parameter_hashes)
        digest = handle.verify_state(mode, names) if handle else None
        return VerificationReport(
            success=True,
            model_id=model_id,
            state_id=handle.state_id if handle else None,
            content_digest=digest,
            verified_hash=loader.compute_tensor_sha256(loader.load_tensor_slice(model_id, name))
            if name
            else digest or "",
            verification_scope="full_model" if mode == "full" else "fast",
            restores_original_baseline=not self._records.get(model_id),
            restored_at=datetime.datetime.now(datetime.UTC).isoformat(),
            checked_parameters=names,
        )

    def stack(self, model_id):
        loader = get_tensor_loader()
        with loader.model_lock(model_id), loader._registry_lock, self._records_lock:
            handle = loader.runtime_handle(model_id)
            if handle is None and model_id not in loader._registered_models:
                raise NotFound("Model not found")
            error = None
            try:
                digest = handle.verify_state() if handle else None
            except StateIntegrityError as exc:
                error, digest = str(exc), None
            return PatchStack(
                journal_id=self._bindings.get(model_id, (None, None))[0],
                journal_revision=self._bindings.get(model_id, (None, None))[1],
                model_id=model_id,
                state_id=handle.state_id if handle else None,
                content_digest=digest,
                integrity="corrupted" if error else "verified" if handle else "parameter_container",
                integrity_error=error,
                patches=self._records.get(model_id, []),
            )

    def reset(self, model_id, recover_corruption=False):
        loader = get_tensor_loader()
        handle = loader.runtime_handle(model_id)
        if handle is None:
            raise NotFound("Reset requires a loaded inference model")
        with handle.lock, loader._registry_lock, self._records_lock:
            if not recover_corruption:
                handle.verify_state()
            parameters = dict(handle.module.named_parameters())
            baseline = {name: loader.load_baseline_tensor(model_id, name) for name in parameters}
            aliases = dict(handle.module.named_parameters(remove_duplicate=False))
            leaves = {
                name: parameter_digest(baseline[next(key for key, value in parameters.items() if value is parameter)])
                for name, parameter in aliases.items()
            }
            if combine_leaves(leaves) != handle.base_fingerprint:
                raise StateIntegrityError("Checkpoint baseline differs from the registered base fingerprint")
            previous = {name: loader.load_tensor_slice(model_id, name) for name in parameters}
            snapshot = handle.ledger_snapshot()
            try:
                for name, tensor in baseline.items():
                    loader.write_parameter(model_id, name, tensor)
                handle.commit_state([], baseline)
                handle.verify_state()
                self._persist(model_id, [])
            except BaseException:
                with torch.no_grad():
                    for name, tensor in previous.items():
                        parameter = loader.parameter(model_id, name)
                        parameter.copy_(tensor.to(parameter))
                handle.restore_ledger(snapshot)
                raise
            self._records[model_id] = []
            self._expected = {key: value for key, value in self._expected.items() if key[0] != model_id}
            get_memory_guard().forget_tensors(list(parameters))
            return self.report(model_id, mode="full")

    def restore(self, model_id, journal_id):
        from filelock import Timeout

        loader = get_tensor_loader()
        handle = loader.runtime_handle(model_id)
        if handle is None:
            raise NotFound("Restore requires a loaded inference model")
        try:
            with handle.lock, loader._registry_lock, self._records_lock, journal_lock(journal_id):
                document = read_journal(journal_id)
                handle.verify_state()
                if self._records.get(model_id) or handle.expected_digest != handle.base_fingerprint:
                    raise Conflict("Restore requires a freshly loaded or reset baseline model")
                if document.base_fingerprint != handle.base_fingerprint:
                    raise StateIntegrityError("Saved journal base fingerprint differs from the loaded checkpoint")
                if len(document.patches) > get_settings().max_active_patches:
                    raise Invalid("Saved stack exceeds the active-patch budget")
                for record in document.history:
                    known = self._identities.get(record.patch_id)
                    if known is not None and known != record.state_manifest():
                        raise StateIntegrityError("Saved patch UUID conflicts with known identity")
                # Re-read every unique baseline parameter before any patch write. A source modified
                # after this model was loaded must fail too, including untouched parameters.
                try:
                    for name, _ in handle.module.named_parameters():
                        loader.load_baseline_tensor(model_id, name)
                except Conflict as exc:
                    raise StateIntegrityError("Checkpoint baseline changed since this model was loaded") from exc
                parameters = {}
                for record in document.patches:
                    name = loader.canonical_name(model_id, record.target_layer)
                    parameter = loader.parameter(model_id, name)
                    if (
                        name != record.target_layer
                        or list(parameter.shape) != record.shape
                        or str(parameter.dtype) != record.dtype
                    ):
                        raise StateIntegrityError("Saved patch parameter metadata differs from the loaded model")
                    parameters[name] = parameter
                if (
                    sum(p.numel() * p.element_size() * 2 for p in parameters.values())
                    > get_settings().max_patch_restore_bytes
                ):
                    raise Invalid("Saved stack exceeds its restore staging byte budget")
                before = {name: loader.load_tensor_slice(model_id, name) for name in parameters}
                candidates = {name: value.clone() for name, value in before.items()}
                for record in document.patches:
                    request = load_provenance(record)
                    if loader.canonical_name(model_id, request.target_layer) != record.target_layer:
                        raise StateIntegrityError("Saved operation provenance targets a different parameter")
                    values = load_payload(record)
                    candidate = candidates[record.target_layer]
                    selected = candidate.reshape(-1)[values["indices"]] if record.storage == "sparse" else candidate
                    if not torch.equal(
                        selected.reshape(-1).view(torch.uint8), values["before"].reshape(-1).view(torch.uint8)
                    ):
                        raise StateIntegrityError("Saved patch preimage differs from the reconstructed stack")
                    if record.storage == "sparse":
                        candidate.reshape(-1)[values["indices"]] = values["after"]
                    else:
                        candidate.copy_(values["after"])
                        for attr in ("_wf_q_packed", "_wf_q_scales", "_wf_q_bits"):
                            if hasattr(values["after"], attr):
                                setattr(candidate, attr, getattr(values["after"], attr))
                leaves = dict(handle.parameter_hashes)
                for name, parameter in handle.module.named_parameters(remove_duplicate=False):
                    for target, written in parameters.items():
                        if parameter is written:
                            leaves[name] = parameter_digest(candidates[target])
                if combine_leaves(leaves) != document.content_digest:
                    raise StateIntegrityError("Reconstructed stack differs from the saved content digest")
                states = {**handle.state_records, **document.state_records}
                if any(states[key] != value for key, value in handle.state_records.items()):
                    raise StateIntegrityError("Saved state records conflict with known contents")
                snapshot = handle.ledger_snapshot()
                try:
                    for name, value in candidates.items():
                        loader.write_parameter(model_id, name, value)
                    handle.state_records = states
                    handle.commit_state([record.state_manifest() for record in document.patches], candidates)
                    if handle.state_id != document.state_id or handle.verify_state() != document.content_digest:
                        raise StateIntegrityError("Restored live state differs from the saved journal")
                except BaseException:
                    with torch.no_grad():
                        for name, value in before.items():
                            parameter = loader.parameter(model_id, name)
                            parameter.copy_(value.to(parameter))
                    handle.restore_ledger(snapshot)
                    get_memory_guard().forget_tensors(list(parameters))
                    raise
                self._records[model_id] = list(document.patches)
                self._bindings[model_id] = journal_id, document.revision
                self._history[model_id] = {record.patch_id: record for record in document.history}
                self._used_ids.update(self._history[model_id])
                self._identities.update({record.patch_id: record.state_manifest() for record in document.history})
                self._expected.update(
                    {(model_id, name): self.compute_sha256(value) for name, value in candidates.items()}
                )
                get_memory_guard().forget_tensors(list(parameters))
                return self.report(model_id, mode="full")
        except Timeout as exc:
            raise Conflict("Saved journal is busy; retry restore") from exc
        except OSError as exc:
            raise StateIntegrityError("Unable to read saved journal or its payloads") from exc


@singleton
def get_rollback_manager() -> RollbackManager:
    return RollbackManager()
