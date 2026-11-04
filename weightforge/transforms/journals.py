"""Versioned, checksummed journals. Atomic replacement and revision CAS protect disk publication."""

import datetime
import hashlib
import json
import os
import re
import uuid
from typing import Annotated, Literal

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field

from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.runtime.digests import logical_state_id
from weightforge.transforms.stack_schemas import PatchRecord

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
JournalId = Annotated[str, Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")]


class JournalDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal[1] = 1
    journal_id: JournalId
    revision: int = Field(ge=1)
    updated_at: str = Field(max_length=64)
    checkpoint_path: str = Field(min_length=1, max_length=4096)
    dtype: Literal["float32", "float16", "bfloat16"]
    base_fingerprint: Digest
    state_id: Digest
    content_digest: Digest
    patches: list[PatchRecord] = Field(max_length=4096)
    history: list[PatchRecord] = Field(max_length=4096)
    state_records: dict[Digest, Digest] = Field(max_length=16384)

    def check_identity(self):
        expected = logical_state_id(self.base_fingerprint, [record.state_manifest() for record in self.patches])
        if expected != self.state_id or self.state_records.get(expected) != self.content_digest:
            raise StateIntegrityError("Journal logical state/content record is inconsistent")
        base_id = logical_state_id(self.base_fingerprint, [])
        if self.state_records.get(base_id) != self.base_fingerprint:
            raise StateIntegrityError("Journal baseline record is inconsistent")
        history = {record.patch_id: record for record in self.history}
        if len(history) != len(self.history) or len({r.patch_id for r in self.patches}) != len(self.patches):
            raise StateIntegrityError("Journal has duplicate patch UUIDs")
        for record in self.history:
            if record.base_fingerprint != self.base_fingerprint:
                raise StateIntegrityError("Journal contains a patch for a different base")
        for record in self.patches:
            if history.get(record.patch_id) != record:
                raise StateIntegrityError("Active journal patch differs from its history")


class JournalSummary(BaseModel):
    journal_id: str
    integrity: Literal["metadata_verified", "corrupted"]
    integrity_error: str | None = None
    revision: int | None = None
    checkpoint_path: str | None = None
    dtype: str | None = None
    state_id: str | None = None
    content_digest: str | None = None
    base_fingerprint: str | None = None
    patch_count: int | None = None
    updated_at: str | None = None


def journal_root():
    data = get_settings().data_dir
    return safe_path("patch-journals", [data], base=data, must_exist=False)


def journal_path(journal_id, suffix=".json"):
    if not re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", journal_id):
        raise Invalid("Invalid journal UUID")
    root = journal_root()
    return safe_path(journal_id + suffix, [root], base=root, must_exist=False)


def journal_lock(journal_id):
    root = journal_root()
    root.mkdir(parents=True, exist_ok=True)
    return FileLock(journal_path(journal_id, ".lock"), timeout=5)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def read_journal(journal_id):
    path = journal_path(journal_id)
    if not path.exists():
        raise NotFound("Saved patch journal not found")
    if not path.is_file() or path.stat().st_size > get_settings().max_patch_journal_bytes:
        raise StateIntegrityError("Saved journal exceeds its metadata byte budget or is not a file")
    try:
        with path.open("rb") as stream:
            data = stream.read(get_settings().max_patch_journal_bytes + 1)
        if len(data) > get_settings().max_patch_journal_bytes:
            raise ValueError("Oversize journal")
        envelope = json.loads(data, object_pairs_hook=unique_keys)
        if set(envelope) != {"document", "sha256"}:
            raise ValueError("Invalid envelope")
        if hashlib.sha256(canonical(envelope["document"])).hexdigest() != envelope["sha256"]:
            raise StateIntegrityError("Saved journal failed its checksum")
        document = JournalDocument.model_validate(envelope["document"])
        if document.journal_id != journal_id:
            raise StateIntegrityError("Saved journal UUID differs from its filename")
        document.check_identity()
        return document
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise StateIntegrityError("Saved journal metadata is invalid") from exc


def save_journal(document, previous_revision):
    document.check_identity()
    body = document.model_dump(mode="json")
    data = canonical({"document": body, "sha256": hashlib.sha256(canonical(body)).hexdigest()})
    if len(data) > get_settings().max_patch_journal_bytes:
        raise Invalid("Patch journal exceeds its metadata byte budget")
    try:
        with journal_lock(document.journal_id):
            path = journal_path(document.journal_id)
            if previous_revision:
                if read_journal(document.journal_id).revision != previous_revision:
                    raise Conflict("Saved journal changed; reload a base model and restore its latest revision")
            elif path.exists():
                raise Conflict("Journal UUID already exists")
            if document.revision != previous_revision + 1:
                raise Conflict("Invalid journal revision transition")
            temporary = journal_path(document.journal_id, f".{uuid.uuid4().hex}.tmp")
            try:
                with temporary.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    except Timeout as exc:
        raise Conflict("Saved journal is busy; retry the operation") from exc
    except OSError as exc:
        raise StateIntegrityError("Unable to commit saved journal; live edit was cancelled") from exc


def list_journals(limit=50, offset=0):
    root = journal_root()
    if not root.exists():
        return []
    result = []
    # Stable pagination; do not load payload blobs or silently omit damaged metadata.
    from itertools import islice

    paths = list(islice(root.glob("*.json"), 10001))
    if len(paths) > 10000:
        raise Invalid("Saved journal directory exceeds its listing budget")
    for path in islice(sorted(paths), offset, offset + limit):
        try:
            doc = read_journal(path.stem)
            result.append(
                JournalSummary(
                    journal_id=doc.journal_id,
                    integrity="metadata_verified",
                    revision=doc.revision,
                    checkpoint_path=doc.checkpoint_path,
                    dtype=doc.dtype,
                    state_id=doc.state_id,
                    content_digest=doc.content_digest,
                    base_fingerprint=doc.base_fingerprint,
                    patch_count=len(doc.patches),
                    updated_at=doc.updated_at,
                )
            )
        except (Invalid, NotFound, StateIntegrityError) as exc:
            result.append(JournalSummary(journal_id=path.stem, integrity="corrupted", integrity_error=str(exc)))
    return result


def timestamp():
    return datetime.datetime.now(datetime.UTC).isoformat()
