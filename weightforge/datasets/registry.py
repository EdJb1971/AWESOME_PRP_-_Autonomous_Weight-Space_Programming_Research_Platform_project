"""Bounded JSONL validation and staged publication. No labels in public models."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from filelock import FileLock, Timeout
from pydantic import ValidationError

from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound, PayloadTooLarge, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.datasets.schemas import (
    DatasetExamples,
    DatasetImportResult,
    DatasetInfo,
    DatasetList,
    DatasetRecord,
    PublicExample,
    Split,
)


def strict_json(raw: bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def constant(_value):
        raise ValueError("non-finite number")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)


def canonical(record: DatasetRecord) -> bytes:
    return (
        json.dumps(
            record.model_dump(
                exclude_none=True, exclude={"history_policy"} if record.task != "conversation" else set()
            ),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def dataset_root() -> Path:
    settings = get_settings()
    return safe_path("datasets", [settings.data_dir], base=settings.data_dir, must_exist=False)


def validate_lines(source: Path, destination: Path | None = None):
    """Reads at most one bounded line at a time; errors never echo input values."""
    settings = get_settings()
    digest = hashlib.sha256()
    splits = {split: 0 for split in ("dev", "val", "test")}
    tasks = {task: 0 for task in ("completion", "choice", "lm")}
    records = []  # Bounded by both record and canonical-byte limits.
    size = 0
    raw_size = 0
    identities = set()
    output = destination.open("xb") if destination else None
    try:
        with source.open("rb") as stream:
            line_number = 0
            while raw := stream.readline(settings.max_dataset_line_bytes + 1):
                line_number += 1
                raw_size += len(raw)
                if len(raw) > settings.max_dataset_line_bytes:
                    raise PayloadTooLarge(f"Line {line_number}: line byte limit exceeded")
                if raw_size > settings.max_dataset_upload_bytes:
                    raise PayloadTooLarge(f"Line {line_number}: dataset byte limit exceeded")
                if line_number > settings.max_dataset_records:
                    raise PayloadTooLarge(f"Line {line_number}: record limit exceeded")
                try:
                    # Cap nesting before JSON/Pydantic recursively constructs metadata.
                    text = raw.decode("utf-8")
                    depth = 0
                    quoted = escaped = False
                    for character in text:
                        if escaped:
                            escaped = False
                        elif quoted and character == "\\":
                            escaped = True
                        elif character == '"':
                            quoted = not quoted
                        elif not quoted and character in "[{":
                            depth += 1
                            if depth > 12:
                                raise ValueError("nesting limit")
                        elif not quoted and character in "]}":
                            depth -= 1
                    record = DatasetRecord.model_validate(strict_json(raw))
                    encoded = canonical(record)
                except (ValueError, UnicodeError, RecursionError, ValidationError) as exc:
                    raise Invalid(f"Line {line_number}: invalid UTF-8, JSON or dataset record schema") from exc
                if record.example_id is not None:
                    if record.example_id in identities:
                        raise Invalid(f"Line {line_number}: duplicate example_id")
                    identities.add(record.example_id)
                size += len(encoded)
                if len(encoded) > settings.max_dataset_line_bytes:
                    raise PayloadTooLarge(f"Line {line_number}: canonical line byte limit exceeded")
                if size > settings.max_dataset_upload_bytes:
                    raise PayloadTooLarge(f"Line {line_number}: canonical dataset byte limit exceeded")
                digest.update(encoded)
                if output:
                    output.write(encoded)
                records.append(record)
                splits[record.split] += 1
                tasks.setdefault(record.task, 0)
                tasks[record.task] += 1
        if not records:
            raise Invalid("Line 1: dataset must contain at least one record")
        if output:
            output.flush()
            os.fsync(output.fileno())
    finally:
        if output:
            output.close()
    return digest.hexdigest(), size, splits, tasks, records


class DatasetRegistry:
    def __init__(self):
        # Initialize once before concurrent service calls; avoid racing creation
        # of missing Windows path components during resolve().
        root = dataset_root()
        root.mkdir(parents=True, exist_ok=True)
        # Resolve once before any worker acquires the file. Windows realpath can
        # retain an extended-path prefix when its two handle lookups race an
        # exclusive file lock, making a confined path appear outside its root.
        # FileLock keeps per-thread acquisition state and coordinates processes.
        self._writer_lock = FileLock(str(safe_path(".registry.lock", [root], base=root, must_exist=False)))

    def _directory(self, dataset_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", dataset_id):
            raise Invalid("Invalid dataset ID")
        root = dataset_root()
        return safe_path(dataset_id, [root], base=root, must_exist=False)

    def _info(self, dataset_id: str) -> DatasetInfo:
        directory = self._directory(dataset_id)
        if not directory.exists():
            raise NotFound("Dataset not found")
        try:
            path = safe_path("manifest.json", [directory], base=directory)
            if not path.is_file():
                raise ValueError("manifest is not a regular file")
            with path.open("rb") as stream:
                raw = stream.read(8193)
            if len(raw) > 8192:
                raise ValueError("oversize manifest")
            info = DatasetInfo.model_validate(strict_json(raw))
            if info.dataset_id != dataset_id or info.content_hash != dataset_id:
                raise ValueError("identity mismatch")
            return info
        except (OSError, ValueError, ValidationError, NotFound) as exc:
            raise StateIntegrityError("Dataset manifest is damaged") from exc

    def read_verified(self, dataset_id: str):
        info = self._info(dataset_id)
        directory = self._directory(dataset_id)
        try:
            path = safe_path("records.jsonl", [directory], base=directory)
            if not path.is_file():
                raise ValueError("records are not a regular file")
            digest, size, splits, tasks, records = validate_lines(path)
            if (digest, size, splits, tasks, len(records)) != (
                info.content_hash,
                info.canonical_bytes,
                info.splits,
                info.tasks,
                info.records,
            ):
                raise ValueError("content mismatch")
            return info, records
        except (OSError, ValueError, Invalid, PayloadTooLarge, NotFound) as exc:
            raise StateIntegrityError("Dataset content is damaged or exceeds current limits") from exc

    def import_file(self, source: Path, name: str) -> DatasetImportResult:
        root = dataset_root()
        root.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".stage-", dir=root))
        try:
            digest, size, splits, tasks, records = validate_lines(source, stage / "records.jsonl")
            info = DatasetInfo(
                dataset_id=digest,
                content_hash=digest,
                name=name,
                records=len(records),
                canonical_bytes=size,
                splits=splits,
                tasks=tasks,
            )
            with (stage / "manifest.json").open("xb") as stream:
                stream.write(info.model_dump_json().encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            try:
                with self._writer_lock.acquire(timeout=5):
                    destination = self._directory(digest)
                    if destination.exists():
                        previous, _ = self.read_verified(digest)
                        return DatasetImportResult(dataset=previous, deduplicated=True)
                    if (
                        sum(1 for entry in root.iterdir() if re.fullmatch(r"[0-9a-f]{64}", entry.name))
                        >= get_settings().max_registered_datasets
                    ):
                        raise Conflict("Dataset registry is full")
                    stage.rename(destination)
                    stage = None
                    return DatasetImportResult(dataset=info, deduplicated=False)
            except Timeout as exc:
                raise Conflict("Dataset registry is busy; retry import") from exc
        except OSError as exc:
            raise StateIntegrityError("Unable to publish dataset") from exc
        finally:
            if stage is not None:
                shutil.rmtree(safe_path(stage, [root]))

    def list(self, offset: int, limit: int) -> DatasetList:
        root = dataset_root()
        if not root.exists():
            return DatasetList(items=[], total=0, offset=offset, limit=limit)
        ids = sorted(entry.name for entry in root.iterdir() if re.fullmatch(r"[0-9a-f]{64}", entry.name))
        if len(ids) > get_settings().max_registered_datasets:
            raise StateIntegrityError("Dataset registry exceeds configured capacity")
        return DatasetList(
            items=[self._info(item) for item in ids[offset : offset + limit]],
            total=len(ids),
            offset=offset,
            limit=limit,
        )

    def examples(self, dataset_id: str, split: Split, offset: int, limit: int) -> DatasetExamples:
        _, records = self.read_verified(dataset_id)
        selected = [(index, record) for index, record in enumerate(records) if record.split == split]
        # IDs reveal no imported metadata; fixed server-derived ordinals are opaque to source IDs.
        items = [
            PublicExample(example_id=f"record-{index + 1:08d}", prompt=record.prompt)
            for index, record in selected[offset : offset + limit]
        ]
        return DatasetExamples(
            dataset_id=dataset_id, split=split, items=items, total=len(selected), offset=offset, limit=limit
        )


@singleton
def get_dataset_registry() -> DatasetRegistry:
    return DatasetRegistry()
