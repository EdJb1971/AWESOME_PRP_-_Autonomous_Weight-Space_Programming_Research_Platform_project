# Durable patch journals (Slice 2.2)

> Slice 2.3 adds realised budgets, dry-run, row/column edits and uploaded factors, including verification of factor provenance on restore. See [Edit operations](edit-operations.md) for the current edit API. Existing 2.2 journals remain readable.

Loaded inference models now save their ordered patch stack and `state_id → content_digest` records after each successful apply, replay, revert or reset. A journal has a stable UUID and an increasing revision; unloading a model or restarting the server leaves it on disk. A model receives its journal on the first mutation. A reset saves an empty active stack while retaining prior state and UUID history.

## Restore a model state

1. Load the original base checkpoint with the same dtype, through Model Explorer or `POST /api/v1/models/load`.
2. Find the journal in Weight Transforms, or call `GET /api/v1/models/patch-journals/saved?limit=50&offset=0`.
3. Restore it with **Restore saved stack**, or `POST /api/v1/models/{model_id}/patches/restore` and `{"journal_id":"<saved UUID>"}`.

Restore requires a verified baseline model with no active patches. It never automatically loads a path from saved metadata or replaces an edited model. The saved path and dtype help the user choose the base; the live base fingerprint is the authority. Missing journals return 404. Damaged journals remain visible in the list with a diagnostic; they are never silently treated as an empty stack. Listing verifies metadata only, not every payload.

Before writing any live parameter, restore verifies the document version/checksum/schema and logical identity, compares the base fingerprint, rereads every unique checkpoint parameter, verifies active payload and operation-provenance hashes, and checks target metadata and ordered preimages. It reconstructs touched tensors in CPU staging and checks their combined model digest against the saved digest. Only then does it publish live tensors and import state records. A final full verification must match both saved identifiers. A write failure restores the previous baseline tensors and ledger without attaching the journal.

The same pre/post values support exact fp32, fp16 and bf16 restore (R1); operations are never recomputed. Full low-rank factors and scalar/sparse operation arguments remain in hash-addressed JSON provenance sidecars, while safetensors preserve the realised parameter-dtype values. Subsequent undo uses the recovered stack and retains earlier edits and state identities.

## Storage and concurrency

Files live under the configured data directory:

- `patch-journals/<UUID>.json`: versioned document plus SHA-256 checksum, active records, previously used patch records and state/digest records.
- `patch-journals/<UUID>.lock`: local cross-process file lock.
- `patch-blobs/<SHA-256>.safetensors` and `.json`: immutable value payloads and operation provenance.

Journal writes flush and fsync a temporary file, then atomically replace the head while holding the journal lock. Revision comparison prevents two loaded copies of the same journal from overwriting each other's progress. A stale writer receives 409 and its live edit is rolled back. Reload a base and restore the latest journal to continue. A failed disk commit leaves the previous journal, live tensors and ledger intact. After a process crash the head is an old or new complete document; a crash after commit but before the API response can leave the last operation saved but unacknowledged, so inspect the journal before retrying.

Checksums detect corruption; they are not signatures or protection against an attacker able to rewrite the trusted data directory. Hardware power-loss guarantees, distributed filesystems, portable artifact import/export and automatic garbage collection are outside this slice. Do not remove payload/provenance files referenced by a saved journal.

## Bounds and limitations

All API routes require bearer authentication. Restore accepts a UUID rather than a path. Paths for journals, locks and payloads are confined to the data directory, including symlink checks. Unknown versions, duplicate JSON keys, malformed metadata, duplicate patch identities and inconsistent state records fail closed. Payload files retain their size, dtype, shape, coordinate and finiteness validation.

`WEIGHTFORGE_MAX_PATCH_JOURNAL_BYTES` defaults to 8 MiB. Each journal permits at most 4,096 historical patch records and 16,384 state records; active patches retain their existing configurable cap. `WEIGHTFORGE_MAX_PATCH_RESTORE_BYTES` defaults to 1 GiB for the two CPU staging copies of touched parameters. Payload decoding also uses its existing per-blob budget. The list is paginated (at most 100 rows/request) and capped at 10,000 journal files. A journal lock times out after five seconds with 409.

Durability applies to real loaded inference models. Header-only inspection containers retain live-only edit/revert behavior and do not claim a whole-model state. Slice 2.1 payload files without a journal cannot recover a lost ordered stack. Migration of such orphan files is not implied. Post-cast budget/rounding reports and uploaded factors remain Slice 2.3; scientific success still requires Phase 3 evaluation.

Deterministic T1 covers an actual fresh Python-process restore, all three dtypes and sparse/dense/low-rank payloads, retained state/UUID history and undo, changed bases, missing/tampered payloads and provenance, malformed/checksummed metadata, storage failure, partial live-write rollback, revision races, bounds, auth and symlink confinement. The real-API browser test unloads/reloads the base and restores identical state/content identifiers, saving a screenshot for inspection. No pretrained behavior claim or T2 demonstration is introduced by this storage slice.
