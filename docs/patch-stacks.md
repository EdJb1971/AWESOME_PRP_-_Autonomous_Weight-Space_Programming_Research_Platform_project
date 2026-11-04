# Patch stacks (Slice 2.1)

> Slice 2.2 adds automatic durable journals and explicit restart restore. See [Patch persistence](patch-persistence.md) for current storage, restore and concurrency behavior. Session-only statements below describe the original 2.1 implementation.

Weight edits now form an ordered journal for each loaded model. Revert restores only the selected patch's saved preimage. An earlier sparse patch can be reverted when every later edit of the same physical parameter touches disjoint coordinates. Overlapping sparse edits and dense edits must be reverted from the top down; refusal is HTTP 409. Tied parameter aliases share a canonical target and lock.

Each patch has a generated UUID. Explicit canonical UUIDs remain accepted for client compatibility, but applying a previously used UUID is refused. Stored-value replay may use the same UUID on another matching base; an active duplicate or a different manifest under the same UUID is refused. Portable state manifests exclude ephemeral runtime model IDs and whole-parameter contextual hashes. Operation requests are retained in hash-addressed JSON sidecars for provenance.

## Exact values and state identity

Application computes on CPU in fp32 with deterministic algorithms enabled, then casts once to the parameter dtype. Sparse payloads store unique flattened coordinates and pre/post values. Dense scale/low-rank payloads store full pre/post tensors. Content-addressed safetensors files preserve fp32, fp16 or bf16 bytes. Replay writes these saved values, checks their preimage and performs a full verification; it does not recompute from operation parameters. This is the R1 exact-weight guarantee. It does not imply cross-device bit-identical inference (R2).

`state_id` hashes the base fingerprint and ordered portable manifests. `content_digest` combines cached per-parameter dtype/shape/byte hashes, including tied aliases. A write reads the live parameter back and updates only that parameter's leaves. Every produced logical state has a recorded digest; returning to a previous state must reproduce its recorded contents. Failed writes or ledger publication restore both live values and the previous ledger.

## API and workbench

All routes require the normal bearer token:

| Route | Behavior |
|---|---|
| `GET /api/v1/models/{id}/patches` | Ordered active records and current integrity diagnostic |
| `POST /api/v1/models/{id}/patches/{patch_id}/revert` | Individual revert with touched-parameter verification |
| `POST /api/v1/models/{id}/patches/replay` | Accept a returned patch record and write its locally stored, hash-checked values |
| `POST /api/v1/models/{id}/verify` | `{"mode":"fast"}` checks parameters touched since load/reset (including reverted edits); `{"mode":"full"}` checks every parameter |
| `POST /api/v1/models/{id}/reset` | `{}` restores all checkpoint parameters after verifying current state; `{"recover_corruption":true}` explicitly permits discarding corrupted live state |
| `POST /api/v1/transforms/rollback` | Compatibility endpoint with individual-revert semantics |

Apply and revert automatically verify their written parameter. Reset and replay verify the full model. Reports name their scope and checked parameters. Fast verification uses cached leaves for untouched parameters and cannot detect an out-of-band change there; use full verification to audit arbitrary live-memory corruption. Full verification raises `StateIntegrityError` (409) and names the corrupted parameters. Corrupted models remain listed for explicit recovery, while inference/trace operations refuse them.

Weight Transforms shows the server's active journal across route changes, with individual revert, fast/full verification and a confirmation for whole-model reset. A corruption diagnostic exposes baseline recovery. Reset rereads and validates the original checkpoint before changing anything. Source files are never modified.

## Bounds and current limits

The HTTP body cap still applies. Sparse JSON has a 65,536-entry cap; patch names and targets are bounded. `WEIGHTFORGE_MAX_PATCH_BLOB_BYTES` defaults to 512 MiB of tensor payload; reads also allow a bounded safetensors header. `WEIGHTFORGE_MAX_ACTIVE_PATCHES` defaults to 128 per model. Replay accepts hash handles rather than paths, validates payload SHA-256, keys, shapes, dtypes, finite values and unique in-range indices, and refuses base/parameter/preimage mismatches. Blob paths, including a symlinked blob directory, must remain under the data directory.

The active journal and state records are in memory. Payload files survive restart, but this slice does not restore a journal or provide portable artifact import/export; Slice 2.2 owns durable restore. Unload discards a model's active journal. No automatic blob garbage collection ships here. Header-only inspection IDs can edit/revert parameters, but do not claim a whole inference-model identity or support reset/replay. Post-cast delta statistics and realised-value budgets remain Slice 2.3. Direct Python callers must enable `torch.use_deterministic_algorithms(True)`; API startup enables it.

T1 tests prove A/B/top revert returns exactly to A's weights and both identifiers, disjoint middle undo, non-commuting refusal, corruption naming/recovery, fp32/fp16/bf16 stored-value replay, failure rollback, tamper/preimage/base refusals, budgets, auth and path confinement. CPU-to-CUDA replay is tested when CUDA is available and otherwise explicitly skipped.
