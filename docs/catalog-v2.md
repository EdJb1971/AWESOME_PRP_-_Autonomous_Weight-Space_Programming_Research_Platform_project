# Catalog v2: reproducible artifacts (Slice 4.3)

`weightforge/catalog/catalog_service.py` and `weightforge/catalog/router.py` implement the verified-artifact catalog, portable `.wfpatch` export/import, and **R1–R4** replay verification, while keeping unverified experiment archives strictly separate.

## Registration from passed regression gates

`POST /api/v1/catalog/register` requires a `regression_id` whose `RegressionReport` achieved `scientific_gate_passed: true` (`decision == "passed"` and `target_decision == "supported"`). Legacy patch-only registration remains refused (`501`).

- The catalog entry stores the full `PatchRecord` manifests, content-addressed safetensors payloads and operation provenance digests, `base_fingerprint`, `state_id`, `content_digest`, evaluation results with bootstrap confidence intervals (`claims`), dataset hashes, protocol, hypothesis (from the experiment session or protocol objective), execution environment, and seeds.
- `GET /api/v1/catalog/entries` returns real global `total` counts (`SELECT count(*)` across matching filters) with `offset` and `limit` pagination. Historical records remain explicitly labeled `verification_status: "legacy_unverified"`.

## Portable `.wfpatch` export, import and zip security

- `GET /api/v1/catalog/entries/{catalog_id}/export` packages a verified catalog entry into a portable `.wfpatch` zip containing `manifest.json` (`format: "weightforge-wfpatch-v1"`), `payload-{sha256}.safetensors`, and `provenance-{sha256}.json`.
- `POST /api/v1/catalog/import` validates uploaded `.wfpatch` archives before any file or weight is written:
  - Enforces `WEIGHTFORGE_MAX_WFPATCH_UPLOAD_BYTES` (default 64 MiB), `WEIGHTFORGE_MAX_WFPATCH_UNCOMPRESSED_BYTES` (default 128 MiB), and `WEIGHTFORGE_MAX_WFPATCH_COMPRESSION_RATIO` (default `50.0` zip-bomb guard), checking both zip headers and actual decompressed byte streams.
  - Rejects path components, `..`, drive letters, duplicate names, and any file extension other than `.json` or `.safetensors` (no pickle, no executable code, no zip-slip).
  - Verifies that `manifest.base_fingerprint` matches a locally loaded base model before writing blobs or updating the catalog.
  - Verifies the SHA-256 of every payload and provenance blob against its content-addressed name and validates safetensors headers/shapes/dtypes/finiteness.

## Replay verification (R1–R4)

`POST /api/v1/catalog/entries/{catalog_id}/replay` executes a full replay on a clean loaded base model:

1. Verifies `handle.base_fingerprint == record.base_fingerprint` and ensures the model has no active patches.
2. Re-applies the stored patch values (`manager.replay`).
3. Runs a full verification of `state_id` **and** `content_digest` (**R1** required; any mismatch raises `409 StateIntegrityError`).
4. Re-runs the recorded `EvaluationProtocol` with `use_cache=False`, compares per-panel metrics and per-example scores against the original evaluation and confidence intervals, and reverts the replayed patches in `finally` so the loaded base remains clean.
5. Returns a `CatalogReplayReport` stating `weights_r1: true` and `achieved_level`:
   - `R1+R2` when environment and seed match and all per-example scores and metrics are bit-identical,
   - `R1+R3` when cross-device/library outputs fall within the numerical tolerance (`1e-3` for `fp32`, `2e-2` for `fp16`/`bf16`),
   - `R1+R4` when replayed with a seed change and metrics fall within the original bootstrap confidence intervals.

## Experiment archives vs verified catalog

Negative, inconclusive, failed, and analysis-only experiments can be exported and re-imported via `POST /api/v1/catalog/archives/export`, `POST /api/v1/catalog/archives/import`, and `GET /api/v1/catalog/archives/{archive_id}` (`format: "weightforge-experiment-archive-v1"`). Archives record `verification_status: "unverified_archive"`, `catalog_eligible: false`, and `provenance_history_status` (`"known"`, `"self_reported"`, or `"unavailable"`), and are rejected if submitted to `/api/v1/catalog/import`.
