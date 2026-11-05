# Threat Model & Security Audit (Slice 10.1)

## 1. Deployment model and trust boundaries

WeightForge is designed as a **local-first single-user research workbench**:

- **Process & network boundary:** The API binds to loopback (`127.0.0.1:8000`) by default (`weightforge serve` / `weightforge dev` refuse non-loopback binds without `--allow-remote`). Every `/api/v1/*` route requires the shared 256-bit bearer token (`data_dir/auth-token`, mode `0600` on POSIX) verified in constant time (`secrets.compare_digest`).
- **Filesystem boundary:** All reads and writes are confined by `weightforge.core.paths.safe_path(raw, roots, base=..., must_exist=...)`. Checkpoint reads are restricted to `data_dir/models` plus `allowed_model_dirs`. Symlinks pointing outside permitted roots, drive-letter mismatches, UNC shares, reserved Windows device names (`CON`, `NUL`, `COM1`, etc.), and NUL bytes are rejected before opening files.
- **Untrusted checkpoints & tokenizers:** `ModelRuntime` enforces an architecture allowlist (`gpt2`, `llama`, `qwen2`), rejects `auto_map` and `custom_pipelines`, hardcodes `trust_remote_code=False`, defaults to `safetensors`, requires explicit `allow_pickle=True` for `weights_only=True` pickle checkpoints, and validates shard indices and sidecar sizes before loading.
- **Untrusted datasets & `.wfpatch` archives:**
  - Dataset imports (`POST /api/v1/datasets/import`) stream line-by-line under `max_dataset_line_bytes` (64 KiB) and `max_dataset_upload_bytes` (10 MiB), enforce nesting depth ≤ 12, reject duplicate JSON keys and `NaN`/`Infinity`, and never expose gold targets, choices, or imported metadata in public preview/evaluation responses (`BenchmarkLeakageGuard.project_response`).
  - `.wfpatch` and experiment archive imports (`POST /api/v1/catalog/import`, `POST /api/v1/catalog/archives/import`) validate zip entry names (no slashes, `..`, or colons; `.json` and `.safetensors` only; no pickle), enforce `max_wfpatch_upload_bytes` (64 MiB), `max_wfpatch_uncompressed_bytes` (128 MiB), and `max_wfpatch_compression_ratio` (50× zip-bomb defence), and verify SHA-256 content addresses and `base_fingerprint` before applying weights.
- **Prompt-injected or runaway agents:**
  - Tool schemas are generated from strict Pydantic models (`extra="forbid"`, `allow_inf_nan=False`).
  - File-taking tools accept only `SafeHandle` identifiers (`^[A-Za-z0-9][A-Za-z0-9._\-]{0,127}$`), never raw filesystem paths.
  - Model/dataset text in tool summaries is wrapped in `<untrusted_content>...</untrusted_content>` delimiters with embedded tags neutralized.
  - `ResearchAgentRunner` executes **only** structured tool calls returned by the configured provider and validated against `TOOL_SCHEMA_MODELS`—text inside dataset records or model outputs is never parsed as tool calls.
  - Budgets (`tool_calls`, `tokens_consumed`, `forward_passes`, `sequences`, `input_tokens`, `evaluation_calls`, `candidate_attempts`, `wall_clock_seconds`, `gpu_seconds`) are reserved atomically in SQLite (`BEGIN IMMEDIATE`) **before** side effects and settled after.
  - Mutating tools (`apply_patch`, `final_evaluation`, `register_catalog`) support single-use human approvals bound via SHA-256 `action_digest` to `(session_id, model_id, operation, scope, state_id_before, content_digest_before, tool_arguments)`.

## 2. Token, CORS, and logging audit

- **Bearer token:** Generated once with `secrets.token_urlsafe(32)` and atomically hard-linked into `data_dir/auth-token`. Corrupt, empty, whitespace-containing, or symlinked token files fail closed (`RuntimeError`).
- **CORS configuration:** `settings.cors_origins` defaults strictly to `["http://localhost:5280", "http://127.0.0.1:5280"]` (never `["*"]`).
- **Structured request logging:** `JsonFormatter` logs only `level`, `event`, `request_id`, `method`, `path`, `status`, `duration_ms`, and `error_type`. Headers, bodies, query strings, and exception messages are never logged.

## 3. Parser fuzzing coverage

`tests/t1/test_security_audit_and_release.py` fuzzes all three binary/text ingestion parsers against random, truncated, oversized, deeply nested, duplicate-key, non-finite, and zip-slip/zip-bomb inputs:

1. **Safetensors factor header parser (`factor_header`)**: truncated headers, huge declared header lengths (>64 KiB), duplicate JSON keys, missing `U`/`V` keys, non-finite `NaN`/`Inf` float payloads.
2. **JSONL dataset parser (`validate_lines`)**: invalid UTF-8 sequences, NUL bytes, nesting depth > 12, duplicate keys, `NaN`/`Infinity` constants, oversized lines.
3. **`.wfpatch` zip parser (`_validate_zip_archive`, `_read_zip_entry_checked`)**: corrupt zip magic, path traversal entries (`../evil.json`), `.pkl`/`.py` entries, zip-bomb compression ratios, mismatched stream lengths.
