# Contamination controls (Slice 3.5)

Use **Final locked-test evaluation** below off-target regressions in **Datasets & Evaluation**, or the `/api/v1/evaluations/protocols/freeze`, `/api/v1/evaluations/split-leakage/{dataset_id}`, and `/api/v1/evaluations/final/run` endpoints.

## Locked `test` split and atomic exposure accounting

Ordinary `/evaluations/run`, `/evaluations/comparisons/run`, and `/evaluations/regressions/run` calls reject `split: "test"` with **403 (`BudgetExceeded`)** before any cache lookup or inference. The `test` split can only be evaluated through `POST /api/v1/evaluations/final/run` against a previously frozen confirmatory protocol.

- Each final evaluation atomically increments `(base_fingerprint, dataset_id, "test")` inside SQLite's `benchmark_exposures` table under a `UNIQUE(model_id, benchmark_suite, split)` constraint and `BEGIN IMMEDIATE` transaction (`INSERT ... ON CONFLICT DO UPDATE ... WHERE exposure_count < ? RETURNING exposure_count`).
- Concurrent requests are serialized by SQLite without lost updates or duplicate rows.
- When `exposure_count` reaches `WEIGHTFORGE_MAX_TEST_EXPOSURES` (default `3`, configurable `1..100`), subsequent final evaluations return **403 (`BudgetExceeded`)**.
- Because exposure is keyed by `(base_fingerprint, dataset_id, "test")`, changing a frozen protocol creates a new `freeze_id` and `protocol_digest` without resetting or bypassing prior exposure history on that dataset and base model.

## Cross-split group overlap and derivation split guard

`GET /api/v1/evaluations/split-leakage/{dataset_id}` inspects verified dataset records for any declared `group_id` that spans multiple splits (`dev`, `val`, `test`) and reports `overlapping_group_count`, `overlapping_splits` (e.g. `["dev↔test"]`), and `contaminated`.

- By default (`allow_group_overlap_override: false`), `POST /api/v1/evaluations/final/run` rejects datasets with cross-split group overlap with **409 (`Conflict`)** before consuming any locked-test exposure budget.
- When the researcher explicitly sets `allow_group_overlap_override: true`, the final evaluation runs and records `contaminated: true`, `clean_held_out: false`, and `confirmatory_claim_valid: false`, ensuring an overlapping paraphrase/entity group can never be presented as a clean held-out confirmation.
- `FinalEvaluationRequest.derivation_splits_used` rejects `"test"` (`422`), enforcing that learned directions, probes, and editing examples use development/validation data rather than locked test targets.

## Allowlist-by-schema leakage guard

The legacy substring key blocklist (`FORBIDDEN_KEYS`, `is_forbidden_key`, `sanitize_agent_payload`) in `weightforge/benchmarks/leakage_guard.py` has been deleted (fixing D13). Agent tool dispatch in `weightforge/orchestrator/agent_protocol.py` now uses `BenchmarkLeakageGuard.project_response(response_model)`, which requires a typed Pydantic response model and serializes only its declared schema fields. No response model in OpenAPI or agent tool dispatch contains dataset gold labels, choices, or answers.
