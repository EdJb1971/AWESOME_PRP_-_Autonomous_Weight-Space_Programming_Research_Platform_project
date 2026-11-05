# Unified service layer (Slice 4.1)

`weightforge/services/experiment_service.py` provides `get_experiment_service()`, the single execution layer for model inspection, activation tracing, causal interventions, weight transforms/reverts, and evaluations (`evaluate`, `compare`, `run_regression`, `run_final_evaluation`).

## Experiment context and scratch provenance

- Every operation executes inside an `ExperimentContext`.
- Agent tool dispatch (`POST /api/v1/agent/tool_call`) supplies its explicit `session_id` with `enforce_budget=True`.
- Direct REST routes (`/models/inspect`, `/models/inspect/tensor`, `/models/{id}/trace`, `/models/{id}/traces`, `/models/{id}/interventions`, `/models/{id}/interventions/sweep`, `/activations/trace`, `/activations/intervene`, `/transforms/apply`, `/transforms/rollback`, `/models/{id}/patches/{patch_id}/revert`, and `/evaluations/*`) accept an optional `session_id` query parameter; when omitted, `ExperimentService.resolve_context` automatically resolves or creates the model's deterministic scratch experiment (`scratch-{model_id}`).
- Dry-run patch previews (`dry_run: true`) never write lineage steps.
- Every committed step projects its typed Pydantic response model via `BenchmarkLeakageGuard.project_response` and records `phase`, `action`, `metrics`, `tool_arguments`, `output_summary`, `state_id`, and `content_digest` in SQLite lineage.
- `PatchRecord.state_manifest()` excludes the per-call `patch_id` UUID alongside `before_hash`, `after_hash`, and `provenance`, so applying the same semantic edit on the same base model via REST or via an agent tool produces the exact same logical `state_id`, the same measured `content_digest` (**R1**), and identical lineage step records (fixing S2).
