# Typed experiment DAG & specifications (Slice 4.2)

## Database tables and branching DAG

`weightforge/orchestrator/db_models.py` and the Alembic migration revision `0001_experiment_dag` (`weightforge/migrations/`) manage the experiment tables:

- `experiments`: `experiment_id`, `hypothesis`, `model_id`, `status`, `head_run_id`, `spec_digest`, `spec_json`, `created_at`, `updated_at`.
- `runs`: `run_id`, `experiment_id`, `parent_run_id`, `kind`, `action`, `inputs`, `outputs`, `metrics`, `state_id_before`, `state_id_after`, `content_digest_before`, `content_digest_after`, `started_at`, `finished_at`, `status`.
- `patches`: `patch_id`, `experiment_id`, `run_id`, `model_id`, `base_fingerprint`, `target_layer`, `operation`, `category`, `delta_l2`, `state_id_after`, `content_digest_after`, `manifest_json`, `created_at`.
- `evaluations`: `evaluation_id`, `experiment_id`, `run_id`, `kind`, `model_id`, `state_id`, `content_digest`, `protocol_digest`, `status`, `decision`, `summary_json`, `created_at`.
- `datasets`: `dataset_id`, `content_hash`, `name`, `records`, `canonical_bytes`, `splits_json`, `tasks_json`, `created_at`.

Every step recorded through `LineageTracker.append_step` executes inside an atomic SQLite `BEGIN IMMEDIATE` transaction that increments `tool_calls_used` and `tokens_consumed` in place (preventing lost updates under concurrent tool calls, fixing D12) and updates `head_run_id`. When a patch is reverted, `head_run_id` rewinds to the run that produced the restored `state_id_after` (or `None` when restored to the unpatched baseline), so applying a subsequent patch creates a new branch in `ExperimentLineageResponse.branches` (fixing §3.8).

## Versioned experiment specifications and bounded matrices

`POST /api/v1/experiments/specs/run` (`weightforge/services/experiment_spec.py`) validates and executes `ExperimentSpec` (`schema_version: 1`):

- Declares `hypothesis`, `objective`, `protocol` (`EvaluationProtocol`), `models` (`ModelTargetSpec`), `methods` (`CandidateMethodSpec`, supporting `analysis_only` without weight mutations as well as `sparse_edit`, `scalar_scale`, `low_rank_update`), `entity_pairs`, `seeds`, `constraints` (`ExperimentConstraintsSpec`), `evidence_policy` (`descriptive` or `controlled`), and `approval_policy`.
- `spec_digest()` hashes the canonical specification excluding runtime `model_id` handles, so equivalent specifications share identity without implying equal parameter coordinates across architectures.
- Executes a bounded matrix (up to 64 cells), preserving completed, failed, and `skipped_unsupported` cells along with actual `ExecutionCounts`, `run_ids`, `patch_ids`, and before/after `state_id` and `content_digest`.

## Multi-parameter stack and branch controls

`ComparisonRequest` (`weightforge/evaluation/control_schemas.py`) and `ComparisonService` (`weightforge/evaluation/controls.py`) generalize Slice 3.3's single-patch controls:

- Callers may specify `baseline_patch_ids` (default `[]`) and `candidate_patch_ids` (or a single `patch_id` when on the unpatched base).
- The active patch stack on the source model must equal `baseline_patch_ids + candidate_patch_ids` in exact order; ambiguous baselines or partial-stack comparisons fail with `409 Conflict`.
- Optional `expected_parameter_shapes` validates target parameter dimensions before staging and rejects mismatched subspaces with `400 Invalid`.
- On the isolated worker, `baseline_patch_ids` are replayed first to establish the verified baseline state (`baseline_digest`), and `candidate_patch_ids` are replayed/reverted as a group with aggregate realised L2 norm $\sqrt{\sum_i \|\Delta_i\|_2^2}$ and per-parameter subspace/rank-matched shuffle and random controls.
