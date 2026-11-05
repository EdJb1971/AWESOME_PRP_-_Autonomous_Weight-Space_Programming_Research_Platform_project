# Off-target regression suite (Slice 3.4)

Use **Off-target regression suite** below controlled comparison in **Datasets & Evaluation**, or `POST /api/v1/evaluations/regressions/run`. `GET /api/v1/evaluations/regressions/{regression_id}` reads a stored regression report. Both require the shared bearer token.

## Suite structure and modes

Every `PreservationSuite` requires 4 or 5 distinct `RegressionCheck` entries across distinct registered dataset hashes:

1. Exactly **1 `general_lm`** check, which must measure `perplexity` on an LM-only dataset split.
2. Exactly **1 `neighbourhood`** check near the edited behaviour (supporting direct, inverse, paraphrase, neighbourhood, multi-hop and conversational challenge coverage).
3. **2 or 3 `unrelated`** task checks.

Off-target datasets in candidate mode must be distinct from all target comparison panels. Locked `test` splits remain refused (`403 BudgetExceeded`) until Slice 3.5 exposure controls ship.

Two discriminated modes are supported:

- **`mode: "candidate"` (`CandidateRegressionRequest`):** Runs the 3.3 controlled target comparison alongside the preservation suite on an isolated verified reload of the original checkpoint. For each check in the suite, the isolated worker measures:
  1. `baseline` (original unpatched checkpoint),
  2. `candidate` (stored-value replay verified at **R1**),
  3. `no_op` (reverted back to original baseline, verified at **R1** and checked for exact per-example **R2** score equality against `baseline`),
  4. `candidate_repeat` (replayed again, verified at **R1** and checked for exact per-example **R2** score equality against `candidate`), followed by full revert and verification.
- **`mode: "baseline_only"` (`BaselineRegressionRequest`):** Requires `use_cache: false` on the primary measurement and runs `baseline` and `no_op` repeat checks on the current state without requiring or applying a candidate patch. Cells report `status: "baseline_only"`, overall decision is `"descriptive"` (or `"inconclusive"` if coverage/repeat fails or unavailable semantic consistency is requested), and `scientific_gate_passed` is always `false`.

## Thresholds, statistics and gating

Each `RegressionCheck` declares configurable preservation thresholds:

- `max_absolute_loss` (required, $\ge 0$), where loss is `candidate - baseline` for `perplexity` and `baseline - candidate` for `accuracy`, `mean_target_logprob` and `logit_difference`.
- Optional `max_relative_loss`, `minimum_value` and `maximum_value`.
- Coverage requirements: `minimum_groups` (default 6), `minimum_examples`, `required_relations` and `minimum_challenges`.
- Evaluation `basis`: `"confidence_bound"` (default) or `"observed"`.

Paired cluster basic-bootstrap intervals (`loss_ci95` and Bonferroni family-adjusted `adjusted_loss_ci` with `preservation_family_size = candidate_count * len(checks)`) are computed over declared example groups.

- Any observed threshold breach marks the cell `"failed"` and sets the overall report `decision: "blocked"` and `scientific_gate_passed: false` — even when `target_decision` is `"supported"`.
- Under `basis: "confidence_bound"`, if observed values pass their thresholds but the family-adjusted confidence bound (or candidate bound) exceeds a declared threshold, or if group/resampling resolution is insufficient, the cell is `"inconclusive"` rather than `"passed"`.
- Missing metric coverage, invalid task types for the metric, unmet relation/challenge/group counts or failed **R2** repeat checks mark the cell `"inconclusive"`.
- Cell reports also record reference accuracy failure counts (`baseline_reference_failures`, `candidate_reference_failures`, `newly_failed_references`) and `mixed_reference_groups` (declared groups whose candidate examples receive mixed accuracy outcomes).
- General automated semantic contradiction detection is not claimed (`semantic_consistency_status: "unavailable"`, `semantic_contradictions: null`); setting `require_semantic_consistency: true` yields an explicit `"inconclusive"` report.
- `scientific_gate_passed` is `true` only when `target_decision == "supported"`, every preservation cell is `"passed"`, and `decision == "passed"`. `catalog_eligible` remains `false` until Slice 3.5 and 4.3.
