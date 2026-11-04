# Controlled evaluation (Slice 3.3)

Use **Controlled comparison** below model evaluation in **Datasets & Evaluation**, or `POST /api/v1/evaluations/comparisons/run`. `GET /api/v1/evaluations/comparisons/{comparison_id}` reads a stored comparison. Both require the shared bearer token. Ordinary `/evaluations/run` remains descriptive; it does not execute controls merely because they were requested in a protocol. Legacy suite/agent benchmark dispatch still returns 501, and catalog registration remains unavailable.

## What runs

The first implementation accepts **exactly one active candidate patch on its original base**. It does not silently treat the last edit of a stack as the original baseline. Stacked and multi-parameter candidate comparisons are deferred to the experiment/DAG work in 4.2. The original checkpoint must remain readable through the runtime's existing path/format policy; no download or caller-supplied path is accepted by this API.

A separate runtime model loads the original checkpoint on the source device/dtype. Its measured base fingerprint and functional config/tokenizer must match the source. The runtime lock prevents other requests from seeing a temporary worker as a selectable model. The source's full tensor digest and a deep snapshot of its patch stack/journal are checked before/after, including failure paths. No experiment mutation is applied to the user's model.

Every trial uses the **same 3.2 evaluation service**, protocol, dataset/split, prompt format and generation settings, with cache bypassed:

1. Measure the actual original baseline.
2. Replay the stored candidate values and verify both logical state ID and full content digest against the source; measure it.
3. Revert the candidate, fully verify the original weights (**R1**), and measure the no-op baseline again.
4. Replay and measure the candidate again, then revert.
5. Apply a magnitude-matched shuffle, measure and revert.
6. For each declared random seed, construct a matched control, apply/measure/revert and fully verify baseline restoration.

No-op and candidate **R2 checks compare all recorded per-example/turn scores**, not just aggregate means, and require completed measurements. They do not claim to verify every unobserved logit or every possible prompt. The worker is unloaded in `finally`; its journals, stored patch values and evaluation reports remain as evidence under the data directory. Failed control construction produces an explicit failed comparison with completed trial references retained. Integrity/storage failures remain hard domain errors; no success is published when storage fails.

## Control construction and rounding

The candidate delta is the stored **post-cast after minus before** in CPU float64. Sparse/row/column controls use exactly its addressed flat coordinates, including coordinates with zero change. Dense scalar edits use all coordinates. Random directions are CPU float64 Gaussian vectors normalized to that delta's L2 norm, using a local Torch generator per seed. No global RNG is used by the sampler.

For a low-rank candidate, random directions are Gaussian factor products with the same **construction rank** (factor inner dimension), normalized in the same parameter. Rank must be at most 64 and the matrix dimensions. Applying the resulting delta through the existing fp32 edit path can increase numerical rank through rounding, as can the candidate itself; no exact post-cast rank claim is made. The sampler/version, construction rank, seed, actual patch records and realised norms are retained. Control patches record their actual sparse-value application, rather than pretending the edit engine applied factors it did not receive.

Shuffle permutes the candidate's realised delta values over its own coordinates. This preserves intended magnitude but need not preserve low rank. A single-coordinate or constant-valued shuffle may be identical to the candidate. Shuffle results are reported; beating the shuffle is not an additional universal requirement that would make such cases impossible by definition.

Every applied control's **realised L2** is checked against the candidate, using declared relative tolerance (default `1e-4`, maximum `0.05`) plus floating-point norm-roundoff allowance. Zero norms must match exactly; tiny nonzero deltas are not treated as zero by an absolute tolerance floor. If casting makes controls fail the match, results are inconclusive. The system never reports intended norms as realised matches. Low-precision edits may therefore need different declared tolerances or remain unsupported by this control study.

## Statistics and decisions

Related-example groups are the sampling unit. All turns/examples and their token denominators stay together, with the same resampled indices for baseline and candidate. Accuracy/logit-difference use sums and counts; target likelihood and perplexity retain token-weighted sufficient statistics. Declared group IDs do not prove independence. Group overlap/contamination enforcement remains 3.5.

Version 1 uses a **paired cluster basic bootstrap** and a **two-sided paired label-swap test** on the absolute metric difference. Up to 12 groups, all `2^G` label assignments are enumerated. Otherwise the Monte Carlo numerator and denominator both include the observed statistic (`+1` correction). Swapping keeps each whole cluster paired. The test assumes exchangeability of state labels within independent clusters under the null. Bootstrap coverage is approximate and basic intervals are not clipped to a metric's natural range. See the primary [bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) and [permutation-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) references for the conventions; the implementation uses existing NumPy, without a new SciPy dependency.

Reports include raw candidate-minus-baseline effect, 95% interval, family-adjusted interval/paired p, candidate interval, the oriented random-control distribution and conservative 95th percentile (`higher` quantile), empirical control-rank p, and shuffle effect. Decreases flip the effect sign only for judging favourable movement; raw effects/intervals remain in metric units. Fewer than six independent declared groups cannot earn support. With two to five groups the estimates are still shown; with fewer than two, no bootstrap interval is invented.

For an improvement/suppression requirement, support requires **all** of:

- Full no-op/repeat/norm checks and completed metric coverage.
- A positive favourable effect with the adjusted interval wholly favourable, and an adjusted paired p at or below alpha.
- Strictly exceeding the random-control 95th percentile and passing the empirical rank p at the family-adjusted alpha.
- Any declared absolute `at_least`/`at_most` goal met by the adjusted candidate interval.

Preservation panels require explicit absolute bounds (or descriptive metrics); their candidate interval is checked against that bound, without requiring artificial improvement. These manually declared panel bounds are **not** the automatic off-target regression gate in 3.4. A descriptive study makes no acceptance claim. Zero edits fail targeted-improvement criteria. Missing/failed metrics, inadequate resampling/control resolution and norm/stability failures produce inconclusive results rather than a pass. Multiple required claims must all be supported; an inconclusive claim prevents overall support.

The Bonferroni family is `candidate_count × number_of_non_descriptive_metric_claims`. Candidate count and prior feedback exposure are recorded but **self-reported, not server-verified history**. Both scientific decision settings and selection declarations participate in the controlled protocol digest, separate from source model/patch identity. More candidates/claims can require more controls and resamples; the tool reports insufficient resolution rather than extrapolating a p-value below the attainable minimum. Default 20 controls have minimum rank p `1/21`. Requests support 19–256 distinct strict uint32 seeds and 999–9999 resamples.

Support is **exploratory statistical support**, not independent confirmation, complete preservation or artifact verification. `confirmatory: true` is refused until exposure/freezing controls exist. `catalog_eligible` and `selection_history_verified` remain false. A repeated researcher-selected study is not made confirmatory by changing a label.

## Limits, provenance and evidence

New settings (usual `WEIGHTFORGE_` prefix): `MAX_CONTROL_ELEMENTS=16384` (at most 65536), `MAX_CONTROL_STAGING_BYTES=1073741824`, and `MAX_CONTROL_FORWARD_INVOCATIONS=8192`. Payload element count is checked before loading control tensors. A conservative six-copy target-parameter staging estimate and a worst-case forward reservation for **all** trials precede worker execution. Existing runtime loading admission, JSON/provenance bounds and evaluation limits still apply. A default study has 25 evaluations; its inference counts are summed from actual measured work, not estimated tool-call charges. Hashing/loading/tracing preparation is separate from those inference counters.

Comparison reports are UUID-named, checksummed, bounded JSON under `data_dir/evaluations`. They reference each evaluation and stored control patch, avoiding duplicated per-example payloads. They contain protocol/settings, source state identities, actual costs, NumPy/Torch/environment and method versions, intervals, outcomes and limitations; no gold labels, choices, source group names or generated histories. Raw patch values stay in existing safe payload storage. Checksums detect corruption, not malicious authorship. Aggregate quotas, retention, background progress and cancellation remain Phase 7. Full verification can dominate the runtime of large-parameter studies; it has not been replaced by a formula or fake timing claim.

T1 includes 1,000 known Gaussian simulations: observed 95% interval coverage **94.7%**, two-sided false-positive rate **5.0%**. An independent exact-enumeration oracle checks paired p-values; a separate 1,000-candidate planted-feature oracle checks the actual application decision against iid control ranks. A real tiny model's planted direction is supported, zero edits rejected, and suppression/preservation/descriptive/missing-data policies exercised. Seed repeats, rank/subspace/norm checks, failure cleanup, immutable source state, identity, strict schemas and a real browser comparison are covered.

The GPT-2 small T2 edit uses the Phase-1 final-normalized activation trace to choose a fixed target-row direction. One full study measures six pooled development/validation convenience examples, explicitly excluding test examples and making **no held-out confirmation claim**. It records a **rejected** improvement hypothesis: mean target log-probability change about **−0.50946**, 95% basic interval **[−2.02227, 1.37214]**, paired p **0.53125**, with unchanged source state and exact candidate/no-op score repeats. This is failure to meet the improvement criteria, not statistically significant proof of harm. The full distribution, patch/evaluation identities and actual work are in `reports/empirical/`; pretrained success is never a T1 gate.
