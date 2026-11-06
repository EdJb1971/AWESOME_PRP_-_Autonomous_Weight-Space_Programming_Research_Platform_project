# WeightForge User Guide, Core Concepts & Tutorials (Slice 10.3)

## 1. Core Concepts

### Logical state ID (`state_id`) vs. Content digest (`content_digest`)
Every model state in WeightForge is identified by two complementary cryptographic hashes:
- **`state_id`**: `SHA256(base_fingerprint, ordered_patch_manifests)` — proves what edits are *intended* to be active and in what order.
- **`content_digest`**: A Merkle root over sorted parameter names, where each leaf hashes the parameter's dtype, shape, and raw bytes (or packed weights + scales for quantised models) — proves what the live tensors in memory *actually contain*.

A model state is **verified** only when its live `content_digest` matches the digest recorded when that `state_id` was produced. Any mismatch raises `StateIntegrityError` (`409 Conflict`).

### Reproducibility guarantee levels (R1–R4)
- **R1 (Bitwise weights):** Identical `state_id` and `content_digest` across machines/restarts when replaying stored patch values onto the same base checkpoint.
- **R2 (Bitwise outputs, same environment):** Identical logits and greedy token completions when re-running on the same machine, device, dtype, and thread configuration.
- **R3 (Numerical agreement):** Agreement within declared numerical tolerances must be checked against real measurements. The current catalog cross-device simulation is not evidence from another device; replacement is tracked in Roadmap 11.2. GGUF/Ollama export is unavailable (`501`).
- **R4 (Legacy label; equivalence not established):** The current catalog checks membership in an original confidence interval. This is not a statistical equivalence test. Proper difference intervals and prespecified equivalence margins are tracked in Roadmap 11.2.

### Test tiers (T1 vs. T2)
- **T1 (`pytest`):** Deterministic, offline correctness tests on analytic/tiny models. Must pass 100% on every commit.
- **T2 (`pytest -m empirical`):** Recorded demonstrations under `reports/empirical/*.json`. Scripted agent demonstrations are workflow fixtures, not evidence of autonomous discovery. Harness results and leaderboards carry `scientific_claim_valid: false`; live-agent harness trials return `501` pending a blinded benchmark.

---

## 2. Adapter-Authoring Guide

Architecture adapters live in `weightforge/runtime/adapters.py` (`ArchitectureAdapter`). To add a new causal LM family:
1. Add the `model_type` string to the allowlist in `get_adapter` and `expected_class` in `weightforge/runtime/models.py`.
2. Map the canonical hook points in `ArchitectureAdapter.hook_points(config)`:
   - `embed`: token embedding module (`HookPoint(path, "post")`)
   - `blocks[i].resid_pre`: transformer block input (`HookPoint(block_path, "pre")`)
   - `blocks[i].attn.out`: attention submodule output (`HookPoint(attn_path, "post")`)
   - `blocks[i].mlp.out`: MLP submodule output (`HookPoint(mlp_path, "post")`)
   - `blocks[i].resid_post`: transformer block output (`HookPoint(block_path, "post")`)
   - `ln_final`: final layer/RMS normalization (`HookPoint(norm_path, "post")`)
   - `unembed`: language modeling head (`HookPoint(lm_head_path, "post")`)
3. Add a T1 test verifying `model_structure`, final-layer logit-lens equality with actual model logits, and R1 patch apply/revert.

---

## 3. End-to-End Tutorials

### Tutorial 1: Locate a factual association
1. Load your model via `POST /api/v1/models/load` (or `wf.load_model(...)` in `weightforge.client`).
2. Run `trace_tokens` with `include_logit_lens=True` to observe the layer at which the target token enters top-5 predictions.
3. Use `attribution_patching` (`POST /api/v1/models/{id}/attribution`) to estimate candidate effects. Test those hypotheses with actual interventions or `sweep_interventions` (`POST /api/v1/models/{id}/interventions/sweep`). First-order attribution is not a verified causal effect.
4. View attribution nodes through the legacy `/circuits` endpoint. Its `verified_causal_effect` fields are `null` and `edges` is empty; it does not discover causal connections.

### Tutorial 2: Find a steering direction and steer generation
1. Collect positive and negative contrast prompts (or train a linear probe on cached traces via `POST /api/v1/models/{id}/probes/train` with `export_vector_for_hook`).
2. Create a validated steering vector via `POST /api/v1/models/{id}/vectors` (`source="difference_of_means"` or probe export).
3. Run `POST /api/v1/models/{id}/interventions` with `operation="steer"`, `vector_id`, and `alpha` to measure target probability shift and full-vocabulary KL divergence.

### Tutorial 3: Edit a weight association, validate against controls & off-target regressions, and publish a `.wfpatch`
1. Propose a bounded edit via `POST /api/v1/transforms/apply` with `max_delta_l2`. The legacy `/rome` endpoint is an activation outer-product heuristic, not the published ROME/MEMIT algorithm; it defaults to the last layer without localization.
2. Run controlled comparison (`POST /api/v1/evaluations/comparisons/run`) against `baseline`, `random_subspace`, `shuffle`, and `no_op` controls on held-out validation examples.
3. Run the 4–5 check off-target regression suite (`POST /api/v1/evaluations/regressions/run`) covering `general_lm` perplexity, `neighbourhood` prompts, and `unrelated` tasks.
4. When `scientific_gate_passed: true`, register the entry in the catalog (`POST /api/v1/catalog/register`) and export a portable `.wfpatch` bundle (`GET /api/v1/catalog/entries/{id}/export`) or generate demo entries with `python -m scripts.generate_example_catalog`.
