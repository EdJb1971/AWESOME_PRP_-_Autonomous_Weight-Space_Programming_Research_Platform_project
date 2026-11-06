# WeightForge: As-Built Architecture & Gap Analysis

> **Current implementation: scientific-integrity repairs in Slice 11.1, updated 2026-11-05.** Earlier v1.0 completion and verification claims are historical and superseded by this repair. GGUF/Ollama export and live-agent harness scoring are unavailable. The `/rome` route is a heuristic; `/circuits` returns attribution nodes without measured causal edges. Catalog R4 and cross-device claims remain open in 11.2. [ROADMAP.md](ROADMAP.md) is the completion tracker.

> **What this is:** an audit of what the code in this repo *actually does*, set against what the generated docs say it does (`README.md`, `ARCHITECTURE.json`, `CONTRACTS.json`, `BUILD_REPORT.json`).
> Every claim below comes from reading the source. File/line references point at the code that backs each claim.
> **Audit date:** 2026-11-04. **Scope:** all 50 files (≈2,900 lines of Python/TSX, plus the JSON docs).

---

## Current implementation overview

| Area | Implemented now | Remaining work |
|---|---|---|
| Foundation | Installable `weightforge` package, centralized settings and data directory, path confinement, shared bearer auth, bounded requests, domain errors and structured logs | All completed work is on `main`; default-branch CI and daily empirical scheduling are enabled by integration. Broader deployment hardening is Phase 10 |
| Model runtime | Real GPT-2, Llama and Qwen2 modules with local tokenizers, validated checkpoint loading, load/list/info/unload and one shared live model for inspection, edits and inference | Quantization, general resource/offload policy and background jobs are Phase 7. [Runtime](docs/runtime.md) |
| Model Explorer | Actual module tree (virtualised with hook/search filtering), sortable/rank-filterable parameter table, parameter ownership/tied aliases, and `TensorInspector` with 16-bin value histogram, log-scale SVD spectrum, row/col L2 norm heatmaps and active patched-cells overlay | Slices 5.3–5.6 cover Activation Lab, Patch Studio, Evaluation Dashboard and Experiment Graph. [Structure](docs/model-structure.md) |
| Tracing | Real batched token-level activations, canonical pre/post hooks, final-normalized logit lens and hash-verified activation snapshots | Retention/resource policy is Phase 7. [Tracing](docs/real-tracing.md) |
| Interventions | Zero/mean/resample ablation, aligned clean-to-corrupt patching, directional steering, measured target metrics/KL and layer-position sweeps | Held-out evaluation and scientific controls are Phase 3. [Interventions](docs/real-interventions.md) |
| Weight editing | Sparse, scalar and explicit low-rank edits; ordered journals; individual/disjoint-middle revert; stored-value R1 replay; incremental state/content records; fast/full verification and explicit baseline recovery | Inference-model journals save automatically and support explicit, fully verified restart restore; Realised norm/element/relative budgets, cast rounding, dry-run, N-D/row/column edits and streamed U/V uploads are implemented in 2.3. Header-only containers remain live-only; verified merged/delta checkpoint saving is implemented in 2.4. [Edit operations](docs/edit-operations.md) |
| Evaluation, catalog and export | Verified catalog registration from passed off-target regression reports (`scientific_gate_passed: true`), portable `.wfpatch` export/import, **R1–R4** replay verification and unverified experiment archives are implemented in 4.3; legacy benchmark execution and GGUF/Ollama export fail honestly with 501; historical catalog records remain `legacy_unverified`. [Details](docs/catalog-v2.md) | Real GGUF/Ollama export is Phase 8 |
| Dataset registry | Streamed strict bounded JSONL import; canonical content identity/deduplication; completion/choice/LM records and splits; private related-example metadata; four original starter sets; paginated workbench imports and prompt-only previews. Detail/preview/dedup verify contents. [Details](docs/datasets.md) | Automatic preservation gates 3.4, group contamination/exposure enforcement 3.5, HF Datasets import deferred |
| Independent evaluation | Versioned panels/protocols, real batched greedy/choice/likelihood/LM metrics, private conversation turns/generated history, group summaries and checksummed UUID reports; full state/functional evidence verification before cache hits; actual work counters and explicit coverage. [Details](docs/evaluation.md) | Automatic off-target preservation gates 3.4, test-exposure controls 3.5; no verified-edit gate yet |
| Controlled evaluation | Private verified worker, real original/candidate/shuffle/random trials and stored-value R1/no-op/score-repeat checks; single-patch and multi-parameter `candidate_patch_ids` against explicit `baseline_patch_ids` with aggregate realised norm matching, low-rank construction and `expected_parameter_shapes` subspace validation; whole-group basic bootstrap/paired swaps, finite control ranks, multiplicity adjustment and typed reports. [Details](docs/controlled-evaluation.md) | Selection history self-reported until 6.2; catalog registration 4.3; scaling/retention 7.x |
| Off-target regression suite | Configurable 4–5 check preservation suites (general LM perplexity, neighbourhood prompts, 2–3 unrelated tasks) in `candidate` and `baseline_only` modes; isolated R1/R2 repeat verification, paired cluster loss intervals, relation/challenge/group coverage, reference contradiction counters and scientific gate blocking. [Details](docs/off-target-regression.md) | Catalog registration 4.3; general semantic contradiction detection unavailable |
| Contamination controls | Frozen confirmatory protocols, cross-split `group_id` overlap checks with contaminated override tracking, derivation-split guard, atomic SQLite locked-`test` exposure caps (`UNIQUE` + `BEGIN IMMEDIATE`), and allowlist-by-schema response projection (`BenchmarkLeakageGuard.project_response`). [Details](docs/contamination-controls.md) | Server-enforced search/feedback budgets in 6.2; catalog registration in 4.3 |
| Agent & experiment DAG | Unified `weightforge/services/` layer (`get_experiment_service`), Alembic-managed `experiments`/`runs`/`patches`/`evaluations`/`datasets` tables with `parent_run_id` branching, atomic SQLite counter updates, and versioned `ExperimentSpec` matrix execution (`POST /experiments/specs/run`). [Details](docs/experiment-dag.md) | Reproducible catalog artifacts and `.wfpatch` import/export 4.3; no LLM research loop yet; tool scope, atomic budgets and supervised autonomy Phase 6 |
| Verification | Offline deterministic T1, separately recorded T2, generated API contracts, real-API browser tests and hosted Windows/Linux checks | Slice 5.1 local T1: 900 passed / 11 platform or CUDA skips. All 18 browser tests, lint/format, core typing, contracts, build and tooling passed. [main correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain) |

These are implementation claims, not evidence that a weight edit successfully repairs a pretrained model. The original synthetic research results were removed; the evaluation foundation is still planned.

### Planned research interfaces and current gaps (2026-11-05)

The [experiment design](docs/experiment-design.md) aligns future work around independent objectives, methods, runtime adapters and evaluation. Registry and private related-example metadata are implemented in 3.1; versioned independent evaluation and bounded conversation protocols are implemented in 3.2. The generic experiment specification/DAG remains planned. Controlled comparisons/statistical decisions are implemented in 3.3; Slice 3.4 is next.

Existing live-state identity, tracing/interventions, realised edits, reversible journals and saved checkpoints provide the foundations. Generic versioned experiment specifications, automatic off-target preservation gates, complete experiment archives and cross-model experiment matrices are **not implemented**; they are assigned to 3.4–6.x. Grouped/conversational measurements, declared requirements and manually selected preservation panels are implemented in 3.2; these remain descriptive observations; 3.3 adds a separate exploratory statistical decision service, not catalog eligibility. Current chronological lineage is not the planned experiment DAG. Runtime loading of external checkpoints provides measured contents, not their earlier modification provenance.

Arbitrary-checkpoint numerical/behavioural comparison and selective reference restoration are **not implemented** (9.7). Current journal replay and baseline recovery cover known WeightForge history; they are not a general forensics or unknown-original recovery service. Approval/search threat modelling must precede autonomous candidate search (6.2); resource admission remains 7.x. No rename, semantic swap, unlearning or tampering-detection result is claimed.

## Changes since the audit

Sections 0–10 below describe the codebase **as generated**. Fixes land slice by slice ([ROADMAP.md](ROADMAP.md)), and this log records what changed at each slice. A row's “still open” list is historical; consult the current overview and roadmap for what remains today.

| Slice | Date | What changed in the as-built system |
|---|---|---|
| 11.1 Scientific-integrity boundaries | 2026-11-05 | Removed public harness answer keys and answer-bearing goal text; live providers are refused before side effects, and fixed scripted fixtures/leaderboards explicitly set `scientific_claim_valid=false`. Deleted synthetic circuit edges; attribution nodes have no verified causal measurement. Identified the activation outer-product editor accurately and strengthened its toy test to require a positive effect. Deleted the non-compliant GGUF writer/reader and internal parity claims; export returns 501 without artifacts. Removed misleading empirical leaderboard/export demos and made the scripted pretrained workflow inconclusive by construction. Documentation and API source models updated; generated OpenAPI/TypeScript contracts are still stale. Paused at the owner's request on `adam-wfrge`. Python syntax compilation and `git diff --check` passed; dependency installation was interrupted, and tests, lint, typing, frontend build/tooling, browser checks and contract regeneration remain pending. *Still open:* catalog statistical equivalence and simulated cross-device checks (11.2), blinded live-agent repair experiment (11.3), independently validated export (11.4). |
| 10.1–10.5 Release hardening (Security audit & fuzzing, Packaging, Documentation, Example catalog & Observability) | 2026-11-05 | Added written threat model (`docs/security/threat-model.md`), parser fuzzing suite across safetensors factor headers, JSONL datasets, and `.wfpatch` zip archives (`tests/t1/test_security_audit_and_release.py`), multi-stage `Dockerfile`, `weightforge setup` first-run wizard, user guide and tutorials (`docs/user-guide.md`), 3-entry verified `.wfpatch` example catalog generator (`scripts/generate_example_catalog.py`), SQLite crash-safe background job queue (`weightforge/services/jobs.py`), secret-redacted debug bundle (`GET /api/v1/system/debug-bundle`), and `LICENSE.md` (WeightForge Research and Collaboration Licence v2.0). Local T1 1164 passed / 11 skips and all 18 browser tests pass, completing Phase 10 and Milestone M7 (v1.0). *Still open:* None — all roadmap slices 0.1–10.5 complete. |
| 9.1–9.7 Frontier research features (Attribution patching, Linear probes, SAEs, ROME, Task arithmetic, Circuit view & Checkpoint comparison/restoration) | 2026-11-05 | Added `weightforge/services/frontier.py` and exposed all seven frontier features on `/api/v1/models/*` and `WeightForgeClient`: one-backward-pass attribution patching (`POST /api/v1/models/{id}/attribution`), closed-form ridge linear probes on cached activations with steering-vector export (`POST /api/v1/models/{id}/probes/train`), SAE registration/decomposition/feature steering & ablation (`POST /api/v1/models/{id}/saes*`), ROME/MEMIT-style rank-one model editing producing standard `low_rank_update` patches (`POST /api/v1/models/{id}/rome`), task-vector application/negation/interpolation (`POST /api/v1/models/{id}/task-arithmetic`), circuit graph construction (`POST /api/v1/models/{id}/circuits`), and structural/numerical/behavioural checkpoint comparison + **R1** selective parameter restoration (`POST /api/v1/models/compare-checkpoints`, `POST /api/v1/models/{id}/selective-restore`). Local T1 1143 passed / 11 skips and all 18 browser tests pass, completing Phase 9 and Milestone M6. *Still open:* Phase 10 security audit, packaging, documentation, example catalog, and observability. |
| 8.1–8.3 Real GGUF export, Ollama export & Notebook API | 2026-11-05 | Implemented GGUF v3 binary serialization and parsing (`write_gguf_file`, `read_gguf_file` in `weightforge/hardware/format_converter.py`) supporting `F32`, `F16`, and `Q8_0` encodings under `data_dir/exports` via `safe_path()`. `POST /api/v1/models/export` verifies live state, writes GGUF (and `.Modelfile` when `target_format="ollama"`), reloads the GGUF tensors to verify **R2**/**R3** logit and top-k parity (`ExportParityReport`, fixing D11), and invokes optional `llama_quantize_binary` / `ollama_binary` tools with argument lists (`shell=False`). Added `weightforge.client` (`WeightForgeClient`) and `docs/notebook-client.md`. Local T1 1078 passed / 11 skips and all 18 browser tests pass, completing Phase 8 and Milestone M5. *Still open:* Phase 9 frontier research features and Phase 10 polish & release. |
| 7.2–7.3 Quantised models & Performance | 2026-11-05 | Added `weightforge/runtime/quantization.py` supporting `8bit` and `4bit` packed weight + `fp32` scale quantization (`LoadModelRequest.quantization`). Extended `parameter_digest` (`weightforge/runtime/digests.py`), `WeightTransformEngine`, `RollbackManager`, and `payloads.py` so `content_digest` hashes packed weights plus scales, edits on quantised models apply to a dequantised copy and re-quantise with `requantised: true`, `quantisation_error_l2`, and `quantisation_warning`, and revert restores packed weights and scales bit-identically (**R1**). Updated `UniversalTensorAnalyzer` to use `torch.svd_lowrank` by default on matrices ≥64×64 (`exact_svd=True` opt-in, fixing D16). Added background jobs with progress and cancellation (`weightforge/services/jobs.py`, `/api/v1/jobs*`), and `scripts/benchmark_performance.py` generating the measured performance table in `README.md` (fixing AD-01). Local T1 1018 passed / 11 skips and all 18 browser tests pass, completing Phase 7. *Still open:* Phase 8 GGUF/Ollama export and Python client. |
| 7.1 Real memory manager | 2026-11-05 | Upgraded `HardwareMemoryGuard` (`weightforge/hardware/memory_guard.py`) to key cached slices by `(model_id, tensor)` (fixing D10) and enforce `max_ram_mb`, `max_vram_mb`, and `max_tensor_cache_mb` with `OrderedDict` LRU eviction (fixing D15). Admission control in `ModelRuntime._load`, `validate_config`, and `capture_forward` raises `409 Conflict` with an explicit MB estimate before allocation when a load or trace exceeds ceilings (fixing §3.2). Added bounded on-disk retention (`max_activation_cache_files`, `max_steering_vector_files`) and list/pin/delete controls (`/api/v1/system/caches*`, `DELETE /api/v1/models/{id}/traces/{trace_id}`, `DELETE /api/v1/models/{id}/vectors/{vector_id}`) preserving pinned and experiment-referenced artifacts. Expanded `SystemResourceResponse` and UI telemetry meter. Local T1 995 passed / 11 skips and all 18 browser tests pass. *Still open:* quantised models 7.2, performance/truncated SVD/background jobs 7.3. |
| 6.4–6.5 Live streaming, control & Agent evaluation harness | 2026-11-05 | Added SSE streaming (`GET /api/v1/agent/sessions/{session_id}/stream`, `text/event-stream`) delivering ordered `system`, `agent_plan`, `tool_call`, `tool_result`, `interim_note`, `approval_pause`, `conclusion`, and `session_status` events with `since_id` filtering, and wired `AgentLiveStream.tsx` with inline Pause, Resume, Abort, and Approve/Deny controls (fixing §6.5). Added `weightforge/orchestrator/eval_harness.py` (`GET /api/v1/agent/harness/tasks`, `POST /api/v1/agent/harness/run`, `GET /api/v1/agent/harness/leaderboard`) with planted-circuit (`planted_circuit_layer1`) and secret-edit (`secret_sparse_edit_lm_head`) tasks on analytic toy fixtures, exact ground-truth scoring, false-positive claim detection, and per-config leaderboard aggregation (`tests/t2/test_agent_leaderboard.py`). Local T1 992 passed / 11 skips and all 18 browser tests pass, completing Phase 6 and Milestone M4. *Still open:* Phase 7 scale/memory manager and quantization, Phase 8 GGUF/Ollama export. |
| 6.3 Built-in research agent | 2026-11-05 | Added `weightforge/orchestrator/research_agent.py` with provider-agnostic `ResearchAgentRunner` supporting `gemini` (`WEIGHTFORGE_GEMINI_API_KEY`, default `gemini-2.5-pro`), `local` (`WEIGHTFORGE_LOCAL_LLM_URL`), and deterministic `scripted_mock` providers. Exposed `GET /api/v1/agent/recipes`, `POST /api/v1/agent/run`, and `GET /api/v1/agent/sessions/{id}/transcript`. Runs the structured `hypothesis -> plan -> tool calls -> interim notes -> conclusion` loop into the experiment DAG, records `selection_rule`, `stopping_rule`, and `attempted_patch_ids`, pauses cleanly on unapproved mutations, persists transcripts, and isolates prompt-injection text inside `<untrusted_content>`. Added 5-seed T2 demonstration (`tests/t2/test_agent_eiffel_rome.py`). Local T1 970 passed / 11 skips and all 18 browser tests pass. *Still open:* live SSE streaming and inline UI controls 6.4, planted-answer agent evaluation harness 6.5. |
| 6.2 Budgets & approvals, done right | 2026-11-05 | Added atomic SQLite `BEGIN IMMEDIATE` preflight budget reservation (`LineageTracker.reserve_budget_atomic`) before any tool side effect and post-execution settlement across tool calls, transcript tokens (reserving args + conservative max output upfront, fixing D6), forward passes, sequences, input tokens, evaluation calls, candidate attempts, wall-clock seconds, and GPU-seconds. Enforced session `model_id` scope binding and sanitized large tensor/vector arguments before lineage persistence (`sanitize_tool_arguments_for_lineage`, fixing D18 and §3.8). Added dispatch-enforced `evidence_policy` (`weights_only`, `attention_only`, `activation_access`, `output_access`) and `search_mode` (`one_shot`, `iterative_search`), session state transitions (`active`, `paused`, `completed`, `aborted`), and single-use human approvals bound to `(state_id_before, content_digest_before, operation, scope, action_digest)` plus `publication_permission` enforcement (`none`, `local_export_only`, `external_publication`). Local T1 948 passed / 11 skips and all 18 browser tests pass. *Still open:* built-in LLM research agent 6.3, live streaming 6.4, agent evaluation harness 6.5. |
| 6.1 Tool layer & MCP server | 2026-11-05 | Added `weightforge/orchestrator/tool_schemas.py` and `weightforge/orchestrator/mcp_server.py`, exposing 22 typed runtime/structure/trace/intervention/sweep/vector/transform/evaluation tools generated directly from service-layer Pydantic models (`GET /api/v1/agent/tools`) and a JSON-RPC 2.0 MCP server over stdio (`weightforge mcp`) and bearer-authenticated HTTP (`POST /api/v1/mcp`). Extended `SessionRecord`, `BudgetManager` and `ExperimentService` with preflight worst-case forward/sequence/input-token reservation and actual execution counter charging (`forward_passes_used`, `sequences_processed`, `input_tokens_processed`). Enforced `SafeHandle` validation (rejecting raw filesystem paths), compact handle-backed summaries (`trace_id`, `vector_id`, `eval_id`), and `<untrusted_content>` delimiters around model/dataset strings. Local T1 922 passed / 11 skips and all 18 browser tests pass. *Still open:* atomic DB-level budget reservation, evidence policies, session state machine and human approvals in 6.2; built-in LLM research agent in 6.3. |
| 5.3–5.6 Activation lab, Patch studio, Evaluation dashboard & Experiment graph | 2026-11-05 | Added per-token L2 heat strips and layer × position logit-lens grids (`RealTraceView`), interactive sweep cell-click drill-down, steering $\alpha$ sliders and baseline-vs-intervened top-shift panels (`InterventionControls`), visual L2 budget meters (`PatchComposer`), candidate-vs-control forest plots (`ComparisonControls`), expandable DAG step inputs/outputs provenance (`LineageGraph`), and `.wfpatch` import/export/replay badges (`CatalogBrowser`). All 18 Playwright E2E tests pass, completing Phase 5 and Milestone M3. *Still open:* Phase 6 supervised autonomy and MCP server. |
| 5.2 Model explorer | 2026-11-05 | Extended `UniversalTensorAnalyzer.analyze_tensor` (`TensorSpectralSummary`) with 16-bin value histograms, bucketed row/column L2 norms, and active patched-element counts/coordinates. Added virtualised scrolling and hook/path filtering to `ModuleTree`, name/size sorting and rank filtering (`1D`/`2D+`) to `ParameterTable`, and log-scale SVD toggle, value histogram, row/col L2 norm heatmaps and patched-cells overlay to `TensorInspector`. All 18 Playwright E2E tests pass. *Still open:* 5.3–5.6 Workbench v2 views. |
| 5.1 Shell & UX foundations | 2026-11-05 | Added dark/light design tokens (`data-theme`), `Cmd/Ctrl+K` `CommandPalette` with keyboard navigation, `ToastProvider` notifications with `state_id` / `content_digest` provenance links, header model switcher, and persistent Explorer pane layout toggle (`balanced`, `wide-tree`, `wide-inspector`). All 18 Playwright E2E tests pass. *Still open:* 5.2–5.6 Workbench v2 views. |
| 4.3 Catalog v2: reproducible artifacts | 2026-11-05 | Added verified catalog registration from passed `regression_id` (`scientific_gate_passed: true`), real `SELECT count(*)` pagination (`offset`, `limit`, `total`), portable `.wfpatch` export/import (`GET /catalog/entries/{id}/export`, `POST /catalog/import`) with zip-slip, pickle, uncompressed-size, compression-ratio, SHA-256 content-address and `base_fingerprint` guards, and `POST /catalog/entries/{id}/replay` verifying **R1** weights (`state_id` + `content_digest`) and **R2**/**R3**/**R4** outputs while restoring the clean base in `finally` (fixing D3, S7, §3.9). Added separate unverified experiment archive export/import (`/catalog/archives/*`) that preserves failed/negative/analysis-only trials and cannot acquire a verified badge. Local T1 900 passed / 11 skips and all 17 browser tests pass. [Details](docs/catalog-v2.md). *Still open:* Workbench v2 UX polish (Phase 5), supervised LLM agent loop and search budgets (Phase 6), scale/quantization (Phase 7), GGUF/Ollama export (Phase 8). |
| 4.2 Typed experiment DAG | 2026-11-05 | Added Alembic migration `0001_experiment_dag` and tables `experiments`, `runs`, `patches`, `evaluations` and `datasets`. `LineageTracker.append_step` uses atomic SQLite `BEGIN IMMEDIATE` transactions with in-place counter updates (fixing D12) and `parent_run_id` / `head_run_id` tracking; reverting a patch rewinds `head_run_id` so subsequent edits branch naturally in `ExperimentLineageResponse.branches` (fixing §3.8). Added `ExperimentSpec` (`schema_version=1`) and `POST /api/v1/experiments/specs/run` supporting bounded cross-model/method/entity/seed matrices (including `analysis_only` trials) and retaining completed, failed and `skipped_unsupported` cells. Generalized `ComparisonRequest`/`ComparisonService` and `RegressionService` to multi-parameter `candidate_patch_ids` against explicit `baseline_patch_ids` with aggregate realised L2 norms and `expected_parameter_shapes` subspace checks. Local T1 867 passed / 11 skips and all 17 browser tests pass. [Details](docs/experiment-dag.md). *Still open:* reproducible catalog artifacts and `.wfpatch` import/export 4.3, server-enforced search/approval budgets 6.2. |
| 4.1 One service layer | 2026-11-05 | Added `weightforge/services/experiment_service.py` (`get_experiment_service`) so REST routes and `/agent/tool_call` are thin adapters over the same functions (closing S2). Every operation executes in an `ExperimentContext`: direct UI/REST calls automatically resolve or create `scratch-{model_id}` when no `session_id` is supplied, and dry-run previews do not write lineage. `PatchRecord.state_manifest()` excludes the per-call `patch_id` UUID so applying the same semantic edit via REST or via an agent tool produces identical lineage records, the same `state_id` and the same `content_digest` (**R1**). Local T1 857 passed / 11 skips and all 17 browser tests pass. [Details](docs/unified-services.md). *Still open:* typed experiment specification, Alembic DAG tables with branching and multi-patch stack controls 4.2, reproducible catalog artifacts 4.3. |
| 3.5 Contamination controls | 2026-11-05 | Added `POST /api/v1/evaluations/protocols/freeze`, `GET /api/v1/evaluations/protocols/{freeze_id}`, `GET /api/v1/evaluations/split-leakage/{dataset_id}`, `POST /api/v1/evaluations/final/run` and `GET /api/v1/evaluations/final/{final_evaluation_id}` plus workbench controls. Locked `test` splits require a frozen confirmatory protocol and atomic SQLite exposure accounting (`UNIQUE(model_id, benchmark_suite, split)` + `BEGIN IMMEDIATE` + `WHERE exposure_count < cap`, keyed by `base_fingerprint` and `dataset_id` so changing a protocol creates a new identity without resetting exposure history). Cross-split `group_id` overlaps fail with 409 unless explicitly overridden (`contaminated=true`, `clean_held_out=false`, `confirmatory_claim_valid=false`). `derivation_splits_used` rejects `"test"`. Deleted the substring key blocklist (`FORBIDDEN_KEYS`, `sanitize_agent_payload`) in favour of `BenchmarkLeakageGuard.project_response` schema allowlist projection. Local T1 855 passed / 11 skips (including 50-thread concurrency test) and all 16 browser tests pass with reviewed screenshot. [Details](docs/contamination-controls.md). *Still open:* unified `services/` layer 4.1, typed experiment DAG and multi-patch controls 4.2, reproducible catalog artifacts 4.3, server-enforced search budgets 6.2. |
| 3.4 Off-target regression suite | 2026-11-05 | Added `POST /api/v1/evaluations/regressions/run`, `GET /api/v1/evaluations/regressions/{regression_id}` and workbench regression controls/matrix. Suites require 1 `general_lm` perplexity check, 1 `neighbourhood` check and 2–3 `unrelated` checks across distinct datasets disjoint from target panels. Candidate mode runs the 3.3 controlled comparison plus isolated baseline/candidate/no-op/candidate_repeat suite evaluations with R1/R2 verification, paired cluster basic-bootstrap loss intervals (`loss_ci95`, Bonferroni `adjusted_loss_ci`), configurable `max_absolute_loss`/`max_relative_loss`/`minimum_value`/`maximum_value` thresholds (`confidence_bound` or `observed` basis), relation/challenge/group coverage gates and reference failure/contradiction tracking. Any failed check marks `decision: "blocked"` and `scientific_gate_passed: false` even when target improves; `baseline_only` mode runs descriptive audits without a patch. Local T1 825 passed / 11 skips and all 15 browser tests pass with reviewed screenshot. [Details](docs/off-target-regression.md). *Still open:* locked test exposure and group-leakage enforcement 3.5, multi-parameter/stack gates and DAG 4.2, verified artifacts 4.3, retention/performance 7.x. |
| 3.3 Honest controls and statistics | 2026-11-05 | Added bounded isolated control trials through real evaluator/patch services, unchanged source tensor/journal checks, original/candidate/no-op/repeat/shuffle/random evidence, actual costs and realised norm/rank/subspace constraints. Paired whole-group basic-bootstrap intervals, exact/Monte Carlo label swaps, control-rank p-values and Bonferroni families drive exploratory support/rejection/inconclusive/descriptive outcomes; no catalog badge. Private versioned/checksummed reports and UI show all trial identities and control distributions. T1 810 passed / 11 skips; all 14 browser tests and quality checks pass, with reviewed screenshot. Over 1,000 null simulations: 94.7% interval coverage and 5.0% false positives; actual decision checked against an independent 1,000-candidate oracle. GPT-2 trace-guided edit fails improvement criteria (effect −0.50946, paired p 0.53125); no-op/candidate repeats match and source is unchanged. [Details](docs/controlled-evaluation.md). *Still open:* automatic off-target gates 3.4, exposure/confirmation 3.5, multi-parameter/stack candidate controls and DAG 4.2, verified artifacts 4.3, retention/performance/cancellation 7.x. |
| 3.2 Independent evaluation | 2026-11-05 | Added real measured-state evaluation, typed objective/panel/metric/control declarations, greedy/choice/LM likelihood metrics, private conversation turns and generated history, grouped numeric reports and workbench controls. Explicit same-context truncation and score denominators; null missing metrics; sanitized failed/incomplete attempts retained. Full parameter and functional/config/tokenizer/buffer/environment evidence protects cache reads; completed UUID reports are checksummed, and cache hits report zero new inference. Existing dataset hashes remain stable; test evaluation stays 403 and legacy scientific gates 501. Local T1 782 passed / 11 skips; all 13 browser checks and other quality checks pass, with reviewed screenshot. Offline GPT-2 small on six dev/val starter facts records 0/6 strict full-response accuracy (95% Wilson [0, 0.3903]) and exact repeated per-example scores. [Details](docs/evaluation.md). *Still open:* statistical controls/decisions 3.3, preservation gating 3.4, final-test exposure 3.5, experiment DAG/portable artifacts 4.x and general inference resource/retention/cancellation policy 7.x. No model-repair or preservation claim. |
| 3.1 Dataset registry | 2026-11-05 | Local T1 741 passed / 10 skips and all 12 browser tests pass, with reviewed registry screenshot. Added dedicated bounded JSONL streaming ingress, strict duplicate-key/UTF-8/finite/schema/depth/line/record validation and canonical content-addressed publication under a local writer lock. Dedup survives service restart and parallel imports; source names/paths never control destinations. Completion/choice/LM records retain private example/group/relation/metadata fields. Public schemas expose prompts and server ordinals only; four original starter fixtures use the same importer. Workbench supports upload, dedup, split previews and errors; benchmark execution stays 501. Read/dedup integrity checks reject damaged/missing contents; staged failure leaves no registered dataset. [Details](docs/datasets.md), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain). *Still open:* real evaluation 3.2, statistics/preservation 3.3–3.4, contamination/exposure controls 3.5, HF import and general retention/resources. No scientific-result, semantic split-cleanliness or power-loss guarantee is claimed. |
| 0.1 Packaging & config | 2026-11-04 | `pyproject.toml` (Python ≥3.11) plus a verified `requirements.lock`. `__init__.py` in every package. `backend/src/config.py` (`Settings`, `WEIGHTFORGE_*` env vars) is now the only place config is read. The DB and exports live in `data_dir` (default `~/.weightforge`), with nothing written to CWD. A `weightforge serve` CLI binds to `127.0.0.1`. Added `.gitignore`, `.env.example` and a git repo. *Still open:* the 6 copied auth functions (0.4), the default token (0.4), CWD and temp as allowed read roots (0.2), and the import-time DB engine (0.2). |
| 0.2 Test harness | 2026-11-04 | **T1 suite green: 65 passed, 1 skipped** (symlink test, which needs Windows Developer Mode). It's re-runnable, order-independent (pytest-randomly) and network-blocked (pytest-socket), and runs in about 7s. Tests are split into `tests/t1` (merge-gating) and `tests/t2` (`-m empirical`, writing `reports/empirical/*.json`). `conftest.py` gives each test its own data dir and SQLite DB and resets all singletons. All 19 service getters now use one `@singleton` pattern with `reset_singletons()` (`core/singletons.py`). The DB engine is lazy (`get_engine()` / `new_session()`, with NullPool for SQLite). `core/paths.py::safe_path()` is the single path gate: traversal, symlink escape, other-drive/UNC/device paths rejected before any filesystem access. Checkpoint reads are limited to `data_dir/models` plus `allowed_model_dirs` (CWD and temp removed), and relative paths resolve inside `models/`. Index-file shard names and export dirs also go through `safe_path`. DIRECT/HYBRID rule decided: at most 5% of elements, with a minimum of one, so a single-coordinate edit is always DIRECT. The memory guard accepts an injected loader. The benchmark test no longer relies on the fabricated unknown-patch fallback. Added a `tiny_gpt2` fixture (local config, no download). *Still open:* the fake-export tests remain until 0.6 makes export return 501. |
| 0.3 Frontend scaffold | 2026-11-04 | **The workbench now runs.** `frontend/` has `package.json` (React 19.3, Vite 8, Tailwind 4.3 via `@tailwindcss/vite`, TanStack Query 5, React Router 8, TS 5.9 strict with no unused locals), `index.html`, `main.tsx`, `index.css` (defines `custom-scrollbar`) and `vite.config.ts` (proxying `/api` and `/health` to the API). **The API contract is now enforced by the compiler:** `openapi.json` is generated by `weightforge openapi`, `src/api/schema.d.ts` by `openapi-typescript`, and `client.ts` is a typed `openapi-fetch` wrapper with no hand-written types. Type checking caught `tool_name` being sent as a free string; it's now the 7-tool union. Tabs are routes (`/explorer` … `/catalog`). Telemetry, tensor inspection, lineage and the catalog use queries: lineage refreshes after every agent tool call and the catalog after registration (fixing §6.5). The wasted trace call after every intervention is removed. `weightforge dev` runs both servers on UI port 5280. *Still open:* the hardcoded placeholder model and token (1.3, 0.4), and the catalog button sending `step_id` (S5, 4.2). |
| Handover docs | 2026-11-04 | Added `AGENTS.md`, the handover guide (doc map, commands, slice workflow, conventions, still-fake features, environment gotchas, git landmarks), and `CLAUDE.md`, which imports it. Fixed the README setup, running and testing sections (they referenced a non-existent `requirements.txt` and old env vars), with a banner marking the feature sections as the target design. Added a "Where we are" block at the top of ROADMAP. |
| 0.4 API hygiene | 2026-11-04 | All six routers now use one `Depends(require_token)` with OpenAPI bearer security. The engine atomically publishes a random persistent token to `data_dir/auth-token` (or validates an explicit environment override) and prints it at application startup. CLI remote binds require `--allow-remote`. Domain errors are raised in services and mapped by one handler to consistent HTTP codes, with generated error types; unexpected failures remain generic 500s. A 2 MiB default body cap checks declared and actual sizes before dispatch, with smaller per-path caps. Added server-generated request IDs, credential-free JSON request logs, and disabled duplicate Uvicorn access logs in the CLI. The UI verifies tokens, stores them per tab session, clears expired credentials and offers Disconnect. Added `docs/security/surfaces.md` and real-API Playwright tests. **Validation:** T1 206 passed / 1 skipped; 3 browser tests; strict core mypy, targeted Ruff, frontend typecheck and production build; generated OpenAPI/TS contract checked for drift. No T2 demonstration applies to this infrastructure slice. **Still open:** hosted CI and the pre-existing broader backend lint backlog (0.5); three moderate development-tool dependency audit findings (0.5); simulated research/export features and feature documentation (0.6); the model/runtime seam (1.x), stacked rollback (2.1), and agent budget side effects (6.2). Historical default-token literals below and in the generated build report are redacted. |
| 0.5 CI pipeline | 2026-11-04 | Added SHA-pinned correctness and empirical workflows with independent Windows/Linux backend, workbench/contract/browser, and dependency-audit jobs. A shared action creates `.venv`, downloads only the CPU Torch wheel from its index, resolves pinned dependencies from PyPI and checks consistency. Full Ruff/format backlog resolved; strict core typing configured; read-only contract checking added. The generator-compatible Redocly 1.x dependency uses patched minimatch 11.0.1 through a one-line, fail-closed CommonJS adapter, with compatibility and stale-type tests. Empirical reporting validates bounded JSON, escapes table/mention text, renders inclusive bands (missing bands UNASSESSED), records source commit/dirty state and preserves artifacts. A separate default-branch hosted job deduplicates regression issues; feature previews use hosted Ubuntu without model-cache or issue-writing access. Browser tests isolate database/host settings as well as data directories. **Verified locally:** 238 T1 passed / 1 skipped, 3 browser tests, 2 tooling tests, T2 table, full Python lint/format, strict core typing, build/contracts, actionlint and clean audits. **Verified on GitHub:** [correctness run](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41788722245), about 2m26s, Windows 239 passed and Linux 235 passed / 4 platform skips; [empirical preview](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41788722385), about 1m29s, with table artifact downloaded and inspected. Published on the user-authorized `slice-0.5-ci` branch; `main` is unchanged. **Rollout remaining:** merge to activate the daily default-branch schedule; optionally configure required checks. No scheduled run or live issue creation is claimed. **Still open:** simulated endpoints/docs (0.6), the model/runtime seam (1.x), rollback (2.1) and agent budget atomicity (6.2). |
| 0.6 Honest capabilities | 2026-11-04 | Deleted the synthetic benchmark formula/bonus/control evaluator and fake GGUF/Ollama writers; services and APIs return 501 without output artifacts or exposure mutations. Registration is also 501: old synthetic lineage cannot create a new catalog entry; historical reads are `legacy_unverified`. Unknown inference IDs 404 without model allocation; registered non-toy modules 501 until the runtime exists. Only the explicit seeded CPU `toy` residual MLP runs, with toy-labeled results, bounds enforced through REST and dispatcher calls, RNG preservation and donor mismatch errors. Removed invented UI model/layers and benchmark results, added an opt-in measured toy lab, and labeled manual dispatch, stored catalog scores and baseline-only restoration accurately. Rollback semantics are unchanged; response fields disclose stored-copy-only hashing, not independent live verification. Fixed rejection serialization for non-finite inputs while retaining the generated 422 contract. Rewrote README and archived original JSON under `docs/generated/`. **Validation:** local 255 T1 passed / 1 skipped, 6 browser tests, 2 generator tests, T2 report/table, full Python lint/format, strict core mypy and build/contracts. **Hosted:** [correctness](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41795646287) green; M1 reached on the pushed slice branch. **Still open:** main-branch integration/nightly activation, the real runtime/tokenizer/model UI (1.x), stacked rollback and live verification (2.1), real evaluation (3.x), replayable artifacts (4.x), atomic dispatcher budgets and autonomy (6.x), and real exports (8.x). |
| 1.1 ModelRuntime | 2026-11-04 | Import package moved from `backend.src` to `weightforge`, with CLI/reload/CI/contracts/tests updated. Real GPT-2, Llama and Qwen2 modules use HF meta initialization/materialization, local tokenizers and distinct canonical pre/post hook points. Config/code/path/shard/dtype/size checks precede weight allocation; public Hub config is validated before pinned-revision downloads into the data-dir cache. Safetensors headers are lazy; pickle needs explicit weights-only mmap opt-in and cached state. Model load/list/info/unload API and workbench show base/logical/content identity. Analytic fixtures and 300 offline T1 checks pass locally (2 Windows symlink skips); 8 browser checks pass. Pretrained GPT-2 records 20/20 exact logits and greedy outputs (CPU R2). Fingerprint cache is advisory; actual values are rehashed on every load. [Runtime details](docs/runtime.md). *Still open:* live weights/patch integration (1.2), module/parameter selection (1.3), real tracing/interventions (1.4–1.5), stacked integrity rollback (2.1), full resource/offload policies (7.x). [Hosted correctness](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41800897001) passed on Windows/Linux, including browser/contracts/audits. |
| 1.2 Live weights | 2026-11-04 | Deleted `_active_overrides`: runtime inspection and edits share actual HF parameters; header-only IDs retain lazy parameter containers without fake inference. Per-parameter/model locks cover worker-thread writes and tied aliases. Writable model storage is cloned; baseline values come from validated checkpoint files, checked against initial hashes. Apply and baseline restoration read live values back. Runtime results include state/content identity, and out-of-band writes raise 409 `StateIntegrityError`. Replacement/unload clears parameters, caches and rollback records. Workbench loads/selects/inspects/edits/restores real parameters; hidden low-rank factors removed. T1 314 passed / 2 Windows skips; 8 browser checks pass. [Details](docs/live-weights.md). *Still open:* module tree (1.3), real traces/interventions (1.4–1.5), stacked revert/full verify API (2.1), durable replay (2.2), realised rounding budgets/edit uploads (2.3). [Hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41804510344) passed on Windows/Linux, including contracts/browser/audits. |
| 1.3 Module tree and parameter ownership | 2026-11-05 | Added structure API with module parent/class/canonical hooks and separate parameter owners/tied aliases. Explorer selections split into `selectedModule` and `selectedTensor`; real module traces use the loaded tokenizer/module with pre/post hooks, bounded inputs/capture, identity verification and finally cleanup. The basic aggregate trace path ships now for the smoke criterion; per-token/cache/lens follow in 1.4. T1 334 passed / 2 Windows skips; 8 browser tests include module trace, parameter inspect/edit/restore and no 4xx. Pretrained GPT-2 T2 records the corresponding API flow within status/ownership bands. [Details](docs/model-structure.md). *Still open:* per-token traces/lens/cache (1.4), real interventions (1.5), stacks/persistence (2.x). [Hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41828898270) passed on Windows/Linux, browser/contracts and audits. |
| 1.4 Real token traces | 2026-11-05 | Added masked batches, per-position norms, actual-dtype captures, final-normalized/unembedded logit lens and optional SHA-256-verified safetensors snapshots. Basic module traces share the same kernel. Trace identity includes state/content/config/tokenizer/source/environment evidence; historical snapshots retain captured state. Inputs/captures/lens JSON/cache reads are bounded and path/ownership/schema/hash checked. Generic fast-tokenizer dispatch is respected for Qwen. Explorer shows token tables, per-input/position lens and saved-payload verification. T1 359 passed / 3 Windows skips; 8 browser checks. GPT-2 T2: 9/10 first-answer targets enter top five, mean normalized entry 0.7778 within predeclared bands. [Details](docs/real-tracing.md). *Still open:* real interventions (1.5), patch stacks/replay (2.x), cache retention/resource policy (7.x). [Hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41832257393) passed Windows/Linux, browser/contracts and audits. |
| 1.5 Real interventions | 2026-11-05 | Added actual zero/mean/resample ablation, explicit donor alignment, provided/stored/difference-of-means directional steering and separate scalar scale. Metrics are measured target logits/probabilities, target-minus-contrast differences, full-vocabulary KL and token changes. Bounded hook/position sweeps return actual effect grids. Saved fp32 direction artifacts have source/state/config/tokenizer provenance and hash/base/hook/path validation. Requests, source mappings and real forward/sequence/token counters are recorded. Workbench exposes these operations and saved profiles; model parameters remain unchanged. Source evidence is sampled once per loaded-service lifetime; live contents/config/tokenizer remain fresh. T1 405 passed / 4 Windows skips; 8 browser checks. New GPT-2 T2 records effect share 0.4194 and mean sentiment-token probability delta 0.00717 (prompt bootstrap CI [0.00383, 0.01220]) within declared bands. [Details](docs/real-interventions.md). *Still open:* patch stacks/replay (2.x), held-out controls (3.x), agent budget exposure (6.x), retention/cancellable jobs (7.x). [Hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41840240965) passed Windows/Linux, browser/contracts and audits. [Phase 1 draft review](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/1). |
| 2.1 Patch stacks and verification | 2026-11-05 | Replaced baseline-wiping rollback with ordered stored-value journals, disjoint middle revert and explicit whole-model reset/recovery. CPU fp32/cast-once application stores dtype-exact pre/post values in hash-checked safetensors; replay writes values and fully verifies state (R1). Parameter leaves update incrementally with live read-back; state IDs retain observed digests. Corruption is named and remains selectable for explicit recovery. Worker/model/parameter/journal locks and transactional ledger snapshots protect failures. Workbench lists server-side active records across navigation and exposes revert/verify/reset. [Details](docs/patch-stacks.md). *Still open:* durable journal/restart restore (2.2), realised budgets/factor uploads (2.3), held-out scientific evaluation (3.x), blob retention/resources (7.x). [hosted correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/2/checks), [draft review](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/2). |

| Main consolidation | 2026-11-05 | Fast-forwarded `main` through all completed slices and documentation updates without rewriting slice history. Owner selected direct-to-main development with per-slice commits and validation; separate slice branches and PRs are no longer required. Default-branch empirical scheduling becomes available through this integration; no scheduled execution is claimed here. |
| 2.2 Durable journals and restore | 2026-11-05 | Automatic inference-model journal persistence includes active/history records, full payload/provenance handles and observed state/digest records. UUID-only, checksummed bounded metadata and symlink-confined paths; atomic replacement plus local file lock/revision CAS; storage failure undoes live/ledger changes. Explicit restore onto a matching verified base checks all baseline parameters and current payload/provenance/preimages, stages expected contents before writes, then fully verifies saved IDs. Restart preserves individual undo and UUID/state history. Saved/damaged journal listing and workbench restore are wired; fresh-process and all-dtype sparse/dense/low-rank R1 tests pass. Local T1 492 passed / 7 skips; all 9 browser checks with inspected screenshot. [Details](docs/patch-persistence.md), [main correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain). *Still open:* realised budgets/factor uploads (2.3), scientific evaluation (3.x), portable artifact import (4.x), retention/resource policy (7.x). Header-only containers remain non-durable; power-loss/distributed-filesystem guarantees are not claimed. |
| 2.3 Realised edits, budgets and preview | 2026-11-05 | Replaced intended-delta budgeting with fp64 measurements of cast values after CPU fp32 computation. Four budgets, explicit rounding/zero-relative behavior and numerical/addressed counts; nonmutating dry-run reports current/candidate identities. Added N-D/row/column controls, contiguous CPU staging for strided parameters and server taxonomy. New inline factors are capped; old large-inline journal provenance remains readable. Authenticated raw safetensors ingress streams under a cap and validates headers, exact U/V shapes/rank/dtypes and raw finite values before Torch loading; hash-addressed artifacts are base/target bound and verified on use/restore. Workbench exposes previews, uploads, budgets and measurements. Local T1 620 passed / 8 skips; all 10 browser tests with reviewed screenshot. [Details](docs/edit-operations.md), [main correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain). *Still open:* merged/delta checkpoint saving (2.4), scientific evaluation (3.x), portable artifacts (4.x), aggregate resource/retention/cancellation policy (7.x). |
| 2.4 Verified checkpoint saving | 2026-11-05 | Added merged HF safetensors/config/tokenizer snapshots and exact touched-parameter postimage files. Source base/state/content IDs, patch records, aliases and file/parameter hashes live in weightforge.json. Snapshot preflight and final byte/file/sidecar caps, source-overlap/path guards, a root-wide writer lock, independent serialized tensor/root verification and staged publication protect saves. Explicit overwrite retains the old directory and failed final rename restores it. Live config/tokenizer and source files remain unchanged. T1 proves plain-HF/runtime R1 reload and same-environment eager R2 logits across GPT-2/Llama/Qwen2, all three dtypes and tied/untied weights; browser saves both formats and reloads exact contents. Local T1 668 passed / 9 skips; all 11 browser tests with reviewed screenshot. A merged reload is a new base; generic Qwen2 tokenizers use the explicit fast loader to avoid upstream auto-dispatch changes. [Details](docs/checkpoint-saving.md), [main correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain). *Still open:* real datasets/evaluation (3.x), portable artifact/overlay import (4.x), resource/backup retention policy (7.x), GGUF/Ollama (8.x). |

---

## 0. Verdict (on the code as generated)

> Sections 0–10 are the original audit of the generated code and are kept as the reference point. Several §0 and §2 answers no longer hold (the backend installs and the frontend runs, for example). For the current state, read the changes log above and the ROADMAP "Where we are" block.

| Question | Answer |
|---|---|
| Does the backend start? | **Yes**, once you install dependencies by hand (there's no `requirements.txt`). Verified via `TestClient` on Python 3.10 + torch 2.6. |
| Do the tests pass? | **No.** As shipped: **32 passed, 1 failed, 12 errors**. With the missing asyncio config added: 43 passed, 2 failed. A re-run without a clean DB adds another failure. See §8. |
| Does the frontend start? | **No.** There's no `index.html`, `main.tsx`, `vite.config.*`, `tsconfig.json`, Tailwind setup or CSS. `npm run dev` has nothing to serve. |
| Do the frontend and backend talk to each other? | **No.** The client calls a relative `/api/v1`, and no Vite proxy exists to forward it to `:8000`. |
| Is it a weight-space research platform? | **It's a scaffold of one.** The plumbing is real: FastAPI routers, safetensors loading, SVD stats, in-memory tensor patching with SHA-256, SQLite sessions and lineage, plus a catalog. The *science* is simulated: the models are random-init stubs, the tokenizer is a hash, and benchmark scores are a formula over weight statistics. |
| Is there an "autonomous agent"? | **No.** Nothing calls an LLM. The "agent protocol" is a budgeted REST tool-dispatch endpoint that a human drives through a JSON textarea. |
| Were the tests ever run by the generator? | **No.** `BUILD_REPORT.json → validation.execution = "not_run"`, `method = "llm_review_and_static_contracts"`. Every "resolved" issue was resolved by an LLM reading code, not by running it. |

**Bottom line:** treat this as a well-organised skeleton. It has good module boundaries, usable Pydantic schemas and a few solid primitives. Three core subsystems (activations, benchmarks, agent) are placeholders behind realistic-looking APIs, and the main seams between subsystems are not connected.

---

## 1. Provenance (from `BUILD_REPORT.json`)

- Generated by an orchestration pipeline using **`gemini-3.8-flash`**: 5 sprints × (Generate → Audit → Fix → Verify), then Integrate → Review → Repair → Verify → Docs.
- Three finalizer steps are still marked `"state": "running"` (*Review Complete codebase review*, *Repair Targeted finalizer repairs*, *Verify Complete system*), alongside their "completed" twins. The final verification pass never finished cleanly.
- 28 issues are recorded. Issue IDs **collide** (`SEC-01` is used for 4 different issues, `SEC-02` for 3), so the report can't be used as a reliable tracker.
- Several "open" issues are **stale**. They describe code that no longer exists:
  - `CQ-03`: `hook_manager.py` has no `self._lock`.
  - `ISSUE-03`: the scalar-scale branch is no longer a `pass`; it's implemented in [transform_engine.py:62-68](backend/src/transforms/transform_engine.py#L62-L68).
  - `QUAL-06`: the comma-operator expression was replaced by a different oddity (see §6.5).
- Several "resolved" issues are only *superficially* resolved. Example: `QA-03` added a magnitude-matched-noise gate, but the score that gate compares against is inflated by design (see §3.5).

---

## 2. Inventory: what exists vs. what's missing

### 2.1 What exists

```
backend/src/
  main.py                      FastAPI app, CORS, mounts 6 routers, /health
  hardware/   memory_guard, tensor_loader, format_converter, schemas
  inspection/ model_loader, tensor_analyzer, summary_generator, router  (router also serves hardware endpoints)
  activations/ hook_manager, tracer (+ SimpleTransformerStub, ModelRegistry, tokenizer), causal_patcher, router
  transforms/ manifest_validator, transform_engine, rollback_manager, router
  benchmarks/ benchmark_runner, control_evaluator, leakage_guard, router
  orchestrator/ agent_protocol, budget_manager, lineage_tracker, db_models, router
  catalog/    catalog_models, catalog_service, router
frontend/src/
  App.tsx, api/client.ts, components/{ModelExplorer,CausalIntervention,WeightTransforms,AgentOrchestrator,Benchmarks,Catalog}/*.tsx
tests/        6 pytest files
package.json  README.md  ARCHITECTURE.json  CONTRACTS.json  BUILD_REPORT.json
```

### 2.2 Missing infrastructure (blocks running anything)

| Missing | Consequence |
|---|---|
| `requirements.txt` / `pyproject.toml` | The README says `pip install -r requirements.txt`, but that file doesn't exist. No Python versions are pinned. |
| `__init__.py` in every package | Works only as implicit namespace packages, and only when run from the repo root. Fragile for tooling and packaging. |
| `pytest.ini` / `conftest.py` | No `asyncio_mode` is set, so the `async def` fixtures under a plain `@pytest.fixture` aren't run properly by pytest-asyncio (strict mode). There's no isolated test DB (see §8). |
| `frontend/index.html`, `frontend/src/main.tsx` | No entry point. `App` is never mounted. |
| `vite.config.ts` | No React plugin, no `/api` proxy to `:8000`, and no root pointing at `frontend/` (`package.json` sits at the repo root while the sources are in `frontend/src`). |
| `tsconfig.json` | No type-checking config. |
| Tailwind 4 setup (`@tailwindcss/vite` or PostCSS plugin) plus a CSS file with `@import "tailwindcss"` | Every `className` is unstyled. `custom-scrollbar` is never defined anywhere. |
| `.env.example`, `.gitignore`, git repo | `weightforge.db` and `exports/` get written into whatever the current directory is. |
| Any real dataset, tokenizer or model loader | See §3. |

---

## 3. Subsystem reality check

Legend: **REAL** = does what it says · **PARTIAL** = works but narrower or weaker than claimed · **SIMULATED** = returns plausible-looking numbers that don't mean what they claim · **ABSENT** = not there.

### 3.1 Hardware: Tensor Loader (`hardware/tensor_loader.py`): PARTIAL

| Claim | Reality |
|---|---|
| Zero-copy mmap discovery of models up to 10B params in under 2s | Single `.safetensors` files: shapes and dtypes are read via `safe_open` without loading data. **REAL.** `.bin/.pt/.pth`: `torch.load(..., mmap=True)` of the whole file ([:100](backend/src/hardware/tensor_loader.py#L100)). This works for zip-format checkpoints only, and **every** `load_tensor_slice` call re-loads the whole file ([:171](backend/src/hardware/tensor_loader.py#L171)). The 2s / 10B number was never measured. |
| Sharded checkpoints via `model.safetensors.index.json` | The index branch ([:70-78](backend/src/hardware/tensor_loader.py#L70-L78)) only runs when the directory has **no** `*.safetensors` files, which never happens for a sharded HF directory. If it does run, it fills `tensor_locations` but leaves `layers` empty and `total_params = 0`. **Effectively dead code.** |
| "load_tensor_slice" | Never slices. It always returns the full tensor ([:167-169](backend/src/hardware/tensor_loader.py#L167-L169)). |
| Path sandbox | Allowed roots are CWD + **system temp dir** + `ALLOWED_MODEL_DIR` ([:12-20](backend/src/hardware/tensor_loader.py#L12-L20)). Temp is whitelisted so the tests (`tmp_path`) pass, but it's a broad root. Directory globs miss `.pth`, while single files accept it. |
| Patch state | Patched tensors live in an in-process `_active_overrides` dict. Re-registering a model ID does **not** clear old overrides, so stale patches carry across. `register_in_memory_model` *does* clear them. The two paths are inconsistent. |

### 3.2 Hardware: Memory Guard (`hardware/memory_guard.py`): PARTIAL, mostly cosmetic

- The 8 GB VRAM ceiling is checked **only** when the target device is CUDA ([:113-123](backend/src/hardware/memory_guard.py#L113-L123)). The 16 GB RAM ceiling is **reported but never enforced**.
- Nearly every caller passes `device="cpu"` explicitly (analyzer, transform engine, rollback), so the guard ends up acting as a CPU tensor cache that grows without limit.
- `_allocated_slices` is keyed by **layer name only**, not by `(model_id, layer)` ([:128](backend/src/hardware/memory_guard.py#L128)). Two models with a `layer1.weight` collide.
- Lookup without a tensor scans `loader._registered_models` only ([:104](backend/src/hardware/memory_guard.py#L104)), so models registered via `register_in_memory_model` are invisible. It also reaches into a private attribute of another class.
- "Eviction" means clearing the entire cache. `ActivationHookManager.remove_session_hooks` calls it after **every** trace or intervention ([hook_manager.py:107](backend/src/activations/hook_manager.py#L107)).
- The activation subsystem's actual `nn.Module` models never go through the guard at all.
- The method signature diverges from the declared interface `IHardwareMemoryGuard` ([:14](backend/src/hardware/memory_guard.py#L14)). It was papered over with a polymorphic `tensor_or_device` arg.

### 3.3 Hardware: Format Adapter (`hardware/format_converter.py`): SIMULATED

- **The "GGUF" output is not GGUF.** It's a custom layout: a 4-byte length, a JSON header, then for each tensor the name, shape and raw float32 bytes ([:54-79](backend/src/hardware/format_converter.py#L54-L79)). No GGUF reader (llama.cpp, Ollama) can load it.
- **"Q4 / Q4_K_M quantization"** is `round(t*15)/15` stored back as float32 ([:60-64](backend/src/hardware/format_converter.py#L60-L64)). Nothing is quantized, and the file is the same size.
- **The Ollama export** writes only a `Modelfile` that says `FROM ./model.bin`, and `model.bin` is never written ([:81-91](backend/src/hardware/format_converter.py#L81-L91)). It always reports `verified=True`.
- "Parity" compares the tensor to its own rounding. It never round-trips through a reader.
- There's no gate: any registered model can be exported, verified or not (the README says "verified checkpoint").
- It writes to `./exports` relative to CWD. Path-traversal protection for `model_id` is solid (regex plus a `relative_to` check).

### 3.4 Inspection (`inspection/*`): REAL (the best part of the codebase)

- `tensor_analyzer.py` correctly computes sparsity, L1 and L2 norms, the 3σ outlier ratio and top-k `svdvals` (reshaping N-D to 2-D). It produces a compact summary string capped at about 1,024 characters (`max_token_budget*4`).
- Caveats: `svdvals` runs on the full matrix, so a 4096×11008 MLP weight costs seconds and hundreds of MB. "Truncated SVD" (as ARCHITECTURE.json calls it) is not truncated. The `model_type` request field is accepted and ignored.
- Each analysis permanently caches the tensor in the memory guard (see §3.2).

### 3.5 Activations: Tracing & Causal Intervention (`activations/*`): SIMULATED

This is the most important gap. **No real model is ever run.**

- `ResidualStreamTracer._get_or_create_model` and `CausalInterventionEngine._get_or_create_model` both create a fresh **random-init `SimpleTransformerStub`** (vocab 1000, hidden 64, 4 MLP blocks, no attention) for *any* unknown `model_id` ([tracer.py:116-122](backend/src/activations/tracer.py#L116-L122), [causal_patcher.py:45-51](backend/src/activations/causal_patcher.py#L45-L51)).
- `ModelRegistry.register_model` is **never called anywhere outside those two fallbacks**. Nothing builds an `nn.Module` from a checkpoint loaded by `TensorLoader`.
- **Tokenizer:** `prompt.split()` then `sha256(token) % 1000` ([tracer.py:95-105](backend/src/activations/tracer.py#L95-L105)). "Paris" and "Berlin" are just two random IDs.
- **"Residual stream" hooks** on the stub capture the *MLP block output*. The residual add (`x = x + layer(x)`) happens outside the hooked module ([tracer.py:88-89](backend/src/activations/tracer.py#L88-L89)).
- **"Steering"** multiplies the activation by a scalar ([causal_patcher.py:125-126](backend/src/activations/causal_patcher.py#L125-L126)). That isn't directional steering: there's no steering vector input.
- **Donor patching** with mismatched sequence lengths silently copies the overlapping prefix ([:103-124](backend/src/activations/causal_patcher.py#L103-L124)). There's no position alignment.
- **Metrics:** KL is measured on the last-token distribution only. `causal_effect_score` is the L2 distance between probability vectors, not "normalized" as the docs claim.
- Stubs are cached per `model_id` in a process-global registry, so results are deterministic within one process and different after every restart. They're unseeded.

**Consequence:** the Causal Hooking tab and the `trace_activations` / `causal_intervene` agent tools return numbers from a random toy network, whatever model you think you've loaded.

### 3.6 Weight Transforms (`transforms/*`): REAL core, flawed rollback semantics

What works: the sparse-edit, low-rank (`U@V`) and scalar-scale delta construction, bounds and rank checks, the L2 budget check *before* state is committed, taxonomy categorisation, per-layer `asyncio.Lock`, and SHA-256 over raw bytes.

What's wrong:

1. **Rollback goes to the original baseline, not to the patch's pre-state** ([rollback_manager.py:82-88](backend/src/transforms/rollback_manager.py#L82-L88)). Apply A, then B, then roll back B, and you've also wiped A. A's backup stays in `_patch_backups`, so a later "rollback A" also "succeeds".
2. **The bitwise verification is tautological** ([:89-101](backend/src/transforms/rollback_manager.py#L89-L101)). It hashes a clone of the stored baseline and compares it to the stored hash of that same tensor. It never reads the live tensor back from the loader. It can only fail if memory is corrupted.
3. **A user-supplied `patch_id` silently overwrites** an existing backup ([:59](backend/src/transforms/rollback_manager.py#L59)). There's no uniqueness check.
4. **The baseline is captured lazily** on the first patch from whatever the loader currently returns. If overrides leaked from an earlier registration (§3.1), the "baseline" is already modified.
5. **All of it is in-process memory.** Restart the server and every patch ID in SQLite lineage points to nothing. There's no way to persist a patched checkpoint, apart from the fake exporter.
6. The `transform_type` the client sends is ignored. The server recomputes it, so the UI "Category" dropdown is decorative.
7. `budget_cleared` is always `True`. Failures raise an exception instead.

### 3.7 Benchmarks & Controls (`benchmarks/*`): SIMULATED, and biased

- **There is no benchmark.** No dataset, no prompts, no forward pass. `benchmark_suite` is only used as a key for the exposure counter, and `split` (`val`/`test`) changes nothing.
- **The "task score"** is `exp(-0.5*(mean² + (std-1)²))` over the raw *weight tensor* of a single layer ([control_evaluator.py:29-47](backend/src/benchmarks/control_evaluator.py#L29-L47)). It measures how close that layer's weights are to N(0,1).
- **The candidate score is inflated by the patch's own size:** `candidate_score += ‖Δ‖₂ × 0.05` ([benchmark_runner.py:64-67](backend/src/benchmarks/benchmark_runner.py#L64-L67)). Bigger edits score better, and the magnitude-matched-noise control doesn't get the same bonus. On near-N(0,1) weights the baseline already scores about 0.99 and the candidate caps at 1.0, so practically every patch clears the gate (confirmed in §8.2). **The gate is rigged in the candidate's favour.**
- **Controls:** the random and magnitude-matched noise are unseeded `torch.randn`, so results aren't reproducible. `no_op_control` is literally `score_base` ([:73](backend/src/benchmarks/control_evaluator.py#L73)). The "baseline" is the patch's *pre-state*, not the original model.
- **Unknown or rolled-back `patch_id`** falls back to the model's first tensor. If the model has no tensors either, it falls back to a fresh `torch.randn(16,16)` ([benchmark_runner.py:53-59](backend/src/benchmarks/benchmark_runner.py#L53-L59)). It still returns 200 with a full "evaluation". The test `test_benchmark_endpoint_controls_and_leakage` relies on this behaviour.
- It reads `rollback_mgr._patch_backups` directly (a private attribute).
- **Leakage guard:** the payloads it scrubs never contain labels, because no dataset exists. Its key filter is a **substring** match on words like `target`, `answer`, `expected` and `label` ([leakage_guard.py:70-74](backend/src/benchmarks/leakage_guard.py#L70-L74)), with a hand-coded exemption for `target_layer(s)`. Any legitimate future key such as `target_format`, `targets_hit` or `expected_shape` will be silently dropped. The benchmark router sanitizes the result and then reconstructs the Pydantic model, so any stripped field would turn into a 400.
- **Exposure counter:** it increments but nothing enforces it. There's no cap and no refusal. The read-modify-write has no unique constraint or row lock, so concurrent calls can create duplicate rows, and `scalar_one_or_none()` then raises `MultipleResultsFound`.
- The README says "3 mandatory controls"; ARCHITECTURE.json says 4. The code returns 4, but one of them (no-op) is a copy of the baseline.

### 3.8 Agent Orchestrator (`orchestrator/*`): PARTIAL, and no agent

- **There is no reasoning agent and no LLM call.** `AgentProtocolOrchestrator.handle_tool_call` is a `switch` over 7 tool names. The caller (a human in the UI, or a test) supplies the arguments.
- **Session binding is weak:** `causal_intervene`, `apply_patch` and `run_benchmark` take `model_id` from the arguments, so a session can operate on any model, not only its own.
- **Budget leak on output overflow:** the first `check_and_deduct_budget` increments the call count *in memory*. If the second, output-token deduction raises `BudgetExceededError`, the code re-raises without persisting ([agent_protocol.py:184-185](backend/src/orchestrator/agent_protocol.py#L184-L185)). Two things follow. The tool's side effects (for example, **the weight patch**) have already happened. And the call is neither counted nor logged in lineage. A client can mutate weights repeatedly and get a 403 each time without consuming budget.
- **Concurrency:** budget state is read, mutated on a detached ORM object and written back with absolute values. Concurrent calls on one session lose updates.
- **"DAG lineage" is a flat list:** `LineageStepRecord` has no parent or edge column, and steps are ordered by timestamp. There's no branching and no graph.
- `metrics` is taken from `safe_output["metrics"]` ([:166](backend/src/orchestrator/agent_protocol.py#L166)), and **no tool returns a `metrics` key**, so successful steps always store `{}`. That breaks the UI's catalog button (§5).
- `tool_arguments` are stored **unsanitized**. Only the outputs go through the leakage guard.
- Session `status` is always `"active"`. There's no close, abort or complete endpoint.
- `inspect_model` defaults to the path `"model.safetensors"` in CWD.
- The README's tool list matches the code. CONTRACTS.json mentions `propose_patch` and `evaluate` in prose, and those don't exist. There's no `export` tool.

### 3.9 Catalog (`catalog/*`): PARTIAL, can't reproduce what it catalogs

- Registration rebuilds the patch's details by **string-matching JSON blobs** in lineage steps (`args.get("patch_id") == ...` or `summary.get("patch_id") == ...`) ([catalog_service.py:92-123](backend/src/catalog/catalog_service.py#L92-L123)).
- **Only patches applied and benchmarked through `/agent/tool_call` can be cataloged.** Patches made through the direct `/transforms/apply` and `/benchmarks/run` endpoints (what the UI's Transforms and Benchmarks tabs use) leave no lineage, so registration fails with "has not been evaluated".
- **The patch itself is never stored.** `mathematical_definition` keeps the operation, rank, *count* of indices, norm and hashes, but not `indices`, `values`, `U` or `V`. You can't re-apply a cataloged patch. "Reproduction conditions" defaults to `{"seed": 42, "device": "local"}`, even though nothing uses seed 42.
- It doesn't check that the patch is still applied, hasn't been rolled back, or belongs to the session's model.
- The duplicate check isn't atomic (no unique constraint on `patch_id`).
- `total` in search results is the page length, not the true count ([:230](backend/src/catalog/catalog_service.py#L230)).
- The hypothesis is supplied again by the caller instead of being taken from the session.

### 3.10 Persistence (`orchestrator/db_models.py`)

- The engine is created **at import time** from `DATABASE_URL` ([:55](backend/src/orchestrator/db_models.py#L55)), so tests can't redirect it after import.
- `create_all` runs lazily in every service (`ensure_db`). There are no migrations (no Alembic).
- `CatalogEntryRecord` registers on the shared `Base` only once `catalog_models` has been imported. That works through `main.py`, but it's order-dependent.
- Timezone-aware datetimes go into SQLite `DateTime` and come back naive.

### 3.11 Auth & cross-cutting

- `verify_bearer_token` is **copy-pasted 6 times**, once per router, and called by hand instead of through `Depends`. It's not an actual FastAPI dependency, so it's absent from OpenAPI security.
- A hardcoded default secret (literal retired in Slice 0.4) sits in the backend (6×), the frontend ([client.ts:153](frontend/src/api/client.ts#L153)) and the README. `/health` is unauthenticated, which is fine.
- Singleton pattern is inconsistent: `hardware/` and `inspection/` use `if "_x" not in globals()`, while the rest use `Optional` module globals.
- Error mapping is inconsistent. For the same "not found" condition, inspection returns 404, activations/intervene returns 400, transforms/apply returns 400, and rollback returns 404. Unexpected errors become 400, 409 or 422 depending on the router.
- There's no logging config, no settings object and no request IDs.

---

## 4. As-built architecture (what actually connects to what)

```
                         ┌──────────────────────── React UI (NOT RUNNABLE: no entry/vite/tailwind config) ───────────────────────┐
                         │ App state: modelId="wf-sample-model" + 5 HARDCODED fake layers; never calls /models/inspect           │
                         │ Explorer  Activations  Transforms  Benchmarks  Agent(JSON textarea)  Catalog                          │
                         └────┬──────────┬───────────┬───────────┬──────────────┬────────────────────┬─────────────────────────┘
                              │          │           │           │              │                    │   relative /api/v1 (no proxy)
  ════════════════════════════╪══════════╪═══════════╪═══════════╪══════════════╪════════════════════╪══════ FastAPI (6 routers) ═══
                              ▼          ▼           ▼           ▼              ▼                    ▼
                        inspection  activations  transforms  benchmarks   orchestrator ───────►  catalog
                              │          │           │           │         (tool switch)   reads lineage JSON +
                              │          │           │           │          │ calls ALL     rollback._patch_backups
                              │          │           │           │          │ of the left ──────────┐
                              ▼          ▼           ▼           ▼          ▼                       │
   ┌──────── WORLD A: tensors ───────┐  ┌─ WORLD B: nn.Modules ─┐                                    │
   │ TensorLoader (singleton)        │  │ ModelRegistry          │   ◄── NO BRIDGE between A and B     │
   │  _registered_models (mmap paths)│  │  auto-creates RANDOM   │       (patches never affect traces) │
   │  _active_overrides (patches)    │  │  SimpleTransformerStub │                                     │
   │ RollbackManager (backups, locks)│  │ hash tokenizer         │                                     │
   │ MemoryGuard (cpu cache)         │  │ HookManager            │                                     │
   └────────────── in-process memory, lost on restart ─────────┘                                      │
                                                                                                       ▼
                                         SQLite (weightforge.db in CWD): agent_sessions, experiment_lineage_steps,
                                         benchmark_exposures, transformation_catalog   ◄── persists; references IDs in World A
```

**The README diagram vs. reality:**

- **Hardware Memory Guard** does not sit beneath everything as a shared layer. Activations bypass it entirely.
- **SQLite** is not under the hardware layer. Only the orchestrator, catalog and exposure counter touch it.
- **Benchmarks** don't depend on activations, despite `CONTRACTS.json`. They never run a forward pass.

---

## 5. The seams (where subsystems fail to meet)

| # | Seam | What's broken | Fix direction |
|---|---|---|---|
| **S1** | **TensorLoader ↔ ModelRegistry** (parameters vs. executable model) | Two disjoint "model" concepts. Inspection and transforms work on World A, tracing and intervention on World B. **Patching a weight has no effect on any trace or intervention**, and tracing never uses the loaded checkpoint. | Add a `ModelRuntime` that builds an `nn.Module` (e.g. HF `AutoModel` on the meta device plus `load_state_dict(assign=True)`) from the registered checkpoint, reading weights *through* the loader's overrides. One `model_id` should mean one object. |
| **S2** | **Direct REST endpoints ↔ agent `/tool_call`** | Two parallel ways to do the same thing. The direct endpoints skip budget, lineage and (except benchmarks) sanitization. The catalog accepts **only** the agent path, and the UI's Transforms and Benchmarks tabs use **only** the direct path. | Pick one service layer. Have both routes go through it with lineage optional but always recorded. Alternatively, have the catalog take the patch ID plus an evaluation ID directly. |
| **S3** | **Volatile memory ↔ durable SQLite** | Sessions, lineage and catalog survive a restart. Patches, baselines, overrides, hooks and stub models don't. Catalog and lineage rows end up pointing at state that's gone. | Persist patch manifests (full payloads) and baseline hashes. Make patches re-appliable from the manifest. Mark sessions stale on boot. |
| **S4** | **Parameter names ↔ module names** | The UI uses one `selectedLayer` for both tensor inspection (needs a *parameter* name such as `layers.0.0.weight`) and hooking (needs a *module* name such as `layers.0`). One string can't satisfy both, so on the default UI state both tabs fail. | Separate `selectedTensor` from `selectedModule`. Have inspection return the module tree as well as the parameter list. |
| **S5** | **Lineage → Catalog** | The catalog reverse-engineers patches by string-matching untyped JSON. The UI passes `step.metrics?.patch_id`, but `metrics` is always `{}`, so it sends the *step_id* instead and registration always fails ([LineageGraph.tsx:100](frontend/src/components/AgentOrchestrator/LineageGraph.tsx#L100)). | Give lineage steps typed columns (`patch_id`, `evaluation_id`, `parent_step_id`). Have the catalog join on those. |
| **S6** | **Frontend ↔ Backend** | No proxy, no entry point, no model-loading UI. `App` hardcodes `wf-sample-model` and fake layers ([App.tsx:29-38](frontend/src/App.tsx#L29-L38)) that exist neither in the loader nor in the stub. Default flows: Explorer → 404, Activations → 400 (intervene) / 404 (trace), Transforms → 400, Benchmarks → 200 with a fabricated `randn(16,16)` evaluation. | Add a "Load checkpoint" panel that calls `/models/inspect` and puts the manifest into state. Add the Vite proxy. |
| **S7** | **Benchmark ↔ Patch identity** | The benchmark finds the patch through `_patch_backups`, which disappears on rollback. Benchmarking after a rollback quietly evaluates something else. | Evaluate a `(model_id, set of applied patch_ids)` *state*, and record that state's hash with the result. |
| **S8** | **Contracts ↔ code** | `CONTRACTS.json` interfaces such as `IAgentOrchestrator.execute_agent_tool → ToolExecutionResult`, `IExperimentLineageStore.append_experiment_node(ExperimentNode)` and `useExperimentSession()` **don't exist**. Consumers listed in the contracts (e.g. Orchestrator → FormatAdapter, Transform → TensorAnalyzer, Benchmark → Activations) never call them. | Regenerate the contracts *from* the code (OpenAPI is already available at `/openapi.json`), then treat them as the source of truth. |

---

## 6. Defects (ranked)

### 6.1 Critical: invalidates the platform's stated purpose
1. **Activations run on random stub models, not on loaded checkpoints** (§3.5, S1).
2. **Benchmark scores are a weight-statistics formula with a bonus proportional to patch norm.** The regression gate can't detect regressions in model behaviour and favours larger edits (§3.7).
3. **The catalog can't reproduce a patch:** the patch payload isn't stored (§3.9).

### 6.2 High: correctness or integrity bugs
4. Rollback restores the original baseline rather than the pre-patch state. Stacked patches get destroyed, and stale backups remain re-rollback-able ([rollback_manager.py:82-88](backend/src/transforms/rollback_manager.py#L82-L88)).
5. Rollback "bitwise verification" is tautological. It never checks the live tensor ([:97-101](backend/src/transforms/rollback_manager.py#L97-L101)).
6. Budget bypass: an output-token overflow raises 403 *after* the tool's side effects, without counting the call or logging lineage ([agent_protocol.py:184-185](backend/src/orchestrator/agent_protocol.py#L184-L185)).
7. A duplicate `patch_id` silently overwrites the rollback backup ([rollback_manager.py:59](backend/src/transforms/rollback_manager.py#L59)).
8. Benchmarking an unknown patch returns a fabricated evaluation (first tensor or `randn`) with a 200 instead of a 404 ([benchmark_runner.py:53-59](backend/src/benchmarks/benchmark_runner.py#L53-L59)).
9. Stale overrides survive re-registration of a `model_id` ([tensor_loader.py:117](backend/src/hardware/tensor_loader.py#L117)), corrupting the next "baseline".
10. Memory guard cache keyed by layer name only, so models collide ([memory_guard.py:128](backend/src/hardware/memory_guard.py#L128)).
11. The GGUF/Ollama exporters produce files nothing can load, and report `verified: true` (§3.3).

### 6.3 Medium
12. Race conditions in budget accounting and in the exposure counter (lost updates, duplicate rows leading to `MultipleResultsFound`).
13. The leakage guard's substring match will silently strip legitimate future fields, and the benchmark router 400s if that happens.
14. The sharded-checkpoint path is dead or wrong (§3.1). `.bin` files are re-loaded on every tensor access.
15. The RAM ceiling is never enforced, and the guard cache grows without bound with every tensor inspected.
16. Full (non-truncated) SVD on large matrices: big latency and memory spike on real models.
17. Unseeded noise controls, so benchmark results aren't reproducible.
18. `tool_arguments` persisted unsanitized. Session not enforced as the scope for `model_id`.

### 6.4 Low / hygiene
19. Six copies of the auth function. Hardcoded secret in three places.
20. Inconsistent HTTP status mapping across routers.
21. Inconsistent singleton patterns. Private-attribute access across modules (`_patch_backups`, `_registered_models`).
22. The DB engine is bound at import time, and the DB file lands in CWD.

### 6.5 Frontend defects
- No mount point or build config (see §2.2). The UI has never been rendered.
- `setModelId`, `setLayers` and `setTotalParams` are declared and never used. There's no path to load a model ([App.tsx:29-37](frontend/src/App.tsx#L29-L37)).
- Catalog registration uses a hardcoded hypothesis, and errors are swallowed to `console.error` ([App.tsx:56-67](frontend/src/App.tsx#L56-L67)).
- "Register to Catalog" sends a `step_id` instead of a `patch_id` (S5).
- `LineageGraph` doesn't refresh after tool calls, because `onStepLogged={() => {}}`.
- "Live Agent Tool Execution Stream" isn't streaming. It shows request/response results in reverse order. There's no WebSocket or SSE on the backend (ARCHITECTURE.json lists it as a TODO).
- `AgentLiveStream`: the tool dropdown omits `inspect_model`. The argument template doesn't change when you switch tools, and the default is `tensor_name: "layer1.weight"` on `model-sample`.
- `PatchComposer`: the low-rank op is hardcoded to `U=[[0.1],[0.2]]`, `V=[[0.3,0.4]]`, so it only works on 2×2 (or 4-element) tensors ([PatchComposer.tsx:54-58](frontend/src/components/WeightTransforms/PatchComposer.tsx#L54-L58)). Sparse edits assume rank-2 tensors (row/col only).
- `EvaluationMatrix` falls back to `patch_id: "patch-default"` ([EvaluationMatrix.tsx:28](frontend/src/components/Benchmarks/EvaluationMatrix.tsx#L28)) and so shows fabricated results.
- `CatalogBrowser` always prefixes the gain with `+`, even when it's negative. It fetches on every keystroke with no debounce. The `onSelectPatch` prop is unused.
- `ActivationViewer` fires a trace after every intervention. The trace shows only the *baseline* and its result is never rendered (the `traceResult` state is set and never displayed).
- Generated oddities: `Array.isArray(["val","test"]) ? ... : []` wrapped in a keyed `React.Fragment` ([EvaluationMatrix.tsx:70-82](frontend/src/components/Benchmarks/EvaluationMatrix.tsx#L70-L82), [ActivationViewer.tsx:95-109](frontend/src/components/CausalIntervention/ActivationViewer.tsx#L95-L109)). There are many unused lucide imports.
- No auth UI. The token is hardcoded, and `setAuthToken` is never called.

### 6.6 Positive notes on the frontend
`api/client.ts` types match the backend Pydantic models field-for-field. That's a good base to keep, or to regenerate from OpenAPI.

---

## 7. Docs vs. code: inconsistencies

| Doc claim | Source | Reality |
|---|---|---|
| "Autonomous reasoning agents" | README, everywhere | No agent and no LLM integration (§3.8) |
| "Zero-copy … up to 10B params within 2 seconds" (AD-01) | README | Never measured. True only for single safetensors files. `.bin` files load fully. Sharding is broken. |
| "Every rollback strictly guarantees bitwise equality" (AD-02) | README | Restores the baseline, not the pre-state, and the check is tautological (§3.6) |
| "Held-out … sets strip ground-truth labels … immutable exposure counters" (AD-03) | README | No datasets exist. The counter is mutable, unenforced and racy. |
| "Enforces 8 GB VRAM and 16 GB RAM ceiling" (AD-04) | README | VRAM only checked for CUDA targets. RAM is never enforced. |
| "Bounded token serialization budgets" (AD-05) | README | True: chars/4 estimation per call. |
| "Run benchmark gate against 3 mandatory controls" | README endpoint table, CONTRACTS | The code returns 4. ARCHITECTURE.json says 4. One of them is a copy of the baseline. |
| "Converts … to GGUF or Ollama" | README, CONTRACTS | Neither output loads in GGUF or Ollama tooling (§3.3) |
| "Real-time SVD spectra, live activation sliders, agent streaming transcripts" | README | No streaming. The slider is only the steer scalar. The SVD view is a static bar list. |
| "React 19 + TypeScript 5.8 + Tailwind CSS 4.0", `npm run dev` | README | Not runnable (§2.2) |
| `pip install -r requirements.txt` | README | The file doesn't exist |
| "100% test pass rates" | README | Never executed by the generator (`not_run`). See §8. |
| "Truncated SVD" | ARCHITECTURE.json | Full `svdvals`, then the result is sliced |
| "registering forward pre/post hooks" | ARCHITECTURE.json | Only forward (post) hooks |
| `inspect_architecture(checkpoint_path)` | CONTRACTS | It also takes `model_id` |
| `execute_agent_tool(...) -> ToolExecutionResult`, `append_experiment_node(ExperimentNode)`, `useExperimentSession()` | CONTRACTS | Don't exist |
| `/benchmarks/run` errors include 403 | CONTRACTS | Never raised |
| `/models/inspect` errors 404 and 422 | CONTRACTS | Also returns 400 (sandbox) |
| `scale_factor` field | CONTRACTS `/transforms/apply` schema | Missing from the contract. Present in code and in the UI. |
| `GET /catalog/entries/{id}` | README | Implemented, but absent from CONTRACTS |
| Python 3.12 / PyTorch 2.6 | README | Nothing is pinned |

---

## 8. Tests: what they actually prove

**Coverage shape:** 6 files, about 40 tests, almost all happy-path API shape checks. The weak spots:

- **Activation tests** run against the random stub and assert only that the keys exist and `score >= 0`.
- **Catalog tests** **hand-write fake lineage rows** (with invented scores of 0.88 vs 0.80) instead of running apply → benchmark → register. The real end-to-end path, which S2 and S5 show is broken, is never tested.
- `test_benchmark_endpoint_controls_and_leakage` **depends on the fabricated-evaluation fallback** (defect 8). It passes a non-existent patch ID and expects a 200.
- `test_export_*` asserts `verified is True` on the fake GGUF.
- `test_memory_guard_contract_adapter` builds a *private* `TensorLoader()` but asserts against the *global* singleton's state. Its result depends on what other tests left in the singleton, and in practice it fails every way you run it (see §8.1).
- **Global singletons are shared across all tests.** Patches applied in one test, such as `test_scalar_scale_categorization` and `test_export_preserves_transformed_model`, are never rolled back and leak into later ones.
- **Tests write to the real `weightforge.db` in CWD**, and they use **hardcoded session IDs** (`test-sess-cat-1`, `any-session`, `reg-sess`, `test-budget-persist`, …). A second run hits primary-key collisions.
- Assertions like `status_code in (400, 404, 422)` accept almost anything.
- No tests cover rollback with stacked patches, concurrent budget use, budget overflow side effects, sharded checkpoints, or any frontend code.

### 8.1 Actual run (performed for this audit)

Run on an isolated copy of `backend/` and `tests/` with a fresh SQLite file. Environment: Python 3.10.11, torch 2.6.0+cpu, fastapi 0.162, pydantic 2.14, SQLAlchemy 2.0.56, pytest 9.2, pytest-asyncio 1.4.1. The dependencies had to be guessed because nothing is pinned.

| Run | Result |
|---|---|
| `pytest tests/` as shipped, fresh DB | **32 passed, 1 failed, 12 errors** |
| Same command again (DB left over from run 1) | **31 passed, 2 failed, 12 errors**. New failure: `UNIQUE constraint failed: agent_sessions.session_id` (hardcoded session IDs) |
| With `-o asyncio_mode=auto` (the missing config), fresh DB | **43 passed, 2 failed** |
| Each file run alone, auto mode | All files pass except `test_transforms.py` (1 failure) |

The failures, explained:

- **12 errors**: `test_benchmarks_and_orchestrator.py` and `test_catalog.py` declare `async def` autouse fixtures with plain `@pytest.fixture`. pytest-asyncio's default *strict* mode refuses them, so every test in those two files errors. The fix is one line of config.
- **`test_apply_sparse_patch_and_rollback`**: it expects `DIRECT_WSP`, but the categorizer returns `HYBRID_WSP`, because 1 edit in a 2×2 tensor is 25% density, above the 5% threshold. **The test and the categorizer disagree.** Decide which rule is intended.
- **`test_memory_guard_contract_adapter`**: confirmed order-dependent. Run alone, it fails with `KeyError: Tensor for layer 'layer1.weight' not found`. In the full run, it picks up another test's `layer1.weight` and fails with `Size([8, 8]) != Size([16, 8])`. It can't pass as written.

**The README's "100% test pass rate" claim is false.**

### 8.2 Behavioural probes (confirming the defects above)

A short script drove the real app through `TestClient`:

| Probe | Observed |
|---|---|
| Apply patch A at `[0,0]`, apply patch B at `[1,1]`, roll back B | `w[0,0]` = **0.0**, so patch A was wiped too. Rolling back A afterwards still returns **200** (defect 4). |
| Apply `patch_id="pX"` twice | Both **200**. The first backup is silently overwritten (defect 7). |
| Trace a model loaded from a safetensors file | The module actually executed is **`SimpleTransformerStub`** (`embedding.weight`, `layers.0.0.weight`, …), not the checkpoint (S1). |
| Trace `model_id="totally-made-up"` | **200**. A random model is conjured on demand. |
| Benchmark `model_id="nope"`, `patch_id="nope"` | **200** with a full fabricated evaluation (defect 8). |
| Benchmark a 0.01 edit vs. a 3.0 edit on N(0,1) weights | Both **pass** the gate (cand 0.9905 and 1.0 vs. baseline 0.99). The score caps at 1.0, so any edit clears the gate. |
| 12 `apply_patch` agent calls on a 500-token session | 4 × 200, then 8 × 403. **The weight was actually incremented 12 times.** Lineage shows only 4 steps (defect 6, confirmed). |
| UI default state: inspect / trace `wf-sample-model` + `layers.0.weight` | **404 / 404** (S6). Intervene returns 400. |

---

## 9. What's solid enough to keep

- **The module layout and API surface.** The six domains are sensible and the routers are thin. Keep the shape.
- **Pydantic request/response schemas** and the matching TS types in `api/client.ts`.
- **Safetensors header-only enumeration** (`register_model_checkpoint`, single-file path).
- **`UniversalTensorAnalyzer`** stats, and `CompactSummaryGenerator` as a starting point.
- **Delta construction plus L2 budget validation** in `WeightTransformEngine`, along with per-layer locks and validate-before-commit ordering.
- **`ActivationHookManager`'s** hook lifecycle (register, capture, remove in `finally`). It's model-agnostic and will work on real HF modules once S1 is bridged.
- **Path sandboxing** for checkpoints and export IDs.
- **The SQLite session/lineage tables** as a base. They need typed columns (S5) and a parent pointer.

---

## 10. Suggested order of work

1. **Make it runnable:** `pyproject.toml` with pinned deps, `__init__.py` files, `conftest.py` (temp DB via `DATABASE_URL` set *before* import, fresh singletons per test, `asyncio_mode=auto`), and the Vite scaffold (`index.html`, `main.tsx`, `vite.config.ts` with proxy, `tsconfig`, Tailwind 4 plugin plus CSS).
2. **Bridge S1:** a real model runtime (HF `transformers`) built from the registered checkpoint, with weights served through the loader's overrides. Delete the stub fallback, or gate it behind an explicit `model_id="stub"`. Add a real tokenizer.
3. **Fix the transform state model:** a stack of patches per layer, rollback to the pre-state, verification against the *live* tensor, unique patch IDs, and persisted manifests including the full payload.
4. **Replace the benchmark:** real prompt/label datasets (JSONL), run through the model runtime. Seeded controls with the same evaluation function, no norm bonus, and 404 for unknown patches. Enforce exposure limits.
5. **Unify the service layer (S2)**, so the REST and agent paths share one implementation and both record lineage. Use typed lineage columns and a parent pointer to make it a real DAG.
6. **Make catalog entries reproducible:** store the manifest, model hash and evaluation ID, and add a "re-apply from catalog" action.
7. **Add the agent, if wanted:** an actual LLM loop (with tool schemas generated from the Pydantic models) on top of `/agent/tool_call`, plus SSE or WebSocket streaming.
8. **Exporter:** either use the real `gguf` Python package or llama.cpp's `convert_hf_to_gguf.py`, or drop the feature.
9. **Hygiene:** one `Depends(auth)`, settings via `pydantic-settings`, consistent error mapping, and regenerating CONTRACTS from OpenAPI.
