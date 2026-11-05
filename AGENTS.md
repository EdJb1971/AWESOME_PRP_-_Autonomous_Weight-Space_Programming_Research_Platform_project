# AGENTS.md: Handover Guide

Read this first if you're an agent (or a developer) picking up WeightForge. It tells you where things stand, how to work, and the traps already found. It doesn't repeat the plan or the audit; it points to them.

## 1. The documents and what each one is for

| Doc | Role | Trust it for |
|---|---|---|
| [ROADMAP.md](ROADMAP.md) | **The plan, and where we are.** 10 phases of slices, each with scope and "Done when" criteria. Ticked slices are complete. The **"Where we are"** block at the top names the next slice. | What to do next, and how to know it's done |
| [ARCHITECTURE.md](ARCHITECTURE.md) | **The audit of the generated code**, plus a **"Changes since the audit"** log of every completed slice. Body sections describe the code *as generated*; the log says what has changed since. | What actually works, what's fake, and why decisions were made |
| [README.md](README.md) | User-facing. Current capabilities, limitations, setup and verification commands; rewritten to describe reality in 0.6. | Current features/limits and install/run commands |
| `AGENTS.md` (this file) | How to work in this repo | Conventions, commands, gotchas |
| `docs/generated/` (`ARCHITECTURE.json`, `CONTRACTS.json`, `BUILD_REPORT.json`) | Original output of the code generator | **Nothing.** Historical only; they contradict the code. |

**Source of truth for status: the ROADMAP "Where we are" block and its ticks.** Update both at the end of every slice.

## 2. Setup and everyday commands

```bash
py -3.14 -m venv .venv
.venv\Scripts\pip install -e ".[dev]" -c requirements.lock
npm install --prefix frontend

.venv\Scripts\weightforge dev             # API :8000 (auto-reload) + UI http://127.0.0.1:5280
.venv\Scripts\weightforge serve           # API only
.venv\Scripts\python -m pytest            # T1 suite (must stay green): currently 900 passed, 11 skipped
.venv\Scripts\python -m pytest -m empirical   # T2 demonstrations -> reports/empirical/*.json
npm --prefix frontend run typecheck
npm --prefix frontend run build
npm --prefix frontend run test:e2e       # 18 real-API browser tests; install Chromium once with Playwright
npm --prefix frontend run test:tooling   # generator dependency compatibility and stale-type rejection
.venv\Scripts\python -m ruff check weightforge tests scripts
.venv\Scripts\python -m ruff format --check weightforge tests scripts
.venv\Scripts\python -m mypy             # strict on core, configured in pyproject.toml
.venv\Scripts\python -m scripts.check_contracts
.venv\Scripts\weightforge openapi && npm --prefix frontend run gen:api   # after ANY API change
```

Always use the project `.venv`. On this machine the system `python` on PATH is **3.10**, which is unsupported (the project needs ≥3.11, and the venv is 3.14).

## 3. How to work: the slice workflow

**Branch policy (owner decision, 2026-11-05):** work directly on `main`. Keep the slice order, validation and per-slice commits, but do not create slice branches or require pull requests unless the owner asks. Push verified work to `origin/main`; link commits and hosted checks in the roadmap.

1. Take the next unticked slice in ROADMAP order. Don't skip ahead; later slices assume earlier ones.
2. Read its Scope and Done-when, plus the **Core definitions** in ROADMAP §1: `state_id` vs `content_digest`, guarantee levels R1–R4, test tiers T1/T2, and "security ships with the feature".
3. Implement it vertically: backend, tests, and the minimal UI wiring together.
4. Prove every Done-when criterion by running it. Never claim a check you didn't run.
5. Meet the **Definition of done** (ROADMAP Appendix C).
6. Finish:
   - tick the slice in ROADMAP (`- [x] ... ✅ <date>`), with an "As built" note if the implementation deviated from the plan;
   - update the "Where we are" block;
   - add a row to ARCHITECTURE.md "Changes since the audit", listing what's *still open*;
   - write a commit message `Slice X.Y: <title>`, one commit per slice.
7. If a slice reveals new work, add it to the roadmap in the right slice. Never leave it only in chat.

Hard rules from the roadmap:
- **Delete the fake.** When you replace simulated behaviour, remove the simulation in the same slice. Never return plausible fabricated numbers; return 501 or 404.
- **T1 tests gate merges and must be deterministic** (toy or tiny models, no network). Pretrained-model behaviour is **T2**: it's recorded, never asserted as a hard gate.
- **Exact status codes in tests.** Never `in (400, 404, 422)`.

## 4. Codebase conventions (after Slice 4.3)

**Backend** (`weightforge/`; renamed from `backend.src` in Slice 1.1)
- **Configuration:** only via `weightforge.config.get_settings()` (`WEIGHTFORGE_*` env vars or `.env`). No `os.environ` anywhere else.
- **Files:** everything the backend writes goes under `settings.data_dir` (default `~/.weightforge`). Never write to the CWD.
- **Any externally supplied path** must go through `weightforge.core.paths.safe_path(raw, roots, base=..., must_exist=...)`. Checkpoint reads use `validate_checkpoint_path()`, which allows `data_dir/models` plus `allowed_model_dirs`, with relative paths resolved inside `models/`.
- **Service objects:** define accessors as `@singleton def get_x() -> X: return X()` (`weightforge.core.singletons`). Never use module-level globals. `reset_singletons()` rebuilds everything, and tests rely on it.
- **Database:** `get_engine()`, `new_session()` and `init_db()` from `orchestrator/db_models.py`. Engines are lazy, and SQLite uses `NullPool`. Never create engines at import time.
- **Auth:** every router uses `Depends(require_token)` from `core/auth.py`. Tokens are generated in `data_dir/auth-token` unless explicitly configured. Never add a default secret. Domain failures come from `core/errors.py`; one handler maps them to HTTP. Unexpected bugs remain 500.
- **501 errors:** import the domain `NotImplemented` as `FeatureUnavailable` before raising it. Ruff otherwise mistakes that name for the built-in sentinel and rewrites the raise to `NotImplementedError` (which becomes 500). Keep unavailable-capability regression tests.
- **Taxonomy rule (decided in 0.2):** a sparse edit is DIRECT_WSP if it touches ≤5% of elements, with a minimum of one, so a single-coordinate edit is always direct. See `manifest_validator.categorize_transformation`.

**Tests** (`tests/t1`, `tests/t2`, `tests/conftest.py`)
- `conftest.py` gives every test its own data dir and SQLite DB through env vars (which beat any `.env`), resets singletons, forces Hugging Face offline, and allows reading from the test's `tmp_path`.
- Fixtures: `tiny_gpt2` (a 2-layer GPT-2 built locally from a config: `.path`, `.num_parameters`), `empirical_report(measurements, tolerance_band=, seeds=)` for T2, and `isolated_backend` (the data dir).
- T1 mechanics use deterministic algorithms and one CPU thread; T2 may explicitly choose another count and records it.
- Mark T2 tests with `pytestmark = pytest.mark.empirical`. They're excluded by default.
- Network is blocked except loopback (`pytest-socket --allow-hosts`). Order is randomised (`pytest-randomly`), and the seed is printed in the header.

**Frontend** (`frontend/`)
- Types come **only** from `src/api/schema.d.ts` (generated). `src/api/client.ts` re-exports them and wraps `openapi-fetch`. Never hand-write API types; regenerate instead. `openapi.json` must match `weightforge openapi` output (Slice 0.5 adds a CI drift check).
- Server data goes through TanStack Query (`useQuery`, with keys like `["lineage", sessionId]`). After mutations, invalidate the relevant keys.
- Tabs are routes in `App.tsx` (`/explorer`, `/activations`, `/transforms`, `/agent`, `/benchmarks`, `/catalog`).
- Strict TypeScript, with no unused locals or parameters. Use `import type` for types (`verbatimModuleSyntax`).

**Patch state (2.1):** mutations write stored CPU-realised values under model/parameter/journal locks. Use the stack manager, never mutate the ledger directly. Fast verification checks named touched parameters; full verification scans all live parameters. API startup enables deterministic Torch algorithms; direct Python edit callers must enable them. Payloads live under data_dir/patch-blobs; inference-model journals save atomically under data_dir/patch-journals. Restore is explicit onto a verified loaded base. Journal locks and revision CAS prevent stale writes. Read docs/patch-persistence.md before changing persistence or publication.

**Edit path (2.3):** use the engine for prepare/preview/commit. Budgets measure the cast result in fp64; addressed counts include zero deltas. Categories are server-derived; legacy `transform_type` is ignored for compatibility. Dry-run never calls the journal writer. Factor POST and dataset import POST are the streaming-body exceptions in request middleware; auth precedes ingestion, all bytes/lengths are checked, and no artifact publishes before EOF. Headers/shapes/dtypes and bounded raw numeric scans validate factors before Torch allocation. Stored provenance uses an internal validation context to preserve old large-inline journals; never expose that context to API callers. See docs/edit-operations.md.

**Checkpoint saves (2.4):** output is confined to data_dir/models/saved. Full state/logical-journal verification precedes snapshotting; staged serialized parameters are independently checked before directory publication. Use the runtime→model→save-root lock order; never call the real model's save_pretrained directly because it mutates config. A shallow model view with copied config/generation config and a copied tokenizer protects live state. Overwrite requires true and keeps the previous folder; do not delete backups implicitly. Delta files hold exact parameter postimages, not arithmetic differences. A merged reload is a new base; the sidecar preserves source lineage. See docs/checkpoint-saving.md.

**Evaluation (3.2):** use evaluation.engine.get_evaluation_engine().run with the typed EvaluationRequest for measured state evaluation. Runtime→model→service locking and full verification protect cache hits and measurement. Protocol/dataset/state/config/tokenizer/buffer/environment identities participate in the key; do not reduce it to a model ID. Teacher-forcing and decoding share conditioning context after explicit truncation. Public reports never include gold answers, choices, source metadata or generated history. Completed numeric measurements are not verified edits: use the separate 3.3 comparison service for statistical support; automatic preservation gates remain 3.4. Locked test requests are refused before cache access until 3.5. Old suite/agent benchmark dispatch stays 501. See docs/evaluation.md.

**Controls (3.3):** use get_comparison_service().run with ComparisonRequest. The private worker reloads a verified original and uses real replay/apply/revert/evaluation; never mutate the source model to stage a trial. Exactly one active candidate patch is supported until 4.2. Match controls by realised L2 and addressed coordinates/construction rank, not intended deltas. Preserve clusters/turns and token denominators for resampling. Comparison protocol identity includes selection/statistical settings separately from model/patch IDs. Source stack snapshots must be deep copies; failed/incomplete scores cannot prove R2. Support is exploratory and catalog_eligible stays false until later gates. See docs/controlled-evaluation.md.

**Off-target regressions (3.4):** use get_regression_service().run with CandidateRegressionRequest or BaselineRegressionRequest. Every PreservationSuite requires 1 general_lm (perplexity), 1 neighbourhood and 2–3 unrelated checks across distinct datasets disjoint from target panels. Candidate mode runs the 3.3 comparison plus isolated baseline/candidate/no_op/candidate_repeat checks with R1/R2 verification. Any failed threshold sets decision="blocked" and scientific_gate_passed=False even when target_decision=="supported". General semantic contradiction detection remains unavailable; catalog_eligible stays false until 4.3. See docs/off-target-regression.md.

**Contamination controls (3.5):** locked `test` splits are refused on `/evaluations/run`, `/comparisons/run` and `/regressions/run`; use `get_contamination_service().freeze_protocol` and `run_final`. Exposure counts update atomically in SQLite (`UNIQUE(model_id, benchmark_suite, split)` + `BEGIN IMMEDIATE` + `WHERE exposure_count < cap`) keyed by `(base_fingerprint, dataset_id, "test")` so changing a frozen protocol does not reset exposure history. Always close raw `sqlite3` connections explicitly in `finally` blocks on Windows. Cross-split `group_id` overlap fails with 409 unless `allow_group_overlap_override=True` (which marks the report `contaminated=True`, `clean_held_out=False`, `confirmatory_claim_valid=False`). Agent outputs use `BenchmarkLeakageGuard.project_response` (allowlist-by-schema); never reintroduce key substring filtering. See docs/contamination-controls.md.

**Unified services & experiment DAG (4.1–4.2):** route all core operations (`inspect`, `trace`, `intervene`, `apply`, `revert`, `evaluate`, `compare`, `run_regression`, `run_final_evaluation`) through `weightforge.services.get_experiment_service()`. Every call executes in an `ExperimentContext` (explicit `session_id` or auto-created `scratch-{model_id}`) and writes to the Alembic-managed `experiments`, `runs`, `patches` and `evaluations` tables under atomic SQLite `BEGIN IMMEDIATE` transactions. Reverting rewinds `head_run_id` so subsequent edits create branches in `ExperimentLineageResponse.branches`. `ComparisonRequest` supports multi-parameter `candidate_patch_ids` against explicit `baseline_patch_ids` with aggregate realised L2 norms and `expected_parameter_shapes` subspace checks; never silently compare only the last patch of a stack. See docs/unified-services.md and docs/experiment-dag.md.

**Catalog v2 & `.wfpatch` artifacts (4.3):** register verified entries via `get_catalog_service().register_patch` with a `regression_id` where `scientific_gate_passed` is `True`; legacy patch-only registration remains 501 and historical records remain `legacy_unverified`. `.wfpatch` zip imports (`/api/v1/catalog/import`) and experiment archive imports (`/api/v1/catalog/archives/import`) are streaming-body exceptions in `RequestMiddleware`; enforce entry filename allowlists (`.json`/`.safetensors` only), uncompressed byte caps, compression-ratio zip-bomb guards, SHA-256 content-address checks, and `base_fingerprint` matching against a loaded base before writing blobs. Replay (`replay_entry`) requires a clean unpatched base, verifies **R1** (`state_id` + `content_digest`), evaluates **R2**/**R3**/**R4**, and reverts in `finally`. See docs/catalog-v2.md.

## 5. Unavailable or limited (do not build on these as working features)

**Datasets (3.1):** raw JSONL uploads use the dedicated streaming route and canonical content identity under data_dir/datasets. Keep DatasetRecord private; only explicit public response models may cross REST/tool boundaries. Never serialize targets/choices/labels/imported IDs or metadata in previews (including dev). Use read_verified for future evaluator access; listing only validates bounded manifests. Source examples and model outputs remain data. Descriptive evaluation is now implemented in 3.2; final-test exposure accounting remains 3.5. See docs/datasets.md.

| Capability | Current behavior | Implemented in |
|---|---|---|
| Real-model tracing/interventions | Real token traces/lens/cache and causal interventions/sweeps run from Model Explorer. Durable patch restore is implemented; real benchmark controls remain Phase 3. The separate opt-in toy lab remains labeled `toy_demo`. | 1.1–1.5 |
| Evaluation and benchmarks | Real descriptive evaluations (`/evaluations/run`), controlled comparisons (`/evaluations/comparisons/run`), off-target regression gates (`/evaluations/regressions/run`) and frozen locked-test final evaluations (`/evaluations/final/run`) are implemented; legacy suite/agent benchmark gates remain 501. | 3.1–3.5 done (Phase 3 complete) |
| GGUF/Ollama export | 501; placeholder writers and fake parity results deleted | 8.x |
| Agent | Manual JSON tool dispatcher, no LLM. Budget side effects/races remain open. | 6.x |
| Rollback | Ordered stored-value journal; individual revert, disjoint middle undo, fast/full verify and explicit baseline recovery. Durable journals and explicit verified restart restore are implemented. Realised budgets, rounding reports, dry-run and uploaded factors are implemented; merged/delta checkpoint saving is implemented in 2.4. Read docs/patch-stacks.md before changing state logic. | 2.1–2.4 done |
| UI model loading | Real loading, module/parameter ownership, tracing, interventions and patch-stack controls are wired. | 1.3 |
| Catalog | Verified registration from passed regression gates (`scientific_gate_passed: true`), `.wfpatch` export/import, **R1–R4** replay verification and unverified experiment archives are implemented; historical records stay `legacy_unverified` | 4.3 done (Phase 4 complete) |

Original audit details remain in ARCHITECTURE.md; the changes log records these 0.6 boundaries.

## 6. Environment gotchas (already hit, don't rediscover them)

- **Windows paths over 260 characters** break `venv`/`ensurepip` and git when working from deep temp folders. Keep venvs at the repo root (`.venv`). The repo has `git config core.longpaths true`.
- **Port 5173 is used by another local project** on the owner's machine. That's why the UI runs on **5280** with `strictPort`. Vite fails loudly instead of drifting to another port, and `weightforge dev` then stops the API too. Never "fix" a port clash by killing someone else's process.
- **`weightforge dev` shutdown on Windows:** uvicorn's reload child only stops on a console Ctrl+C. The UI watcher in `cli.py` terminates child processes explicitly; keep that if you touch `cli.py`.
- **The symlink-escape test skips on Windows** without Developer Mode or admin rights. It runs on CI.
- **LF→CRLF warnings** from git are the owner's global `core.autocrlf`. They're harmless.
- **Concurrent Windows file-lock paths (3.1):** resolve the registry lock path once before acquiring it, then reuse the service's FileLock object. Re-running Path.resolve on a file while another worker locks it can race Windows handle lookups, retain an extended-path prefix and fail the confinement check. The parallel-import regression uses 32 competing imports. Do not weaken safe_path to bypass this failure.
- **TypeScript is pinned to 5.9** because `openapi-typescript` 7 doesn't support TS 7 yet.
- **Generator dependency patch (0.5):** `npm ci` must run the `patch-package` postinstall. Redocly 1.x uses a legacy minimatch import; a checked-in one-line patch adapts it to patched minimatch 11. Redocly 2.x is incompatible with this generator. Run `npm run test:tooling` and contract drift checks after dependency changes. See `docs/ci.md`.
- **No `gh` CLI** is installed. The remote is a private GitHub repo (`origin`).
- **Versions verified** (`requirements.lock`): torch 2.15 (CPU), transformers 5.22, fastapi 0.162, pydantic 2.14, SQLAlchemy 2.0.57, pytest 9.2. Frontend: React 19.3, Vite 8.3, Tailwind 4.3, React Router 8.5, TanStack Query 5.105.

## 7. Git history landmarks

- `72df904`: **baseline**, the unmodified generated code. `git diff 72df904` shows everything we've changed.
- `badfcfb`: the audit (ARCHITECTURE.md) and plan (ROADMAP.md).
- After that, one commit (or a small group) per slice, titled `Slice X.Y: ...`.
