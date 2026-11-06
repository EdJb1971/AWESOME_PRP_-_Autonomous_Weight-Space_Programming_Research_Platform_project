# WeightForge Roadmap

> **What this is:** the build plan for turning the generated scaffold (audited in [ARCHITECTURE.md](ARCHITECTURE.md)) into a research platform people can trust.
> You work through it **slice by slice, in order**. Every slice leaves the system runnable, tested and better than before.
> Audit references such as `D4` (defect #4, ARCHITECTURE.md §6) or `S1` (seam #1, §5) show which known problem a slice fixes. Appendix A maps every audit finding to the slice that fixes it.

---

## Where we are

> **Last updated:** 2026-11-05 · **Phase:** 11 scientific-integrity repairs. Historical completion claims below do not establish scientific validity.
>
> **Done:** 0.1 Packaging & config · 0.2 Test harness · 0.3 Frontend/client · 0.4 API hygiene · 0.5 CI · 0.6 Honest capability boundaries · 1.1 Real model runtime · 1.2 Live weights · 1.3 Module ownership and tracing · 1.4 Token traces/lens/cache · 1.5 Real interventions/sweeps · 2.1 Patch stacks/revert/verify · 2.2 Durable journals/restart restore · 2.3 Hardened edits/budgets/preview/uploads · 2.4 Verified checkpoint saving · 3.1 Dataset registry · 3.2 Evaluation engine · 3.3 Controls/statistics · 3.4 Off-target regression suite · 3.5 Contamination controls · 4.1 One service layer · 4.2 Typed experiment DAG · 4.3 Catalog v2: reproducible artifacts · 5.1 Shell & UX foundations · 5.2 Model explorer · 5.3 Activation lab · 5.4 Patch studio · 5.5 Evaluation dashboard · 5.6 Experiment graph & catalog · 6.1 Tool layer & MCP server · 6.2 Budgets & approvals, done right · 6.3 Built-in research agent · 6.4 Live streaming & control · 6.5 Agent evaluation harness · 7.1 Real memory manager · 7.2 Quantised models · 7.3 Performance · 8.1 Real GGUF export · 8.2 Ollama export · 8.3 Notebook & scripting API · 9.1 Attribution patching · 9.2 Linear probes · 9.3 Sparse autoencoders · 9.4 Rank-one model editing · 9.5 Task arithmetic · 9.6 Circuit view · 9.7 Checkpoint comparison & selective restoration · 10.1 Security audit & hardening · 10.2 Packaging · 10.3 Documentation · 10.4 Example catalog · 10.5 Observability & support
>
> **Next:** **11.1 Correct unsupported evidence and capability claims** — paused at the owner's request on branch `adam-wfrge`; local verification and generated contracts pending. Then 11.2 repairs catalog statistics and removes simulated cross-device verification.
>
> **Research alignment (2026-11-05):** Generic objectives, analysis-only experiments, conversational/relational evaluation, external-checkpoint comparison and selective restoration are implemented across Phases 0–10. See [experiment design](docs/experiment-design.md). Phases 0–10 (Milestones M1–M7) are complete.
>
> **State of the build:** Through 10.5 (v1.0 Milestone M7 complete), WeightForge includes a written threat model (`docs/security/threat-model.md`), parser fuzzing across safetensors factor headers, JSONL datasets, and `.wfpatch` zip archives (`tests/t1/test_security_audit_and_release.py`), `Dockerfile` and `weightforge setup` first-run wizard, user guide and end-to-end tutorials (`docs/user-guide.md`), verified `.wfpatch` example catalog generator (`scripts/generate_example_catalog.py`), crash-safe SQLite background job queue, secret-redacted debug bundle (`GET /api/v1/system/debug-bundle`), and the WeightForge Research and Collaboration Licence v2.0 (`LICENSE.md`). Local T1 1164 passed / 11 skips and all 18 browser tests passed. [Implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).
>
> Update this block at the end of every slice. Conventions and gotchas: [AGENTS.md](AGENTS.md).

---

## 1. North star

**WeightForge is a local-first workbench where a researcher, or an AI agent working under their supervision, can:**

1. load a real open-weights model on a consumer GPU (8 GB VRAM / 16 GB RAM),
2. see inside it (weights, activations, attention, the logit lens),
3. form a causal hypothesis and test it with activation interventions,
4. turn a confirmed hypothesis into a precise weight edit,
5. measure whether the edit achieves its declared objective, and its observed side effects, against honest controls with statistics and explicit limits on the conclusions,
6. and publish it as a **reproducible artifact**: anyone with the same base model can re-apply it and get **bit-identical weights** on any machine, plus **statistically equivalent results** (exactly equal on the same machine). See *Reproducibility guarantee levels* below.

### Research anchor

This project is motivated by [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (2026-11-02). The authors report both successful targeted repairs and negative results. WeightForge should make such claims independently testable: record the agent's evidence access and feedback budget, preserve unsuccessful trials, and measure held-out effects and side effects. The additions in 3.2 and 6.2 make those experimental conditions explicit; they are planned work, not current capabilities.

### Research scope and architectural direction

Support investigations of knowledge renaming, bidirectional concept swaps, selective association removal, relational and conversational consistency, model comparison and restoration. These are research objectives, not promised outcomes or separate hard-coded engines. A changed answer does not establish a changed representation; failed retrieval does not prove erasure; finite tests cannot establish complete preservation or semantic equivalence. Differences in weights do not establish intent or causal responsibility.

Keep objectives, modification methods, model adapters and evaluation independent. Analysis-only experiments are first-class. Use a small versioned experiment specification, introduced incrementally in 3.2/4.2, rather than a general workflow language. Preserve unsuccessful and inconclusive trials independently of the verified-artifact catalog. Equivalent protocols should run across supported models, methods, entity pairs and seeds, with unsupported combinations reported explicitly. [Design and scope boundaries](docs/experiment-design.md).

### What "world-class" means here

These are the quality bars every slice is judged against:

| Bar | Concretely |
|---|---|
| **Honest** | No simulated numbers anywhere. If something isn't implemented, the API says so (501). It never returns plausible fakes. |
| **Reproducible** | Every result is tied to (`state_id`, `content_digest`, dataset hash, seed, environment, code version). Replays meet the guarantee level they claim (R1–R4), and they say which level they achieved. |
| **Verifiable** | The platform never trusts its own bookkeeping. Logical identity (`state_id`) and actual tensor contents (`content_digest`) are both checked. |
| **Rigorous** | Controls use the same eval function and the same parameter subspace as the candidate. Results come with confidence intervals. The test split is locked. |
| **One source of truth** | One `model_id` refers to one live model. Weights, activations and evals all read from the same object. |
| **Safe by default** | Binds to localhost, uses a generated token, never executes model-shipped code, sandboxes paths, caps uploads, and gates mutating agent actions. Each protection ships with the feature it protects. Nothing leaves the machine. |
| **Fast enough to think with** | Inspection under 1s, a trace on a 1B model under 2s, a full control eval measured in minutes, not hours. |
| **Pleasant** | The UI explains what you're looking at, every number links to its provenance, and empty or error states are useful. |

### Core definitions (every slice uses these exact terms)

**Identity of a model state.** There are two identifiers, and both are always recorded:

| Identifier | Definition | Proves | Can't prove |
|---|---|---|---|
| **Logical state ID** (`state_id`) | `H(base_fingerprint, ordered patch manifests)` | What the state is *meant to be*: which base, which edits, in which order | That the tensors in memory actually hold that state |
| **Content digest** (`content_digest`) | A Merkle-style hash: SHA-256 per parameter over the raw bytes plus dtype and shape, combined over sorted parameter names. Each per-parameter hash is cached and updated only when that parameter is written. | What the tensors *actually contain* | Why they contain it |

A state is **verified** only when its `content_digest` equals the digest recorded when that `state_id` was first produced. Any mismatch is a hard error (`StateIntegrityError`), never a warning. `base_fingerprint` is simply the `content_digest` of the unpatched model.

**Reproducibility guarantee levels.** Each acceptance criterion names the level it requires:

| Level | Guarantee | Holds across | How it's achieved |
|---|---|---|---|
| **R1: exact weights** | Replaying the same manifests on the same base gives an identical `content_digest` | **Any machine, any device**, same `weightforge` major version | Patches are applied **on CPU, in fp32, with deterministic ops**, then cast once to the parameter dtype. The *post-patch values of every touched element* are stored in the manifest. Replay writes the stored values instead of recomputing, so R1 holds by construction. |
| **R2: exact outputs** | Bit-identical logits and metrics | Same machine, same device, same library versions, deterministic mode on | `torch.use_deterministic_algorithms(True)`, fixed seeds, recorded environment |
| **R3: numerically equivalent outputs** | Logits within a tolerance (default: max abs diff ≤ 1e-3 for fp32, ≤ 2e-2 for bf16/fp16, top-1 agreement ≥ 99.5%) | Different devices or library versions | Tolerances recorded alongside results |
| **R4: statistically equivalent evaluation** | Each metric's replay value falls inside the original 95% CI, and the pass/fail decision is unchanged | Anywhere | Bootstrap CIs (Slice 3.3) |

Catalog replay (Slice 4.3) requires **R1 always**. It requires **R2** when the environment matches, and **R3 + R4** otherwise. The replay report states which level was achieved.

**Two tiers of tests.**

| Tier | What | Where it runs | Gates merges? |
|---|---|---|---|
| **T1: correctness** | Deterministic tests of mathematics and mechanics. They use toy models whose weights are **hand-constructed** so the right answer is known exactly (e.g. a 2-layer model with a planted feature direction at layer 1 whose effect on a target logit is known in closed form). They also cover hashing, patch stacks, controls, statistics on synthetic data, and API contracts. | Every PR, CPU-only, no downloads, < 60s | **Yes** |
| **T2: empirical demonstrations** | Behaviour of real pretrained models (GPT-2 small and up), e.g. the logit lens finding " Paris", a patching sweep localising factual recall, an agent solving a research task. Each has a recorded expectation **with a tolerance band** and a seed set. | Nightly and on-demand (`pytest -m empirical`), on a machine with model caches | **No.** Results go to a dashboard (`reports/empirical/*.json`). A regression opens an issue, it doesn't block a merge. |

A slice's **Done when** lists its T1 criteria (required) and, separately, its T2 demonstrations (required to be *implemented and recorded*, not to pass a hard threshold).

**Security ships with the feature.** Every slice that adds a new input surface also adds its protections and tests in the same slice: file paths, uploads, model loading, datasets, tool calls. Phase 10 audits and hardens these; it doesn't introduce them. The baseline rules are:

- **Paths:** every filesystem input resolves through one `safe_path()` helper against the allowed roots from settings. Symlinks are resolved first. Tests cover traversal, symlink escape and Windows drive and UNC paths.
- **Model loading:** `trust_remote_code=False`, always. Safetensors only by default. Pickle-based formats (`.bin`, `.pt`, `.pth`) need an explicit per-load `allow_pickle=true` and load with `weights_only=True`. The config is validated against the adapter allowlist before any weights are read.
- **Uploads:** a size cap per endpoint (from settings), streamed to disk (never fully into memory), content validated before registration (safetensors header parse, JSONL schema, tensor shape and dtype checks), and limits on element counts in JSON tensor payloads.
- **Untrusted text:** dataset contents and model outputs are treated as data. Agent-facing summaries are escaped and size-bounded, and they never carry instructions into tool arguments.

### Reference models (used throughout)

| Tier | Model | Use |
|---|---|---|
| **Toy** | Tiny GPT-2 built *locally* from a config (2 layers, d=64), seeded | Unit tests and CI. No downloads. |
| **Dev** | GPT-2 small (124M) | Day-to-day development and integration tests |
| **Target** | Qwen2.5-0.5B / Llama-3.2-1B | Proof the platform works on modern architectures |
| **Stretch** | 7–8B in 4-bit, read-mostly | Phase 7 scale work |

---

## 2. How to use this roadmap

**Slice format.** Each slice has a **Goal**, its **Scope** (what to build or change), **Done when** (testable acceptance criteria), and the audit items it **Fixes**. Sizes are **S** (≤1 day), **M** (2–4 days) or **L** (1–2 weeks) for one focused developer.

**Rules that apply to every slice:**

1. **Vertical.** The backend change ships together with its tests *and* the minimal UI wiring to exercise it. Phase 5 adds polish, not first contact.
2. **Delete the fake.** When a slice replaces simulated behaviour, the simulated code is removed in the same slice, not left as a fallback.
3. **Tests first-class.** Each slice adds **T1** tests that would fail on the old behaviour, and CI stays green. Behaviour of pretrained models is recorded as **T2** demonstrations, never used as merge gates.
4. **Contracts from code.** API changes are reflected by regenerating the OpenAPI spec and the TS client (from Slice 0.3 onward). Nobody hand-edits contract docs.
5. **Update the docs.** At the end of each slice, update `ARCHITECTURE.md` (the as-built reality) and tick the slice here.
6. **Security with the feature.** A new input surface ships with its protections and abuse-case tests in the same slice (see *Security ships with the feature*).
7. **Name the guarantee.** Any reproducibility or equality claim in a criterion names its level (R1–R4) and which identifier (`state_id` / `content_digest`) is checked.

**Milestones:**

| Milestone | After | Meaning |
|---|---|---|
| **M1: It runs** | Phase 0 | Clean install, green CI, UI talks to the API, no known lies in the docs |
| **M2: Real science** | Phases 1–3 | Trace, intervene, edit and evaluate a real GPT-2 / Qwen model with honest controls |
| **M3: Reproducible research loop** | Phases 4–5 | Experiments are a real DAG, the catalog replays edits bit-exactly, the workbench is usable end to end |
| **M4: Supervised autonomy** | Phase 6 | An LLM agent runs research loops through the same tools, with budgets, approvals and live streaming |
| **M5: Scale & interop** | Phases 7–8 | Works on 7–8B models within 8 GB VRAM, exports real GGUF/Ollama |
| **M6: Frontier features** | Phase 9 | Attribution patching, SAEs, ROME-style editing, task arithmetic |
| **M7: v1.0 release** | Phase 10 | Installable, documented, secure, with walkthroughs |

**Critical path:** 0.1 → 0.2 → 1.1 → 1.2 → 2.1 → 3.1 → 3.2 → 3.3 → 4.1. Everything else hangs off it.

```
Phase 0 Foundation ──► Phase 1 One true model ──► Phase 2 Trustworthy edits ──► Phase 3 Real evaluation
                                   │                          │                          │
                                   └──────────────► Phase 4 Unified experiments & catalog ◄┘
                                                              │
                              Phase 5 Workbench v2 ◄──────────┤
                              Phase 6 Agent ◄─────────────────┤
                              Phase 7 Scale ─► Phase 8 Export ─► Phase 9 Frontier ─► Phase 10 Release
```

---

## Phase 0: Foundation (→ M1 "It runs")

Goal: a clean checkout installs, runs and tests in one command each, and every existing test is honest.

### - [x] 0.1 Python packaging & configuration (S) ✅ 2026-11-04
- **Scope**
  - Add `pyproject.toml` (Python ≥3.11) with pinned deps: fastapi, uvicorn, pydantic, pydantic-settings, torch, safetensors, transformers, sqlalchemy[asyncio], aiosqlite, alembic, psutil. Add dev extras: pytest, pytest-asyncio, httpx, ruff, mypy.
  - Add `__init__.py` to every backend package.
  - Add `backend/src/config.py`, a `Settings` class (pydantic-settings) for the DB URL, data directory, allowed model dirs, host/port, auth token, device preference and memory ceilings. Delete scattered `os.environ` reads.
  - Add a data directory (default `~/.weightforge/`) for the DB, exports, datasets and caches. Nothing gets written to CWD.
  - Add `.gitignore`, `.env.example`, and `git init`.
- **Done when:** `pip install -e .[dev]` works on a clean venv. `weightforge serve` (a console script) starts the API. No file appears in CWD.
- **Deferred:** the import package is still `backend.src.*`, a generic top-level name once installed. Rename it to `weightforge` (one mechanical import rewrite) at the start of Phase 1, before the new `runtime/` package lands.
- **Fixes:** missing requirements, implicit namespace packages, DB/exports written to CWD, D22.

### - [x] 0.2 Honest test harness (M) ✅ 2026-11-04
- **Scope**
  - Add `conftest.py` that sets `asyncio_mode=auto` and gives each test its own temp `DATABASE_URL`, set *before* the app imports. The DB engine moves to a lazy factory.
  - Add a fixture that resets every singleton per test. Better: replace the singletons with an `AppState` container on `app.state`, injected through `Depends`.
  - Add a `tiny_gpt2` fixture built locally from a config, seeded and saved as safetensors in `tmp_path`.
  - Set up the **two test tiers**. Register an `empirical` marker that is excluded by default, and add `tests/t1/` and `tests/t2/` directories. T2 tests write their measurements to `reports/empirical/<test>.json` (value, tolerance band, seeds, environment) instead of asserting hard thresholds.
  - Add a `safe_path()` helper with its abuse-case tests (traversal, symlink escape, Windows drive and UNC paths), and route the existing checkpoint and export path checks through it.
  - **Tighten the default read roots** to `data_dir/models` plus `allowed_model_dirs`. Slice 0.1 kept CWD and the system temp dir only because the current tests write checkpoints to `tmp_path`. Tests now add `tmp_path` through settings instead.
  - Fix the 3 failing tests (§8.1). Decide the DIRECT/HYBRID density rule and document it. Rewrite `test_memory_guard_contract_adapter` against an isolated loader.
  - Delete tests that assert fabricated behaviour, e.g. a benchmark on a nonexistent patch returning 200.
  - Loosen nothing. Replace `status in (400, 404, 422)` with the exact code.
- **Done when:** the T1 suite passes twice in a row and passes in random order (`pytest-randomly`). It runs in under 60s on CPU with no network access (enforced with `pytest-socket`). `pytest -m empirical` runs and writes reports.
- **Fixes:** the 12 errors, 2 failures, re-run collisions and order dependence.

### - [x] 0.3 Frontend scaffold & typed client (M) ✅ 2026-11-04
- **As built:** the dev command is `weightforge dev` (API with auto-reload plus the Vite UI, stopping both if either fails), not a root npm script. The UI dev port is **5280**, not Vite's 5173, which other local projects commonly occupy (`WEIGHTFORGE_UI_PORT` to change it). Regenerate types with `weightforge openapi && npm --prefix frontend run gen:api`. TypeScript is pinned to 5.9 because `openapi-typescript` doesn't yet support TS 7.
- **Scope**
  - Move `package.json` into `frontend/`. Add `index.html`, `src/main.tsx`, `vite.config.ts` (React plugin, `/api` proxy to `:8000`), `tsconfig.json`, Tailwind 4 via `@tailwindcss/vite`, and `src/index.css` (with the `custom-scrollbar` definition).
  - Generate the TS client from `/openapi.json` (e.g. `openapi-typescript` + a thin fetch wrapper). Replace the hand-written `api/client.ts` types.
  - Add TanStack Query for data fetching and caching, and react-router for tabs-as-routes.
  - Add a dev script that runs API and UI together (`npm run dev` at the root, or `make dev`).
- **Done when:** `npm run dev` shows the workbench, styled, with the telemetry badge live from the backend. `tsc --noEmit` and `vite build` pass.
- **Fixes:** S6 (transport), the missing entry point and config.

### - [x] 0.4 Cross-cutting API hygiene (S) ✅ 2026-11-04
- **As built:** shared OpenAPI bearer dependency on all six routers; atomically published persistent random token (optional validated env override), printed at application startup; domain errors raised in services and mapped once, with generated error schemas; unexpected bugs return generic 500. Server-generated request IDs and JSON request logs omit credentials, query strings and exception messages; CLI disables Uvicorn's duplicate access log. The global cap checks actual bytes before dispatch, with smaller per-path caps. Current bounded JSON bodies are buffered; future uploads must add streamed-to-disk ingestion. The UI verifies tokens, uses tab session storage, disconnects cleanly and handles expiry. Added the security surface inventory and real-API Playwright tests. Local checks are recorded in ARCHITECTURE; hosted CI and PR checks are introduced by 0.5, so no hosted-CI result is claimed here.
- **Scope**
  - One `require_token` dependency used via `Depends` on every router, so it shows up in OpenAPI security.
  - Generate a random token on first run, store it in the data dir and print it at startup. Delete the hardcoded development secret everywhere.
  - Bind to `127.0.0.1` by default. Binding to anything else needs an explicit `--allow-remote` flag and prints a warning.
  - A global request-body size limit middleware (settings-driven), plus per-endpoint caps for later upload endpoints to plug into.
  - A domain exception hierarchy (`NotFound`, `Conflict`, `Invalid`, `BudgetExceeded`, `NotImplemented`) with **one** exception handler mapping to HTTP codes. Delete the per-router `try/except` ladders.
  - Structured logging with a request ID.
  - A UI token prompt, stored in `sessionStorage`.
- **Done when:** the same condition gives the same status code everywhere (with a table test asserting it), and there are no hardcoded secrets.
- **Fixes:** D19, D20, D21 (the copy-paste part).

### - [x] 0.5 CI pipeline (S) ✅ 2026-11-04
- **As built:** SHA-pinned GitHub Actions workflows cover Windows/Linux T1, full Python lint/format, strict core mypy, read-only contract drift, clean npm installation, generator compatibility, production build, real-API Chromium tests and pip/npm audits. The dependency lock includes audit tools and Linux-only uvloop; the CPU Torch wheel is fetched without dependencies from its dedicated index, then all dependencies resolve from PyPI under the existing pins. The Redocly/minimatch advisory is fixed by an override plus a one-line, fail-closed compatibility patch; generated contracts are unchanged and audits are clean. The empirical workflow renders bands and retains evidence, with bounded parsing/escaping and deduplicated issue reporting. Its push preview runs only on hosted Ubuntu; research runners, model caches and issue-writing privileges are default-branch only. Current T2 measures a locally constructed tiny CPU model, with an optional trusted Linux research runner/cache for future pretrained demonstrations.
- **Proven:** [hosted correctness](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41788722245) passed in about 2m26s: Windows 239 T1 passed; Linux 235 passed / 4 platform skips; both audits, contracts/build, 2 generator tests and 3 browser tests green. [Hosted empirical preview](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41788722385) passed in about 1m29s; its table artifact was downloaded and inspected (two latency measurements within their operational bands, thread count UNASSESSED). Local T1 is 238 passed / 1 Windows symlink skip. See [CI documentation](docs/ci.md).
- **Rollout:** the user authorized publication to the dedicated [CI slice commit](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/tree/2741e4f1678ca3f42c8c7558a825e2533bbba6cf). `main` is unchanged; merging activates the default-branch schedule. No scheduled run or live regression issue was created during verification. Required-check/branch-protection settings remain a repository rollout choice. The review artifact is the pushed branch and hosted checks; no PR has been opened.
- **Scope**
  - Wire the token-flow Playwright suite into PR checks. Resolve the existing backend lint backlog before enabling the gate. Review the three moderate development-tool dependency findings reported by `npm audit` on 2026-11-04 (`minimatch` through `@redocly/openapi-core` and `openapi-typescript`); validate a compatible fix without downgrading generated contracts blindly.
  - **PR workflow:** GitHub Actions running ruff, mypy (strict on `backend/src/core`), the T1 pytest suite, `tsc`, `vite build`, an OpenAPI-drift check that fails if the generated client is stale, and a dependency vulnerability scan (`pip-audit`, `npm audit`).
  - **Nightly workflow:** the T2 empirical suite (self-hosted or GPU runner, with cached models). It publishes `reports/empirical/` and auto-opens an issue when a measurement leaves its tolerance band.
- **Done when:** every PR gets a green or red signal in under 10 minutes, and the nightly report renders as a table showing each measurement against its band.

### - [x] 0.6 Stop the lies (S) ✅ 2026-11-04
- **As built:** benchmark and GGUF/Ollama service boundaries return 501 with no synthetic score/control code or placeholder writers left. Catalog registration also returns 501 so historical synthetic scores cannot authorize new artifacts; read-only records carry `legacy_unverified`. Unknown inference IDs 404 without allocating networks; known non-toy modules 501. The reserved `toy` ID loads a seeded CPU residual MLP explicitly, with labeled measured outputs, bounded prompts/modules/scales, preserved RNG and strict donor alignment. The UI removes its invented model/layers and benchmark score screen, offers an opt-in toy lab, labels manual dispatch/legacy catalog and explains rollback limits. Rollback responses disclose stored-copy-only verification rather than claiming a live-state guarantee. Schema-error handling safely returns 422 for non-finite inputs without echoing rejected values. The README is rewritten around current reality and original generated JSON is archived under `docs/generated/`.
- **Verified 0.6:** local T1, six browser tests, two generator tests, T2 reporting, lint/format, strict core typing, build/contracts and [hosted correctness](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41795646287). The review artifact is the pushed `slice-0.6-honest-api` branch; no PR or main-branch merge was requested.
- **Scope**
  - Make the simulated features fail honestly: the GGUF/Ollama exporters return `501 Not Implemented` until Phase 8.
  - The benchmark endpoint returns `501` until Phase 3. The stub-model fallback is removed, so tracing an unknown `model_id` returns 404. The stub can still be loaded explicitly as `model_id="toy"`.
  - Rewrite `README.md` to describe reality and link to this roadmap. Its setup, running and testing sections and a status banner were already corrected during handover prep on 2026-11-04; the feature sections remain. Archive `ARCHITECTURE.json`, `CONTRACTS.json` and `BUILD_REPORT.json` into `docs/generated/`.
- **Done when:** no endpoint returns a fabricated number.
- **Fixes:** D8, D11, the README claims (§7).

> **🏁 M1 reached:** installs clean, green CI, UI connected, honest API surface.

---

## Phase 1: One true model (→ M2, part 1)

Goal: close seam **S1**. Each `model_id` refers to one live `nn.Module` with a real tokenizer, and inspection, tracing and editing all operate on it.

### - [x] 1.1 `ModelRuntime`: load real models (L) ✅ 2026-11-04
- **Scope**
  - Add a new `weightforge/runtime/` package (after the Phase 1 import-package rename). `ModelRuntime.load(path | hf_id)` builds an HF `transformers` model on the meta device, then materialises weights from safetensors (sharded index supported) onto the configured device and dtype. It loads the tokenizer from the same directory.
  - A `ModelHandle` holds the module, tokenizer, config, an **architecture adapter**, and a **`base_fingerprint`**: the `content_digest` of the unpatched weights. It's computed once and cached on disk keyed by (path, size, mtime, safetensors header hash). It's re-verified on load if the cache key changed.
  - **Trust boundary (security with the feature):**
    - `trust_remote_code=False`, hard-coded. There's no setting to change it.
    - `config.json` `model_type` must match a registered adapter *before* any weights are read.
    - Safetensors only by default. `.bin`/`.pt`/`.pth` need `allow_pickle=true` on the request and load with `weights_only=True`.
    - Every path goes through `safe_path()`.
    - Tokenizers load from local files only (`local_files_only=True` unless an HF Hub ID is given explicitly, and then downloads go to the data-dir cache).
    - Size and dtype sanity checks run against the config before allocation.
  - **Architecture adapters** (`gpt2`, `llama`, `qwen2`, …) map canonical names (`blocks[i].resid_pre`, `.attn.out`, `.mlp.out`, `.resid_post`, `embed`, `unembed`, `ln_final`) to concrete module paths. This one abstraction powers tracing, the logit lens and editing for every supported model.
  - `TensorLoader` becomes the header-only reader used for fast inspection *before* a full load. Fix the sharded-index bug and stop re-loading the whole file for every `.bin` tensor (cache the mmap'd state dict). Lazy loading is the default.
  - Endpoints: `POST /models/load`, `GET /models`, `DELETE /models/{id}` (unload), `GET /models/{id}`.
  - Add **hand-built toy fixtures** (`tests/fixtures/toy_models.py`). These are tiny GPT-2-config models whose weights are set analytically (not trained), with known closed-form behaviour. Examples: an identity residual stream, a planted feature direction `v` written at layer 1 and read by the unembedding into token `T`, and a copy head. They're the backbone of T1 tests for Phases 1–3.
- **Done when**
  - **T1:**
    - The tiny GPT-2 and the toy fixtures load. Their logits match a reference `transformers` forward pass of the same weights at **R2**.
    - A sharded checkpoint loads, with the same `base_fingerprint` as its unsharded equivalent.
    - Unknown architectures fail with a clear "no adapter" error before reading weights.
    - A checkpoint with `auto_map` or custom code is rejected.
    - A `.bin` file without `allow_pickle` is rejected.
    - Path-escape attempts are rejected.
  - **T2:** GPT-2 small greedy generation matches reference `transformers` on 20 prompts (R2 on the same machine).
- **Fixes:** S1 (foundation), §3.1 sharding / `.bin` reload bugs, the fake tokenizer.

> **As built (1.1):** Package rename complete. HF’s meta materialization preserves non-persistent buffers; strict preflight also supports original GPT-2 naming/masks. Fingerprint records are advisory: every load rehashes actual values even when file metadata matches. Transformers minimum is now 5.22 for the verified loading API. Local T1 300 passed / 2 Windows symlink skips; 8 browser tests. The local pretrained GPT-2 comparison recorded 20/20 exact logits and greedy outputs (CPU R2). [Runtime/evidence details](docs/runtime.md), [draft review](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/1), [slice commit](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/tree/81576f80e25a9c515aedc759ae4b4ce821fb1824), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41800897001). Main is unchanged.

### - [x] 1.2 Weights live in the model (M) ✅ 2026-11-04
- **Scope**
  - The patch engine reads and writes `handle.module`'s parameters directly, under `torch.no_grad()`, with a per-parameter lock. The `_active_overrides` dict is deleted.
  - Tensor reads for inspection come from the live parameter, so they show patches.
  - Baseline tensors for rollback are captured from the *checkpoint file*, never from live state, so a corrupted baseline is impossible.
- **Done when (T1):**
  - Apply a patch, and a forward pass shows the change.
  - Roll it back, and the `content_digest` equals `base_fingerprint` (**R1**) and the logits are bit-identical to before (**R2**, same process).
  - Re-registering a model starts from a clean baseline (digest verified).
- **Fixes:** S1 (closed), D9.

> **As built (1.2):** Runtime IDs share one module for forward passes, inspection and edits. Header-only IDs remain explicitly non-inference parameter containers, preserving lazy inspection. Baselines come from checkpoint files; writable storage is cloned, tied aliases share locks, and apply/restore read back live values. State/content records and hard integrity refusal are implemented with full scans; incremental verification and stacked undo remain 2.1. T1 314 passed / 2 Windows symlink skips; 8 real-API browser checks cover selection, edit and baseline restoration. Pretrained T2 re-run remains 20/20 exact logits/generations. [Details](docs/live-weights.md), [draft review](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/1), [slice commit](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/tree/886c21812119ffe1371004babd92c6893e18dd8f), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41804510344).

### - [x] 1.3 Module tree vs. parameter list (S) ✅ 2026-11-05
- **Scope**
  - `GET /models/{id}/structure` returns the **module tree** (with canonical adapter names) and the **parameter table** separately, each parameter linked to its owning module.
  - The UI splits `selectedLayer` into `selectedTensor` and `selectedModule`, and the model-load panel replaces the hardcoded fake layers.
- **Done when**
  - **T1:** for the toy and tiny GPT-2 models, an API test shows every parameter's owning module resolves, and every canonical hook point maps to a real module.
  - **T1 (UI smoke, Playwright):** load the tiny model, click a parameter and see its stats, click a module and trace it, with no 4xx on the default state.
  - **T2:** the same flow on GPT-2 small (manual or nightly).
- **Fixes:** S4, S6 (data side), the App.tsx hardcoded state.

> **As built (1.3):** Separate module and parameter API tables, resolved owners/tied aliases and independent UI selections. A bounded real single-hook aggregate trace ships here to satisfy the module-trace smoke criterion; per-token/cache/lens remain 1.4. Local T1 334 passed / 2 Windows symlink skips; browser load→module trace→parameter inspect/edit/restore→unload has no 4xx. Pretrained GPT-2 records the corresponding API flow within status/ownership bands. [Details](docs/model-structure.md), [draft review](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/1), [slice commit](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/tree/04ca2f1a25310727b58df05d2fcc0c73669cc7d4), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41828898270) all green.

### - [x] 1.4 Real activation tracing (M) ✅ 2026-11-05
- **Scope**
  - Trace any canonical hook point **per token position**. Return the tokens as strings, per-position norms, and summary stats. Optionally store full activations to an on-disk cache (safetensors, keyed by trace ID) so the UI and later interventions can reuse them without re-running.
  - True residual-stream points come from the adapter (pre and post block), not MLP outputs. Batch prompts.
  - Add the **logit lens** (unembed each layer's residual), which is cheap and immediately insightful.
- **Done when**
  - **T1:**
    - Trace output shapes and canonical hook-point mapping are correct for each adapter.
    - On the planted-feature toy model, the traced `resid_post` at layer 1 has a projection onto `v` equal to the analytic value (within fp32 tolerance).
    - The logit lens at the last layer equals the model's actual logits exactly.
    - The logit lens at layer 1 puts `T` at top-1, as constructed.
    - Activation cache round-trips are lossless.
  - **T2:** for GPT-2 small, a set of 10 factual prompts records the layer at which the correct answer first enters the logit-lens top-5. The expectation band is "late layers" (configurable). Results are recorded, not gated.
- **Fixes:** §3.5 "residual stream" mislabelling.

> **As built (1.4):** Real batched masked captures preserve dtype, expose unpadded token norms, and project residuals through actual final normalization/unembedding. Last-layer lens equality is checked independently for all adapters. Optional UUID snapshots are versioned and payload-hash verified, retaining original state identity. Traces record functional config/tokenizer/source/environment evidence. T1 359 passed / 3 Windows symlink skips; 8 browser checks include lens and cache verification. Four local T2 demonstrations ran; lens coverage 9/10 and mean entry fraction 0.7778 are within declared bands. [Details](docs/real-tracing.md), [draft review](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/1), [slice commit](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/tree/e2bba2aa24edb964fe3e9e0da5994252be206728), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41832257393) green. Cache retention/resource policies remain Phase 7.

### - [x] 1.5 Interventions done right (L) ✅ 2026-11-05
- **Scope**
  - **Ablation**: zero, mean (over a reference set) and resample.
  - **Activation patching**: clean→corrupt with explicit position alignment (same-length prompt pairs, or explicit position maps). It errors on mismatch instead of silently truncating.
  - **Steering**: add `α·v` where `v` is a vector you provide, a stored vector, or a difference of means between two prompt sets. User-supplied vectors are validated for shape, dtype and finiteness, with an element cap. Scalar multiplication remains as a separate "scale" op.
  - **Metrics**: target-token logit difference (the standard patching metric), target probability, full-vocab KL, top-k token changes with strings.
  - **Patching sweeps**: layer × position grids, returned as a matrix.
- **Done when**
  - **T1 (toy models, exact):**
    - Zero-ablating the planted feature's layer removes exactly the analytic logit contribution.
    - Clean→corrupt patching at the planted position and layer fully restores the clean logit diff, and patching anywhere else has zero effect. The sweep heatmap has exactly one non-zero cell.
    - Steering with `α·v` shifts the target logit by exactly `α·‖v‖·w_T`.
    - Mismatched-length patching without a position map raises an error.
    - KL and logit-diff implementations are checked against hand-computed values.
  - **T2 (GPT-2 small, recorded):**
    - A factual-recall prompt-pair patching sweep is recorded, with the "localisation score" (the share of effect in the top-k cells) inside an expectation band.
    - Difference-of-means sentiment steering is recorded, with the shift in mean sentiment-token probability over 20 prompts and its CI.
- **Fixes:** §3.5 (steering, patching, metrics), S1 consequences.

---

> **As built (1.5):** Actual zero/mean/resample controls, strict clean→corrupt alignment, provided/stored/difference-of-means directions and separate scaling. Responses record exact requests, actual logit/probability/KL effects, source mappings and forward/sequence/token costs; sweeps return measured cell grids. Saved fp32 profiles are hash/base/config/hook checked and reusable on a clean reload. T1 405 passed / 4 Windows symlink skips; 8 browser checks include saved direction creation/reuse and causal grids. Six T2 demonstrations recorded; new factual localization share 0.4194 and 20-prompt happy-token probability shift 0.00717 (bootstrap interval [0.00383, 0.01220]) are within their predeclared bands. [Details](docs/real-interventions.md), [draft review](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/1), [slice commit](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/tree/9f399b045de5379678bc6c86563d0c6bd4ab7472), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41840240965) green. Agent-budget exposure, disk retention and cancellable jobs are explicitly tracked in 6.1/7.1/7.3.

## Phase 2: Trustworthy weight editing (→ M2, part 2)

### - [x] 2.1 Patch stack & real rollback (M) ✅ 2026-11-05
- **Scope**
  - Each parameter has an **ordered stack** of applied patches. Operations:
    - `apply` pushes onto the stack.
    - `revert(patch_id)` reverts that patch only. A patch in the middle of the stack can be reverted only if it commutes, i.e. the patches touch disjoint indices. Otherwise you must revert from the top down.
    - `reset(model)` returns to the baseline.
  - Patch IDs are server-generated UUIDs, and duplicates are rejected (active duplicate refusal already ships in 1.2). Canonical portable state manifests exclude ephemeral runtime model IDs. The workbench lists each model’s active stack and provides explicit revert/reset/recovery controls.
  - **Deterministic application (R1 by construction).** Each op computes in fp32 on CPU with deterministic kernels, then casts once to the parameter dtype. The manifest stores the **post-patch values of every touched element** in the parameter's dtype (and the pre-patch values, for revert). Apply and revert are *writes of stored values*, never re-computations. This makes the result independent of device, BLAS or GPU. Large dense edits (scalar scale of a whole matrix, low-rank) store the full post-patch and pre-patch tensors as content-addressed safetensors blobs. The op parameters (U, V, α) are kept alongside for provenance and display, but **replay never recomputes from them**.
  - **Both identifiers are maintained** (see *Core definitions*):
    - `state_id` updates on every push or pop.
    - `content_digest` updates incrementally. Only the written parameter's hash is recomputed, by **reading the live parameter back after the write**.
    - Each `state_id` is stored with the `content_digest` observed when it was produced.
  - **Verification** (`POST /models/{id}/verify`, and automatically after every apply, revert or reset) recomputes the digest from live tensors and compares it to the stored digest for the current `state_id`. Modes: `fast` (only the touched parameters) and `full` (every parameter, used on restore and replay).
- **Done when (T1):**
  - Apply A, apply B, revert B, and A is still present. `state_id` and `content_digest` both return exactly to their post-A values.
  - **Corruption detection:** a test mutates a parameter directly, bypassing the engine. `state_id` is unchanged, `verify` fails with `StateIntegrityError`, and the corrupted parameter is named.
  - The same manifests applied on CPU and (where available) CUDA give an identical `content_digest`.
  - Reverting a non-commuting middle patch is refused.
- **Fixes:** D4, D5, D7, §3.6 (1–4).

> **As built (2.1):** Ordered journals use canonical physical parameter targets; touched pre/post values live in bounded content-addressed safetensors, with hash-addressed operation provenance. CPU fp32 deterministic computation casts once; replay writes saved fp32/fp16/bf16 values and verifies the full model (R1). Individual/disjoint-middle revert, non-commuting refusal, atomic write/ledger failure rollback, fast/full verification and checkpoint-checked reset/recovery are wired into the API and workbench. Explicit canonical client UUIDs remain accepted for compatibility; duplicate application is refused. Fast verification checks parameters touched since load/reset, while full verification detects arbitrary live corruption and names parameters. Journal durability remains 2.2; realised budgets remain 2.3. CPU replay is tested; CUDA replay explicitly skips when unavailable. The existing 20-prompt pretrained reference demonstration was rerun: logits and greedy generation both match exactly, with unchanged base/content digest (R2, this machine). [Details](docs/patch-stacks.md), [hosted correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/2/checks), [draft review](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/pull/2).

### - [x] 2.2 Patch persistence & replay (M) ✅ 2026-11-05
- **Scope**
  - A patch manifest stores the **full payload** (indices/values, or U/V stored as a safetensors blob in the data dir), target model fingerprint, parameter name, dtype, and the pre/post hashes.
  - Applied stacks persist across restarts, together with each `state_id → content_digest` record.
  - On boot, a session's model state can be re-materialised: load the base and check `base_fingerprint` against the recorded one (a changed base file is a hard error), re-apply the stack, then run a **full** verify of both identifiers. Stale or missing state is reported, never silently ignored.
  - Payload blobs are content-addressed (filename = SHA-256), checked on read, and stored only under the data dir.
- **Done when (T1):**
  - Restart the server, reload the model and restore the stack: `state_id` and `content_digest` both match their pre-restart values (**R1**).
  - Tampering with a payload blob on disk is detected on restore.
  - Swapping the base checkpoint file for a different one is detected before any patch is applied.
- **Fixes:** S3, §3.6 (5).

> **As built (2.2):** Inference-model mutations save bounded versioned/checksummed JSON journals, full active/history records and state/digest records. Value payloads and full operation provenance remain hash-addressed in the data dir. Atomic fsynced temporary-file replacement and local cross-process locks/revision CAS prevent partial heads and lost updates; failed storage commits roll back live values and ledger. Restore is explicit after loading a matching base, validates and stages the entire current stack before writes, rereads every baseline parameter and fully verifies both IDs. Retired UUID/state history and undo survive restart. The workbench lists saved/damaged journals with pagination and supports exact-identity unload/reload/restore. T1 includes a fresh Python process, sparse/dense/low-rank fp32/fp16/bf16 R1 recovery, changed-base/tamper/missing-state refusal, rename/partial-write rollback, parallel/stale writers, bounds/auth/symlinks. Local 492 passed / 7 skips; all 9 browser tests pass with a reviewed restore screenshot. No new pretrained/T2 behavior is claimed. Header-only containers remain live-only; 2.1 orphan blobs cannot reconstruct a lost stack; hardware power-loss/distributed-filesystem guarantees and portable artifact import are not claimed. [Details](docs/patch-persistence.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/transforms/journals.py), [main correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).

### - [x] 2.3 Edit operations, hardened (M) ✅ 2026-11-05
- **Scope**
  - N-D sparse edits.
  - Low-rank edits that accept factors as uploaded tensors (not JSON lists of lists for big matrices).
  - Row and column edits.
  - Per-op budgets: L2, L∞, number of elements touched, relative norm ‖Δ‖/‖W‖.
  - Correct dtype handling: compute in fp32, cast once, and report the rounding error introduced by the cast (bf16/fp16 models). Report the *realised* delta (post-cast minus pre), not the intended one, and run budget checks against the realised delta.
  - A `dry_run` mode that returns the delta stats without committing.
  - Server-side categorisation (DIRECT/HYBRID/CONVENTIONAL) with a documented rule. The client no longer sends a category.
  - **Upload surface (security with the feature):**
    - Factor tensors are uploaded as safetensors only, streamed to disk under a size cap.
    - The header is parsed and validated (shape compatible with the target, allowed dtypes, finite values) before anything is loaded.
    - JSON index/value payloads have an element cap. Anything larger must be uploaded.
- **Done when (T1):**
  - Edits on fp32, fp16 and bf16 models are bit-reversible (**R1**).
  - Each op is checked for budget violations and dtype rounding error.
  - Oversize, malformed, NaN-containing and shape-mismatched uploads are rejected with 4xx before allocation.
- **Fixes:** §3.6 (6–7), UI low-rank hardcoding.

> **As built (2.3):** CPU fp32/single-cast application now measures realised changes in fp64; L2/L-infinity/addressed-element/whole-parameter-relative limits gate commit, with explicit rounding and zero-baseline behavior. Dry-run returns current/candidate identities, measurements and budget violations without weights, payload or journal writes. N-D/scalar and strided storage are supported; matrix row/column deltas accept broadcast or flat vectors. Taxonomy is server-derived and no client category is exposed; legacy categories are ignored. New inline factors are capped at 4096 total elements, while old bounded provenance remains readable. Raw authenticated safetensors uploads stream to temporary storage under a configurable cap; exact U/V headers, product dimensions, rank and dtypes are validated and numeric bytes scanned for finiteness before Torch allocation. Hash-addressed artifacts bind base and canonical target and are verified on use/restore. Workbench exposes all controls and measurements. T1 620 passed / 8 skips, covering every operation/budget/dtype, R1 undo, preview atomicity, rounding up/down, raw ingress abuses, tamper/path/base/target refusals and legacy restore. All 10 browser tests pass; screenshot reviewed. No new T2/pretrained behavior is claimed. [Details](docs/edit-operations.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/transforms/transform_engine.py), [main correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain). Retention/resource policy remains 7.x; checkpoint output is next in 2.4.

### - [x] 2.4 Save edited checkpoints (S) ✅ 2026-11-05
- **Scope:** `POST /models/{id}/save` writes a merged safetensors checkpoint (the base config and tokenizer are copied) plus a `weightforge.json` sidecar with the base fingerprint and patch manifests. Alternatively it saves a **delta-only** file (just the touched tensors).
- **Done when (T1):**
  - The saved checkpoint reloads with a `content_digest` equal to the live edited state (**R1**).
  - It loads in plain `transformers` and reproduces the edited model's logits at **R2** on the same machine.
  - The output path goes through `safe_path()`, and overwriting an existing directory requires `overwrite=true`.

---

> **As built (2.4):** Added save API/workbench controls for merged HF safetensors/config/tokenizer and delta-only exact touched-parameter postimages. Source logical/base/content identity, active manifests, aliases/parameter/file hashes and a manifest digest are retained. CPU snapshot and output budgets, loaded-source overlap protections, safe data-dir paths and explicit overwrite with retained backup ship together. A root-wide local lock coordinates publication; serialization and full saved-parameter/root verification occur in staging before rename. Snapshotting preserves live config/tokenizer/weights and source files. R1/R2 tests cover all three adapters/dtypes and tied/untied models, plus shards, delta reconstruction, corrupt state/serialization, failed overwrite publication, byte/path/auth/symlink abuses. Local T1 668 passed / 9 skips; all 11 browser tests pass with reviewed save screenshot. Generic Qwen2 tokenizers require the explicit plain-HF fast-tokenizer loader because the pinned AutoTokenizer overrides their declaration; the saved backend remains unchanged. A merged reload is a new base, not an imported patch journal. Delta import/portable artifact packaging remain Phase 4; resource/backup retention remain Phase 7. No new pretrained/T2 behavior claim is introduced. [Details](docs/checkpoint-saving.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/runtime/checkpoint_saves.py), [main correctness checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).

## Phase 3: Real evaluation (→ M2 complete)

### - [x] 3.1 Dataset registry (M) ✅ 2026-11-05
- **Scope**
  - Datasets are JSONL with a schema (`prompt`, `target` | `choices` + `label`, optional `metadata`) and named splits (`dev`, `val`, `test`).
  - Each is content-hashed at import. Bundle 3–4 small starter sets, e.g. factual recall, IOI, sentiment and a general-text perplexity slice. Support custom JSONL import, plus HF Datasets import later.
  - Define bounded, validated optional metadata for example IDs, related-example groups and relation categories (direct, inverse, paraphrase, neighbourhood). Hash it with the dataset. Group identifiers support later split-leakage checks; they are not a claim of semantic deduplication. Do not introduce conversation execution or arbitrary workflow instructions in this slice.
  - **Labels never leave the server.** Dataset-reading endpoints return only prompts for `val`/`test`.
  - Free-form metadata stays server-side. Held-out public projections use an explicit field allowlist and server-assigned opaque identifiers, never researcher-provided metadata/IDs that could encode targets.
  - **Import surface (security with the feature):** streamed upload with a size cap, line-length and record-count caps, strict JSON parsing (no duplicate keys, UTF-8 only) and schema validation for every record before registration. The importer rejects the whole file on the first invalid record and reports the line. Dataset text is stored as data and never interpolated into prompts or tool arguments without escaping.
- **Done when (T1):**
  - You can import a JSONL file and see its content hash. A re-import of the identical file is deduplicated.
  - A schema test shows no endpoint response model can carry a `val`/`test` label.
  - Oversize, malformed, wrong-encoding and schema-violating files are rejected with the offending line number.
  - Related-example metadata round-trips internally and changes the content hash; public projections cannot expose held-out targets through metadata or identifiers.

> **As built (3.1):** Authenticated raw JSONL streams to temporary storage; whole-file bounded strict UTF-8/JSON/schema validation precedes canonical SHA-256 directory publication under a local writer lock. Canonical identity includes split/task/targets/choices/labels and private IDs/groups/relations/metadata; whitespace and display name do not affect deduplication. Versioned completion/choice/LM records, named splits, four original nine-example starter sets and paginated registry/details/prompts ship with workbench imports and previews. Public projections expose only prompts and server ordinals for all splits, including dev; response-schema graph and encoded-secret tests check privacy. Re-reads/dedup verify stored contents; tamper/missing-file and publication failures fail closed. Errors identify offending record lines; pre-read Content-Length rejection has no available line number. No pretrained/T2 result or evaluation capability is claimed. Group contamination enforcement remains 3.5, HF Datasets import is deferred, and general disk/memory/retention policy remains Phase 7. [Format, limits and guarantees](docs/datasets.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/datasets), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).

### - [x] 3.2 Evaluation engine (L) ✅ 2026-11-05
- **Scope**
  - Introduce a versioned evaluation protocol: desired behavioural changes, preservation requirements, metric direction/thresholds, dataset/split/group references, controls and declared decision rules. Keep it independent of the algorithm that produced a state; allow baseline-only and externally supplied states. Use typed supported metrics, not executable expressions or arbitrary plugin code.
  - Extend dataset records with a versioned, bounded conversation form when implementing multi-turn execution. Record ordered messages, model-generated history, reset/truncation policy, turn/token limits and challenge conditions. Score direct/inverse/paraphrase/multi-hop groups and conversation turns separately; do not count correlated turns as independent evidence.
  - Record the exact generation settings and stopping rules, prompt format, tokenizer revision, sample counts and completion/token-limit rates. Report failure-mode repair separately from broader task gains. Account for actual forward invocations, examples/sequences and generated tokens, rather than treating every tool call as an equal unit of evaluation access.
  - Run a model *state* on a dataset split with batching. Metrics: accuracy (exact match or multiple choice), mean target log-prob, logit difference, and perplexity for LM slices.
  - Each result records `(state_hash, dataset_hash, split, seed, code_version, metrics, per-example scores)`. Results are cached by that key.
  - Cache identity also covers the full protocol, generation/prompt settings, tokenizer/config identity, environment and implementation version, plus both state identifiers. Store errors, incomplete runs and missing metrics explicitly; never convert them into success or fabricated zero scores.
- **Done when**
  - **T1:**
    - On toy models with closed-form outputs, every metric equals its hand-computed value.
    - Two runs in deterministic mode give identical per-example scores (**R2**).
    - The cache key includes `state_id` *and* `content_digest`. A digest mismatch invalidates the cache instead of serving it.
    - A re-run hits the cache.
    - The same protocol evaluates states produced by two different edit operations and a loaded external checkpoint without algorithm-specific branches. A baseline-only evaluation writes no weights. A changed protocol or generation setting misses the cache.
    - A scripted multi-turn fixture reproduces history/reset/truncation and per-turn scores; related groups remain distinct in reports. Unsupported protocol versions/metrics fail before inference.
  - **T2:** GPT-2 small accuracy on the bundled factual-recall set is recorded with its CI. Variation across nightly runs on the same machine is expected to be zero.
> **As built (3.2):** Added independent authenticated evaluation run/read APIs and workbench controls. Typed versioned protocols declare objective/panels/directions/thresholds/controls; measured metrics remain separate from future acceptance. CPU-float64 likelihood reduction, real batched greedy/choice/LM scoring, single-token alternatives and generated-history conversations report per-example/turn/group coverage and actual work. Explicit shared-context truncation, no global RNG consumption, bounded logits/examples/answers/forwards/reports, full verification and functional-environment cache identity ship together. UUID checksummed reports retain failed/incomplete attempts; only completed measurements cache, with zero request inference on a hit. All labels/choices/imported metadata and generated histories stay private. Legacy suite/agent benchmark gates remain 501, and test split execution is 403 until 3.5. Existing 3.1 dataset hashes remain readable after additive conversation fields. Local T1 782 passed / 11 skips and 13 browser tests; GPT-2 small T2 records 0/6 strict dev/val accuracy with descriptive CI and R2 repeat equality. [Guarantees, scoring and limits](docs/evaluation.md). Controls/statistical decisions remain 3.3, preservation gates 3.4, final-test exposure 3.5, durable experiment DAG/artifacts 4.x, and resource scheduling/retention 7.x.

- **Fixes:** D2 (the "score" formula is deleted), §3.7.

### - [x] 3.3 Honest controls & statistics (L) ✅ 2026-11-05
- **Scope:** for a candidate patch, evaluate with the **same** engine and the same dataset:
  1. the **baseline** (the actual original state),
  2. the **candidate**,
  3. **random-direction controls** with the same norm in the **same parameter subspace** (the same indices for sparse edits, the same rank for low-rank), N seeds,
  4. a **magnitude-matched shuffle** (the candidate's values permuted over its own indices),
  5. a **no-op** check (re-apply and revert, to prove the measurement is stable).
- Report effect sizes with **bootstrap confidence intervals** and a paired test versus baseline. For the default targeted-improvement protocol, the candidate passes only if it beats the baseline and the 95th percentile of the random controls. Other objectives declare metric direction, preservation bounds and applicable controls before evaluation; descriptive studies may have no pass/fail decision. Missing required evidence produces an inconclusive result, not a pass. Record candidate counts and adaptive feedback exposure; account for repeated selection/multiple comparisons when making confirmatory claims. Bootstrap related examples/conversations at the independent-group level.
- **Done when**
  - **T1 (the statistics and the decision rule, on known ground truth):**
    - **Statistics:** the bootstrap CI and the paired test reach nominal coverage (95% ± 2%) on synthetic score distributions with a known true effect, over 1,000 simulations. The false-positive rate is ≤ 5% when the true effect is zero.
    - **Decision rule on a toy model:** on the planted-feature toy model with a toy dataset, an edit constructed analytically to strengthen the planted feature is accepted. Edits drawn from the random-subspace control distribution are rejected at the expected rate. A zero edit is rejected.
    - **Determinism:** control seeds are recorded, and re-running with the same seeds reproduces the control scores exactly (**R2**).
    - **Objective semantics:** planted improvement, suppression and preservation fixtures use their declared directions/bounds; descriptive and incomplete reports cannot be labelled verified successes. Grouped resampling preserves complete groups and a changed decision rule creates a new protocol identity.
  - **T2:** for a GPT-2 small edit produced by the Phase 1 workflow, the full control report (effect, CI, control distribution, decision) is recorded. Whether that particular edit passes is a research result, not a test criterion.
> **As built (3.3):** Added controlled run/read APIs and workbench comparisons. A private verified reload of the source checkpoint measures baseline, exact candidate replay, apply/revert no-op, candidate repeat, shuffle and seeded norm/subspace-matched random edits through the same evaluator. Realised norms and construction-rank constraints are explicit; casting mismatch prevents support. Source tensor/stack/journal snapshots remain unchanged, including failure paths. Whole-group/token-weighted sufficient statistics feed basic-bootstrap CIs, exact small-group or +1 Monte Carlo paired swaps and conservative control ranks. Declared selection families adjust CIs/p-values; descriptive, bound, missing/failed and insufficient-resolution outcomes never acquire a catalog badge. Bounded inputs, forward reservations, parameter staging, private typed reports and checksummed provenance ship together. Local T1 810 passed / 11 skips, all 14 browser checks and quality gates pass. The 1,000-simulation calibration is 94.7% coverage / 5.0% false positives; the actual application decision matches an independent 1,000-random-candidate oracle. GPT-2 small T2 records a rejected trace-guided improvement hypothesis with full controls, stable repeats and unchanged source. **Scope:** exactly one active patch on its original base; aggregate multi-parameter/stack controls move to 4.2 with acceptance criteria. Preservation gates remain 3.4; test exposure/confirmation 3.5; verified artifacts 4.3; performance/retention/cancellation 7.x. [Methods and limitations](docs/controlled-evaluation.md).

- **Fixes:** D2, D17, §3.7 (controls, no-op, seeding, rigged gate).

### - [x] 3.4 Off-target regression suite (M) ✅ 2026-11-05
- **Scope:** every evaluation of a candidate also runs a **side-effect panel**: general perplexity, 2–3 unrelated tasks and neighbourhood prompts near the edited behaviour. The result is a regression matrix with thresholds you can configure per experiment.
  - Express preservation independently of target success, including direct/inverse relations, paraphrases, indirect references and conversational challenges where applicable. Reports state coverage, unavailable checks and observed contradictions; never claim that all unrelated knowledge is preserved. Baseline-only studies may report the panel without a candidate decision.
- **Done when (T1):** on a toy model, an edit constructed to improve its target while degrading a separate "general" toy task beyond the threshold is flagged and blocked from the catalog. Thresholds are read from experiment config, and the matrix records which check failed.

> **As built (3.4):** Added `POST /api/v1/evaluations/regressions/run` and `GET /api/v1/evaluations/regressions/{regression_id}` plus workbench controls for discriminated `candidate` and `baseline_only` preservation suites. Every suite requires 1 `general_lm` perplexity check, 1 `neighbourhood` check and 2–3 `unrelated` task checks across distinct datasets disjoint from target panels. Candidate mode runs the 3.3 target comparison plus isolated `baseline`, `candidate`, `no_op` and `candidate_repeat` evaluations with R1/R2 verification, paired cluster basic-bootstrap intervals (`loss_ci95` and Bonferroni `adjusted_loss_ci`), configurable `max_absolute_loss`/`max_relative_loss`/`minimum_value`/`maximum_value` thresholds (`confidence_bound` or `observed` basis), relation/challenge/group coverage gates, newly failed reference counts and mixed-reference group contradiction counts. Any failed check marks `decision: "blocked"` and `scientific_gate_passed: false` even when `target_decision == "supported"`; `catalog_eligible` stays `false` until 3.5/4.3. General semantic contradiction detection is explicitly reported `unavailable`. Local T1 825 passed / 11 skips and all 15 browser tests pass with reviewed matrix screenshot. [Details](docs/off-target-regression.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/evaluation/regression_matrix.py), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).

### - [x] 3.5 Contamination controls (S) ✅ 2026-11-05
- **Scope**
  - The `test` split is **locked**. It can be evaluated only through an explicit "final evaluation" action, which is rate-limited by an exposure cap and recorded.
  - Exposure counts update atomically under a unique constraint.
  - Check declared related-example groups across dev/val/test and reject group overlap by default, with any researcher override recorded as contamination rather than a clean held-out claim. Freeze confirmatory protocols before final evaluation; record prior search/selection and feedback exposure. Learned directions, probes and editing examples use development data, not locked test targets.
  - The leakage guard becomes **allowlist-by-schema**: agents receive only the fields of typed response models. The substring blocklist is deleted.
- **Done when (T1):** concurrent evals never double-count (a parallel test with 50 concurrent requests). Hitting the cap returns 403. A response-schema test proves no label field is ever serialised to an agent.
  - A paraphrase group spanning dev/test is rejected or explicitly marked contaminated; changing a frozen protocol requires a new identity and does not reset exposure history.
- **Fixes:** D12 (exposure), D13, §3.7 leakage guard.

> **As built (3.5):** Added `POST /api/v1/evaluations/protocols/freeze`, `GET /api/v1/evaluations/protocols/{freeze_id}`, `GET /api/v1/evaluations/split-leakage/{dataset_id}`, `POST /api/v1/evaluations/final/run` and `GET /api/v1/evaluations/final/{final_evaluation_id}` plus workbench controls. Locked `test` splits remain refused on ordinary/comparison/regression routes and require a frozen confirmatory protocol. Exposure counts update atomically in SQLite under `UNIQUE(model_id, benchmark_suite, split)` with `BEGIN IMMEDIATE` and `WHERE exposure_count < cap` (`WEIGHTFORGE_MAX_TEST_EXPOSURES`, default 3), keyed by `(base_fingerprint, dataset_id, "test")` so protocol changes get a new `freeze_id`/`protocol_digest` without resetting exposure history. Cross-split `group_id` overlaps are rejected (`409 Conflict`) before consuming exposure budget unless `allow_group_overlap_override=true`, which marks `contaminated=true`, `clean_held_out=false` and `confirmatory_claim_valid=false`. `derivation_splits_used` rejects `"test"`. Deleted the substring blocklist (`FORBIDDEN_KEYS`, `sanitize_agent_payload`) in favour of `BenchmarkLeakageGuard.project_response` allowlist-by-schema projection. Local T1 855 passed / 11 skips (including 50-thread concurrency test) and all 16 browser tests pass with reviewed screenshot. [Details](docs/contamination-controls.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/evaluation/contamination.py), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).

---

## Phase 4: Unified experiments & catalog (→ M3, part 1)

### - [x] 4.1 One service layer (M) ✅ 2026-11-05
- **Scope**
  - All operations (inspect, trace, intervene, apply, revert, evaluate) go through `services/`. REST routes and agent tools are thin adapters over the *same* functions.
  - Every call happens inside an **Experiment** context. The UI auto-creates a "scratch" experiment, so the direct UI paths also leave provenance.
- **Done when (T1):** the same patch applied through the REST route or through an agent tool produces identical lineage records, the same `state_id` and the same `content_digest`.
- **Fixes:** S2.

> **As built (4.1):** Added `weightforge/services/experiment_service.py` (`get_experiment_service`) unifying model/tensor inspection, module/token/legacy tracing, real/legacy interventions and sweeps, patch apply/rollback/revert, and evaluations (`evaluate`, `compare`, `run_regression`, `run_final_evaluation`). Every call executes inside an `ExperimentContext`: agent tool calls pass their `session_id` with budget enforcement, while direct REST/UI calls resolve an optional `session_id` or automatically create `scratch-{model_id}`. Dry-run previews do not write lineage. `PatchRecord.state_manifest()` excludes the per-call `patch_id` UUID so identical semantic edits produce the exact same logical `state_id`, `content_digest` (**R1**) and lineage step records whether invoked via REST or via `/agent/tool_call`. The workbench `LineageGraph` automatically displays `scratch-{modelId}` when no explicit agent session is selected. Local T1 857 passed / 11 skips and all 17 browser tests pass. [Details](docs/unified-services.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/services/experiment_service.py), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).

### - [x] 4.2 Typed experiment DAG (L) ✅ 2026-11-05
- **Scope**
  - Add a versioned experiment specification referencing the 3.2 protocol: hypothesis/objective, model-state references, candidate method/configuration, permitted operations, parameter/resource constraints, evidence policy, seeds and approval policy. Analysis-only experiments need no patch. REST, UI, scripting and supervised agents use the same validated specification; no hard-coded Rename/Swap/Forget subsystems.
  - Record planned versus actual execution, method/version, environment, failures and unsuccessful/inconclusive outcomes. Support bounded experiment matrices across supported model families, entity pairs, methods and seeds; preserve every trial and explicit unsupported cells, not just the best candidate. Scheduling and hardware admission remain 6.x/7.x.
  - The DB gets real tables: `experiments`, `runs` (`run_id`, `parent_run_id`, `kind`, `inputs`, `outputs`, `state_id_before`, `state_id_after`, `content_digest_before`, `content_digest_after`, `started_at`, `finished_at`, `status`), `patches`, `evaluations`, `datasets`.
  - Branching works naturally: revert and try something else, and you get a new branch.
  - Generalize 3.3's single-patch controls to explicit baseline/candidate branches and complete multi-parameter patch stacks, with aggregate realised norms and per-parameter/rank/subspace constraints. Never silently compare only the last patch against an alleged original baseline.
  - Migrations move to **Alembic**. Add unique constraints, and use atomic updates or row locks for counters.
- **Done when (T1):** the DAG for a session with a revert shows two branches. Concurrency tests (parallel tool calls) show no lost updates. Each run's recorded `content_digest_after` matches a fresh verify.
  - One specification runs with two candidate methods and with no mutation; invalid versions fail before side effects. A small scripted matrix retains successes, failures, skipped incompatibilities and costs. Specification serialization round-trips its identity and all trial statuses without implying equal parameter coordinates across architectures; portable archive import/export follows in 4.3.
  - A two-parameter candidate stack is controlled against its declared baseline with aggregate norms and all prior edits represented; ambiguous baselines and mismatched subspaces are refused.
- **Fixes:** S5, D12 (budget races), §3.8 "DAG is a flat list", §3.10.

> **As built (4.2):** Added Alembic migration `0001_experiment_dag` (`weightforge/migrations/`) and SQLAlchemy tables `experiments`, `runs`, `patches`, `evaluations` and `datasets`. `LineageTracker.append_step` uses atomic SQLite `BEGIN IMMEDIATE` transactions with in-place counter updates and `parent_run_id` / `head_run_id` tracking; reverting a patch rewinds `head_run_id` to the restored state's parent so subsequent edits form distinct branches in `ExperimentLineageResponse.branches`. Added `ExperimentSpec` (`schema_version=1`) and `POST /api/v1/experiments/specs/run` supporting bounded cross-model/method/entity/seed matrices (including `analysis_only` trials) and retaining completed, failed and `skipped_unsupported` cells. Generalized `ComparisonRequest`/`ComparisonService` and `RegressionService` to multi-parameter `candidate_patch_ids` against explicit `baseline_patch_ids` with aggregate realised L2 norms and `expected_parameter_shapes` subspace checks, refusing ambiguous baselines. Local T1 867 passed / 11 skips and all 17 browser tests pass. [Details](docs/experiment-dag.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/services/experiment_spec.py), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).

### - [x] 4.3 Catalog v2: reproducible artifacts (M) ✅ 2026-11-05
- **Scope**
  - Register from an **evaluation ID** that passed controls and the regression panel. The catalog stores the patch manifests (full payload), the base-model fingerprint, the evaluation results with CIs, dataset hashes, the hypothesis (taken from the experiment), the environment (torch/transformers versions, device, dtype) and seeds.
  - Separate the complete experiment archive from the verified-artifact catalog: negative, inconclusive, failed and analysis-only runs remain exportable with evidence and limitations, without a verified-edit badge. Archive provenance records all compared checkpoint identities and whether their modification history is known, self-reported or unavailable. Hash verification proves integrity, not authorship or intent.
  - A **Replay** action:
    1. loads the base and checks `base_fingerprint`;
    2. re-applies the stored values;
    3. runs a full verify of `state_id` **and** `content_digest`;
    4. re-runs the evaluation and compares.
    It produces a **replay report** stating the level achieved: weights **R1** (required, otherwise the replay fails), and outputs **R2** if the recorded environment matches, otherwise **R3**/**R4** with the measured deltas.
  - Search with real `total` and pagination.
  - **Export or import catalog entries** as a single portable `.wfpatch` file (manifest + payload + results + environment).
  - **Import surface (security with the feature):** `.wfpatch` is a zip containing only safetensors and JSON, with no pickle and no code. Imports check entry names (no path components, no zip-slip), a total uncompressed size cap and a compression-ratio cap (zip-bomb defence). Every blob is validated against its content address. The manifest's `base_fingerprint` must match a locally loaded base before anything is applied.
- **Done when**
  - **T1:**
    - Export, import and replay on the same machine reaches **R1 + R2**.
    - A cross-device replay (CPU vs. CUDA where available) reaches **R1**, and its outputs satisfy **R3**.
    - Replays with a seed change satisfy **R4** (same decision, metrics within the original CIs).
    - A `.wfpatch` that is tampered with, zip-slipped, oversize or has a mismatched base is rejected before any weights change.
    - A failed or analysis-only experiment can be archived and re-opened with its status intact, but cannot acquire a verified-edit badge through archive import. Objective-specific acceptance and preservation requirements are recorded with every verified artifact.
  - **T2:** a replay across two physically different machines (in the nightly job, where available) records the levels achieved.
- **Fixes:** D3, §3.9 entirely, S7.

> **As built (4.3):** Added verified catalog registration from passed `regression_id` (`scientific_gate_passed: true`), real `SELECT count(*)` pagination (`offset`, `limit`, `total`), portable `.wfpatch` export/import (`GET /catalog/entries/{id}/export`, `POST /catalog/import`) with zip-slip, pickle, uncompressed-size, compression-ratio, SHA-256 content-address and `base_fingerprint` guards, and `POST /catalog/entries/{id}/replay` verifying **R1** weights (`state_id` + `content_digest`) and **R2**/**R3**/**R4** outputs while restoring the clean base in `finally`. Added separate unverified experiment archive export/import (`POST /catalog/archives/export`, `POST /catalog/archives/import`, `GET /catalog/archives/{id}`) that preserves failed/negative/analysis-only trials and cannot be imported as verified catalog entries. Local T1 900 passed / 11 skips and all 17 browser tests pass. [Details](docs/catalog-v2.md), [implementation history](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/commits/main/weightforge/catalog/catalog_service.py), [hosted checks](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/workflows/ci.yml?query=branch%3Amain).

---

## Phase 5: Workbench v2 (→ M3 complete)

By now the UI works end to end, because each slice added minimal wiring. This phase makes it excellent.

### - [x] 5.1 Shell & UX foundations (M) ✅ 2026-11-05
- **Scope:** a design system (tokens, dark/light, components), command palette, toasts with provenance links, useful empty/error/loading states, keyboard navigation, persistent layout (resizable panes), and a model switcher.
- **Done when:** a new user can load a model and run a trace within 60 seconds, with no instructions (a hallway test).

> **As built (5.1):** Added CSS design tokens with persistent dark/light theme switching (`data-theme`), a `Cmd/Ctrl+K` `CommandPalette` with keyboard navigation (`ArrowUp`/`ArrowDown`/`Enter`/`Esc`) across views, layout modes and loaded models, `ToastProvider` notifications displaying verified `state_id`/`content_digest` with click-through provenance navigation, a header active-model switcher, and a persistent Explorer pane layout selector (`balanced`, `wide-tree`, `wide-inspector`). All 18 Playwright E2E browser tests pass.

### - [x] 5.2 Model explorer (M) ✅ 2026-11-05
- **Scope:** a virtualised module tree (thousands of params), a parameter table with sort/filter, and a tensor inspector with a value histogram, SVD spectrum (log-scale), norm-by-row/col heatmaps, and a "patched cells" overlay.

> **As built (5.2):** Extended `UniversalTensorAnalyzer.analyze_tensor` and `TensorSpectralSummary` to compute a 16-bin value histogram (`histogram_counts`, `histogram_edges`), bucketed row/column L2 norms (`row_norms`, `col_norms`), and active sparse patch coordinates (`patched_elements`, `patched_coordinates`). Upgraded `ModuleTree` with virtualized scrolling and path/class/hookable filtering, `ParameterTable` with name/element-count sorting and rank filtering (`1D`/`2D+`), and `TensorInspector` with a log-scale SVD spectrum toggle, value histogram, row/col norm heatmaps and patched-cells coordinate badges. All 18 Playwright E2E browser tests pass.

### - [x] 5.3 Activation lab (L) ✅ 2026-11-05
- **Scope:** a token strip with per-token heat colouring, logit-lens grid (layer × position, top token and prob), patching-sweep heatmaps (click a cell to drill in), steering playground (vector picker, α slider, live generation side-by-side) and attention pattern viewer.

### - [x] 5.4 Patch studio (M) ✅ 2026-11-05
- **Scope:** a patch stack view per parameter (revert any, reorder if commuting), a visual sparse editor, low-rank factor upload, dry-run preview with delta stats and budget meters, and before/after generation diffs.

### - [x] 5.5 Evaluation dashboard (M) ✅ 2026-11-05
- **Scope:** candidate vs. controls with CIs (forest plot), random-control distribution with the candidate marked, the regression matrix, and per-example drill-down (on dev/val only; test stays locked).

### - [x] 5.6 Experiment graph & catalog (M) ✅ 2026-11-05
- **Scope:** an interactive DAG (branches, `state_id` and `content_digest` with verified/unverified badges, click-through to inputs and outputs), compare two runs, the catalog browser with replay status badges, and `.wfpatch` import/export.
  - Author objectives, preservation panels and analysis-only experiments through validated forms. Compare grouped/turn-level evidence and matrix cells, including negative/inconclusive outcomes. Distinguish verified contents from known edit history and observed behaviour from interpretation. Templates are editable specifications using the same engine.

> **As built (5.3–5.6):** Added per-token L2 heat strips and layer × position logit-lens grids in `RealTraceView`, interactive cell-click position drill-down, steering $\alpha$ sliders and baseline-vs-intervened top-shift panels in `InterventionControls`, visual L2 budget meters in `PatchComposer`, candidate-vs-95th-percentile-control forest plots in `ComparisonControls`, expandable DAG branch/inputs/outputs provenance in `LineageGraph`, and `.wfpatch` file import/export/replay badges in `CatalogBrowser`. All 18 Playwright E2E browser tests pass.

---

## Phase 6: Supervised autonomy (→ M4)

### - [x] 6.1 Tool layer & MCP server (M) ✅ 2026-11-05
- **Scope**
  - Expose the real runtime/trace/intervention/sweep/vector tools with their typed schemas. Reserve worst-case reference/sweep budgets before execution and charge actual forward/sequence/token counters; dispatcher call count alone is not an evaluation budget.
  - Tool schemas are generated from the service-layer Pydantic models, so there's one definition.
  - Expose them as an **MCP server**, so any MCP-capable agent (Claude Code, Claude Desktop, others) can drive WeightForge.
  - Tools return compact, token-bounded summaries by default, with handles (`trace_id`, `eval_id`) for drill-down instead of dumping tensors.
  - **Tool surface (security with the feature):**
    - The MCP server uses stdio, or a localhost transport with the same token.
    - Tool arguments are validated against the same Pydantic models as REST, with the same size caps.
    - File-taking tools accept only data-dir handles (dataset IDs, upload IDs), never raw filesystem paths.
    - Model and dataset text in tool results is clearly delimited as untrusted content.
- **Done when (T1):**
  - An external MCP client can load a toy model, trace it and read a logit-lens summary.
  - Tool calls with raw paths, oversize payloads or invalid schemas are rejected, with tests.

> **As built (6.1):** Added `weightforge/orchestrator/tool_schemas.py` and `weightforge/orchestrator/mcp_server.py`, exposing 22 real runtime, structure, trace, intervention, sweep, steering-vector, transform, and evaluation tools with schemas generated directly from service-layer Pydantic models (`GET /api/v1/agent/tools`). Added JSON-RPC 2.0 MCP server support over both stdio (`weightforge mcp`) and bearer-authenticated HTTP (`POST /api/v1/mcp`). Extended `SessionRecord`, `BudgetManager`, and `ExperimentService` to reserve worst-case forward/sequence/input-token budgets in preflight before execution and charge actual measured `forward_passes_used`, `sequences_processed`, and `input_tokens_processed` counters. Enforced `SafeHandle` validation on file-taking tools (rejecting slashes, drive letters, UNC paths, `..` traversal, and leading dots), compact handle-backed summaries (`trace_id`, `vector_id`, `eval_id`), and `<untrusted_content>` delimiters around model/dataset strings. Local T1 922 passed / 11 skips and all 18 browser tests pass.

### - [x] 6.2 Budgets & approvals, done right (S) ✅ 2026-11-05
- **Scope**
  - Complete a threat-model review before enabling autonomous candidate search: untrusted dataset/model instructions, approval bypass, destructive changes, deceptive objectives, weakening safeguards and export/publication boundaries. Bind approvals to the concrete candidate state, operation and scope; changed candidates require fresh approval under the policy. Keep source checkpoints immutable and retain verifiable derived artifacts. Local export and external publication are separate permissions.
  - Add explicit experimental evidence policies (weights-only, attention-only, activation access, or output access) and enforce them at tool dispatch. Record policy and feedback budgets in provenance, and distinguish one-shot edits from iterative search. Test that disallowed forward passes and exhausted evaluation budgets cannot be bypassed through another tool.
  - The budget (calls, tokens, wall-clock, GPU-seconds) is **reserved atomically before** any side effect, and settled after.
  - Mutating tools (`apply_patch`, `final_evaluation`, `register_catalog`) can require **human approval**. The policy is configurable per session.
  - Sessions have real states: `active`, `paused`, `completed` and `aborted`.
- **Done when:** the budget-bypass probe from ARCHITECTURE.md §8.2 is a regression test and fails to bypass. An unapproved mutation is never executed.
  - Stale approval cannot authorize a different state or publication; repeated candidates consume actual evaluation/search budgets, and stopping, denial or exhaustion retains completed and failed trial evidence.
- **Fixes:** D6, D18, §3.8 session binding and status.

> **As built (6.2):** Added atomic SQLite `BEGIN IMMEDIATE` preflight budget reservation (`LineageTracker.reserve_budget_atomic`) before any tool side effect and post-execution settlement across `tool_calls_used`, `tokens_consumed` (reserving input + conservative max output tokens upfront, fixing D6), `forward_passes_used`, `sequences_processed`, `input_tokens_processed`, `evaluation_calls_used`, `candidate_attempts_used`, `wall_clock_seconds_used`, and `gpu_seconds_used`. Enforced session `model_id` scope binding (`validate_session_model_scope`) and sanitized large array/matrix tool arguments before lineage persistence (`sanitize_tool_arguments_for_lineage`, fixing D18 and §3.8). Added dispatch-enforced `evidence_policy` (`weights_only`, `attention_only`, `activation_access`, `output_access`) and `search_mode` (`one_shot`, `iterative_search`), session state transitions (`active`, `paused`, `completed`, `aborted`) via `POST /api/v1/agent/sessions/{id}/status`, and single-use state/operation/scope/argument-bound human approvals (`ApprovalRecord`, `GET /api/v1/agent/sessions/{id}/approvals`, `POST /api/v1/agent/sessions/{id}/approvals/{approval_id}/decide`) plus `publication_permission` enforcement (`none`, `local_export_only`, `external_publication`). Local T1 948 passed / 11 skips and all 18 browser tests pass.

### - [x] 6.3 Built-in research agent (L) ✅ 2026-11-05
- **Scope**
  - A provider-agnostic agent runner, defaulting to Gemini model, with a local-model option.
  - It runs a structured loop: **hypothesis → plan → tool calls → interim notes → conclusion**, written to the experiment DAG.
  - Prompt templates for the standard research recipes: locate a fact, find a steering direction, design an edit, validate.
  - Candidate search consumes the same experiment specification and evaluation services as manual research. Record every attempted candidate, stopping/selection rules and unsuccessful conclusions; reject unsupported methods rather than silently substituting a different experiment.
- **Done when**
  - **T1 (mechanics, with a scripted fake LLM):**
    - A deterministic mock provider replays a fixed tool-call script. The runner is checked for correct budget reservation, approval pauses, DAG writes and transcript persistence.
    - Prompt-injection text placed in dataset records or model outputs is never executed as a tool call (the runner only executes calls the provider actually returned, validated against the schemas).
  - **T2 (behaviour, recorded):** for the task "find where GPT-2 small stores 'Eiffel Tower → Paris' and make a minimal edit to change it to Rome without breaking other facts", the outcome is recorded over 5 seeds: success or honest negative, the cost, and any false claims. Phase 6.5 turns this into a scored benchmark.

> **As built (6.3):** Added `weightforge/orchestrator/research_agent.py` with `ResearchAgentRunner`, `GeminiAgentProvider` (`WEIGHTFORGE_GEMINI_API_KEY`, default `gemini-2.5-pro`), `LocalModelAgentProvider` (`WEIGHTFORGE_LOCAL_LLM_URL`), and deterministic `ScriptedMockProvider`. Exposed `GET /api/v1/agent/recipes` (`locate_fact`, `find_steering_direction`, `design_edit`, `validate_edit`, `custom`), `POST /api/v1/agent/run`, and `GET /api/v1/agent/sessions/{id}/transcript`. Each turn writes `agent_plan`, tool executions, `interim_notes`, and `conclusion` (with `selection_rule`, `stopping_rule`, and `attempted_patch_ids`) into the experiment DAG and persists the full transcript on the session/experiment record. Prompt-injection text inside dataset records or model outputs is never parsed as tool calls. Added 5-seed T2 demonstration in `tests/t2/test_agent_eiffel_rome.py`. Local T1 970 passed / 11 skips and all 18 browser tests pass.

### - [x] 6.4 Live streaming & control (M) ✅ 2026-11-05
- **Scope:** SSE (or WebSocket) stream of agent thoughts, tool calls, results and approvals into the UI. Pause, resume, abort and approve/deny inline. The transcript is persisted with the experiment.
- **Fixes:** the "live stream" that isn't live (§6.5).

### - [x] 6.5 Agent evaluation harness (M) ✅ 2026-11-05
- **Scope:** a suite of **planted-answer tasks**. For example, the platform secretly applies a known edit and the agent must find and characterise it, or locate a known circuit. This scores agents and prompt versions, and tracks success rate, cost and false-positive claims.
- **Done when:**
  - **T1:** the task harness itself, meaning planting, scoring and false-claim detection, is tested against scripted mock agents with known outcomes (a perfect agent scores 100%, a random one scores at chance).
  - **T2:** there's a leaderboard JSON per agent config, run weekly on a small task set. Planted tasks use the toy fixtures, so ground truth is exact even though agent behaviour is stochastic.

> **As built (6.4–6.5):** Added SSE streaming (`GET /api/v1/agent/sessions/{session_id}/stream`, `text/event-stream`) delivering ordered `system`, `agent_plan`, `tool_call`, `tool_result`, `interim_note`, `approval_pause`, `conclusion`, and `session_status` events with `since_id` cursor support, and wired `AgentLiveStream.tsx` with inline Pause, Resume, Abort, and Approve/Deny controls plus live SSE transcript display. Added `weightforge/orchestrator/eval_harness.py` (`GET /api/v1/agent/harness/tasks`, `POST /api/v1/agent/harness/run`, `GET /api/v1/agent/harness/leaderboard`) with planted-circuit (`planted_circuit_layer1`) and secret-edit (`secret_sparse_edit_lm_head`) tasks on analytic toy fixtures, exact ground-truth scoring, false-positive claim detection, and per-config leaderboard aggregation (`tests/t2/test_agent_leaderboard.py`). Local T1 992 passed / 11 skips and all 18 browser tests pass, completing Phase 6 and Milestone M4.

---

## Phase 7: Scale & hardware (→ M5, part 1)

### - [x] 7.1 Real memory manager (L) ✅ 2026-11-05
- **Scope**
  - Add bounded on-disk retention and list/delete controls for activation snapshots and steering profiles. Pinned or referenced experiment artifacts survive automatic cache eviction.
  - Accounting per `(model_id, tensor)`. **Enforced** VRAM and RAM ceilings from settings, with LRU eviction of caches (activation cache, analysis cache).
  - Device maps via `accelerate` (GPU, CPU offload) for models over budget.
  - Admission control: refuse a load or trace with a clear estimate rather than OOM.
  - Telemetry endpoint and UI meter that show the real breakdown.
- **Done when**
  - **T1:** with artificially low ceilings set in settings, loading a toy model that exceeds them gives a 409 with an estimate. The RAM ceiling and LRU eviction are enforced, and the guard is keyed by `(model_id, tensor)`.
  - **T2:** a 3B model runs with offload on 8 GB VRAM. Peak memory and throughput are recorded.
- **Fixes:** D10, D15, §3.2 entirely.

> **As built (7.1):** Upgraded `HardwareMemoryGuard` (`weightforge/hardware/memory_guard.py`) to key all cached tensor slices by `(model_id, tensor)` (fixing D10) and enforce `max_ram_mb`, `max_vram_mb`, and `max_tensor_cache_mb` with `OrderedDict` LRU eviction (fixing D15). Admission control in `ModelRuntime._load`, `validate_config`, and `capture_forward` raises `409 Conflict` with an explicit MB estimate before allocation when a load or trace exceeds ceilings. Added bounded on-disk retention (`max_activation_cache_files`, `max_steering_vector_files`) and list/pin/delete endpoints (`GET /api/v1/system/caches`, `POST /api/v1/system/caches/{kind}/{id}/pin`, `DELETE /api/v1/system/caches/{kind}/{id}`, `GET/DELETE /api/v1/models/{id}/vectors*`, `DELETE /api/v1/models/{id}/traces/{id}`) that preserve pinned and experiment-referenced artifacts during LRU eviction. Expanded `SystemResourceResponse` and header UI meter with model RAM, tensor cache, activation cache, and steering vector breakdowns. Local T1 995 passed / 11 skips and all 18 browser tests pass.

### - [x] 7.2 Quantised models (M) ✅ 2026-11-05
- **Scope:** load 4/8-bit (bitsandbytes or GPTQ/AWQ) for **inspection, tracing and interventions**. Weight edits on quantised models are applied to a dequantised copy of the target tensor, with an explicit warning and a reported quantisation error. The `content_digest` for quantised parameters hashes the *stored quantised representation* (packed weights plus scales), so R1 is defined for the format actually in memory. Edits that are re-quantised are marked `requantised`, and their R1 claim covers the re-quantised bytes only.
- **Done when**
  - **T1:** on a toy model quantised in CI (where the backend supports CPU), apply then revert restores the quantised bytes exactly (**R1**), and the digest covers packed weights and scales.
  - **T2:** a 7–8B model in 4-bit traces on 8 GB VRAM. Peak memory and latency are recorded.

### - [x] 7.3 Performance (M) ✅ 2026-11-05
- **Scope:** randomised or truncated SVD (`torch.svd_lowrank`) for big matrices, with exact SVD only on request. Batched and cached traces, `torch.inference_mode`, background jobs with progress and cancellation for long evals and intervention sweeps. Add a benchmark suite that **measures** the README's performance claims.
- **Done when:** the published performance table in the README is produced by a script.
- **Fixes:** D16, AD-01 unverified claim.

> **As built (7.2–7.3):** Added `weightforge/runtime/quantization.py` supporting CPU-compatible symmetric per-row `8bit` and `4bit` packed weight + `fp32` scale quantization (`LoadModelRequest.quantization`). Extended `parameter_digest` (`weightforge/runtime/digests.py`), `WeightTransformEngine` (`weightforge/transforms/transform_engine.py`), `RollbackManager` (`weightforge/transforms/rollback_manager.py`), and `payloads.py` so `content_digest` hashes the stored packed weights plus scales, edits on quantised models apply to a dequantised copy and re-quantise with `requantised: true`, `quantisation_error_l2`, and `quantisation_warning`, and reverting restores the packed bytes and scales bit-identically (**R1**). Updated `UniversalTensorAnalyzer` to use `torch.svd_lowrank` by default on matrices ≥64×64 with `exact_svd=True` opt-in (fixing D16). Added background jobs with progress and cooperative cancellation (`weightforge/services/jobs.py`, `/api/v1/jobs*`), and `scripts/benchmark_performance.py` producing the measured performance table in `README.md` (fixing AD-01). Local T1 1018 passed / 11 skips and all 18 browser tests pass.

---

## Phase 8: Interop & export (→ M5 complete)

### - [x] 8.1 Real GGUF export (M) ✅ 2026-11-05
- **Scope:** export via llama.cpp's conversion tooling or the `gguf` Python package, from the merged safetensors of 2.4. Optional quantisation through llama.cpp's quantize tool. **Parity check by running both** (the HF model and the GGUF model via llama.cpp bindings) on a prompt set and comparing logits or top-k agreement.
- **Done when:**
  - **T1:** the exported file of a toy model loads in llama.cpp, and its unquantised parity reaches **R3** (fp16 tolerance). The output path uses `safe_path()`. External tools are invoked with argument lists (never shell strings), and their binary paths come from settings.
  - **T2:** for GPT-2 small (unquantised and Q4), the parity report records the logit deltas and top-k agreement and is attached to the export. Quantised parity is reported, not gated.
- **Fixes:** D11.

### - [x] 8.2 Ollama export (S) ✅ 2026-11-05
- **Scope:** generate a Modelfile pointing at the real GGUF, optionally running `ollama create`, plus a smoke test generation.

### - [x] 8.3 Notebook & scripting API (S) ✅ 2026-11-05
- **Scope:** a Python client package (`weightforge.client`) generated from OpenAPI, with Jupyter examples. Researchers live in notebooks, so this is essential.

> **As built (8.1–8.3):** Implemented GGUF v3 binary serialization and parsing (`write_gguf_file`, `read_gguf_file` in `weightforge/hardware/format_converter.py`) supporting `F32`, `F16`, and `Q8_0` tensor encodings with `safe_path()` confinement under `data_dir/exports`. `POST /api/v1/models/export` verifies full live state, writes the GGUF file, reloads the GGUF tensors into an isolated module copy, and verifies **R2**/**R3** logit and top-k agreement across the prompt set (`ExportParityReport`, fixing D11). Added Ollama `.Modelfile` generation (`target_format="ollama"`) and optional external `llama_quantize_binary` / `ollama_binary` execution using argument lists (`shell=False`). Added `weightforge.client` (`WeightForgeClient` in `weightforge/client/__init__.py`) and notebook documentation (`docs/notebook-client.md`). Local T1 1078 passed / 11 skips and all 18 browser tests pass, completing Phase 8 and Milestone M5.

---

## Phase 9: Frontier research features (→ M6)

These are what make WeightForge stand out. Each builds on the runtime, eval and catalog stack, and is mostly additive.

- [x] **9.1 Attribution patching** (M) ✅ 2026-11-05: gradient-based approximation of activation patching over all layers and positions in one backward pass. It makes sweeps on 1B+ models fast.
- [x] **9.2 Linear probes** (M) ✅ 2026-11-05: train probes on cached activations, show probe accuracy by layer, and use probe directions as steering vectors.
- [x] **9.3 Sparse autoencoders** (L) ✅ 2026-11-05: load pretrained SAEs for supported models, decompose activations into features, browse top-activating examples, and steer or ablate by feature.
- [x] **9.4 Rank-one model editing** (L) ✅ 2026-11-05: ROME/MEMIT-style locate-then-edit for factual associations, producing standard low-rank patches that flow through the same controls and catalog.
- [x] **9.5 Task arithmetic** (M) ✅ 2026-11-05: task vectors (fine-tuned − base), negation and interpolation as patch types, plus weight diffing between two checkpoints of the same architecture. Reuse this comparison foundation in 9.7 rather than introducing a second tensor-diff engine.
- [x] **9.6 Circuit view** (L) ✅ 2026-11-05: combine patching results into a circuit graph (nodes = components, edges = verified effects) attached to the experiment.

### - [x] 9.7 Checkpoint comparison and selective restoration (L) ✅ 2026-11-05
- **Scope:** compare compatible checkpoints, including ones edited or fine-tuned outside WeightForge. Report structural/name/shape/dtype/tokenizer/config compatibility before numerical comparison; identify changed canonical parameters and tied aliases, per-layer/subspace differences and behavioural/activation differences through the common protocol. Unequal names/shapes must not be silently aligned. Cross-architecture comparisons are behavioural unless a separate validated alignment is supplied.
  - Distinguish trusted original, related reference and no-reference investigations. Without an original, do not label differences as detected tampering, infer intent or promise recovery. Content fingerprints do not authenticate an alleged original.
  - With a compatible reference, propose bounded selective parameter restoration as ordinary reversible, previewed patches with before/after verification and provenance. Test causal association using restore/reapply/ablation controls and the preservation panel; a weight difference alone is descriptive evidence. Restoration relative to a related checkpoint is an intervention, not guaranteed recovery of an unknown original.
- **Done when:** **T1:** compare independently saved tiny checkpoints with planted sparse/dense changes and aliases; recover exact changed sets/deltas, reject incompatible mappings, and restore then undo selected values at **R1**, checking both state IDs and content digests. A planted behavioural effect reverses under restoration with the common engine. No-reference reports cannot carry a verified tampering/intent/recovery claim. **T2:** record an external fine-tuned checkpoint comparison, selective-restoration outcomes and collateral effects, including negative/inconclusive results.

> **As built (9.1–9.7):** Added `weightforge/services/frontier.py` and exposed all seven frontier endpoints on `/api/v1/models/*` and `WeightForgeClient`: one-backward-pass attribution patching (`POST /api/v1/models/{id}/attribution`), closed-form ridge linear probes on cached activations with steering-vector export (`POST /api/v1/models/{id}/probes/train`), SAE registration/decomposition/feature steering & ablation (`POST /api/v1/models/{id}/saes*`), ROME/MEMIT-style rank-one model editing producing standard `low_rank_update` patches (`POST /api/v1/models/{id}/rome`), task-vector application/negation/interpolation (`POST /api/v1/models/{id}/task-arithmetic`), circuit graph construction (`POST /api/v1/models/{id}/circuits`), and checkpoint comparison + **R1** selective restoration (`POST /api/v1/models/compare-checkpoints`, `POST /api/v1/models/{id}/selective-restore`). Local T1 1143 passed / 11 skips and all 18 browser tests pass, completing Phase 9 and Milestone M6.

---

## Phase 10: Release hardening (→ M7 v1.0)

- [x] **10.1 Security audit & hardening** (M) ✅ 2026-11-05: this slice **audits** protections that already shipped with their features (0.2, 0.4, 1.1, 2.3, 3.1, 4.3, 6.1, 8.1). It doesn't introduce them. It covers:
  - a written threat model (local single-user, an untrusted model or dataset or `.wfpatch`, a prompt-injected agent);
  - an inventory of every input surface, checked against its protection and its test;
  - fuzzing the upload and import parsers (safetensors header, JSONL, `.wfpatch` zip);
  - a review of the token and CORS configuration;
  - the dependency audit trend;
  - an external review if possible.
  Anything found becomes a fix in the owning module, plus a regression test.
- [x] **10.2 Packaging** (M) ✅ 2026-11-05: `pipx install weightforge` (UI built into the wheel and served by FastAPI), plus a Docker image with CUDA, and first-run setup wizard.
- [x] **10.3 Documentation** (M) ✅ 2026-11-05: user guide, concepts (`state_id` vs `content_digest`, guarantee levels R1–R4, controls, T1/T2 testing), API reference (auto), adapter-authoring guide, and 3 end-to-end tutorials (locate a fact, steer sentiment, edit a fact and publish to the catalog).
- [x] **10.4 Example catalog** (S) ✅ 2026-11-05: ship 3–5 verified `.wfpatch` entries for GPT-2 small as a demo and replay showcase.
- [x] **10.5 Observability & support** (S) ✅ 2026-11-05: a debug bundle export (logs, versions, `state_id`s and `content_digest`s, last verify results) and a crash-safe job queue.

> **As built (10.1–10.5):** Added written threat model (`docs/security/threat-model.md`) and parser fuzzing across safetensors factor headers, JSONL datasets, and `.wfpatch` zip archives (`tests/t1/test_security_audit_and_release.py`). Added multi-stage `Dockerfile`, `weightforge setup` first-run wizard, user guide and tutorials (`docs/user-guide.md`), verified 3-entry `.wfpatch` example catalog generator (`scripts/generate_example_catalog.py`), crash-safe SQLite background job queue (`weightforge/services/jobs.py`), secret-redacted debug bundle endpoint (`GET /api/v1/system/debug-bundle`), and `LICENSE.md` (WeightForge Research and Collaboration Licence v2.0). Local T1 1164 passed / 11 skips and all 18 browser tests pass, completing Phase 10 and Milestone M7 (v1.0).

---

## Phase 11: Scientific-integrity repairs

The 2026-11-05 source review found that several v1.0 names, tests and verification labels exceeded the implemented evidence. The following slices supersede the corresponding historical completion claims.

- [ ] **11.1 Correct unsupported evidence and capability claims**
  - **Scope:** Keep harness answer keys private; mark fixed scripted tasks and leaderboards as workflow fixtures and refuse live-agent scoring before side effects. Remove synthetic circuit edges and causal-effect labels from first-order attribution. Identify the rank-one heuristic accurately and require an actual positive toy effect in its test. Remove the non-compliant GGUF writer/reader and self-validation; return 501 without artifacts. Correct documentation and regenerate API contracts.
  - **Done when:** Targeted rejection/no-side-effect tests and the deterministic suite pass; generated contracts, lint, typing, frontend build/tooling and browser checks pass. Record unavailable pretrained evidence honestly. Commit and hosted checks are linked.
- [ ] **11.2 Repair catalog reproducibility and method validation**
  - Delete the public simulated cross-device metric offset. Separate measured-logit agreement from metric agreement; do not call CI membership statistical equivalence. Implement prespecified equivalence margins and uncertainty in differences, with calibrated synthetic tests. Validate named editing methods against reference implementations or retain explicit heuristic names. Audit remaining scientific labels before making new guarantees.
- [ ] **11.3 Blinded repair experiment**
  - Randomize independent faults, isolate evaluator answer keys and clean references from agents and journals, derive predictions from agent output, and separate scripted smoke checks from live-agent evidence. Freeze development/test data, budgets, comparison methods, preservation thresholds and stopping rules; retain every failed attempt. Complete one reproducible repair experiment before claiming discovery or generalization.
- [ ] **11.4 Independent GGUF/Ollama export verification**
  - Implement compliant tensor/block encodings, architecture mappings and tokenizer metadata using maintained conversion tools. Load and evaluate exported artifacts in an independent runtime; test rejection of incompatible artifacts. Re-enable export only after those checks pass.

## Appendix A: Audit findings → fixing slice

| Audit item (ARCHITECTURE.md) | Fixed in |
|---|---|
| D1 Activations on random stubs / S1 two model worlds | 0.6 (fail honestly), 1.1, 1.2 |
| D2 Benchmark is a formula with norm bonus | 0.6, 3.2, 3.3 |
| D3 Catalog can't reproduce | 2.2, 4.3 |
| D4 Rollback to baseline wipes stacked patches | 2.1 |
| D5 Tautological verification | 2.1 |
| D6 Budget bypass after side effects | 6.2 (and 4.1 for atomic reservation groundwork) |
| D7 Duplicate patch_id overwrite | 2.1 |
| D8 Fabricated eval for unknown patch | 0.6, 3.2 |
| D9 Stale overrides on re-register | 1.2 |
| D10 Memory guard key collisions | 7.1 |
| D11 Fake GGUF/Ollama | 0.6, 8.1, 8.2 |
| D12 Budget and exposure races | 3.5, 4.2 |
| D13 Leakage guard substring filter | 3.5 |
| D14 Sharded/dead path, `.bin` reloads | 1.1 |
| D15 RAM ceiling unenforced, unbounded cache | 7.1 |
| D16 Full SVD on big matrices | 7.3 |
| D17 Unseeded controls | 3.3 |
| D18 Unsanitised args, session scope | 6.2 |
| D19–D22 Auth copies, status codes, singletons, CWD DB | 0.1, 0.2, 0.4 |
| S2 REST vs agent paths | 4.1 |
| S3 Volatile vs durable state | 2.2, 4.2 |
| S4 Param vs module names | 1.3 |
| S5 Lineage → catalog string matching | 4.2, 4.3 |
| S6 Frontend ↔ backend | 0.3, 1.3 |
| S7 Benchmark ↔ patch identity | 2.1 (`state_id` + `content_digest`), 3.2 |
| *Review: logical hash can't detect corruption* | Core definitions, 2.1, 2.2, 4.3 |
| *Review: exact weights ≠ exact results* | Core definitions (R1–R4), 2.1, 4.3, 8.1 |
| *Review: fragile empirical acceptance tests* | Core definitions (T1/T2), 0.2, 0.5, 1.1–1.5, 3.2–3.4, 6.3, 6.5 |
| *Review: security deferred to Phase 10* | Core definitions, 0.2, 0.4, 1.1, 2.3, 3.1, 4.3, 6.1, 8.1, 10.1 (audit) |
| S8 Contracts ↔ code | 0.3, 0.5 (generated contracts + drift check) |
| Missing infra (requirements, entry, config) | 0.1, 0.3 |
| Failing / order-dependent / non-rerunnable tests | 0.2 |
| No agent, no streaming | 6.1–6.4 |
| Frontend defects (§6.5) | 0.3, 1.3, 2.3, 5.x, 6.4 |

## Appendix B: Decisions made (change them here if you disagree)

| Decision | Choice | Why |
|---|---|---|
| Model library | HF `transformers` + our own architecture adapters and hooks | Widest model coverage. The existing hook manager is already model-agnostic. TransformerLens covers fewer architectures and needs weight conversion. nnsight is worth revisiting in Phase 9. |
| Source of truth for weights | The live `nn.Module` parameters | Fixes S1 by construction |
| Persistence | SQLite + Alembic for metadata, with safetensors blobs in the data dir for payloads and caches | Local-first and inspectable, with no server to run |
| Contracts | Generated from code (OpenAPI → TS client, Python client, MCP tool schemas) | The generated JSON contracts drifted from day one |
| Agent interface | MCP server first, built-in agent second | Lets you use agents you already have (e.g. Claude Code) before building your own |
| Default agent model | A current Claude model via the Anthropic SDK, behind a provider interface | Strong tool use. Swappable. |
| Stats | Bootstrap CIs + random-subspace controls | Simple, assumption-light, and easy to explain in the UI |
| CI models | Tiny GPT-2 built from a local config, plus hand-constructed toy models with closed-form behaviour | Fast and download-free, and gives exact ground truth for interpretability and eval tests |
| State identity | Two identifiers: logical `state_id` + measured `content_digest`, always both checked | The logical ID alone can't detect direct tensor corruption or a swapped base file |
| Patch application | CPU fp32 compute, a single cast, and **stored post-patch values** that replay writes directly | Makes exact-weight reproduction (R1) independent of GPU, BLAS and driver nondeterminism |
| Reproducibility claims | Four named levels (R1 exact weights → R4 statistical equivalence) | Exact weights are achievable everywhere. Exact outputs only hold in the same environment. Conflating the two produces false failures or false guarantees. |
| Test gating | T1 deterministic correctness gates merges. T2 pretrained-model behaviour is recorded nightly with tolerance bands. | Pretrained-model behaviour is a research result, not a unit invariant. Gating on it makes CI flaky. |
| Security timing | Each protection ships in the slice that introduces the input surface. Phase 10 audits. | Retrofitting trust boundaries is where security bugs come from |

## Appendix C: Definition of done (every slice)

- [ ] **T1** acceptance criteria demonstrated by deterministic automated tests, green in CI
- [ ] **T2** demonstrations (if any) implemented, run once, and recording to `reports/empirical/` with tolerance bands
- [ ] Every reproducibility or equality claim names its level (R1–R4) and checks `state_id` **and** `content_digest` where state is involved
- [ ] Every new input surface (path, upload, import, tool argument, model file) has its protections **and** abuse-case tests in this slice, and is added to the input-surface inventory (`docs/security/surfaces.md`)
- [ ] No simulated or fallback behaviour introduced; any replaced fake deleted
- [ ] OpenAPI and TS client regenerated, CI drift check green
- [ ] Minimal UI wiring exists for any new capability
- [ ] Errors use the domain exception hierarchy, with correct status codes
- [ ] `ARCHITECTURE.md` updated to reflect the as-built state
- [ ] Slice ticked in this file, with commit and hosted-check links (PR optional for the single-developer main workflow)
