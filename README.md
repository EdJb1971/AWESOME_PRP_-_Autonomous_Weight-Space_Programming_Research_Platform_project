# WeightForge

A local-first workbench under development for inspecting and editing neural-network weights, with a planned supervised research loop.

**Status: Controlled model evaluation implemented (Slice 3.3).** The API and workbench run, contracts are generated, and correctness checks run on Windows and Linux. This is not yet an end-to-end weight-space research platform. [ROADMAP.md](ROADMAP.md) tracks implementation; [ARCHITECTURE.md](ARCHITECTURE.md) records the original audit and subsequent changes. Contributors should read [AGENTS.md](AGENTS.md).

## What works today

| Capability | Current behavior |
|---|---|
| Checkpoint inspection | The API enumerates safetensors shapes/dtypes and computes actual parameter counts, norms, sparsity, outliers and singular values. Reads are restricted to configured model roots. Sharded safetensors are supported; pickle inspection requires an explicit weights-only opt-in. |
| Real model runtime | Loads real GPT-2, Llama and Qwen2 modules with their local tokenizer, validates canonical hook mappings, and reports base/state/content identity. Optional explicit Hub downloads go into the data directory. See [runtime details](docs/runtime.md). |
| Tensor edits | N-D sparse, row/column, scalar and low-rank edits modify the actual live parameters. CPU fp32/cast-once computation reports realised deltas and rounding; four budgets gate publication. Dry-run previews effects without writing a patch/journal. Bounded safetensors factor uploads are wired into the workbench. [Edit details](docs/edit-operations.md). Header-only IDs remain live-only parameter containers. |
| Patch stacks and recovery | Individual revert preserves other active edits; disjoint middle edits can be removed. Stored fp32/fp16/bf16 values replay exactly (R1), with fast/full verification and explicit whole-model baseline recovery. Inference-model journals save automatically and restore explicitly after restart. See [persistence details](docs/patch-persistence.md). See [patch-stack details](docs/patch-stacks.md). |
| Checkpoint saving | Verified merged safetensors with config/tokenizer and provenance, or touched-parameter postimages only. Staged publication, explicit overwrite with retained backup, and safe data-dir paths. Merged reload preserves the edited content digest. [Details](docs/checkpoint-saving.md). |
| Dataset registry | Bounded strict JSONL import, canonical SHA-256 identity/deduplication, dev/val/test splits, private related-example metadata, four original starter sets and prompt-only previews. Descriptive evaluation is available below. [Format and limits](docs/datasets.md). |
| Model-state evaluation | Real greedy exact-match/choice accuracy, target likelihood, single-token logit difference and LM perplexity; versioned protocols, generated-history conversations, grouped evidence, measured work and verified cache reuse. Test execution stays locked; no catalog eligibility yet. [Scoring and limits](docs/evaluation.md). |
| Controlled comparisons | Real original/candidate/random/shuffle/no-op studies on an isolated worker, realised norm/subspace checks, grouped confidence intervals and paired tests, selection-aware decisions and trial provenance. One active candidate patch; support is exploratory, not catalog verification. [Methods and limits](docs/controlled-evaluation.md). |
| Real activation tracing | Canonical pre/post hooks, batched token-level norms, final-normalized logit lens and optional hash-verified safetensors snapshots. Same live module as edits. See [trace details](docs/real-tracing.md). |
| Real activation interventions | Zero/reference mean/resample ablation, aligned donor patching, provided/stored/difference-of-means steering, separate scaling, actual target metrics/full-vocab KL and measured sweep grids. [Details](docs/real-interventions.md). |
| Activation demo | Explicit `model_id="toy"` runs a seeded residual MLP with no attention or training. Hashes of whitespace tokens provide toy inputs. Results are actual measurements of this toy network, labeled `execution_kind=toy_demo`; they are not pretrained-model research results. |
| Manual tool dispatch | A human can create a session and submit JSON tool calls. SQLite stores session counters and a flat chronological log. No LLM, autonomous loop, streaming or branching DAG exists yet. |
| Legacy catalog | Existing records can be searched/read, labeled `verification_status=legacy_unverified`. Historical scores and metadata do not establish a real evaluation or replayable patch. New registration returns 501. |
| Workbench | Token connection, live resource telemetry, a model-unloaded state, an opt-in toy lab, manual tool dispatch and legacy catalog browsing. Real-model load/list/unload controls show identity; parameter selection/inspection and live edits are wired; a separate module tree resolves ownership, traces per-token activations and explores the logit lens. |
| Verification tools | Offline T1 correctness tests, separate T2 latency and pretrained GPT-2 reference, logit-lens and causal demonstrations, generated OpenAPI/TypeScript drift checks, browser tests, lint, core typing and dependency audits. See [docs/ci.md](docs/ci.md). |

## What is unavailable

- **Scientific benchmark controls:** legacy suite/agent benchmark gates remain **501**; controlled comparisons are available through `/api/v1/evaluations/comparisons/run`, while automatic off-target/catalog gates remain pending. Descriptive evaluation runs separately through `/api/v1/evaluations/run`. The synthetic score formula, candidate bonus and random-model fallback have been deleted.
- **GGUF/Ollama export:** the API returns **501** until real conversion and runtime parity checks ship in Phase 8. No placeholder files or success certificates are written.
- **Locked-test evaluation and autonomous research:** development/validation measurements are usable, while automatic off-target gates, final-test exposure/confirmation and the supervised agent loop remain 3.4–3.5 and Phase 6. The old toy lab stays explicitly separate; header-only inspection IDs do not authorize inference.
- **Catalog registration:** returns **501** until real evaluations and reproducible artifacts exist in Phases 3–4. Old synthetic benchmark records cannot authorize new registrations.
- **Autonomous research:** planned in Phase 6, after the runtime, editing and evaluation foundations.

The remaining correctness limits matter: automatic off-target preservation and final-test exposure remain 3.4–3.5; header-only inspection containers remain live-only; runtime loading has conservative RAM/VRAM admission, but the memory guard does not enforce a general inference-memory ceiling; and dispatcher budget exhaustion can occur after a mutation. Token counters are character-based estimates, not measured LLM usage. These are tracked in the roadmap. The current R1 stored-value replay guarantee does not establish successful model repair, cross-device bit-identical inference or secure autonomous execution.

## Install

The verified setup uses Python 3.14 and Node.js 24. The package declares Python 3.11+ and the frontend declares Node.js 22.12+, but the checked-in Python lock is validated on 3.14. On this Windows machine, the `python` on PATH is older; use the launcher and project virtualenv.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]" -c requirements.lock
npm ci --prefix frontend
```

On macOS/Linux, create `.venv` with a supported Python and use `.venv/bin/python`. CI explicitly installs a CPU Torch wheel before the constrained install; a CUDA build is optional and is not required for correctness tests. The checked-in dependency patch is applied during `npm ci`; do not skip its postinstall.

## Configure and run

Settings come from `WEIGHTFORGE_*` environment variables or `.env`; see [.env.example](.env.example).

- Backend files live under `WEIGHTFORGE_DATA_DIR` (default `~/.weightforge`).
- Checkpoints are read from `<data dir>/models` and `WEIGHTFORGE_ALLOWED_MODEL_DIRS` (a JSON list). Relative paths resolve inside `models/`.
- A bearer token is generated on first run at `<data dir>/auth-token` and printed in the startup terminal. An optional `WEIGHTFORGE_AUTH_TOKEN` override must contain at least 32 ASCII characters without whitespace.

```powershell
.venv\Scripts\weightforge dev       # API :8000 and workbench http://127.0.0.1:5280
.venv\Scripts\weightforge serve     # API only at 127.0.0.1:8000
```

Enter the terminal token in the workbench connection form. It is verified and stored for the browser tab's session; Disconnect clears credentials and cached queries. Port 5280 avoids another local project on 5173. Change it with `WEIGHTFORGE_UI_PORT`.

The CLI binds to loopback by default; other bind addresses require `--allow-remote`. Request bodies have a default 2 MiB cap, with smaller per-path limits configurable in settings. Domain failures carry `{detail, code, request_id}` and `X-Request-ID`. See [the input-surface inventory](docs/security/surfaces.md) for implemented protections and remaining work.

## Use the current API

Interactive reference: `http://127.0.0.1:8000/docs` (Authorize with the startup token). All `/api/v1` routes require bearer authentication; `/health` is public.

| Endpoint | Current purpose |
|---|---|
| `GET /api/v1/system/resources` | Actual process RAM and Torch device/VRAM telemetry |
| `POST /api/v1/models/load`, `GET /api/v1/models`, `GET` / `DELETE /api/v1/models/{model_id}` | Load/list/identify/unload real inference modules and tokenizers |
| `POST /api/v1/models/{model_id}/interventions`, `interventions/sweep`, `vectors` | Real causal activation experiments, measured grids and saved direction profiles |
| `POST /api/v1/models/{model_id}/traces`, `GET /api/v1/models/{model_id}/traces/{trace_id}` | Batched per-token tracing, logit lens and verified snapshot summaries |
| `GET /api/v1/models/{model_id}/structure`, `POST /api/v1/models/{model_id}/trace` | Separate module/parameter ownership and real canonical aggregate traces |
| `POST /api/v1/models/inspect` | Register/enumerate a checkpoint and return its model ID and parameter table |
| `POST /api/v1/models/inspect/tensor` | Inspect a registered parameter's actual tensor statistics |
| `POST /api/v1/models/{model_id}/save` | Save a verified merged checkpoint or delta-only postimages under the data directory |
| `POST /api/v1/transforms/apply` | Preview or commit a post-cast-budgeted edit; request categories are server-derived |
| `POST /api/v1/transforms/factors?model_id=...&target_layer=...` | Stream raw safetensors U/V under a size cap; return a validated factor handle |
| `POST /api/v1/transforms/rollback` | Revert only the requested patch, preserving other disjoint edits |
| `GET /api/v1/models/{model_id}/patches`, `POST .../patches/{patch_id}/revert`, `POST .../patches/replay` | List/revert/replay the active stored-value journal |
| `POST /api/v1/models/{model_id}/verify`, `POST .../reset` | Fast/full state verification and explicit baseline reset/recovery |
| `GET /api/v1/models/patch-journals/saved`, `POST /api/v1/models/{model_id}/patches/restore` | List durable journals and restore verified saved values onto a matching loaded base |
| `POST /api/v1/activations/trace` | Explicit toy module-output measurements only |
| `POST /api/v1/activations/intervene` | Toy ablation, equal-length donor replacement or scalar multiplication (`steer` is the legacy name; this is not directional steering) |
| `POST /api/v1/agent/session` / `agent/tool_call` | Manual budgeted tool dispatch |
| `GET /api/v1/experiments/{session_id}/lineage` | Flat session log; older logs may contain retired synthetic results |
| `GET /api/v1/catalog/entries` / `entries/{id}` | Unverified historical metadata; `total` is the returned page count |
| `POST /api/v1/benchmarks/run`, `models/export`, `catalog/register` | Unavailable; return 501 |

For checkpoint inspection, POST `{"checkpoint_path":"your-model.safetensors"}`, then use the returned `model_id` and a returned parameter name for tensor inspection and edits. There is no automatic bridge from these tensors to the toy lab.

For a toy trace, POST `{"model_id":"toy","prompt":"hello world","target_layers":["layers.0"]}`. The toy uses seed 0, vocabulary size 1000, four residual MLP blocks and hash/whitespace encoding. Prompts are bounded to 4096 characters and 256 tokens, traces to 16 requested modules; unknown modules return 404. Donor/base token counts must match. The reserved `toy` ID cannot be used for checkpoint/tensor registration.

## Tests and contracts

```powershell
.venv\Scripts\python -m pytest                       # T1: offline deterministic correctness
.venv\Scripts\python -m pytest -m empirical          # T2: offline pretrained experiments and latency; recorded outcomes
.venv\Scripts\python -m scripts.empirical_summary    # table against declared bands
.venv\Scripts\python -m ruff check weightforge tests scripts
.venv\Scripts\python -m ruff format --check weightforge tests scripts
.venv\Scripts\python -m mypy                         # strict core checks
.venv\Scripts\python -m scripts.check_contracts
npm --prefix frontend run build
npm --prefix frontend run test:tooling
npm --prefix frontend exec -- playwright install chromium  # once for browser tests
npm --prefix frontend run test:e2e
```

After any API change, regenerate and review both contracts:

```powershell
.venv\Scripts\weightforge openapi
npm --prefix frontend run gen:api
```

T1 gates correctness. T2 records empirical observations, environment and seeds; missing bands are unassessed, and declared band violations are reported separately. The current latency demonstration does not evaluate pretrained-model capability. CI, audit commands and hosted evidence are documented in [docs/ci.md](docs/ci.md).

## Measured performance benchmarks (Slice 7.3)

Produced deterministically by `.venv\Scripts\python -m scripts.benchmark_performance`:

| Operation | Scope / Input | Measured latency (ms) | Notes |
|---|---|---:|---|
| Header-only safetensors enumeration | 16 layers (1,048,576 params) | 191.12 | Zero-copy metadata parse without full payload read |
| Tensor spectral analysis (`truncated_lowrank`) | 256x256 fp32 matrix (top-8 SVD) | 5.99 | `torch.svd_lowrank` default on matrices >=64x64 |
| Tensor spectral analysis (`exact`) | 256x256 fp32 matrix (full `svdvals`) | 5.41 | Explicit `exact_svd=True` opt-in |
| Local GPT-2 load & digest verification | 2-layer analytic GPT-2 (CPU) | 64.41 | Full parameter Merkle digest + writable clone |
| Batched token trace + logit lens | 2 prompts x 2 hooks + 2-layer lens | 149.08 | `torch.inference_mode()` with before/after state verification |

## Research direction and documentation

The project is motivated by [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/). The planned sequence is one live model runtime, trustworthy persistent edits, real dataset evaluation, reproducible catalog artifacts, then supervised agents. Successes and negative results must both be recorded. The roadmap distinguishes exact weights (R1), exact outputs in the same environment (R2), numerical equivalence (R3) and statistical evaluation equivalence (R4); these are design requirements, not current platform-wide guarantees.

The original generated `ARCHITECTURE.json`, `CONTRACTS.json` and `BUILD_REPORT.json` are archived in [docs/generated/](docs/generated/). They are historical output and contradict the current system. Use [ROADMAP.md](ROADMAP.md), [ARCHITECTURE.md](ARCHITECTURE.md), [docs/user-guide.md](docs/user-guide.md), and the generated OpenAPI (`frontend/openapi.json`) as the authoritative references.

## Licence

WeightForge is distributed under the **WeightForge Research and Collaboration Licence (Version 2.0)** — see [LICENSE.md](LICENSE.md). Copyright © 2026–present Edward Jonathan Bentley. All rights reserved.
