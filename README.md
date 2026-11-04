# WeightForge


> [!WARNING]
> **Project status: rebuilding, in Phase 0 of [ROADMAP.md](ROADMAP.md).** This README was generated with the code and
> describes the *target* design. Several features below are **simulated** in the current code: activation tracing runs
> on a random stub model, benchmark scores are a formula, the GGUF/Ollama exports aren't loadable, and there is no LLM
> agent yet. See [ARCHITECTURE.md](ARCHITECTURE.md) for what actually works. The setup, running and testing sections
> below **are accurate**. New contributors and agents: start with [AGENTS.md](AGENTS.md).

> **Rigorous, Local-First Weight-Space Programming (WSP) Platform for Autonomous Reasoning Agents**

WeightForge is an experimentally rigorous, extensible, local-first platform designed to enable autonomous reasoning agents and AI safety researchers to inspect, diagnose, transform, and synthesize neural network parameters directly—without reliance on gradient descent or traditional backpropagation fine-tuning.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Core Architectural Invariants](#core-architectural-invariants)
- [Key Features & Subsystems](#key-features--subsystems)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [API Contracts & Endpoints](#api-contracts--endpoints)
- [Getting Started & Installation](#getting-started--installation)
- [Running the Platform](#running-the-platform)
- [Testing & Quality Assurance](#testing--quality-assurance)
- [Workflow & User Journeys](#workflow--user-journeys)
- [Security & Governance](#security--governance)

---

## Project Overview

Traditional model adaptation techniques (e.g., gradient-based fine-tuning, standard LoRA training) treat neural representations as black boxes optimized solely through loss gradients on vast token corpora. **WeightForge** establishes a mechanistic, weight-space programming paradigm where parameter interventions are formulated as structured scientific hypotheses, evaluated causally through forward-pass activation tracing, applied reversibly with bitwise verification, and cataloged through tamper-evident lineage tracking.

### Primary Stakeholders
- **AI Safety & Interpretability Researchers**: Mechanistically inspect representations and validate causal circuits.
- **Machine Learning Research Engineers**: Implement precise model repairs and sparse low-rank interventions.
- **Autonomous Systems & Robotics Scientists**: Deploy deterministic, budget-bounded behavioral corrections.
- **Scientific Advisory & Research Directors**: Review tamper-evident experiment DAGs and anti-contamination benchmarks.

---

## Core Architectural Invariants

1. **Zero-Copy Parameter Discovery (AD-01)**: Discover and enumerate models up to 10B parameters within 2 seconds using memory-mapped (`safetensors` mmap) access and PyTorch meta-device abstractions without loading full tensor weights into GPU memory.
2. **Bitwise Baseline Immutability (AD-02)**: SHA-256 digests over layer buffers are calculated prior to modifications. Every rollback cycle strictly guarantees bitwise equality with the original baseline state.
3. **Anti-Contamination Benchmark Isolation (AD-03)**: Held-out validation and test sets strip ground-truth labels and evaluation answers from agent tool payloads while maintaining immutable exposure counters.
4. **Constrained Hardware Memory Guard (AD-04)**: Enforces an 8 GB VRAM and 16 GB system RAM ceiling (e.g., NVIDIA RTX 5050), dynamically evicting inactive layer buffers and falling back gracefully to CPU offloading.
5. **Bounded Agent Tool Protocol (AD-05)**: Reasoners interact with structured JSON schemas enforced by strict Pydantic v2 validation and bounded token serialization budgets to prevent context exhaustion.

---

## Key Features & Subsystems

### 1. Universal Model Inspection Engine (`COMP-INSPECT-MODEL`)
- **Zero-Copy Architecture Enumeration**: Discovers layers, shapes, dtypes, and tensor allocations via memory-mapped checkpoints (`.safetensors`, `.pt`, `.bin`).
- **Spectral & Distribution Decomposition**: Computes L1/L2 Frobenius norms, sparsity ratios, outlier distributions (>3σ), and Singular Value Decomposition (SVD) summaries.
- **Token-Bounded LLM Serialization**: Compresses spectral properties into compact ASCII tokens engineered specifically for LLM context budgets.

### 2. Activation Hook & Causal Intervention Subsystem (`COMP-HOOK-ACTIVATION`)
- **Non-Invasive Forward Tracing**: Injects lifecycle-managed hooks into residual stream and attention layers without corrupting execution states.
- **Causal Activation Interventions**: Implements directional steering, zero-ablation, and donor activation patching across clean and corrupted evaluation prompts.
- **Variance & Shift Metrics**: Computes Kullback-Leibler (KL) divergence and normalized causal shift scores.

### 3. Declarative Weight Transformation Engine (`COMP-WEIGHT-TRANSFORM`)
- **Reversible In-Memory Transformations**:
  - *Direct WSP*: Sparse coordinate edits targeting individual parameter indices.
  - *Hybrid WSP*: Low-rank outer-product updates ($U \times V$).
  - *Conventional*: Declarative scalar scaling ($\\alpha$).
- **Cryptographic Checkpoints**: Produces pre- and post-patch SHA-256 hashes and verifies exact bitwise identity on rollback.
- **Parameter Delta Guardrails**: Rejects modifications exceeding configured Frobenius L2 norm boundaries.

### 4. Autonomous Agent Protocol & Research Orchestrator (`COMP-RESEARCH-ORCHESTRATOR`)
- **Structured Tool Interface**: Supports tools (`inspect_model`, `inspect_tensor`, `trace_activations`, `causal_intervene`, `apply_patch`, `rollback_patch`, `run_benchmark`).
- **Budget Management**: Enforces session-specific caps on tool calls and total consumed tokens.
- **Asynchronous SQLite Provenance**: Persists experiment lineage trees, tool arguments, metrics, and researcher hypotheses into SQLite via SQLAlchemy 2.0 Async.

### 5. Scientific Benchmark & Control Harness (`COMP-BENCHMARK-HARNESS`)
- **Mandatory Comparative Controls**: Evaluates candidate patches against: (1) unmodified baseline, (2) random Gaussian perturbation, (3) magnitude-matched noise, and (4) identity no-op.
- **Contamination Resistance**: Strips sensitive diagnostic keys (`labels`, `ground_truth`, `solution`) from response dictionaries.

### 6. Hardware Resource Manager & Format Adapter (`COMP-CORE-HARDWARE`)
- **Hardware Memory Guard**: Monitors allocated/reserved VRAM and host RAM, automatically executing tensor evictions under memory pressure.
- **Model Exporter**: Converts verified Safetensors checkpoints to GGUF or Ollama runtimes while validating numerical parity against declared tolerances.

### 7. Transformation Catalog & Research Workbench UI (`COMP-CATALOG-SERVICE` & `COMP-UI-WORKBENCH`)
- **Searchable Catalog**: Stores verified patches that have passed all regression gates, cataloging hypotheses, mathematical definitions, and reproduction conditions.
- **Interactive Workbench**: React 19 UI featuring an interactive architecture tree, real-time SVD spectra, live activation intervention sliders, agent streaming transcripts, and evaluation matrices.

---

## System Architecture

```
+-----------------------------------------------------------------------------------+
|                         WeightForge Research Workbench UI                        |
|                   (React 19 + TypeScript 5.8 + Tailwind CSS 4.0)                  |
+-----------------------------------------+-----------------------------------------+
                                          | JSON over HTTP (Bearer Auth)
                                          v
+-----------------------------------------------------------------------------------+
|                              FastAPI Service Gateway                              |
|                       (Uvicorn + Python 3.12 + PyTorch 2.6)                       |
+--------+------------------+------------------+------------------+-----------------+
         |                  |                  |                  |                 
         v                  v                  v                  v                 
+-----------------+  +-----------------+  +-----------------+  +-------------------+
| Model Inspector |  | Activation Hook |  | Weight Engine   |  | Agent Orchestrator|
|  & SVD Analyzer |  | & Causal Patcher|  | & Rollback Mgr  |  |  & Budget Guard   |
+--------+--------+  +--------+--------+  +--------+--------+  +---------+---------+
         |                    |                    |                     |
         +--------------------+----------+---------+---------------------+  
                                         |                                  
                                         v                                  
                      +--------------------------------------+              
                      |   Hardware Memory Guard & Adapters   |              
                      |  (8GB VRAM / 16GB RAM Offloader)     |              
                      +------------------+-------------------+              
                                         |                                  
                                         v                                  
                      +--------------------------------------+              
                      |  aiosqlite / SQLAlchemy 2.0 Engine   |              
                      | (Lineage DAG, Budgets, Catalog, DB)  |              
                      +--------------------------------------+              
```

---

## Technology Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, PyTorch 2.6, Safetensors, Pydantic v2, SQLAlchemy 2.0 (Async), aiosqlite, psutil
- **Frontend**: React 19, TypeScript 5.8, Vite 6, Tailwind CSS 4.0, Lucide Icons
- **Storage**: SQLite 3 with Async I/O, memory-mapped checkpoints

---

## API Contracts & Endpoints

All endpoints reside under `/api/v1` and require Bearer token authentication (`Authorization: Bearer <token>`). The engine generates a token on first run, stores it at `<data dir>/auth-token`, and prints it at startup. The live API reference is `/docs` on the running server (or `frontend/openapi.json`); use its Authorize button to enter the token.

| Domain | Method | Endpoint | Description |
|---|---|---|---|
| **Hardware** | `GET` | `/api/v1/system/resources` | Query VRAM/RAM allocations and device telemetry. |
| **Hardware** | `POST` | `/api/v1/models/export` | Export verified checkpoint to GGUF/Ollama. |
| **Inspection** | `POST` | `/api/v1/models/inspect` | Discover architecture layout via zero-copy mmap. |
| **Inspection** | `POST` | `/api/v1/models/inspect/tensor` | Extract SVD singular values, norms, and outliers. |
| **Activations**| `POST` | `/api/v1/activations/trace` | Record residual stream activation distributions. |
| **Activations**| `POST` | `/api/v1/activations/intervene` | Apply patch, ablate, or steer causal interventions. |
| **Transforms** | `POST` | `/api/v1/transforms/apply` | Apply in-memory reversible weight patch. |
| **Transforms** | `POST` | `/api/v1/transforms/rollback` | Rollback to baseline with bitwise SHA-256 proof. |
| **Benchmarks** | `POST` | `/api/v1/benchmarks/run` | Run benchmark gate against 3 mandatory controls. |
| **Agent** | `POST` | `/api/v1/agent/session` | Initialize budgeted research session. |
| **Agent** | `POST` | `/api/v1/agent/tool_call` | Execute budgeted agent action with lineage logging. |
| **Agent** | `GET` | `/api/v1/experiments/{session_id}/lineage` | Retrieve SQLite experiment lineage DAG. |
| **Catalog** | `GET` | `/api/v1/catalog/entries` | Search verified transformation knowledge base. |
| **Catalog** | `POST` | `/api/v1/catalog/register` | Register regression-cleared patch into catalog. |
| **Catalog** | `GET` | `/api/v1/catalog/entries/{catalog_id}` | Retrieve comprehensive patch metadata. |

---

## Getting Started & Installation

### Prerequisites
- **Python 3.11+** (developed on 3.14). On Windows, use the `py -3.14` launcher if your default `python` is older.
- **Node.js 22.12+** with npm (for the workbench UI).
- Optional: a CUDA GPU. PyPI's torch wheel is CPU-only on Windows; install a CUDA build from https://download.pytorch.org/whl first if you want one.

### Setup
```bash
py -3.14 -m venv .venv                     # or: python3 -m venv .venv
.venv\Scripts\pip install -e ".[dev]" -c requirements.lock      # Windows
# .venv/bin/pip install -e ".[dev]" -c requirements.lock         # macOS/Linux
npm install --prefix frontend
```

### Configuration (optional)
All settings are `WEIGHTFORGE_*` environment variables or a `.env` file. See [.env.example](.env.example).
Everything the backend writes (SQLite DB, exports) goes to `WEIGHTFORGE_DATA_DIR` (default `~/.weightforge`).
Models can only be loaded from `<data dir>/models` and the folders listed in `WEIGHTFORGE_ALLOWED_MODEL_DIRS`.

---

## Running the Platform

```bash
.venv\Scripts\weightforge dev      # API on :8000 (auto-reload) + workbench UI on http://127.0.0.1:5280
.venv\Scripts\weightforge serve    # API only, bound to 127.0.0.1:8000
```
The UI deliberately avoids Vite's default port 5173. Change it with `WEIGHTFORGE_UI_PORT`.
Enter the token printed by the engine into the workbench connection form. The UI verifies it and keeps it in `sessionStorage` for that tab; Disconnect clears it. An optional `WEIGHTFORGE_AUTH_TOKEN` override must be at least 32 ASCII characters without whitespace.

The CLI binds to loopback by default. A non-loopback bind requires an explicit `--allow-remote` flag. API bodies are capped at 2 MiB by default (`WEIGHTFORGE_MAX_REQUEST_BODY_BYTES`); `WEIGHTFORGE_REQUEST_BODY_LIMITS` can set smaller caps by URL path. Domain errors include a request ID, also returned as `X-Request-ID`. See [the input-surface inventory](docs/security/surfaces.md).

---

## Testing & Quality Assurance

```bash
.venv\Scripts\python -m pytest                # T1: deterministic, merge-gating, no network, ~10s
.venv\Scripts\python -m pytest -m empirical   # T2: real-model demonstrations, writes reports/empirical/*.json
npm --prefix frontend run typecheck           # strict TypeScript
npm --prefix frontend run build               # typecheck + production build
npm --prefix frontend exec -- playwright install chromium  # once, for browser tests
npm --prefix frontend run test:e2e             # real API + browser token-flow tests
```
After any API change, regenerate the frontend types: `weightforge openapi && npm --prefix frontend run gen:api`.
Testing tiers and rules are defined in [ROADMAP.md](ROADMAP.md) (Core definitions).

CI workflows and local equivalents are described in [docs/ci.md](docs/ci.md). Additional checks:

```powershell
.venv\Scripts\python -m ruff check backend tests scripts
.venv\Scripts\python -m ruff format --check backend tests scripts
.venv\Scripts\python -m mypy
.venv\Scripts\python -m scripts.check_contracts
npm --prefix frontend run test:tooling
.venv\Scripts\python -m pip_audit -r requirements.lock --no-deps --disable-pip --strict
npm --prefix frontend audit
.venv\Scripts\python -m scripts.empirical_summary  # after running T2; writes a table against declared bands
```

---

## Workflow & User Journeys

1. **Model Discovery & Inspection**: Load a `.safetensors` model. The inspector performs zero-copy mapping to list all parameter tensors and extracts spectral summaries.
2. **Diagnostic Causal Tracing**: Formulate a hypothesis around a known failure case. Trace activations across layers, apply an ablation or donor activation patch, and assess the KL divergence and logit shift.
3. **Reversible Patch Synthesis**: Compose a sparse coordinate or low-rank update. The engine checks the L2 budget, stores a pre-patch state, and modifies the target layer in memory.
4. **Scientific Benchmark Verification**: Submit the patched model to the benchmark harness. Performance is evaluated alongside unmodified baseline, random perturbation, and magnitude-matched noise controls. Test set labels are sanitized to guarantee zero contamination.
5. **Lineage Auditing & Catalog Indexing**: Upon passing the regression gate, register the candidate patch to the transformation catalog, immortalizing the mathematical definition, lineage graph, and reproduction conditions.

---

## Security & Governance

- **Strict Sandboxing**: Execution of agent-synthesized patches occurs in-memory with path traversal protection forbidding checkpoints outside permitted directories.
- **Zero Checkpoint Exfiltration**: WeightForge operates locally; no checkpoints or raw parameter buffers are transmitted off-premises.
- **Cryptographic Baseline Audits**: The SHA-256 digest of original models is strictly guarded against silent overwriting.

---

*WeightForge — Experimental Rigor in Weight-Space Programming.*
