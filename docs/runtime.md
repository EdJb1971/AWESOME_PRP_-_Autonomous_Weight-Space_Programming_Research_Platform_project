# Real model runtime (Slice 1.1)

The import package is now `weightforge` (the former `backend.src` package is removed).
The CLI command remains `weightforge`. Reinstall the editable package after updating an older checkout.

Load a directory containing `config.json`, tokenizer files and safetensors through the Model Explorer,
or POST `/api/v1/models/load` with `{"checkpoint_path":"my-model"}`. Relative paths resolve under
`<data dir>/models`; additional roots come from `WEIGHTFORGE_ALLOWED_MODEL_DIRS`.
GET `/api/v1/models`, GET `/api/v1/models/{model_id}` and DELETE `/api/v1/models/{model_id}`
list, inspect identity and unload real modules. All routes require the bearer token.

An explicit `{"hf_id":"openai-community/gpt2"}` requests a Hub download into `<data dir>/model-cache`.
The runtime downloads config first, validates its adapter, then pins remaining downloads to the resolved
commit. Local loads always use `local_files_only=True`. Model-shipped Python is never enabled.
The returned revision identifies Hub loads; local directories have a null revision.

Supported adapters are `gpt2`, `llama` and `qwen2`. Hook mappings distinguish pre-hooks
(`blocks[i].resid_pre`) from post-hooks (`resid_post`, `attn.out`, `mlp.out`, `embed`, `unembed`,
`ln_final`). These names resolve against the real loaded module; bounded aggregate tracing is available in Slice 1.3, with per-token tracing and the lens in 1.4.
The workbench lists loaded models and their identity. Slice 1.2 connects parameter inspection and
editing to their actual live values; see [live weights](live-weights.md). The separate module tree and ownership links are implemented in Slice 1.3; see [module structure](model-structure.md).

Configuration, tokenizer references, checkpoint shards and sidecars pass the shared path gate.
Custom architecture/tokenizer classes, `auto_map`, adapter-only and quantized checkpoints are rejected.
Config dimensions, header shapes/dtypes, shard mappings and conservative memory bounds are checked
before weight materialization. Only fp32, fp16 and bf16 are supported. Device selection is explicit or
uses `WEIGHTFORGE_DEVICE`, defaulting to CPU; automatic offload is not implemented.
These checks reject obviously excessive loads; they do not promise a fixed inference-memory ceiling.

Safetensors inspection reads headers without materializing tensors. Pickle formats require
`allow_pickle=true` separately for both loading and inspection; `torch.load(weights_only=True, mmap=True)`
is mandatory. Its state dictionary is cached by file size/mtime, avoiding a full reload per tensor.
The runtime supports sharded safetensors and tensor-only `.bin`, `.pt` and `.pth` state dictionaries.
Original GPT-2 files use unprefixed parameter names and obsolete causal-mask buffers; the runtime
validates their exact known shapes while HF handles the documented legacy naming and mask omission.

`base_fingerprint` hashes actual unpatched parameter values including dtype, shape and tied aliases.
The initial `state_id` hashes that base plus an empty ordered patch list. A content digest reports actual
values separately. Fingerprint records live under `<data dir>/fingerprints`, keyed by path, size,
mtime, safetensors header hash and requested dtype. Every load rehashes the materialized values,
even when file signatures match: the cache is advisory, never evidence that memory is correct.
This deliberately spends additional load-time hashing to avoid trusting filesystem metadata.

## Evidence

T1 uses offline tiny GPT-2, Llama and Qwen2 checkpoints plus analytic identity, constant-feature and
uniform causal copy-head GPT-2 fixtures. It checks exact reference logits (same-process R2), an
independent LayerNorm/logit formula, equal sharded/unsharded digests, dtype materialization, lifecycle,
header-only inspection, cached pickle reads and malformed/unsafe inputs.

For the pretrained demonstration, first explicitly download GPT-2 through the runtime. Then:

```powershell
$env:WEIGHTFORGE_EMPIRICAL_MODEL_DIR = 'C:/path/to/cached/gpt2/snapshot'
.venv\Scripts\python -m pytest -m empirical tests/t2/test_runtime_reference.py
.venv\Scripts\python -m scripts.empirical_summary
```

The test stays offline and records all 20 prompts, generated token IDs, prompt hash, environment,
logical state, content digests and exact-match fractions. An absent cache records availability and
skips the comparison explicitly. Expectation bands are `[1, 1]` for both logits and greedy generation;
they are observations, not T1 assertions. The first local run on GPT-2 revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e` recorded 20/20 exact logits and 20/20 exact greedy generations
(8 new tokens, CPU fp32, eager attention, deterministic algorithms): R2 in that environment only.
Its base fingerprint was `34c913fa2df1ef82a922b02688c357d0bca0b9fa3fb5e6180af40c89cd247a70`.
Reports remain local in `reports/empirical/`; CI preserves its own reports as artifacts.
