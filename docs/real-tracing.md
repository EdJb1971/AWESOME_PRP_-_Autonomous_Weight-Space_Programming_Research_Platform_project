# Per-token real traces and logit lens (Slice 1.4)

POST `/api/v1/models/{model_id}/traces` accepts `prompts`, canonical `hook_points`, optional
`include_logit_lens`, `cache_activations` and `top_k`. Model Explorer exposes a selected canonical
hook, one prompt per line, per-token norms, lens input/position selectors and optional saved snapshots.
The earlier single-module trace endpoint delegates to this same capture implementation.

Inputs use the loaded tokenizer. Right-padded batches have explicit attention masks; returned token
lists and position norms omit padding, and aggregate statistics exclude padded activations. True
residual inputs use pre-hooks; residual outputs and attention/MLP outputs use their adapter post-hooks.
Captures retain the model's actual dtype. Statistics use fp64 on CPU to avoid fp32 norm overflow.

The logit lens passes each block's residual through the model's actual final normalization and
unembedding. Intermediate predictions are diagnostic, not calibrated descriptions of the model's
beliefs. The final layer is checked independently against actual model logits, exactly in the same
environment (R2). Responses return bounded top-k token strings/logits per input and position;
the full-vocabulary projection is not serialized into JSON.

Each trace records base fingerprint, state ID, actual content digest, functional config/tokenizer
digests, package/source version, source-snapshot dirty-worktree status, library versions, device/dtype, initial Torch
seed and deterministic-algorithms setting. Parameters are verified before and after inference.
Hooks are always removed. HF's automatic Qwen tokenizer dispatch was found to replace a declared
generic WordLevel backend; runtime loading now respects explicitly declared generic fast tokenizers.
Tracing currently requires a fast tokenizer backend for complete tokenizer provenance.

Limits: 4 prompts, 4096 characters each, 128 tokens per prompt or the smaller model context,
256 padded tokens, 16 requested hook points, 64 MiB total captured activations, 32768 lens token
records, top-k at most 10, and 16 MiB response metadata. These are checked before large captures
and again at the hook. Oversized prompts/captures, invalid IDs/hooks and non-finite outputs fail.
The single-module compatibility endpoint retains its smaller 32 MiB capture budget.

Optional snapshots live under `<data dir>/activation-cache`, keyed by UUID trace ID. A versioned
JSON sidecar records identity and a SHA-256 of the safetensors payload. GET
`/api/v1/models/{model_id}/traces/{trace_id}` validates paths, model ownership, size, schema,
payload hash, tensor names/shapes/dtypes and finiteness before returning the recorded summary.
Snapshots retain their original state even after edits or unload; they are historical records,
not relabeled as current results. The UI's verification button verifies the saved payload.
Disk retention/LRU policy remains Phase 7; saving is opt-in.

T1 covers all three adapters, analytic planted-feature projections, independent exact final-layer
lens logits, padding exclusion, fp32/fp16/bf16 lossless cache round-trips, capture admission,
payload tampering, ownership/path/symlink refusal, historical identity and cleanup after failure.
The real browser flow includes token norms, the lens and saved-payload verification.

The pretrained T2 demonstration uses 10 fixed factual prompts and records when the **first answer
token** first enters the lens top five at the final input position. The declared bands are coverage
`[0.5, 1]` and mean normalized entry depth `[0.5, 1]` among found targets (the lower depth bound is
configurable with `WEIGHTFORGE_EMPIRICAL_LENS_LATE_MIN`). The first GPT-2 run recorded 9/10 targets
found and mean entry fraction 0.7778, within both bands. This is not full-answer accuracy and does
not gate merges. Run the offline test with the cache setup in [runtime.md](runtime.md).
