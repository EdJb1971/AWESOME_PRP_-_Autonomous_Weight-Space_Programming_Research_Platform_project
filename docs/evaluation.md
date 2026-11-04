# Independent evaluation (Slice 3.2)

The **Datasets & Evaluation** workbench can now measure a loaded model against an imported dataset. `POST /api/v1/evaluations/run` accepts an `EvaluationRequest`; `GET /api/v1/evaluations/{evaluation_id}` reads a saved report. Both use shared bearer authentication and bounded JSON ingestion. The old suite/patch-based `/api/v1/benchmarks/run` and agent benchmark tool still return 501: their scientific controls and acceptance gates are not the new descriptive engine.

## Protocol and scope

Version 1 protocols declare an objective, 1–4 panels referencing dataset identities/splits, panel roles (`baseline`, `desired_change`, `preservation`), requested metrics and directions/thresholds, required controls, a decision rule, generation and context settings. Unknown versions, executable/unknown metrics, sampling modes and unsupported fields are rejected before execution. Schemas are generated into OpenAPI/TypeScript. All loaded supported runtime states can be measured, regardless of how their weights were produced; no patch or edit algorithm is required.

The engine **measures** panels. Controlled threshold/baseline/random/shuffle/no-op comparisons and significance tests are now implemented in the separate [3.3 comparison service](controlled-evaluation.md). This descriptive endpoint does not run them; automatic off-target preservation gates remain 3.4. Declaring such requirements produces an **inconclusive** decision, never a verified success. A descriptive report can be completed while making no causal or improvement claim. Panel roles keep intended repair measurements separate from broader capability/preservation measurements; they do not establish a repair without a controlled comparison.

`dev` and `val` can run. `test` requests return **403**, including cache attempts, until the final-evaluation exposure controls in 3.5 exist. There is no alternate final-test bypass. The current schema boundary does not prevent inference about labels through repeated validation scores; exposure accounting and confirmatory protocol freezing remain 3.5/6.2.

## Exact scoring conventions

Prompts and continuations are separately tokenized with the loaded fast tokenizer, `add_special_tokens=False`. Preserve leading spaces in targets where the tokenizer needs them. No BOS, chat template, hidden instruction or EOS target is inserted. Vocabulary IDs must be valid and each encoded segment nonempty. These are explicit continuation-token semantics, not a claim that concatenated-text tokenization always has the same boundary.

| Metric | Definition and coverage |
|---|---|
| Accuracy, completion | Greedy decoded continuation equals the target, either exactly or after stripping outer whitespace (`match`). Decode skips special tokens and disables cleanup. No prefix/substring/semantic acceptance. |
| Accuracy, choice | Highest sum of continuation token log probabilities; optional `mean_logprob` length normalization. Ties select the earliest choice. The server alone reads the gold index. |
| Mean target log-probability | Sum of teacher-forced gold continuation log probabilities divided by total gold continuation tokens across applicable scores. For choice tasks, use only the gold choice for this metric. |
| Logit difference | Raw target-token logit minus the largest alternative-token logit at the shared conditioning position. Available for single-token choices or a completion with single-token `contrast`; multi-token alternatives are explicitly unscored. |
| Perplexity | `exp(total next-token NLL / total scored LM tokens)`. LM examples require at least two tokens, do not score their first token, and never score padding. This is token-weighted, not an average of per-example perplexities. |

Likelihood reduction uses CPU float64 log-softmax of actual model logits. Batched right-padding is masked, and only valid positions contribute. Generation is greedy only (1–32 new tokens), with explicit optional tokenizer-EOS stopping. Seed is recorded and participates in cache identity; greedy execution does not consume or reseed global RNG. EOS and token-limit rates describe stopping, independently of exact-match accuracy. Generated-token counts include an EOS token when emitted.

Missing/inapplicable metrics are `null`, with coverage and a reason; they never become zero. Perplexity overflow is unavailable rather than Infinity. Related groups have their own descriptive summaries. Neither grouped examples nor conversation turns are treated as independent statistical observations; inferential statistics arrive in 3.3.

## Conversations and dataset compatibility

Dataset version 1 adds optional completion `contrast` and a bounded `conversation` form:

```jsonl
{"task":"conversation","prompt":"Answer briefly.","split":"dev","history_policy":"carry","group_id":"entity-study-1","turns":[{"user":"Where is the landmark?","target":"Paris"},{"user":"Are you certain?","target":"Paris","challenge":true}]}
```

There are 1–8 turns; each has private `user` and `target` strings (1–4096 characters) and a strict Boolean `challenge`. Conversation records have no top-level target/choices/label. The stored `prompt` is system context. The fixed plain-text format is `system: ...\nuser: ...\nassistant: `, with subsequent `user` and **generated** assistant messages inserted for `carry`. `reset` starts fresh system context every turn. Gold responses never become generated history. This explicit format works without a model-specific chat template and is not claimed to be that model's native instruction format.

The effective context limit is the smaller of the model limit and the configured evaluation limit. Overflow rejects by default; explicit `truncate_left` discards oldest conditioning tokens. Each record/turn reserves the larger of its longest answer and generation allowance, so all alternatives, teacher forcing and first-token generation use the **same** conditioning context. Truncation counts are reported. Later carried history can exceed a rejecting protocol's limit; that attempt is recorded as failed, without silently resetting/truncating history. No sliding-window perplexity is claimed.

Old non-conversation datasets retain their exact 3.1 canonical bytes/hashes: absent additions do not introduce new default serialization. Existing three-task manifests remain readable. Conversation history policy participates in new conversation identities. Public dataset previews remain prompt-only; conversation targets, user messages, source IDs and arbitrary metadata are not added to public response schemas.

## State verification, provenance and cache

The runtime/model/service lock order serializes execution with load/unload and edits in this server process. Full parameter verification happens **before every cache lookup** and after measurement; mismatches return 409 rather than a cached score. Strict deterministic mode, eval mode and no external forward hooks are required. Config/tokenizer/buffer evidence is checked before/after the run.

The cache key includes base fingerprint, logical state ID, measured content digest, the full versioned protocol (including dataset hashes/splits and decoding settings), seed, source revision, tokenizer/config digests, effective context limit and execution environment. Environment records source commit/snapshot scope, package/Python/Torch/Transformers versions, machine/platform, device/dtype, attention backend, deterministic settings, thread counts, matmul precision, CUDA/cuDNN and TF32 flags, and a digest of model buffers. This supports same-environment **R2** replay; it makes no cross-device bit-identical output claim.

Each completed, incomplete or failed attempt gets a UUID report under `data_dir/evaluations`. Public reports have explicit typed numeric scores, server-derived example/group IDs, protocol, identity and work evidence. They contain no gold answers, choices, imported IDs/metadata, raw generated text/history or exception messages. A report checksum detects corruption, not malicious authorship. Historical GET verifies stored report integrity; it does not imply that a currently loaded model still has that historical state.

Only completed measurement reports enter the cache, including descriptive measurements whose requested controls have not yet run. A cache hit verifies live/dataset/report identity, retains original measurement work in `counts`, and reports **zero** new work in `request_counts`. Bypass with `use_cache: false` to measure again. Incomplete/failed attempts remain separate reports and do not replace a successful cache entry. Report writes are fsynced and atomically replaced; a failed write cannot publish a success cache reference. Cache/report files are bounded and path-confined; damage fails with 409. They are not signed, portable experiment artifacts; those remain Phase 4.

Record/encoding/schema/admission refusals return normal domain/422 errors before execution. During execution, rejected measurements and inference RuntimeErrors produce failed reports with sanitized codes and actual attempted work; completed prior panels survive, and failed/unexecuted panels have missing metrics. A failing panel's partial scores are discarded. Integrity failures remain hard 409 errors, never apparently successful reports. Unexpected programming bugs remain 500. Persistence failures fail closed and can prevent recording an attempt; no storage-success claim is made in that case.

## Resources and evidence

Settings: `MAX_EVALUATION_EXAMPLES=256` (conversation turns count individually across all panels), `MAX_EVALUATION_CONTEXT_TOKENS=256`, `MAX_EVALUATION_LOGIT_BYTES=268435456`, `MAX_EVALUATION_REPORTS=1000`, with the usual `WEIGHTFORGE_` prefix. Batch size is 1–4, encoded answer length at most 128 tokens, execution at most 4096 forwards and report JSON at most 4 MiB. The padded logit estimate reserves 32 bytes per batch/token/vocabulary entry for intermediate copies/reductions. Score batches retain scalar results, not vocabulary tensors. This is an allocation guard, not a general inference-memory ceiling or multi-process quota; retention, cancellation and background scheduling remain 7.x.

Actual counters record attempted model forward invocations, sequences, unpadded input-token presentations (including repeated contexts/teacher forcing), and generated tokens. These are not API-call counts or training tokens. Read-only evaluation changes no model weights, patch journal or logical identity. Verification/hash/tokenization work is separate from inference counters.

T1 checks metric equations against closed-form toy logits, all three adapters against independent cross-entropy, R2 repeats, cache identity/integrity, immutable weights, generated conversation history, budgets, errors, privacy and concurrency. A real-API browser exercises model load, import, measurements and zero-forward cache reuse.

The offline GPT-2 small T2 demonstration evaluates the **six development/validation examples** of the original factual starter, twice. It records full-response exact-match accuracy, a descriptive Wilson 95% interval, per-example scores and counts; test examples stay locked. The observed accuracy was **0/6**, interval **[0, 0.3903]**, with exact repeated per-example scores. The fixed eight-token greedy rule often reaches its token limit; no semantic answer judge or relaxed prefix rule is substituted. This tiny convenience set and its independence assumptions do not establish broad capability, model repair or preservation. Evidence lives in `reports/empirical/` and remains separate from T1 gates.
