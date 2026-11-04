# Dataset registry (Slice 3.1)

Use **Datasets & Evaluation** in the workbench to upload a `.jsonl` file, add a starter, view its SHA-256 identity and preview split prompts. No model needs to be loaded for imports. Descriptive model evaluation is implemented in [3.2](evaluation.md); scientific controls and legacy benchmark execution remain unavailable. Version 1 now supports bounded conversation records and optional completion contrasts; existing dataset identities remain unchanged.

## File format

One UTF-8 JSON object per line, without a BOM, duplicate keys or blank lines. CRLF and a missing final newline are accepted. Unknown top-level fields and non-finite numbers are rejected. Version 1 examples:

```jsonl
{"prompt":"The capital of France is","target":" Paris","split":"dev","group_id":"france-capital","relation":"direct"}
{"prompt":"A pleasant afternoon.","choices":["positive","negative","neutral"],"label":0,"split":"val"}
{"task":"lm","prompt":"The gardener watered the seedlings before sunset.","split":"test"}
```

`schema_version` defaults to integer `1`. `split` defaults to `dev`; only `dev`, `val` and `test` are accepted. Completion records require a nonempty string `target`. Choice records infer `task: "choice"` from `choices`/`label`, or specify it explicitly; labels are zero-based strict integers. Choices must be distinct nonempty strings. Prompt-only language-model records explicitly specify `task: "lm"`. Mixed tasks are allowed; each record retains its type for the future evaluator.

Optional `example_id` (unique within the dataset), `group_id` and `relation` support later grouped evaluation. IDs are bounded to 128 characters. Relations are `direct`, `inverse`, `paraphrase`, `neighbourhood`, `multi_hop` or `other`. Optional free-form `metadata` is a JSON object capped at 4096 encoded bytes. None of these imported fields appear in public example responses. Group overlap and semantic contamination checks remain 3.5; an imported group ID is not evidence that the split is clean.

Prompts are 1–16384 characters; targets and individual choices 1–4096. Choice lists have 2–32 entries. Total JSON nesting is capped at 12 levels. Settings, all prefixed `WEIGHTFORGE_`:

| Setting | Default |
|---|---|
| `MAX_DATASET_UPLOAD_BYTES` | 10485760 (10 MiB) |
| `MAX_DATASET_LINE_BYTES` | 65536 (64 KiB, including line terminator) |
| `MAX_DATASET_RECORDS` | 10000 |
| `MAX_REGISTERED_DATASETS` | 1000 |

Both uploaded and canonical serialized bytes/lines must fit the limits. Defaulted fields can make canonical serialization larger than the input. Per-path body limits may lower the upload cap. Invalid record/encoding/JSON returns 400 with a line number and no rejected values; size/line/count violations return 413. A declared oversized Content-Length is rejected before reading, so it has no record line number. Chunked overflow identifies the line at the byte boundary. Transport length mismatch or disconnect returns 400. No dataset is registered after any such failure.

## Identity and storage

Records are validated, defaults resolved, null optional fields omitted, and serialized with sorted keys, compact separators, UTF-8 and an LF after each record. SHA-256 of the concatenation is both `dataset_id` and `content_hash`. Split, task, target, choices, label, groups and metadata participate. Record order matters; input whitespace/key order and display name do not. This canonicalization is specific to schema version 1, not a general cross-language JSON standard.

Re-import of the same canonical content returns the existing entry with `deduplicated: true`, retaining its original display name. Raw uploads and canonical staging files stay under `data_dir/datasets`; only a fully validated staged directory is renamed to its hash under a local file lock. Publication failures remove staging, and readers never observe a partially published dataset. Completed files are flushed/fsynced before publication. No power-loss or distributed-filesystem transaction guarantee is claimed.

The manifest records name, hash, byte count, split/task counts and schema version. Listing reads bounded manifests; full content verification occurs for detail, preview, deduplication and the internal evaluator-facing read method. Modified/missing registered content or inconsistent manifests fail with 409. Damaged entries are not silently overwritten by deduplication. There is no delete/rename API, automatic retention or aggregate disk/memory scheduler yet; those need feature-specific work in Phase 7.

## Authenticated API

| Operation | Route |
|---|---|
| Import | `POST /api/v1/datasets/import?name=...`, raw `application/x-ndjson` |
| List | `GET /api/v1/datasets?offset=0&limit=20` |
| Detail (verified) | `GET /api/v1/datasets/{dataset_id}` |
| Prompt preview | `GET /api/v1/datasets/{dataset_id}/examples?split=val&offset=0&limit=20` |
| Starter descriptions | `GET /api/v1/datasets/starters` |
| Add starter | `POST /api/v1/datasets/starters/{key}` |

All routes use the shared bearer dependency. Lists/previews cap page size at 100. No caller filename or filesystem path is accepted. Prompt responses contain only a server-derived ordinal `example_id` and `prompt`, for **all** splits including development. They cannot carry targets, choices, labels or arbitrary metadata through their response schemas. Import errors do not echo secret record values. React renders text as text, without HTML interpretation or tool execution.

This is a field-disclosure boundary, not a claim that prompts contain no answers, hashes resist guessing low-entropy datasets, or local data-directory readers cannot inspect labels. Full evaluation/test exposure policies and future agent budgets remain 3.5/6.2. Model/tool text remains untrusted data.

## Starter sets

`factual`, `ioi`, `sentiment` and `lm` contain nine original examples each, three per split. They are bundled as Python-authored data, require no download and use the same validation/publication path as imports. They exercise the formats and future evaluator; they are too small to substantiate research conclusions and are not copies of established benchmarks. No pretrained behaviour or successful knowledge edit is claimed by this slice.
