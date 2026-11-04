# Modules and parameters (Slice 1.3)

GET `/api/v1/models/{model_id}/structure` returns separate module and parameter tables for a
loaded model. Modules have concrete paths, parent paths, class names and canonical hook names.
Parameters have an owning module, shape/dtype/device and scalar count. Tied aliases identify their
canonical parameter while retaining the correct owning module for each name. The response records
the verified logical state and actual content digest.

The explorer keeps `selectedModule` separate from `selectedTensor`. Selecting a tensor inspects its
live statistics and prepares it for editing; selecting a module offers its available canonical hooks.
The module tree does not pass parameter names to the tracer. A block offers distinct input (`pre`)
and output (`post`) hooks. Modules without canonical hooks are listed but cannot be traced yet.

POST `/api/v1/models/{model_id}/trace` accepts `prompt` and `hook_point`. This initial trace uses the
loaded model and its real tokenizer, returning token strings/IDs, activation shape and measured
aggregate mean, population standard deviation and L2 norm. Results include `execution_kind=real_model`,
state ID and content digest. This small trace path ships here to satisfy the explorer smoke criterion;
Slice 1.4 extends it with batching, per-token views, safetensors caches and the logit lens.

The request is limited to 4096 characters and 128 encoded tokens (or the model context limit when
smaller). Only registered adapter hooks are accepted. Capture size is capped at 32 MiB, checked before
inference and again at the hook. Blank prompts, unknown hooks, invalid token IDs and non-finite
activations fail explicitly. Tracing holds the model lock, verifies parameter identity before/after,
uses inference mode and removes its hook in a `finally` block, including on forward failure.

T1 checks parameter ownership, aliases, canonical coverage, analytic pre/post residual measurements,
input limits, non-finite rejection and cleanup after failure. The real-API browser flow loads the tiny
model, selects/traces a module, selects/inspects a parameter, edits/restores it and unloads, with no
4xx responses. The pretrained T2 API counterpart records GPT-2 loading, structure, tensor statistics
and tracing against expected HTTP/status and owner-resolution bands; it remains offline and does
not gate merges. Run it with the local cache configured as described in [runtime.md](runtime.md).
