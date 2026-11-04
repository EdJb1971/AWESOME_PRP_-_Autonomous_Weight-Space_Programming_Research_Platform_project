# Live weights (Slice 1.2)

> Slice 2.1 supersedes the original rollback behavior described below. Current individual revert, stored-value replay, verification and recovery semantics are documented in [Patch stacks](patch-stacks.md).

For a loaded runtime ID, tensor inspection and patching now use exactly the parameters in
`handle.module`. `TensorLoader` has no `_active_overrides` dictionary. Writes use `copy_` under
`torch.no_grad()` with a shared per-parameter lock; tied aliases share the same lock and storage.
A model lock coordinates whole-model identity, edits and unload. CPU edit work runs in a worker
thread so the API event loop remains responsive, and no lock is held across an async suspension.

Model Explorer automatically selects a newly loaded model. Its parameter table comes from the
real module. Select a parameter, inspect its statistics, then open Weight Transforms to edit it.
Mutations invalidate model identity and tensor queries. Unload clears selection and removes its
parameter, rollback and inspection-cache access. The composer no longer supplies hidden 2×2
low-rank factors; explicit factors remain available through the API until the editor in 2.3.
The current coordinate form is for matrices; N-dimensional coordinate UI and richer budgets are 2.3.

Header-only inspection remains available without full inference loading. Its IDs own a lazy
parameter container with no forward method or tokenizer: a requested tensor becomes a real
`nn.Parameter`, and subsequent reads/edits use that parameter. This does not create an inference
model or authorize activation execution. Internal in-memory registrations first save their source
as safetensors under the data directory. Re-registering an inspection ID clears its old parameters,
cached statistics and rollback records; runtime IDs must be unloaded before replacement.

The runtime owns a clone of writable parameter storage, independent of checkpoint mmap behavior.
Rollback baselines are read from checkpoint files, never captured from possibly modified live
values. A runtime's baseline parameter is checked against its initial hash, with dtype conversion
matching the loaded model. Paths are checked again on baseline reads. Changed baseline bytes or
shapes cause a conflict before committing an edit.

Apply checks the actual live parameter hash after writing it. Baseline restoration likewise reads
the live parameter back and compares its hash with the stored checkpoint baseline. Responses now
carry `verification_scope=live_parameter`, plus `state_id` and a whole-model `content_digest` for
runtime models. Parameter-only IDs return null for those whole-inference-model fields.
Every known transition records its observed digest. Runtime info and edits verify live contents
against that record; unexpected writes produce HTTP 409 `state_integrity_error`.

This is **baseline restoration, not stacked undo**. Restoring one parameter resets all edits on
that parameter, and removes their manifests from the logical state. Other parameters remain edited.
Durable stacks, individual revert, portable replay payloads, incremental hashing and the verify/reset
API are Slice 2.1–2.2. Current hashing scans the full loaded model and state records are in memory.
R1 below proves exact baseline restoration, not portable patch replay. Constructed-delta budgets
still need the realised post-cast reporting and rounding analysis planned in 2.3.

T1 proves that an edit changes a real forward pass, inspection sees that edit, restoration returns
the full digest to `base_fingerprint` (R1), and logits return exactly (R2 in the same process).
It also covers fp16/bf16 restoration, tied aliases, threaded writes without lost updates, clean
re-registration/reload, changed checkpoint refusal, duplicate patch IDs, finite-input/overflow
rejection and direct-memory corruption detection. The browser suite exercises load → select a real
parameter → inspect → edit → verified baseline restoration → unload against the actual API.
