# Realised edits, budgets and preview (Slice 2.3)

> Slice 2.4 adds verified merged and delta-only checkpoint output. See [Checkpoint saving](checkpoint-saving.md).

`POST /api/v1/transforms/apply` computes edits on CPU in fp32, casts once to the parameter dtype, and measures the difference between the final cast values and the current parameter in fp64. Budget checks now use this **realised delta**, including fp16/bf16 rounding. The prior intended-delta budget behavior has been replaced.

## Operations

| Operation | Inputs | Semantics |
|---|---|---|
| `sparse_edit` | `indices`, `values` | Add one delta per N-D coordinate. Integer, nonnegative coordinates must match the target rank and bounds. Duplicate coordinates use the last delta and count once. Scalar parameters use `[[]]`. |
| `row_edit` / `column_edit` | `axis_indices`, `values` | Matrix parameters only. Axis indices are unique. One value broadcasts across all selected rows/columns; otherwise flat values concatenate one complete delta vector per axis index, in request order. |
| `scalar_scale` | `scale_factor` | Multiply the whole parameter by a finite scalar. The legacy `values[0]` fallback remains readable. |
| `low_rank_update` | `factor_id`, optional `rank` | Add `U @ V`, using validated uploaded factors bound to the base and canonical target parameter. Small inline `u_matrix`/`v_matrix` requests remain supported up to 4,096 combined elements. New low-rank edits require matrix targets. |

Coordinate/value JSON has a 65,536-entry cap. Row/column expansion is also capped at 65,536 addressed elements. Supported parameter rank is at most eight; fp32/fp16/bf16 parameters must be finite. CPU working copies are contiguous even when a live parameter has strided storage. The existing stored-value payload and active-journal budgets also apply.

Categories are derived by the server. Sparse/row/column edits are DIRECT_WSP when they address at most 5% of the target elements, with a minimum allowance of one; larger edits are HYBRID_WSP. Low-rank updates are HYBRID_WSP; scaling is CONVENTIONAL. `transform_type` is absent from the request schema and workbench. Legacy supplied categories are ignored when reading old requests/provenance.

## Budgets and measurements

Each optional limit is nonnegative and applies before publication:

| Limit | Checked against |
|---|---|
| `max_delta_l2` | Realised delta L2 (`delta_norm`) |
| `max_delta_linf` | Largest absolute realised delta (`delta_linf`) |
| `max_touched_elements` | Addressed elements, including selected zero deltas and values rounded away |
| `max_relative_norm` | Realised delta L2 divided by the whole pre-edit parameter's L2 |

The response also reports `intended_delta_norm` (fp32 result minus pre-edit values), `rounding_l2` / `rounding_linf` (cast result minus fp32 result), `baseline_norm`, `touched_elements` and `changed_elements` (numerically nonzero realised deltas). A signed-zero byte change can have zero numerical delta. A zero-norm baseline with a nonzero delta has `relative_norm=null` and exceeds any finite relative limit; zero delta on a zero baseline uses relative norm zero.

Apply refuses a budget violation with HTTP 400 and no live or journal change. Malformed request schemas return 422; non-finite derived values or dtype overflow return 400. A delta that rounds to zero can pass a zero norm budget, while addressed-element limits still count its selected coordinates. All committed values remain bit-reversible through the existing stored preimages (R1).

## Dry-run

Set `dry_run=true` on the same request. The response has `committed=false`, `patch_id=null`, measurements and `budget_violations`. A budget violation is a successful preview response (`budget_cleared=false`); applying that request still fails. Invalid shapes, unknown models, corrupted state and invalid numeric results remain errors.

Dry-run writes no patch payload, provenance or journal and leaves weights, logical identity and state records unchanged. `state_id` / `content_digest` describe the current state. `pre_patch_hash` identifies the evaluated parameter; `patched_hash` is the candidate parameter hash, and `candidate_content_digest` projects that candidate into the cached model leaves. Verification uses the existing fast touched-parameter scope; full verification remains available to audit arbitrary out-of-band writes elsewhere. `evaluated_state_id` / `evaluated_content_digest` identify the pre-edit state for both preview and commit.

Preview reserves no state. A subsequent apply recomputes against then-current weights and rechecks all budgets. The workbench exposes preview/apply, N-D and row/column inputs, uploaded factors, all four limits, measured rounding, addressed/changed counts and current/candidate identities.

## Streamed factor uploads

Send raw safetensors bytes to `POST /api/v1/transforms/factors?model_id=<id>&target_layer=<parameter>` with `Content-Type: application/octet-stream` and the normal bearer token. A multipart wrapper or user-supplied filename is not used. The response supplies the `factor_id` for apply/preview. Factor uploads require a loaded inference model and a matrix target.

This is the sole binary-streaming exception to the default JSON ingress buffer. Its independent `WEIGHTFORGE_MAX_FACTOR_UPLOAD_BYTES` cap defaults to 64 MiB; a configured smaller per-path cap still wins. Authentication runs before body ingestion. Actual chunks and declared lengths are checked, and a disconnected, dishonest or oversized stream is cleaned up before an artifact can be published.

The file must contain exactly `U` and `V`, both nonempty fp32/fp16/bf16 matrices, with compatible rank (at most 8,192) and a product matching the target shape. The header is capped at 64 KiB. Safetensors offsets/lengths, keys, shapes and dtypes are validated first; numeric payloads are scanned in bounded raw-byte chunks for non-finite values **before any factor Torch tensor is allocated**. Malformed, shape-mismatched and non-finite files return 400; oversized uploads return 413.

Validated bytes and metadata live under `data_dir/patch-factors`. The returned handle hashes metadata including payload SHA-256, base fingerprint and canonical target. Reads recheck path confinement, metadata/payload hashes, sizes, header/shape and finiteness. There are no client-controlled filesystem paths, pickle inputs or model-shipped code. Uploaded factors can be reused across edits of the same base/parameter. Factor provenance is retained and verified during journal restore; stored postimages are still written rather than recomputing operations. Older 2.2 journals with larger inline factors remain readable under the bounded provenance-file cap; the new 4,096-element limit applies to new requests.

Temporary uploads are removed on failure. Artifact retention, aggregate disk quotas, general inference-memory policy and background cancellation remain Phase 7. Checkpoint export is next in 2.4; these edits do not by themselves establish a successful scientific repair.

T1 tests independently compare post-cast deltas and rounding, exercise every budget on every operation in all three dtypes, prove preview/failed-apply nonmutation and exact revert, and cover N-D/scalar/strided parameters. Upload tests cover byte limits, chunked/dishonest/disconnected ingress, auth, malformed headers, incompatible shapes/dtypes, NaN/Infinity, path escape and artifact tampering before Torch allocation. Browser tests exercise preview violations, uploaded factors, measured apply and revert, with a reviewed screenshot. No new pretrained/T2 behavior claim is introduced.
