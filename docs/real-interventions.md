# Real activation interventions (Slice 1.5)

POST `/api/v1/models/{model_id}/interventions` runs a baseline and a transient activation intervention
on the loaded, verified model. It uses the same module as inspection, tracing and weight edits.
Parameters stay unchanged; the model lock spans the experiment, state/content are verified before
and after, and intervention hooks are removed even on failure. Research inference requires eval mode.

The request chooses a canonical `hook_point`, a `prompt`, metric target token text or ID, an optional
contrast token, and one of these operations:

| Operation | Behavior |
|---|---|
| `zero` | Zero the selected token-position activations |
| `mean` | Replace them with the feature-wise mean over valid tokens in explicit reference prompts |
| `resample` | Replace them with seeded samples from those reference-token activations; record source input/position and recipient position |
| `patch` | Copy donor-prompt activations into the recipient; equal encoded lengths or an explicit `[donor, recipient]` position map is required |
| `steer` | Add `alpha * vector`, without implicit normalization; choose a provided vector, saved direction or positive-minus-negative reference means |
| `scale` | Multiply activations by an explicit scalar, including a valid factor of zero |

Positions are zero-based; omitted positions mean all valid tokens. Mean/resample references pool
all unpadded reference tokens, rather than estimating a separate mean per position. Resampling uses
its own CPU generator and preserves the caller's Torch RNG. Sweep cells reuse the same source
sample for a given recipient position across hooks. Steering vectors use fp32 values and match the
hook width. Scalar scale and directional steering are distinct operations.

Metrics are computed in fp64 from measured model logits. Metric text must encode to exactly one
known token; explicit IDs are also supported. The metric
position defaults to the final recipient token. Results report baseline/intervened target logit and
probability, target-minus-contrast logit difference when supplied, their changes, full-vocabulary
`KL(baseline || intervened)` in nats, and top probability changes with decoded strings. Default donor
metrics use the last donor position; explicit positions use the alignment map when available, with
the actual donor metric position recorded. No mismatched prompts are silently shortened.

POST `/api/v1/models/{model_id}/interventions/sweep` accepts canonical `hook_points` and returns a
hook × recipient-position grid. Each cell changes exactly one hook at one position. The effect is
the measured logit-difference change when a contrast is provided, otherwise target-logit change.
The workbench renders signed values with a color scale; it never invents a localization score.

POST `/api/v1/models/{model_id}/vectors` saves a provided or difference-of-means direction (or a
copy of an existing profile) as fp32 safetensors under `<data dir>/steering-vectors`. GET
`/api/v1/models/{model_id}/vectors/{vector_id}` verifies it. Versioned metadata records source,
reference token IDs, original model state, functional config/tokenizer identity and direction digest.
Reads validate UUID paths, size, tensor type/shape/finiteness, payload SHA-256, base-model and config
identity. Reusing a profile on a fresh load of the same base is supported; using another hook/base
is refused. Source state remains recorded even when the current model has changed.

Experiments include their exact requests, input IDs, mappings, state/content identifiers, direction
digests and environment evidence. Counters report actual forward invocations, sequences, valid
tokens and padded tokens processed, including reference/donor passes. Source provenance is sampled
from the checkout at the first result after service reset; live parameter/config/tokenizer
evidence is recomputed. Test mechanics use deterministic algorithms and one CPU thread; empirical
tests explicitly choose and record their own count.

Limits: prompts inherit tracing's 4096-character/128-token and padded-batch budgets; references
and positive/negative groups each have at most four prompts; vectors have at most 8192 finite
elements; alpha is bounded to ±100 and scalar scale to ±10. Sweeps have at most 16 unique hooks and
256 cells, admitted before forward execution. Alignment indices, duplicate recipients, token IDs,
vector shape/dtype/overflow, non-finite changed activations and malformed operation-specific inputs
are checked. All routes require the existing bearer token. Experiments currently run synchronously
in API workers; background progress/cancellation and artifact retention remain Phase 7.

T1 proves an independently calculated feature/logit contribution, zero ablation, complete donor
restoration, a sweep with exactly one non-zero cell, and the exact linear steering contribution
after final normalization. It also checks real mean/resample controls, RNG preservation, all adapter
output structures, saved-profile equivalence/reload, KL against hand math, alignment refusal,
resource admission and malicious/corrupt vector inputs. Steering before nonlinear layers is measured
through the real model; a linear logit shift is only claimed for the analytic linear readout test.

The browser flow exercises actual interventions and sweep grids. Two offline GPT-2 T2 demonstrations
record exploratory evidence: the five largest cells contain 0.4194 of absolute effect in the factual
patching sweep (declared band `[0.1, 0.9]`); difference-of-means steering increases mean happy-token
probability by 0.00717 over 20 fixed prompts (band `[0, 0.1]`). Its 2000-resample, prompt-level bootstrap
95% interval is `[0.00383, 0.01220]`; vector creation plus experiments used 42 forwards. These are
fixed exploratory prompt sets. Held-out evaluation, scientific controls and broader repair claims
belong to Phase 3. T2 observations do not gate merges.
