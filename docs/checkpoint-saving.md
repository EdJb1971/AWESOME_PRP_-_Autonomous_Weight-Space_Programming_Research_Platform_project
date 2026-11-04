# Saving edited checkpoints (Slice 2.4)

`POST /api/v1/models/{model_id}/save` saves a verified snapshot of a loaded inference model without changing its live weights, configuration, tokenizer or patch stack. The workbench exposes the same operation under **Save edited checkpoint** in Weight Transforms.

```json
{"output_path":"experiment-1/edited-model","mode":"merged","overwrite":false}
```

All routes require the normal bearer token. Output folders resolve under `data_dir/models/saved`; absolute paths must also stay under that root. The default model reader can load these saved directories without adding an allowed-model directory. Traversal outside the root, reserved internal directories, device/alternate-stream names, ambiguous trailing dots/spaces, overlong components and symlink escapes are refused. Raw names are checked before filesystem normalization, including aliases of existing directories. Paths that overlap any currently loaded checkpoint source in this server, including ancestors/descendants, cannot be overwritten.

## Merged checkpoints

Merged output is a normal Hugging Face safetensors directory: model weights (sharded when needed), configuration, generation configuration and the actual loaded tokenizer, plus `weightforge.json`. Tied weights are serialized using the supported Transformers serializer and their alias relationships are recorded. Configuration/tokenizer copies prevent the serializer's normal configuration updates from modifying the live model. Chat templates remain tokenizer-config data rather than user-derived output filenames.

Before publication, every serialized tensor is compared to its CPU snapshot. Every physical parameter and its tied aliases must be represented; the combined serialized parameter digest must equal the live edited `content_digest` (R1). Persistent buffers must also be preserved. Saving never returns a successful certificate for a partial or mismatched serialization.

Reloading a merged checkpoint starts a **new base**: its `base_fingerprint` equals the saved edited content digest. Its logical `state_id` normally differs from the source's patched state ID. `weightforge.json` retains the original base fingerprint, source logical/content identities, active patch records, parameter hashes/aliases and file hashes. The save response uses the source identities; it does not pretend to restore the old patch journal on a new base. Saved patch/provenance handles are evidence references, not a packaged portable journal; standalone artifact import remains Phase 4.

## Delta-only output

Use `mode="delta"` to save `delta.safetensors` plus `weightforge.json`. The file contains complete **post-edit values of just the active touched physical parameters**, stored once per tied group. It does not store arithmetic differences: subtracting and re-adding fp16/bf16 deltas could lose exact reversibility. The sidecar declares `delta_semantics="parameter_postimages"` and identifies the required original base and aliases.

Delta-only output is not a standalone Transformers model; it has no config/tokenizer and requires a matching base. R1 verification here compares the saved parameter postimages with the live touched parameters; the source whole-model digest is retained for checking a later reconstruction. No automatic overlay-import endpoint is claimed in this slice. An empty active patch stack returns 400 rather than writing an apparently useful empty delta.

## Publication, overwrite and bounds

Saving holds the runtime/model locks so the selected source state and loaded-source protections remain consistent. A root-wide local file lock coordinates saves across processes, including overlapping parent/child output paths. Serialization occurs in a sibling staging directory, and full live-state, serialized-tensor, output-size and file-hash checks complete before the final rename. Files are flushed before publication. A failure before publication cleans staging and preserves existing output.

An existing directory requires the strict boolean `overwrite=true`. Its old contents are renamed into a retained `.previous-<UUID>` directory under the save root before the staged output takes its place. The response names that backup. A failed final rename restores the previous directory; backups are never recursively deleted. This avoids leaving stale shards mixed with a new checkpoint or silently discarding the previous output. Readers inside this server are serialized with publication. Hardware power-loss guarantees and coordination with other processes reading source paths are not claimed; a crash during the two-rename overwrite can require recovery from the retained backup.

`WEIGHTFORGE_MAX_CHECKPOINT_SAVE_BYTES` defaults to 4 GiB: the CPU snapshot is preflighted and the final files/sidecar are capped before publication. `WEIGHTFORGE_CHECKPOINT_SHARD_BYTES` defaults to 256 MiB (a single larger tensor occupies its own shard). Output has at most 1,024 files and an 8 MiB sidecar. These limits do not establish a global peak-RAM or aggregate-disk quota; general resource/retention policy remains Phase 7. Retained backups consume disk space until the owner removes them.

The response includes the output/backup paths, source identities, saved parameter names, per-file SHA-256 values, manifest SHA-256, actual byte count and verification kind (`merged_model_r1` or `parameter_postimages_r1`). A successful save proves those bytes, not scientific repair quality. R2 inference parity is demonstrated by deterministic same-environment tests, not automatically measured by each save request.

## Plain Transformers reload

Match dtype, eager attention and evaluation mode when checking exact same-environment logits. For a saved generic fast tokenizer, load that class explicitly:

```python
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

torch.use_deterministic_algorithms(True)
tokenizer = PreTrainedTokenizerFast.from_pretrained(saved_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    saved_path, local_files_only=True, trust_remote_code=False,
    dtype="auto", attn_implementation="eager",
).eval()
with torch.inference_mode():
    logits = model(**tokenizer("clean corrupt", return_tensors="pt")).logits
```

Model-specific tokenizers may use `AutoTokenizer` as usual. The pinned Transformers version overrides generic tokenizer declarations for Qwen2, so `AutoTokenizer` can change a deliberately generic tokenizer's preprocessing even on the original base. The explicit generic loader above and WeightForge's runtime preserve that backend; the save operation does not rewrite it into a different tokenizer.

T1 covers GPT-2/Llama/Qwen2, tied/untied and fp32/fp16/bf16 models: plain Transformers logits match exactly (R2), runtime reload digests match the edited state (R1), and live configuration/tokenizer/source files remain unchanged. Other tests cover sharded saves, delta reconstruction, alias evidence, corrupt serialization, byte limits before snapshot allocation, bad live/logical state, overwrite/rollback, source overlap, auth and path/symlink abuses. The real-API browser flow saves both formats and reloads the merged checkpoint with the same content digest, with a reviewed screenshot. No new pretrained/T2 behavior claim is introduced.
