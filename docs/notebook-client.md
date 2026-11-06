# WeightForge Notebook & Scripting API (`weightforge.client`)

Researchers can drive the entire WeightForge workflow from a Jupyter notebook or Python script using `WeightForgeClient`:

```python
from weightforge.client import WeightForgeClient

# Connects to http://127.0.0.1:8000 using the local auth token in ~/.weightforge/auth-token
wf = WeightForgeClient()

# 1. Load a local model
model = wf.load_model("my-gpt2-checkpoint", dtype="float32")
print(f"Loaded {model.model_id} (state={model.state_id[:12]}, digest={model.content_digest[:12]})")

# 2. Trace activations and inspect the logit lens
trace = wf.trace_tokens(
    model.model_id,
    prompts=["The Eiffel Tower is in"],
    hook_points=["blocks[0].resid_post", "blocks[1].resid_post"],
    include_logit_lens=True,
)

# 3. Run a causal intervention
intervention = wf.intervene(
    model.model_id,
    {
        "operation": "zero",
        "prompt": "The Eiffel Tower is in",
        "hook_point": "blocks[1].resid_post",
        "target_token": " Paris",
    },
)
print("Delta target logit:", intervention.delta_target_logit)

# 4. Apply a sparse edit and verify R1 revert
patch = wf.apply_patch(
    {
        "model_id": model.model_id,
        "target_layer": "lm_head.weight",
        "operation": "sparse_edit",
        "indices": [[6, 0]],
        "values": [0.25],
        "max_delta_l2": 2.0,
    }
)
print("Patched state:", patch.state_id)

# 5. Revert to clean baseline
reverted = wf.revert_patch(model.model_id, patch.patch_id)
assert reverted.restores_original_baseline
```

GGUF/Ollama export currently returns `501`: the former private writer/reader round trip did not establish format compatibility or independent runtime parity. Use the [safetensors checkpoint save API](checkpoint-saving.md) for supported model persistence.
