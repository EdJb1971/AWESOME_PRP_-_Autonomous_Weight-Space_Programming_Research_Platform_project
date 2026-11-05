import json

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoModelForCausalLM

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.core.errors import Conflict, Invalid
from weightforge.hardware.tensor_loader import TensorLoader
from weightforge.main import app
from weightforge.runtime.models import ModelRuntime, content_digest
from weightforge.runtime.schemas import LoadModelRequest

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


def load(runtime, path, **kwargs):
    return runtime.load(LoadModelRequest(checkpoint_path=str(path), **kwargs))


def test_tiny_exact_r2(tiny_gpt2):
    runtime = ModelRuntime()
    handle = load(runtime, tiny_gpt2.path)
    reference = AutoModelForCausalLM.from_pretrained(
        tiny_gpt2.path, local_files_only=True, attn_implementation="eager"
    ).eval()
    tokens = handle.tokenizer("clean corrupt", return_tensors="pt")
    with torch.inference_mode():
        assert torch.equal(handle.module(**tokens).logits, reference(**tokens).logits)
    info = handle.info()
    assert info.content_digest == info.base_fingerprint == content_digest(reference)
    assert info.state_id != info.content_digest
    assert info.hook_kinds["blocks[0].resid_pre"] == "pre"
    assert info.hook_kinds["blocks[0].resid_post"] == "post"
    for point in handle.adapter.hook_points(handle.config).values():
        handle.module.get_submodule(point.module_path)


@pytest.mark.parametrize("kind", ["identity", "planted", "copy"])
def test_analytic_models(tmp_path, kind):
    reference = analytic_gpt2(kind)
    path = tmp_path / kind
    reference.save_pretrained(path)
    save_tokenizer(path, 16)
    handle = load(ModelRuntime(), path)
    tokens = torch.tensor([[4, 5, 4]])
    with torch.inference_mode():
        assert torch.equal(handle.module(tokens).logits, reference(tokens).logits)
        if kind in {"identity", "planted"}:
            # Independent closed form: LN(a*v), v=(1,-1,0,...), w_target=v.
            amplitudes = torch.tensor([1.0, -1.0, 1.0]) + (2 if kind == "planted" else 0)
            expected = 2 * amplitudes / torch.sqrt(amplitudes.square() / 4 + reference.config.layer_norm_epsilon)
            torch.testing.assert_close(handle.module(tokens).logits[0, :, 6], expected)


def test_sharded_digest_and_header_only(tiny_gpt2, tmp_path, monkeypatch):
    original = load(ModelRuntime(), tiny_gpt2.path)
    sharded = tmp_path / "sharded"
    original.module.save_pretrained(sharded, max_shard_size="12KB")
    original.tokenizer.save_pretrained(sharded)
    loaded = load(ModelRuntime(), sharded)
    assert loaded.base_fingerprint == original.base_fingerprint
    assert loaded.state_id == original.state_id
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Header inspection read tensor payload"))
    manifest = TensorLoader().register_model_checkpoint("headers", str(sharded))
    assert manifest.layers
    assert len(manifest.layers) == len(original.module.state_dict()) - 1  # tied lm_head omitted by HF


@pytest.mark.parametrize(
    "change,match",
    [
        ({"model_type": "mystery"}, "No adapter"),
        ({"auto_map": {"AutoModel": "evil.Model"}}, "custom code"),
        ({"architectures": ["CustomModel"]}, "custom model"),
        ({"n_embd": 1000000}, "limits"),
        ({"torch_dtype": "int8", "dtype": "int8"}, "dtype"),
    ],
)
def test_reject_config_before_weights(tiny_gpt2, change, match, monkeypatch):
    path = tiny_gpt2.path / "config.json"
    config = json.loads(path.read_text())
    config.update(change)
    path.write_text(json.dumps(config))
    monkeypatch.setattr("weightforge.runtime.models.checkpoint_files", lambda *a, **k: pytest.fail("Read weights"))
    with pytest.raises(Invalid, match=match):
        load(ModelRuntime(), tiny_gpt2.path)


def test_pickle_requires_optin_and_cached(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    torch.save({"w": torch.ones(2)}, path)
    loader = TensorLoader()
    with pytest.raises(Invalid, match="allow_pickle"):
        loader.register_model_checkpoint("x", str(path))
    loader.register_model_checkpoint("x", str(path), allow_pickle=True)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Re-read pickle"))
    assert torch.equal(loader.load_tensor_slice("x", "w"), torch.ones(2))


def test_shard_escape_rejected(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "../outside.safetensors"}}))
    with pytest.raises(Invalid, match="outside permitted"):
        TensorLoader().register_model_checkpoint("x", str(folder))


def test_load_lifecycle_api(tiny_gpt2):
    with TestClient(app, headers=AUTH) as client:
        assert client.get("/api/v1/models").json() == []
        response = client.post("/api/v1/models/load", json={"checkpoint_path": str(tiny_gpt2.path)})
        assert response.status_code == 200, response.text
        info = response.json()
        model_id = info["model_id"]
        assert client.get(f"/api/v1/models/{model_id}").json() == info
        assert len(client.get("/api/v1/models").json()) == 1
        assert client.delete(f"/api/v1/models/{model_id}").status_code == 200
        assert client.get(f"/api/v1/models/{model_id}").status_code == 404
        assert client.delete(f"/api/v1/models/{model_id}").status_code == 404
        assert client.post("/api/v1/models/load", json={}).status_code == 422


def test_load_missing_tokenizer_no_published_handle(tiny_gpt2):
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        (tiny_gpt2.path / name).unlink(missing_ok=True)
    runtime = ModelRuntime()
    with pytest.raises(Invalid):
        load(runtime, tiny_gpt2.path)
    assert runtime.list() == []


@pytest.mark.parametrize("model_type", ["llama", "qwen2"])
def test_other_architecture_adapters(tmp_path, model_type):
    from transformers import AutoConfig

    config = AutoConfig.for_model(
        model_type,
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=16,
        max_position_embeddings=32,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    reference = AutoModelForCausalLM.from_config(config).eval()
    path = tmp_path / model_type
    reference.save_pretrained(path)
    save_tokenizer(path, 16)
    handle = load(ModelRuntime(), path)
    tokens = torch.tensor([[4, 5]])
    with torch.inference_mode():
        assert torch.equal(handle.module(tokens).logits, reference(tokens).logits)
    for point in handle.adapter.hook_points(handle.config).values():
        handle.module.get_submodule(point.module_path)


def test_pickle_runtime_explicit_optin(tiny_gpt2):
    reference = AutoModelForCausalLM.from_pretrained(
        tiny_gpt2.path, local_files_only=True, attn_implementation="eager"
    ).eval()
    (tiny_gpt2.path / "model.safetensors").unlink()
    torch.save(reference.state_dict(), tiny_gpt2.path / "weights.pt")
    with pytest.raises(Invalid, match="allow_pickle"):
        load(ModelRuntime(), tiny_gpt2.path)
    handle = load(ModelRuntime(), tiny_gpt2.path, allow_pickle=True)
    assert content_digest(handle.module) == content_digest(reference)


def test_corrupt_safetensors_returns_400(tiny_gpt2):
    (tiny_gpt2.path / "model.safetensors").write_bytes(b"abcdefghbad")
    with TestClient(app, headers=AUTH) as client:
        response = client.post("/api/v1/models/load", json={"checkpoint_path": str(tiny_gpt2.path)})
        assert response.status_code == 400
        assert client.get("/api/v1/models").json() == []


def test_custom_tokenizer_rejected(tiny_gpt2):
    path = tiny_gpt2.path / "tokenizer_config.json"
    raw = json.loads(path.read_text())
    raw["auto_map"] = {"AutoTokenizer": ["evil.Tokenizer", None]}
    path.write_text(json.dumps(raw))
    with pytest.raises(Invalid, match="custom code"):
        load(ModelRuntime(), tiny_gpt2.path)


def test_tokenizer_file_escape_rejected(tiny_gpt2):
    path = tiny_gpt2.path / "tokenizer_config.json"
    raw = json.loads(path.read_text())
    raw["tokenizer_file"] = "../../outside.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(Invalid, match="local sidecar"):
        load(ModelRuntime(), tiny_gpt2.path)


@pytest.mark.parametrize("path", ["../../../../outside", "Z:/model", "//outside.invalid/share/model"])
def test_runtime_path_escape(path):
    with TestClient(app, headers=AUTH) as client:
        response = client.post("/api/v1/models/load", json={"checkpoint_path": path})
        assert response.status_code == 400


def test_memory_budget_rejects_before_model_creation(tiny_gpt2, monkeypatch):
    from weightforge.config import get_settings

    get_settings().max_ram_mb = 0.001
    monkeypatch.setattr(AutoModelForCausalLM, "from_config", lambda *a, **k: pytest.fail("Allocated model"))
    with pytest.raises(Conflict, match="memory budget"):
        load(ModelRuntime(), tiny_gpt2.path)


def test_cache_never_conceals_changed_weights(tiny_gpt2):
    from safetensors.torch import load_file, save_file

    runtime = ModelRuntime()
    original = load(runtime, tiny_gpt2.path)
    path = tiny_gpt2.path / "model.safetensors"
    state = load_file(path)
    state["transformer.wte.weight"][0, 0] += 1
    save_file(state, path, metadata={"format": "pt"})
    changed = load(runtime, tiny_gpt2.path)
    assert original.base_fingerprint != changed.base_fingerprint
    assert original.state_id != changed.state_id
    assert original.info().content_digest == original.base_fingerprint


def test_runtime_delete_requires_authentication():
    with TestClient(app) as client:
        assert client.delete("/api/v1/models/unknown").status_code == 401


def test_hub_unknown_config_never_downloads_weights(tiny_gpt2, monkeypatch):
    config_path = tiny_gpt2.path / "config.json"
    config_path.write_text('{"model_type":"unknown"}')
    import huggingface_hub

    from weightforge.config import get_settings

    # The fake Hub result must remain inside its configured cache root.
    cache = get_settings().data_dir / "model-cache"
    cache.mkdir(parents=True)
    (cache / "config.json").write_text(config_path.read_text())
    calls = []

    def snapshot(*args, **kwargs):
        calls.append(kwargs["allow_patterns"])
        return str(cache)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    with pytest.raises(Invalid, match="No adapter"):
        ModelRuntime().load(LoadModelRequest(hf_id="example/model"))
    assert calls == [["config.json", "tokenizer_config.json"]]


def test_shard_index_cannot_lie(tiny_gpt2):
    path = tiny_gpt2.path / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": {"invented": "model.safetensors"}}))
    with pytest.raises(Invalid, match="index does not match"):
        load(ModelRuntime(), tiny_gpt2.path)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_dtype_materialization_and_fingerprint(tiny_gpt2, dtype):
    handle = load(ModelRuntime(), tiny_gpt2.path, dtype=dtype)
    assert next(handle.module.parameters()).dtype == getattr(torch, dtype)
    assert handle.info().content_digest == handle.base_fingerprint


def test_tokenizer_symlink_escape(tiny_gpt2, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    link = tiny_gpt2.path / "tokenizer.json"
    link.unlink()
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks requires Windows Developer Mode")
    with pytest.raises(Invalid, match="outside permitted"):
        load(ModelRuntime(), tiny_gpt2.path)
