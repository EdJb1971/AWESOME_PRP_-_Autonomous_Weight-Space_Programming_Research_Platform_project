"""Independent reload/R1/R2 and safe staged checkpoint publication."""

import asyncio
import copy
import hashlib
import json

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, StateIntegrityError
from weightforge.main import app
from weightforge.runtime.checkpoint_saves import SaveCheckpointRequest, save_checkpoint, save_root
from weightforge.runtime.models import content_digest, get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


def edit(handle, target="lm_head.weight", coordinate=None):
    from weightforge.transforms.transform_engine import get_weight_transform_engine

    return asyncio.run(
        get_weight_transform_engine().apply_patch(
            PatchManifest(
                model_id=handle.model_id,
                target_layer=target,
                operation="sparse_edit",
                indices=[coordinate or [6, 0]],
                values=[0.375],
            )
        )
    )


@pytest.fixture
def handle(tmp_path):
    path = tmp_path / "save-source"
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    loaded = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))
    edit(loaded)
    return loaded


def tree(path):
    return {
        str(file.relative_to(path)): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in path.rglob("*")
        if file.is_file()
    }


@pytest.mark.parametrize("model_type", ["gpt2", "llama", "qwen2"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("tied", [False, True])
def test_merged_checkpoint_plain_hf_and_runtime_reload_r1_r2(tmp_path, model_type, dtype, tied):
    kwargs = (
        {"n_layer": 2, "n_head": 2, "n_embd": 16, "n_positions": 32}
        if model_type == "gpt2"
        else {
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "max_position_embeddings": 32,
        }
    )
    config = AutoConfig.for_model(
        model_type, vocab_size=16, tie_word_embeddings=tied, bos_token_id=1, eos_token_id=2, **kwargs
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).eval()
    source = tmp_path / "base"
    model.save_pretrained(source)
    save_tokenizer(source, 16)
    runtime = get_model_runtime()
    loaded = runtime.load(LoadModelRequest(checkpoint_path=str(source), dtype=dtype))
    edit(loaded)
    initial = (
        loaded.state_id,
        loaded.verify_state(),
        loaded.config.to_dict(),
        copy.deepcopy(loaded.tokenizer.init_kwargs),
    )
    source_files = tree(source)
    inputs = loaded.tokenizer("clean corrupt", return_tensors="pt")
    with torch.inference_mode():
        logits = loaded.module(**inputs, use_cache=False).logits.clone()
    saved = save_checkpoint(loaded.model_id, SaveCheckpointRequest(output_path="merged"))
    plain = AutoModelForCausalLM.from_pretrained(
        saved.output_path, local_files_only=True, trust_remote_code=False, dtype="auto", attn_implementation="eager"
    ).eval()
    # These fixtures deliberately use a generic fast tokenizer. AutoTokenizer in the
    # pinned HF version overrides that declaration for Qwen2 (also on the original base).
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        saved.output_path, local_files_only=True, trust_remote_code=False
    )
    assert torch.equal(tokenizer("clean corrupt", return_tensors="pt")["input_ids"], inputs["input_ids"])
    assert content_digest(plain) == saved.content_digest == loaded.verify_state()  # R1
    with torch.inference_mode():
        assert torch.equal(
            plain(**tokenizer("clean corrupt", return_tensors="pt"), use_cache=False).logits, logits
        )  # R2
    reloaded = runtime.load(LoadModelRequest(checkpoint_path=saved.output_path, dtype=dtype))
    assert reloaded.verify_state() == saved.content_digest
    assert reloaded.base_fingerprint == saved.content_digest
    assert reloaded.state_id != saved.state_id  # merged output is a new base; source lineage lives in the sidecar
    assert (loaded.state_id, loaded.verify_state(), loaded.config.to_dict(), loaded.tokenizer.init_kwargs) == initial
    assert tree(source) == source_files
    sidecar = json.loads((save_root() / "merged" / "weightforge.json").read_bytes())
    assert sidecar["source_state_id"] == saved.state_id
    assert sidecar["source_content_digest"] == saved.content_digest
    assert sidecar["base_fingerprint"] == loaded.base_fingerprint
    assert len(sidecar["patches"]) == 1
    assert sidecar["files"] == saved.files


def test_sharded_save_is_verified_and_reloadable(handle, monkeypatch):
    monkeypatch.setattr(get_settings(), "checkpoint_shard_bytes", 1024)
    saved = save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="sharded"))
    assert "model.safetensors.index.json" in saved.files
    loaded = get_model_runtime().load(LoadModelRequest(checkpoint_path=saved.output_path))
    assert loaded.verify_state() == handle.verify_state()


def test_delta_contains_only_touched_postimages_and_can_reconstruct_r1(handle):
    edit(handle, "transformer.wpe.weight", [1, 2])
    result = save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="delta", mode="delta"))
    values = load_file(save_root() / "delta" / "delta.safetensors")
    assert set(values) == {"lm_head.weight", "transformer.wpe.weight"}
    assert set(result.files) == {"delta.safetensors"}
    assert result.verification == "parameter_postimages_r1"
    baseline = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(handle.checkpoint_path)))
    with torch.no_grad():
        for name, value in values.items():
            assert torch.equal(value, handle.module.get_parameter(name))
            baseline.module.get_parameter(name).copy_(value)
    assert content_digest(baseline.module) == handle.verify_state()


def test_existing_directory_requires_explicit_overwrite_and_is_backed_up(handle):
    request = SaveCheckpointRequest(output_path="overwrite")
    first = save_checkpoint(handle.model_id, request)
    previous_files = tree(save_root() / "overwrite")
    edit(handle)
    with pytest.raises(Conflict, match="overwrite=true"):
        save_checkpoint(handle.model_id, request)
    assert tree(save_root() / "overwrite") == previous_files
    second = save_checkpoint(handle.model_id, request.model_copy(update={"overwrite": True}))
    assert second.previous_output_path
    from pathlib import Path

    assert tree(Path(second.previous_output_path)) == previous_files
    assert second.content_digest != first.content_digest
    loaded = get_model_runtime().load(LoadModelRequest(checkpoint_path=second.output_path))
    assert loaded.verify_state() == handle.verify_state()


def test_failed_publication_restores_previous_directory(handle, monkeypatch):
    from pathlib import Path

    request = SaveCheckpointRequest(output_path="kept", overwrite=True)
    save_checkpoint(handle.model_id, request)
    previous = tree(save_root() / "kept")
    rename = Path.rename

    def fail_staging(path, target):
        if path.name.startswith(".wf-save-"):
            raise OSError("Injected publication failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_staging)
    with pytest.raises(StateIntegrityError):
        save_checkpoint(handle.model_id, request)
    assert tree(save_root() / "kept") == previous
    assert not list(save_root().rglob(".wf-save-*"))
    handle.verify_state()


def test_corrupted_serialization_is_never_published(handle, monkeypatch):
    from safetensors.torch import load_file, save_file
    from transformers import PreTrainedModel

    save = PreTrainedModel.save_pretrained

    def corrupt(self, directory, **kwargs):
        save(self, directory, **kwargs)
        path = directory / "model.safetensors"
        tensors = load_file(path)
        tensors[next(iter(tensors))].add_(1)
        save_file(tensors, path, metadata={"format": "pt"})

    monkeypatch.setattr(PreTrainedModel, "save_pretrained", corrupt)
    with pytest.raises(StateIntegrityError, match="Serialized tensor differs"):
        save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="bad"))
    assert not (save_root() / "bad").exists()
    assert not list(save_root().glob(".wf-save-*"))
    handle.verify_state()


def test_save_cap_and_corruption_refuse_before_snapshot_or_publication(handle, monkeypatch):
    import weightforge.runtime.checkpoint_saves as saves

    monkeypatch.setattr(get_settings(), "max_checkpoint_save_bytes", 1)
    monkeypatch.setattr(saves, "_snapshot", lambda *args: pytest.fail("Oversized snapshot was allocated"))
    with pytest.raises(Invalid, match="byte budget"):
        save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="too-large"))
    with torch.no_grad():
        handle.module.lm_head.weight.add_(1)
    with pytest.raises(StateIntegrityError, match="Corrupted live parameter"):
        save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="corrupt"))
    assert not save_root().exists()


@pytest.mark.parametrize(
    "path",
    [
        "../../escape",
        "Z:\\elsewhere",
        "\\\\server\\share\\model",
        ".",
        ".locks",
        "a/../.previous-x",
        "CON",
        "NUL.txt",
        "COM1",
        "run.",
        "run ",
        "model:stream",
    ],
)
def test_unsafe_or_reserved_output_paths_are_refused(handle, path):
    with TestClient(app, headers=AUTH) as client:
        result = client.post(f"/api/v1/models/{handle.model_id}/save", json={"output_path": path})
    assert result.status_code == 400, result.text


def test_save_auth_schema_missing_and_loaded_source_overlap(handle):
    url = f"/api/v1/models/{handle.model_id}/save"
    with TestClient(app) as client:
        assert client.post(url, json={"output_path": "no-auth"}).status_code == 401
    with TestClient(app, headers=AUTH) as client:
        assert client.post(url, json={"output_path": "x", "overwrite": "true"}).status_code == 422
        assert client.post("/api/v1/models/missing/save", json={"output_path": "x"}).status_code == 404
        saved = client.post(url, json={"output_path": "active-source"})
        assert saved.status_code == 200, saved.text
        get_model_runtime().load(LoadModelRequest(checkpoint_path=saved.json()["output_path"]))
        assert client.post(url, json={"output_path": "active-source", "overwrite": True}).status_code == 409


def test_symlinked_save_root_cannot_escape_data_dir(handle, tmp_path):
    outside = tmp_path / "outside-save"
    outside.mkdir()
    root = get_settings().data_dir / "models" / "saved"
    root.parent.mkdir(parents=True, exist_ok=True)
    try:
        root.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink creation requires Developer Mode or elevation")
    with TestClient(app, headers=AUTH) as client:
        result = client.post(f"/api/v1/models/{handle.model_id}/save", json={"output_path": "escaped"})
    assert result.status_code == 400, result.text
    assert not list(outside.iterdir())


def test_empty_delta_and_mismatched_logical_journal_are_refused(handle):
    from weightforge.transforms.rollback_manager import get_rollback_manager

    clean = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(handle.checkpoint_path)))
    with pytest.raises(Invalid, match="no active touched"):
        save_checkpoint(clean.model_id, SaveCheckpointRequest(output_path="empty", mode="delta"))
    get_rollback_manager()._records[handle.model_id] = []
    with pytest.raises(StateIntegrityError, match="logical state"):
        save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="inconsistent"))
    assert not save_root().exists()


def test_delta_tied_parameter_is_stored_once_with_alias_evidence(tiny_gpt2):
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(tiny_gpt2.path)))
    edit(handle)
    saved = save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="tied-delta", mode="delta"))
    tensors = load_file(save_root() / "tied-delta" / "delta.safetensors")
    assert len(tensors) == 1
    sidecar = json.loads((save_root() / "tied-delta" / "weightforge.json").read_bytes())
    canonical = next(iter(tensors))
    assert "lm_head.weight" in sidecar["parameter_aliases"][canonical]
    assert "transformer.wte.weight" in sidecar["parameter_aliases"][canonical]
    assert saved.content_digest == handle.verify_state()


def test_loaded_source_parent_and_child_cannot_be_replaced(handle):
    result = save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="group/source"))
    get_model_runtime().load(LoadModelRequest(checkpoint_path=result.output_path))
    before = tree(save_root() / "group")
    for destination in ("group", "group/source/child"):
        with pytest.raises(Conflict, match="overlaps"):
            save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path=destination, overwrite=True))
    assert tree(save_root() / "group") == before


@pytest.mark.parametrize("suffix", [".", " "])
def test_existing_directory_aliases_are_rejected_before_normalization(handle, suffix):
    saved = save_checkpoint(handle.model_id, SaveCheckpointRequest(output_path="existing"))
    before = tree(save_root() / "existing")
    with TestClient(app, headers=AUTH) as client:
        response = client.post(
            f"/api/v1/models/{handle.model_id}/save", json={"output_path": "existing" + suffix, "overwrite": True}
        )
    assert response.status_code == 400, response.text
    assert tree(save_root() / "existing") == before
    assert not list(save_root().glob(".previous-*"))
    assert saved.content_digest == handle.verify_state()


def test_overlong_folder_component_is_rejected_before_snapshot_allocation(handle, monkeypatch):
    import weightforge.runtime.checkpoint_saves as saves

    monkeypatch.setattr(saves, "_snapshot", lambda *args: pytest.fail("Invalid path allocated a checkpoint snapshot"))
    with TestClient(app, headers=AUTH) as client:
        response = client.post(f"/api/v1/models/{handle.model_id}/save", json={"output_path": "x" * 256})
    assert response.status_code == 400, response.text
