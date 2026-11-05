"""Tests for Phase 8: Real GGUF export (8.1), Ollama export (8.2), and WeightForgeClient scripting API (8.3)."""

from pathlib import Path

import pytest

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.client import WeightForgeClient
from weightforge.config import get_settings
from weightforge.hardware.format_converter import read_gguf_file
from weightforge.main import app


def _save_toy_under_models_dir(name: str = "s81-toy-gpt2") -> str:
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name
    analytic_gpt2().save_pretrained(dest)
    save_tokenizer(dest, 16)
    return name


@pytest.mark.parametrize("quant", ["F32", "F16", "Q8_0"])
def test_gguf_export_writes_valid_gguf_v3_and_verifies_r3_parity(quant: str):
    """Slice 8.1: exported GGUF file of a toy model loads in GGUF reader, unquantised parity reaches R3 (fp16 tolerance),
    and output path is confined by safe_path().
    """
    wf = WeightForgeClient(app=app)
    handle_name = _save_toy_under_models_dir(f"gguf-{quant}-toy")
    model = wf.load_model(handle_name)

    exported = wf.export_model(
        model.model_id,
        target_format="gguf",
        quantization=quant,
        parity_tolerance=1e-2,
        output_name=f"toy-{quant.lower()}",
        prompts=["clean", "clean corrupt"],
    )
    assert exported.verified is True
    assert exported.parity.passed is True
    assert exported.parity.top1_agreement == 1.0
    if quant in {"F32", "F16"}:
        assert exported.parity.reproducibility_level in {"R2", "R3"}
        assert exported.parity.max_abs_logit_delta <= 1e-2

    gguf_path = Path(exported.gguf_path)
    assert gguf_path.is_file()
    assert gguf_path.parent == get_settings().exports_dir.resolve()

    meta, tensors = read_gguf_file(gguf_path)
    assert meta["general.architecture"] == "gpt2"
    assert meta["weightforge.state_id"] == model.state_id
    assert meta["weightforge.content_digest"] == model.content_digest
    assert "lm_head.weight" in tensors


def test_ollama_export_generates_modelfile_pointing_at_real_gguf():
    """Slice 8.2: Ollama export generates a Modelfile pointing at the real verified GGUF."""
    wf = WeightForgeClient(app=app)
    handle_name = _save_toy_under_models_dir("ollama-toy")
    model = wf.load_model(handle_name)

    exported = wf.export_model(
        model.model_id,
        target_format="ollama",
        quantization="F16",
        output_name="ollama-toy-f16",
    )
    assert exported.target_format == "ollama"
    assert exported.verified is True
    assert exported.modelfile_path is not None
    assert exported.modelfile_content is not None
    assert "FROM ollama-toy-f16.gguf" in exported.modelfile_content
    assert Path(exported.modelfile_path).is_file()
    assert Path(exported.gguf_path).is_file()


def test_python_client_package_end_to_end_notebook_workflow():
    """Slice 8.3: WeightForgeClient supports full notebook research workflow."""
    wf = WeightForgeClient(app=app)
    res = wf.system_resources()
    assert res.ram_ceiling_mb > 0

    handle_name = _save_toy_under_models_dir("client-workflow-toy")
    model = wf.load_model(handle_name)
    assert any(m.model_id == model.model_id for m in wf.list_models())

    struct = wf.model_structure(model.model_id)
    assert len(struct.modules) > 0
    assert len(struct.parameters) > 0

    spec_summary = wf.inspect_tensor(model.model_id, "lm_head.weight", max_singular_values=4)
    assert spec_summary.tensor_name == "lm_head.weight"

    trace = wf.trace_tokens(
        model.model_id,
        prompts=["clean"],
        hook_points=["blocks[0].resid_post", "blocks[1].resid_post"],
        include_logit_lens=True,
    )
    assert len(trace.logit_lens) == 2

    intervention = wf.intervene(
        model.model_id,
        {
            "operation": "zero",
            "prompt": "clean",
            "hook_point": "blocks[1].resid_post",
            "target_token": "target",
        },
    )
    assert intervention.operation == "zero"

    patch = wf.apply_patch(
        {
            "model_id": model.model_id,
            "target_layer": "lm_head.weight",
            "operation": "sparse_edit",
            "indices": [[6, 0]],
            "values": [0.2],
        }
    )
    assert patch.committed is True
    assert patch.patch_id is not None
    assert len(wf.patch_stack(model.model_id).patches) == 1

    rev = wf.revert_patch(model.model_id, patch.patch_id)
    assert rev.restores_original_baseline is True
    assert wf.unload_model(model.model_id).unloaded is True
