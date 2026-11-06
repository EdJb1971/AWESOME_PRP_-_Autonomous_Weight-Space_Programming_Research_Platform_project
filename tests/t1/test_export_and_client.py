"""Unavailable export boundaries and the supported Python client workflow."""

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.client import WeightForgeClient
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.core.errors import NotImplemented as FeatureUnavailable
from weightforge.hardware.format_converter import get_format_adapter
from weightforge.hardware.schemas import ExportSpec
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime


def _save_toy_under_models_dir(name: str = "s81-toy-gpt2") -> str:
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name
    analytic_gpt2().save_pretrained(dest)
    save_tokenizer(dest, 16)
    return name


@pytest.mark.parametrize("format_name", ["gguf", "ollama"])
@pytest.mark.parametrize("quant", ["F32", "F16", "Q8_0"])
def test_export_refused_without_artifacts_or_weight_changes(format_name: str, quant: str, monkeypatch):
    wf = WeightForgeClient(app=app)
    handle_name = _save_toy_under_models_dir(f"gguf-{quant}-toy")
    model = wf.load_model(handle_name)

    settings = get_settings()

    def unexpected_process(*args, **kwargs):
        pytest.fail("Unavailable export must not launch an external process")

    with TestClient(app, headers={"Authorization": f"Bearer {get_auth_token()}"}) as client:
        before_files = set(settings.data_dir.rglob("*"))
        monkeypatch.setattr("subprocess.run", unexpected_process)
        response = client.post(
            "/api/v1/models/export",
            json={
                "model_id": model.model_id,
                "target_format": format_name,
                "quantization": quant,
                "run_ollama_create": True,
            },
        )
        assert response.status_code == 501
        assert "independent runtime" in response.json()["detail"]
        assert set(settings.data_dir.rglob("*")) == before_files
    handle = get_model_runtime().get(model.model_id)
    assert handle.verify_state("full") == model.content_digest


@pytest.mark.asyncio
async def test_direct_export_service_also_refuses_without_writing():
    wf = WeightForgeClient(app=app)
    model = wf.load_model(_save_toy_under_models_dir())
    with pytest.raises(FeatureUnavailable):
        await get_format_adapter().export_checkpoint(
            model.model_id, ExportSpec(model_id=model.model_id, target_format="gguf")
        )
    assert not get_settings().exports_dir.exists()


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
