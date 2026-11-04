import math

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.core.errors import Invalid
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.runtime.structure import ModuleTraceRequest, model_structure, trace_module

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def planted(tmp_path):
    path = tmp_path / "planted"
    analytic_gpt2("planted").save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))


@pytest.mark.parametrize("fixture_name", ["tiny_gpt2", "planted"])
def test_parameter_owners_and_canonical_hooks(request, fixture_name):
    fixture = request.getfixturevalue(fixture_name)
    handle = (
        fixture
        if fixture_name == "planted"
        else get_model_runtime().load(LoadModelRequest(checkpoint_path=str(fixture.path)))
    )
    with TestClient(app, headers=AUTH) as client:
        response = client.get(f"/api/v1/models/{handle.model_id}/structure")
        assert response.status_code == 200
        data = response.json()
    assert data["state_id"] == handle.state_id
    assert data["content_digest"] == handle.base_fingerprint
    module_paths = {module["path"] for module in data["modules"]}
    for parameter in data["parameters"]:
        assert parameter["owner_module"] in module_paths
        owner = handle.module.get_submodule(parameter["owner_module"])
        assert owner.get_parameter(parameter["name"].split(".")[-1]) is handle.module.get_parameter(parameter["name"])
    seen = {name for module in data["modules"] for name in module["hook_points"]}
    assert seen == set(handle.adapter.hook_points(handle.config))


def test_actual_pre_and_post_block_measurements(planted):
    pre = trace_module(planted.model_id, ModuleTraceRequest(prompt="clean corrupt", hook_point="blocks[1].resid_pre"))
    post = trace_module(planted.model_id, ModuleTraceRequest(prompt="clean corrupt", hook_point="blocks[1].resid_post"))
    assert pre.hook_kind == "pre" and post.hook_kind == "post"
    assert pre.module_path == post.module_path == "transformer.h.1"
    assert pre.token_ids == post.token_ids == [4, 5]
    assert pre.shape == post.shape == [1, 2, 8]
    assert pre.l2_norm == 2
    assert post.l2_norm == pytest.approx(math.sqrt(20))
    assert pre.state_id == post.state_id == planted.state_id
    assert pre.content_digest == post.content_digest == planted.base_fingerprint
    assert not planted.module.transformer.h[1]._forward_hooks
    assert not planted.module.transformer.h[1]._forward_pre_hooks


@pytest.mark.parametrize(
    "body,status",
    [
        ({"prompt": "clean", "hook_point": "missing"}, 404),
        ({"prompt": " ", "hook_point": "embed"}, 400),
        ({"prompt": "clean " * 33, "hook_point": "embed"}, 400),
        ({"prompt": "x" * 4097, "hook_point": "embed"}, 422),
    ],
)
def test_trace_input_bounds(planted, body, status):
    with TestClient(app, headers=AUTH) as client:
        response = client.post(f"/api/v1/models/{planted.model_id}/trace", json=body)
        assert response.status_code == status
    assert not planted.module.transformer.wte._forward_hooks


def test_hook_cleanup_on_forward_error(planted, monkeypatch):
    def broken(**kwargs):
        raise RuntimeError("test failure")

    monkeypatch.setattr(planted.module, "forward", broken)
    with pytest.raises(RuntimeError, match="test failure"):
        trace_module(planted.model_id, ModuleTraceRequest(prompt="clean", hook_point="blocks[1].resid_pre"))
    assert not planted.module.transformer.h[1]._forward_pre_hooks


def test_nonfinite_activations_refused(planted):
    module = planted.module.transformer.wte
    hook = module.register_forward_hook(lambda _, __, output: output * float("nan"))
    try:
        with pytest.raises(Invalid, match="Non-finite"):
            trace_module(planted.model_id, ModuleTraceRequest(prompt="clean", hook_point="embed"))
    finally:
        hook.remove()


def test_tied_parameter_ownership(tiny_gpt2):
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(tiny_gpt2.path)))
    structure = model_structure(handle.model_id)
    head = next(p for p in structure.parameters if p.name == "lm_head.weight")
    assert head.owner_module == "lm_head"
    assert head.tied_to == "transformer.wte.weight"
