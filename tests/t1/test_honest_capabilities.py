"""Unavailable features never fabricate results or create output artifacts."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from weightforge.activations.hook_manager import get_hook_manager
from weightforge.activations.tracer import encode_toy_tokens, get_model_registry, get_residual_stream_tracer
from weightforge.core.errors import Invalid
from weightforge.core.singletons import reset_singletons
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.main import app

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}
client = TestClient(app)


@pytest.mark.parametrize("model_id", ["missing", "registered"])
@pytest.mark.parametrize("format_name", ["gguf", "ollama"])
def test_export_501_leaves_no_artifacts_or_weight_changes(isolated_backend, model_id, format_name):
    loader = get_tensor_loader()
    if model_id == "registered":
        loader.register_in_memory_model(model_id, {"w": torch.ones(2, 2)})
    response = client.post(
        "/api/v1/models/export", json={"model_id": model_id, "target_format": format_name}, headers=AUTH
    )
    assert response.status_code == 501, response.text
    assert response.json()["code"] == "not_implemented"
    assert not (isolated_backend / "exports").exists()
    assert not (isolated_backend / "weightforge.db").exists()
    if model_id == "registered":
        assert torch.equal(loader.load_tensor_slice(model_id, "w"), torch.ones(2, 2))


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("registered", [False, True])
def test_benchmark_501_never_scores_or_counts_exposure(isolated_backend, split, registered):
    loader = get_tensor_loader()
    if registered:
        loader.register_in_memory_model("m", {"w": torch.ones(2, 2)})
    response = client.post(
        "/api/v1/benchmarks/run",
        headers=AUTH,
        json={
            "model_id": "m",
            "patch_id": "nonexistent",
            "benchmark_suite": "anything",
            "split": split,
        },
    )
    assert response.status_code == 501, response.text
    assert set(response.json()) == {"detail", "code", "request_id"}
    assert not (isolated_backend / "test.db").exists()
    if registered:
        assert torch.equal(loader.load_tensor_slice("m", "w"), torch.ones(2, 2))


@pytest.mark.parametrize("operation", ["trace", "intervene"])
def test_unknown_ids_never_allocate_a_model(operation):
    for index in range(8):
        payload = {"model_id": f"unknown-{index}"}
        payload.update(
            {"prompt": "hello", "target_layers": ["layers.0"]}
            if operation == "trace"
            else {"base_prompt": "hello", "target_layer": "layers.0", "intervention_type": "ablate"}
        )
        response = client.post(f"/api/v1/activations/{operation}", json=payload, headers=AUTH)
        assert response.status_code == 404, response.text
    assert get_model_registry()._models == {}
    assert get_hook_manager()._active_hooks == {}


def test_checkpoint_registration_does_not_enable_stub_inference():
    get_tensor_loader().register_in_memory_model("weights", {"w": torch.ones(2, 2)})
    response = client.post(
        "/api/v1/activations/trace",
        headers=AUTH,
        json={"model_id": "weights", "prompt": "hello", "target_layers": ["layers.0"]},
    )
    assert response.status_code == 404
    assert get_model_registry().get_model("weights") is None


def test_known_non_toy_module_never_uses_a_hash_tokenizer():
    get_model_registry().register_model("real", torch.nn.Linear(2, 2))
    response = client.post(
        "/api/v1/activations/trace",
        headers=AUTH,
        json={"model_id": "real", "prompt": "hello", "target_layers": ["weight"]},
    )
    assert response.status_code == 501


async def test_toy_is_opt_in_measured_and_preserves_rng():
    torch.manual_seed(123)
    before = torch.random.get_rng_state().clone()
    first = await get_residual_stream_tracer().trace_residual_stream("toy", "hello world", ["layers.0"])
    assert torch.equal(before, torch.random.get_rng_state())
    assert first.execution_kind == "toy_demo" and first.model_id == "toy"
    model = get_model_registry().get_model("toy")
    with torch.no_grad():
        output = model.layers[0](model.embedding(encode_toy_tokens(["hello", "world"])))
    assert first.activations["layers.0"].l2_norm == round(torch.norm(output).item(), 4)
    reset_singletons()
    replay = await get_residual_stream_tracer().trace_residual_stream("toy", "hello world", ["layers.0"])
    # Repeatability of rounded demo statistics only; not a platform state-replay guarantee.
    assert first.activations == replay.activations


def test_toy_namespace_is_reserved_for_the_demo(tmp_path):
    with pytest.raises(Invalid, match="reserved"):
        get_tensor_loader().register_in_memory_model("toy", {"w": torch.ones(2, 2)})
    with pytest.raises(Invalid, match="reserved"):
        get_tensor_loader().register_model_checkpoint("toy", str(tmp_path))


@pytest.mark.parametrize(
    "payload,status",
    [
        ({"model_id": "toy", "prompt": "x " * 257, "target_layers": ["layers.0"]}, 400),
        ({"model_id": "toy", "prompt": "x" * 4097, "target_layers": ["layers.0"]}, 422),
        ({"model_id": "toy", "prompt": "hello", "target_layers": ["layers.0"] * 17}, 422),
    ],
)
def test_toy_inputs_are_bounded(payload, status):
    response = client.post("/api/v1/activations/trace", headers=AUTH, json=payload)
    assert response.status_code == status
    assert get_hook_manager()._active_hooks == {}


def test_dispatcher_cannot_bypass_toy_trace_limits():
    created = client.post("/api/v1/agent/session", headers=AUTH, json={"model_id": "toy", "hypothesis": "input limits"})
    assert created.status_code == 200
    response = client.post(
        "/api/v1/agent/tool_call",
        headers=AUTH,
        json={
            "session_id": created.json()["session_id"],
            "tool_name": "trace_activations",
            "tool_arguments": {"model_id": "toy", "prompt": "hello", "target_layers": ["layers.0"] * 17},
        },
    )
    assert response.status_code == 400
    assert get_model_registry()._models == {}
    assert get_hook_manager()._active_hooks == {}


def test_mismatched_toy_donor_is_rejected_and_hooks_removed():
    response = client.post(
        "/api/v1/activations/intervene",
        headers=AUTH,
        json={
            "model_id": "toy",
            "base_prompt": "two tokens",
            "source_prompt": "one",
            "target_layer": "layers.0",
            "intervention_type": "patch",
        },
    )
    assert response.status_code == 400
    assert get_hook_manager()._active_hooks == {}


@pytest.mark.parametrize("scale", ["NaN", "Infinity", "-Infinity", "1000"])
def test_non_finite_or_excessive_toy_scaling_is_rejected(scale):
    body = (
        '{"model_id":"toy","base_prompt":"hello","target_layer":"layers.0","intervention_type":"steer","steering_scale":'
        + scale
        + "}"
    )
    response = client.post(
        "/api/v1/activations/intervene", headers={**AUTH, "Content-Type": "application/json"}, content=body
    )
    assert response.status_code == 422, response.text
    assert all(set(error) == {"loc", "msg", "type"} for error in response.json()["detail"])
    assert get_model_registry()._models == {}


def test_openapi_advertises_only_error_responses_for_unavailable_features():
    schema = app.openapi()
    for path in ["/api/v1/models/export", "/api/v1/benchmarks/run", "/api/v1/catalog/register"]:
        responses = schema["paths"][path]["post"]["responses"]
        assert not any(code.startswith("2") for code in responses)
        assert responses["501"]["content"]["application/json"]["schema"]["$ref"].endswith("ErrorResponse")
    assert "BenchmarkEvaluationResult" not in schema["components"]["schemas"]


def test_original_generated_documents_are_archived():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for name in ["ARCHITECTURE.json", "CONTRACTS.json", "BUILD_REPORT.json"]:
        assert not (root / name).exists()
        assert isinstance(json.loads((root / "docs/generated" / name).read_text()), dict)
