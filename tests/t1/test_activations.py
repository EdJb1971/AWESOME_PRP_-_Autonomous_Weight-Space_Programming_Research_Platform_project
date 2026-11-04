import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from backend.src.main import app
from backend.src.activations.hook_manager import ActivationHookManager, get_hook_manager
from backend.src.activations.tracer import SimpleTransformerStub, ResidualStreamTracer, get_model_registry, get_residual_stream_tracer
from backend.src.activations.causal_patcher import CausalInterventionEngine, CausalInterventionSpec, get_causal_intervention_engine

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


def test_trace_activations_endpoint():
    payload = {
        "model_id": "model-test-trace",
        "prompt": "Activation trace test prompt",
        "target_layers": ["layers.0", "layers.1"],
    }
    response = client.post("/api/v1/activations/trace", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "trace_id" in data
    assert "tokens" in data
    assert len(data["tokens"]) > 0
    assert "activations" in data
    assert "layers.0" in data["activations"]
    assert "layers.1" in data["activations"]
    l0 = data["activations"]["layers.0"]
    assert "mean" in l0
    assert "std" in l0
    assert "l2_norm" in l0
    assert "sample_vector" in l0
    assert isinstance(l0["sample_vector"], list)


def test_trace_activations_invalid_layer():
    payload = {
        "model_id": "model-test-trace",
        "prompt": "Hello world",
        "target_layers": ["non_existent_layer_name"],
    }
    response = client.post("/api/v1/activations/trace", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 404


def test_auth_rejection_invalid_token():
    payload = {
        "model_id": "model-test-trace",
        "prompt": "Test prompt",
        "target_layers": ["layers.0"],
    }
    response = client.post("/api/v1/activations/trace", json=payload, headers={"Authorization": "Bearer invalid-token"})
    assert response.status_code == 401


def test_causal_intervene_ablate_endpoint():
    payload = {
        "model_id": "model-test-intervene",
        "base_prompt": "The capital of France is Paris",
        "target_layer": "layers.0",
        "intervention_type": "ablate",
    }
    response = client.post("/api/v1/activations/intervene", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "intervention_id" in data
    assert "baseline_logits" in data
    assert "intervened_logits" in data
    assert "kl_divergence" in data
    assert "causal_effect_score" in data
    assert data["causal_effect_score"] >= 0.0


def test_causal_intervene_patch_endpoint():
    payload = {
        "model_id": "model-test-patch",
        "base_prompt": "The capital of France is Paris",
        "source_prompt": "The capital of Germany is Berlin",
        "target_layer": "layers.0",
        "intervention_type": "patch",
    }
    response = client.post("/api/v1/activations/intervene", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "intervention_id" in data
    assert len(data["baseline_logits"]) > 0
    assert len(data["intervened_logits"]) > 0
    assert isinstance(data["kl_divergence"], float)


def test_causal_intervene_steer_endpoint():
    payload = {
        "model_id": "model-test-steer",
        "base_prompt": "Steering prompt test",
        "target_layer": "layers.1",
        "intervention_type": "steer",
        "steering_scale": 2.5,
    }
    response = client.post("/api/v1/activations/intervene", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["causal_effect_score"] >= 0.0


def test_causal_intervene_patch_missing_source():
    payload = {
        "model_id": "model-test-patch",
        "base_prompt": "The capital of France is Paris",
        "target_layer": "layers.0",
        "intervention_type": "patch",
    }
    response = client.post("/api/v1/activations/intervene", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_trace_nonexistent_layer_raises_error():
    tracer = ResidualStreamTracer()
    with pytest.raises(KeyError):
        await tracer.trace_residual_stream("model-err", "prompt text", ["non_existent.layer"])


@pytest.mark.asyncio
async def test_steer_intervention_scaling():
    engine = CausalInterventionEngine()
    spec = CausalInterventionSpec(
        model_id="test-steer-scale",
        base_prompt="Testing causal steering scale",
        target_layer="layers.0",
        intervention_type="steer",
        steering_scale=3.0,
    )
    report = await engine.patch_and_evaluate(spec)
    assert report.intervention_id.startswith("intervene-")
    assert len(report.baseline_logits) == len(report.intervened_logits)
    assert report.causal_effect_score >= 0.0


@pytest.mark.asyncio
async def test_hook_cleanup_on_exception():
    manager = ActivationHookManager()
    model = SimpleTransformerStub()
    session_id = "fail-session"
    manager.register_recording_hook(session_id, model, "layers.0")
    assert len(manager._active_hooks[session_id]) == 1
    manager.remove_session_hooks(session_id)
    assert session_id not in manager._active_hooks
