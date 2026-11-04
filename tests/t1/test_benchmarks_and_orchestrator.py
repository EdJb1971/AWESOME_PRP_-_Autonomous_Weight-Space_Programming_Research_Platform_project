import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from weightforge.benchmarks.leakage_guard import get_leakage_guard
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.main import app

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def registered_model(tmp_path):
    loader = get_tensor_loader()
    model_file = tmp_path / "bench_model.safetensors"
    w = torch.randn(8, 8, dtype=torch.float32)
    b = torch.zeros(8, dtype=torch.float32)
    save_file({"layer1.weight": w, "layer1.bias": b}, str(model_file))
    model_id = "test-bench-model"
    loader.register_model_checkpoint(model_id, str(model_file))
    return model_id


def test_agent_session_creation():
    payload = {
        "hypothesis": "Sparse modifications to layer 1 enhance accuracy without regression",
        "model_id": "model-test-agent",
        "max_tool_calls": 5,
        "max_token_budget": 4000,
    }
    response = client.post("/api/v1/agent/session", json=payload, headers=AUTH_HEADERS)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "session_id" in data
    assert data["session_id"].startswith("sess-")
    assert data["status"] == "active"
    assert data["remaining_calls"] == 5
    assert "created_at" in data


def test_agent_tool_calling_and_lineage(registered_model):
    model_id = registered_model
    # 1. Create session
    sess_resp = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Test tool lineage", "model_id": model_id, "max_tool_calls": 10},
        headers=AUTH_HEADERS,
    )
    session_id = sess_resp.json()["session_id"]

    # 2. Inspect tensor via agent
    tool_payload = {
        "session_id": session_id,
        "tool_name": "inspect_tensor",
        "tool_arguments": {
            "model_id": model_id,
            "tensor_name": "layer1.weight",
            "max_singular_values": 4,
        },
    }
    tool_resp = client.post("/api/v1/agent/tool_call", json=tool_payload, headers=AUTH_HEADERS)
    assert tool_resp.status_code == 200, tool_resp.text
    tool_data = tool_resp.json()
    assert "call_id" in tool_data
    assert tool_data["tool_name"] == "inspect_tensor"
    assert "output" in tool_data
    assert tool_data["budget_spent"]["tool_calls_remaining"] == 9

    # 3. Apply patch via agent
    patch_tool = {
        "session_id": session_id,
        "tool_name": "apply_patch",
        "tool_arguments": {
            "model_id": model_id,
            "target_layer": "layer1.weight",
            "transform_type": "DIRECT_WSP",
            "operation": "sparse_edit",
            "indices": [[0, 0]],
            "values": [0.2],
            "max_delta_l2": 1.0,
        },
    }
    patch_resp = client.post("/api/v1/agent/tool_call", json=patch_tool, headers=AUTH_HEADERS)
    assert patch_resp.status_code == 200, patch_resp.text
    patch_id = patch_resp.json()["output"]["patch_id"]
    assert patch_resp.json()["budget_spent"]["tool_calls_remaining"] == 8

    # 4. Run benchmark via agent
    bench_tool = {
        "session_id": session_id,
        "tool_name": "run_benchmark",
        "tool_arguments": {
            "model_id": model_id,
            "patch_id": patch_id,
            "benchmark_suite": "synthetic-eval",
            "split": "val",
        },
    }
    bench_resp = client.post("/api/v1/agent/tool_call", json=bench_tool, headers=AUTH_HEADERS)
    assert bench_resp.status_code == 501, bench_resp.text
    assert bench_resp.json()["code"] == "not_implemented"

    # 5. Fetch experiment lineage
    lineage_resp = client.get(f"/api/v1/experiments/{session_id}/lineage", headers=AUTH_HEADERS)
    assert lineage_resp.status_code == 200, lineage_resp.text
    lineage_data = lineage_resp.json()
    assert lineage_data["session_id"] == session_id
    assert len(lineage_data["steps"]) == 3
    step_actions = [s["action"] for s in lineage_data["steps"]]
    assert "inspect_tensor" in step_actions
    assert "apply_patch" in step_actions
    assert "run_benchmark:error" in step_actions


def test_agent_budget_exhaustion(registered_model):
    model_id = registered_model
    sess_resp = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Budget exhaustion test", "model_id": model_id, "max_tool_calls": 1},
        headers=AUTH_HEADERS,
    )
    session_id = sess_resp.json()["session_id"]

    # Call 1: succeeds
    tool_payload = {
        "session_id": session_id,
        "tool_name": "inspect_tensor",
        "tool_arguments": {
            "model_id": model_id,
            "tensor_name": "layer1.weight",
        },
    }
    call1 = client.post("/api/v1/agent/tool_call", json=tool_payload, headers=AUTH_HEADERS)
    assert call1.status_code == 200
    assert call1.json()["budget_spent"]["tool_calls_remaining"] == 0

    # Call 2: fails with 403 Forbidden due to persisted budget depletion
    call2 = client.post("/api/v1/agent/tool_call", json=tool_payload, headers=AUTH_HEADERS)
    assert call2.status_code == 403
    assert "exhausted" in call2.text.lower() or "budget" in call2.text.lower()


def test_leakage_guard_sanitizer():
    guard = get_leakage_guard()
    polluted = {
        "score": 0.95,
        "labels": ["positive", "negative"],
        "ground_truth": {"correct": "yes"},
        "target_labels": [1, 0, 1],
        "expected_test_output": 99,
        "nested": {
            "accuracy": 0.9,
            "answer": "42",
        },
    }
    sanitized = guard.sanitize_agent_payload(polluted)
    assert "labels" not in sanitized
    assert "ground_truth" not in sanitized
    assert "target_labels" not in sanitized
    assert "expected_test_output" not in sanitized
    assert "answer" not in sanitized["nested"]
    assert sanitized["score"] == 0.95
    assert sanitized["nested"]["accuracy"] == 0.9
