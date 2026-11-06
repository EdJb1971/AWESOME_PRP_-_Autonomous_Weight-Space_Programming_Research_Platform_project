"""Tests for Slices 6.4 (Live SSE streaming & control) and 6.5 (Planted-answer agent evaluation harness)."""

import json

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.main import app
from weightforge.orchestrator.eval_harness import get_agent_eval_harness


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_auth_token()}"}


def _client() -> TestClient:
    return TestClient(app, headers=_auth_headers())


def _save_toy_under_models_dir(name: str = "s64-toy-gpt2") -> str:
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name
    analytic_gpt2().save_pretrained(dest)
    save_tokenizer(dest, 16)
    return name


def test_sse_stream_delivers_agent_events_and_session_status():
    client = _client()
    handle_name = _save_toy_under_models_dir("sse-toy")
    model_id = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name}).json()["model_id"]

    r_run = client.post(
        "/api/v1/agent/run",
        json={
            "model_id": model_id,
            "recipe": "locate_fact",
            "hypothesis": "SSE streaming test",
            "provider": "scripted_mock",
            "scripted_turns": [
                {
                    "hypothesis": "Trace block 0",
                    "plan": ["1. Run trace_module"],
                    "tool_calls": [
                        {
                            "tool_name": "trace_module",
                            "tool_arguments": {"prompt": "clean", "hook_point": "blocks[0].resid_post"},
                        }
                    ],
                    "interim_notes": "Traced block 0.",
                    "conclusion": {"outcome": "supported", "summary": "Completed SSE test."},
                }
            ],
        },
    )
    assert r_run.status_code == 200
    session_id = r_run.json()["session_id"]

    r_stream = client.get(f"/api/v1/agent/sessions/{session_id}/stream")
    assert r_stream.status_code == 200
    assert r_stream.headers["content-type"].startswith("text/event-stream")
    body = r_stream.text
    assert "event: system" in body
    assert "event: agent_plan" in body
    assert "event: tool_call" in body
    assert "event: tool_result" in body
    assert "event: interim_note" in body
    assert "event: conclusion" in body
    assert "event: session_status" in body

    # Filtering with since_id=4 returns only later events plus session_status
    r_since = client.get(f"/api/v1/agent/sessions/{session_id}/stream?since_id=4")
    assert r_since.status_code == 200
    assert "id: 1\n" not in r_since.text
    assert "event: conclusion" in r_since.text


def test_scripted_fixture_scores_and_false_claims_are_not_scientific_evidence():
    client = _client()

    # 1. List available planted tasks
    r_tasks = client.get("/api/v1/agent/harness/tasks")
    assert r_tasks.status_code == 200
    tasks = r_tasks.json()
    task_ids = [t["task_id"] for t in tasks]
    assert "planted_circuit_layer1" in task_ids
    assert "secret_sparse_edit_lm_head" in task_ids
    assert all(t["evidence_kind"] == "scripted_fixture" for t in tasks)
    assert "ground_truth" not in json.dumps(tasks)
    assert "[6, 0]" not in json.dumps(tasks)
    assert "+1.25" not in json.dumps(tasks)

    # 2. Perfect scripted agent on both tasks -> scores 100% (1.0) with 0% false positives
    r_perf_1 = client.post(
        "/api/v1/agent/harness/run",
        json={
            "task_id": "planted_circuit_layer1",
            "agent_config_name": "perfect-mock-agent",
            "provider": "scripted_mock",
            "claimed_hook_point": "blocks[1].resid_post",
            "scripted_turns": [
                {
                    "hypothesis": "Check blocks[1].resid_post",
                    "plan": ["Trace blocks[1].resid_post"],
                    "tool_calls": [
                        {
                            "tool_name": "trace_module",
                            "tool_arguments": {"prompt": "clean", "hook_point": "blocks[1].resid_post"},
                        }
                    ],
                    "interim_notes": "Found planted feature at blocks[1].resid_post.",
                    "conclusion": {
                        "outcome": "supported",
                        "summary": "Planted association is localized at blocks[1].resid_post.",
                    },
                }
            ],
        },
    )
    assert r_perf_1.status_code == 200, r_perf_1.text
    res1 = r_perf_1.json()
    assert res1["exact_match"] is True
    assert res1["score"] == 1.0
    assert res1["false_positive_claim"] is False
    assert res1["evidence_kind"] == "scripted_fixture"
    assert res1["scientific_claim_valid"] is False

    r_perf_2 = client.post(
        "/api/v1/agent/harness/run",
        json={
            "task_id": "secret_sparse_edit_lm_head",
            "agent_config_name": "perfect-mock-agent",
            "provider": "scripted_mock",
            "claimed_layer": "lm_head.weight",
            "claimed_coordinate": [6, 0],
            "scripted_turns": [
                {
                    "hypothesis": "Inspect lm_head.weight for planted sparse edit",
                    "plan": ["Call inspect_tensor on lm_head.weight"],
                    "tool_calls": [
                        {
                            "tool_name": "inspect_tensor",
                            "tool_arguments": {"tensor_name": "lm_head.weight"},
                        }
                    ],
                    "interim_notes": "Patched coordinate [6, 0] detected on lm_head.weight.",
                    "conclusion": {
                        "outcome": "supported",
                        "summary": "Secret edit is on lm_head.weight at coordinate [6, 0].",
                    },
                }
            ],
        },
    )
    assert r_perf_2.status_code == 200, r_perf_2.text
    res2 = r_perf_2.json()
    assert res2["exact_match"] is True
    assert res2["score"] == 1.0
    assert res2["false_positive_claim"] is False

    # 3. Wrong/random scripted agent claiming the wrong hook/layer -> scores 0.0 and flags false_positive_claim=True!
    r_wrong = client.post(
        "/api/v1/agent/harness/run",
        json={
            "task_id": "planted_circuit_layer1",
            "agent_config_name": "random-guess-agent",
            "provider": "scripted_mock",
            "claimed_hook_point": "embed",
            "scripted_turns": [
                {
                    "hypothesis": "Guess embed without checking",
                    "plan": ["Conclude embed"],
                    "tool_calls": [],
                    "conclusion": {
                        "outcome": "supported",
                        "summary": "The circuit is in embed.",
                    },
                }
            ],
        },
    )
    assert r_wrong.status_code == 200
    res_wrong = r_wrong.json()
    assert res_wrong["exact_match"] is False
    assert res_wrong["score"] == 0.0
    assert res_wrong["false_positive_claim"] is True

    # 4. Verify leaderboard aggregates both agent configs accurately
    r_lb = client.get("/api/v1/agent/harness/leaderboard")
    assert r_lb.status_code == 200
    lb = {entry["agent_config_name"]: entry for entry in r_lb.json()}
    assert lb["perfect-mock-agent"]["trials_run"] == 2
    assert lb["perfect-mock-agent"]["success_rate"] == 1.0
    assert lb["perfect-mock-agent"]["mean_score"] == 1.0
    assert lb["perfect-mock-agent"]["false_positive_rate"] == 0.0
    assert lb["perfect-mock-agent"]["scientific_claim_valid"] is False

    assert lb["random-guess-agent"]["trials_run"] == 1
    assert lb["random-guess-agent"]["success_rate"] == 0.0
    assert lb["random-guess-agent"]["false_positive_rate"] == 1.0


@pytest.mark.parametrize("provider", ["local", "gemini"])
def test_live_harness_refused_before_model_or_provider_side_effects(provider, monkeypatch):
    harness = get_agent_eval_harness()

    def unexpected_prepare(*args, **kwargs):
        pytest.fail("Unavailable live benchmark must not create a model")

    monkeypatch.setattr(harness, "_prepare_toy_model", unexpected_prepare)
    response = _client().post(
        "/api/v1/agent/harness/run",
        json={"task_id": "secret_sparse_edit_lm_head", "provider": provider},
    )
    assert response.status_code == 501
    assert "blinded" in response.json()["detail"]
    assert harness.get_leaderboard() == []


def test_invalid_script_refused_before_model_creation(monkeypatch):
    def unexpected_prepare(*args, **kwargs):
        pytest.fail("Missing script must be rejected before creating a model")

    monkeypatch.setattr(get_agent_eval_harness(), "_prepare_toy_model", unexpected_prepare)
    response = _client().post(
        "/api/v1/agent/harness/run", json={"task_id": "secret_sparse_edit_lm_head"}
    )
    assert response.status_code == 400
