import pytest
import torch
from fastapi.testclient import TestClient

from backend.src.benchmarks.control_evaluator import ComparativeControlEvaluator
from backend.src.benchmarks.leakage_guard import BenchmarkLeakageGuard
from backend.src.main import app
from backend.src.orchestrator.lineage_tracker import get_lineage_tracker

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.mark.asyncio
async def test_session_budget_persistence_in_db():
    tracker = get_lineage_tracker()
    session = await tracker.create_session(
        session_id="test-budget-persist",
        hypothesis="Hypothesis persistence",
        model_id="model-test",
        max_tool_calls=2,
        max_token_budget=1000,
    )
    assert session.tool_calls_used == 0
    assert session.tokens_consumed == 0

    # Step 1: append step with tokens
    await tracker.append_step(
        session_id="test-budget-persist",
        step_id="step-1",
        phase="inspection",
        action="inspect_tensor",
        metrics={},
        tool_arguments={},
        output_summary={},
        tokens_used=150,
    )
    reloaded = await tracker.get_session("test-budget-persist")
    assert reloaded is not None
    assert reloaded.tool_calls_used == 1
    assert reloaded.tokens_consumed == 150
    assert reloaded.updated_at is not None


def test_composite_key_leakage_sanitization():
    guard = BenchmarkLeakageGuard()
    dirty_payload = {
        "score": 0.88,
        "target_labels": [0, 1, 0],
        "ground_truth_answer": "option_a",
        "expected_test_output": 42,
        "safe_metrics": {"eval_loss": 0.12},
    }
    sanitized = guard.sanitize_agent_payload(dirty_payload)
    assert "safe_metrics" in sanitized
    assert "eval_loss" in sanitized["safe_metrics"]
    assert "target_labels" not in sanitized
    assert "ground_truth_answer" not in sanitized
    assert "expected_test_output" not in sanitized
    assert sanitized["score"] == 0.88


def test_magnitude_matched_noise_regression_detection():
    evaluator = ComparativeControlEvaluator()
    base_tensor = torch.zeros(10, 10)
    delta = torch.ones(10, 10) * 0.01
    controls = evaluator.evaluate_controls(base_tensor, delta)
    assert controls.unmodified_baseline > 0.0
    assert controls.magnitude_matched_noise > 0.0
    assert controls.random_perturbation > 0.0
