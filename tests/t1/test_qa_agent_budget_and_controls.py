import pytest
from fastapi.testclient import TestClient

from weightforge.benchmarks.leakage_guard import BenchmarkLeakageGuard
from weightforge.main import app
from weightforge.orchestrator.lineage_tracker import get_lineage_tracker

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


def test_allowlist_by_schema_replaces_substring_blocklist():
    guard = BenchmarkLeakageGuard()
    assert not hasattr(guard, "FORBIDDEN_KEYS")
    assert not hasattr(guard, "sanitize_agent_payload")
    assert not hasattr(guard, "is_forbidden_key")
    from weightforge.inspection.model_loader import ModelArchitectureManifest

    manifest = ModelArchitectureManifest(
        model_id="m1",
        total_parameters=8,
        total_bytes_fp16=16,
        estimated_vram_mb=1.0,
        fits_hardware_budget=True,
        layers=[],
    )
    projected = guard.project_response(manifest)
    assert set(projected) == set(ModelArchitectureManifest.model_fields)
