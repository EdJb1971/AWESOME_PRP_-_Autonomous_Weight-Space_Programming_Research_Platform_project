"""Historical metadata can be read but cannot be promoted into verified research."""

import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from weightforge.catalog.catalog_models import CatalogEntryRecord
from weightforge.main import app
from weightforge.orchestrator.db_models import init_db, new_session
from weightforge.orchestrator.lineage_tracker import get_lineage_tracker

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}
client = TestClient(app)


@pytest.fixture
async def legacy_entry():
    await init_db()
    async with new_session() as db:
        # This is a historical database fixture, not a result of an evaluation.
        db.add(
            CatalogEntryRecord(
                catalog_id="legacy",
                patch_id="p",
                session_id="old-session",
                patch_name="old patch",
                target_layer="w",
                hypothesis="old claim",
                transform_category="DIRECT_WSP",
                baseline_score=0.8,
                candidate_score=0.88,
                delta_vs_baseline=0.08,
                created_at=datetime.datetime.now(datetime.UTC),
            )
        )
        await db.commit()


async def test_legacy_search_and_detail_are_explicitly_unverified(legacy_entry):
    response = client.get("/api/v1/catalog/entries", headers=AUTH)
    assert response.status_code == 200
    assert response.json()["entries"][0]["verification_status"] == "legacy_unverified"
    assert response.json()["entries"][0]["candidate_score"] == 0.88
    response = client.get("/api/v1/catalog/entries/legacy", headers=AUTH)
    assert response.status_code == 200
    assert response.json()["verification_status"] == "legacy_unverified"
    assert response.json()["reproduction_conditions"] == {}
    response = client.get("/api/v1/catalog/entries", params={"query": "absent"}, headers=AUTH)
    assert response.status_code == 200
    assert response.json()["entries"] == []


@pytest.mark.parametrize("session_id", ["missing", "old-session"])
async def test_registration_is_unavailable_even_with_historical_passing_lineage(legacy_entry, session_id):
    if session_id == "old-session":
        tracker = get_lineage_tracker()
        await tracker.create_session(session_id=session_id, hypothesis="old", model_id="m")
        await tracker.append_step(
            session_id=session_id,
            step_id="old-eval",
            phase="benchmarking",
            action="run_benchmark",
            metrics={},
            tool_arguments={"patch_id": "p"},
            output_summary={"candidate_score": 1, "regression_detected": False},
        )
    response = client.post(
        "/api/v1/catalog/register",
        headers=AUTH,
        json={
            "session_id": session_id,
            "patch_id": "p",
            "hypothesis": "do not trust old scores",
        },
    )
    assert response.status_code == 501, response.text
    assert response.json()["code"] == "not_implemented"
    async with new_session() as db:
        assert await db.scalar(select(func.count()).select_from(CatalogEntryRecord)) == 1


def test_catalog_auth_and_missing_entry():
    assert client.get("/api/v1/catalog/entries").status_code == 401
    assert client.get("/api/v1/catalog/entries/missing", headers=AUTH).status_code == 404
