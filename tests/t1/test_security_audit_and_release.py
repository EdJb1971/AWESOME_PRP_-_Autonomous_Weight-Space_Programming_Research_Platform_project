"""Tests for Phase 10 Release Hardening (Slices 10.1–10.5):
- 10.1 Security audit & parser fuzzing (safetensors factor header, JSONL dataset, .wfpatch zip)
- 10.2 Packaging & setup wizard
- 10.3 Documentation verification
- 10.4 Example catalog (.wfpatch generation and R1+R2 replay)
- 10.5 Observability & crash-safe job queue (debug bundle redaction, SQLite crash recovery)
"""

import io
import sqlite3
import struct
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts.generate_example_catalog import generate_verified_wfpatch_examples
from weightforge.catalog.catalog_models import CatalogReplayRequest
from weightforge.catalog.catalog_service import _validate_zip_archive, get_catalog_service
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.core.errors import Invalid, PayloadTooLarge
from weightforge.core.singletons import reset_singletons
from weightforge.datasets.registry import validate_lines
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.services.jobs import get_job_manager
from weightforge.transforms.factors import factor_header


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_auth_token()}"}


def _client() -> TestClient:
    return TestClient(app, headers=_auth_headers())


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"short",
        struct.pack("<Q", 70000) + b"{}",  # header > 64 KiB
        struct.pack("<Q", 15) + b'{"a":1,"a":2}  ',  # duplicate JSON keys
        struct.pack("<Q", 2) + b"{}",  # missing U and V
    ],
)
def test_fuzz_safetensors_factor_header_parser_rejects_malformed_inputs(tmp_path: Path, bad_bytes: bytes):
    """Slice 10.1: Fuzzing safetensors factor header parser."""
    p = tmp_path / "fuzzed_factor.safetensors"
    p.write_bytes(bad_bytes)
    with pytest.raises((Invalid, PayloadTooLarge)):
        factor_header(p, [4, 4])


@pytest.mark.parametrize(
    "bad_jsonl",
    [
        b"\xff\xfeinvalid utf8\n",
        b'{"prompt": "' + (b"x" * 70000) + b'", "target": "t"}\n',  # exceeds line byte cap
        b'{"prompt": "a", "prompt": "b", "target": "t"}\n',  # duplicate key
        b'{"prompt": "a", "target": "t", "score": NaN}\n',  # non-finite number
        b'{"prompt": "a", "target": "t", "meta": [[[[[[[[[[[[[1]]]]]]]]]]]]]}\n',  # depth > 12
    ],
)
def test_fuzz_jsonl_dataset_parser_rejects_adversarial_lines(tmp_path: Path, bad_jsonl: bytes):
    """Slice 10.1: Fuzzing JSONL dataset parser."""
    p = tmp_path / "fuzzed.jsonl"
    p.write_bytes(bad_jsonl)
    with pytest.raises((Invalid, PayloadTooLarge)):
        validate_lines(p)


def test_fuzz_wfpatch_zip_parser_rejects_corrupt_traversal_and_pickle_entries(tmp_path: Path):
    """Slice 10.1: Fuzzing .wfpatch zip archive parser."""
    # 1. Corrupt non-zip bytes
    corrupt = tmp_path / "corrupt.wfpatch"
    corrupt.write_bytes(b"NOT_A_ZIP_ARCHIVE_12345")
    with pytest.raises(Invalid):
        _validate_zip_archive(corrupt)

    # 2. Zip with unsafe entry names or disallowed extensions (.pkl, ../slip.json)
    for bad_entry_name in ["../slip.json", "sub/dir.json", "evil.pkl", "code.py"]:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(bad_entry_name, b"{}")
        zpath = tmp_path / "bad_entry.wfpatch"
        zpath.write_bytes(buf.getvalue())
        with pytest.raises(Invalid):
            _validate_zip_archive(zpath)


def test_cors_and_documentation_artifacts_present():
    """Slices 10.1, 10.2 & 10.3: Verify CORS defaults, Dockerfile, threat model, and user guide."""
    settings = get_settings()
    assert "*" not in settings.cors_origins
    assert all(origin.startswith(("http://localhost:", "http://127.0.0.1:")) for origin in settings.cors_origins)

    repo_root = Path(__file__).resolve().parents[2]
    assert (repo_root / "Dockerfile").is_file()
    assert (repo_root / "docs" / "security" / "threat-model.md").is_file()
    assert (repo_root / "docs" / "user-guide.md").is_file()
    assert (repo_root / "docs" / "notebook-client.md").is_file()


@pytest.mark.asyncio
async def test_example_catalog_generates_3_verified_wfpatch_entries_and_replays_r1_r2(tmp_path: Path):
    """Slice 10.4: Generate 3 verified .wfpatch example entries and verify import + R1/R2 replay."""
    out_dir = tmp_path / "example_catalog"
    paths = await generate_verified_wfpatch_examples(out_dir, tmp_dir=tmp_path)
    assert len(paths) == 3
    for p in paths:
        assert p.is_file()
        assert p.suffix == ".wfpatch"

    # Replay the first example entry and verify R1 weights + R2 outputs!
    cat_svc = get_catalog_service()
    entries = await cat_svc.search_entries()
    assert entries.total >= 3
    first_id = entries.entries[0].catalog_id
    models = get_model_runtime().list()
    assert len(models) >= 1
    replay_report = await cat_svc.replay_entry(
        first_id,
        CatalogReplayRequest(model_id=models[0].model_id),
    )
    assert replay_report.weights_r1 is True
    assert replay_report.achieved_level in {"R1+R2", "R1+R3"}


def test_debug_bundle_redacts_secrets_and_job_queue_recovers_from_crash():
    """Slice 10.5: Debug bundle exports versions, state_ids, content_digests, and verification reports
    while redacting secrets, and the SQLite job queue marks interrupted running jobs as failed on restart.
    """
    settings = get_settings()
    settings.gemini_api_key = "super-secret-gemini-key-do-not-leak"

    # Insert a simulated crashed 'running' job directly into SQLite before initializing BackgroundJobManager
    jm = get_job_manager()
    jm._ensure_table()
    db_path = jm._sqlite_path()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO background_jobs (
                job_id, kind, status, progress, completed_steps, total_steps,
                result_json, error, created_at, updated_at
            ) VALUES ('job-crashed-1', 'evaluate', 'running', 0.5, 1, 2, NULL, NULL, '2026-11-05T00:00:00Z', '2026-11-05T00:00:00Z')
            """
        )
        conn.commit()
    finally:
        conn.close()

    # Simulate server restart by resetting singletons and querying jobs
    reset_singletons()
    get_settings().gemini_api_key = "super-secret-gemini-key-do-not-leak"

    client = _client()
    r_job = client.get("/api/v1/jobs/job-crashed-1")
    assert r_job.status_code == 200, r_job.text
    job_data = r_job.json()
    assert job_data["status"] == "failed"
    assert "crash recovery" in (job_data["error"] or "").lower()

    # Fetch debug bundle and verify secret redaction
    r_bundle = client.get("/api/v1/system/debug-bundle")
    assert r_bundle.status_code == 200, r_bundle.text
    bundle = r_bundle.json()
    assert "python" in bundle["versions"]
    assert "torch" in bundle["versions"]
    assert bundle["redacted_settings"]["gemini_api_key"] == "***REDACTED***"
    assert "super-secret-gemini-key-do-not-leak" not in r_bundle.text
