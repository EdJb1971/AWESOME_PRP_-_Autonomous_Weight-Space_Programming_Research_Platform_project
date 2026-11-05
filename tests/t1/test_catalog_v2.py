"""Catalog v2 reproducible artifacts (Slice 4.3): registration, .wfpatch export/import, R1-R4 replay, and zip security."""

import asyncio
import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.datasets.registry import get_dataset_registry
from weightforge.evaluation.regression_matrix import get_regression_service
from weightforge.evaluation.regression_schemas import CandidateRegressionRequest
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine


def _client():
    return TestClient(app, headers={"Authorization": f"Bearer {get_auth_token()}"})


def _import_jsonl(tmp_path, name, records):
    path = tmp_path / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return get_dataset_registry().import_file(path, name).dataset.dataset_id


@pytest.fixture
def verified_regression_fixture(tmp_path):
    checkpoint = tmp_path / "catalog-base"
    analytic_gpt2().save_pretrained(checkpoint)
    save_tokenizer(checkpoint, 16)
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(checkpoint)))
    manifest = PatchManifest(
        model_id=handle.model_id,
        patch_name="verified-planted-edit",
        target_layer="lm_head.weight",
        operation="sparse_edit",
        indices=[[6, i] for i in range(8)],
        values=[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    patch_id = asyncio.run(get_weight_transform_engine().apply_patch(manifest)).patch_id

    target_ds = _import_jsonl(
        tmp_path,
        "cat-target",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{7 + i}"] * i + ["clean"]),
                "target": "target",
                "contrast": "word7",
                "group_id": f"tg-{i}",
            }
            for i in range(6)
        ],
    )
    lm_ds = _import_jsonl(
        tmp_path,
        "cat-lm",
        [
            {
                "split": "val",
                "task": "lm",
                "prompt": " ".join([f"word{7 + i}"] * (i + 1) + ["clean", f"word{7 + i}"]),
                "group_id": f"lmg-{i}",
            }
            for i in range(6)
        ],
    )
    neigh_ds = _import_jsonl(
        tmp_path,
        "cat-neigh",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{7 + i}"] * (i + 1) + ["clean"]),
                "target": "target",
                "contrast": "word7",
                "group_id": f"ng-{i}",
                "relation": "neighbourhood",
            }
            for i in range(6)
        ],
    )
    unrel_a_ds = _import_jsonl(
        tmp_path,
        "cat-ua",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{8 + (i % 5)}"] * (i + 1) + ["clean"]),
                "target": "word8",
                "contrast": "word9",
                "group_id": f"ua-{i}",
            }
            for i in range(6)
        ],
    )
    unrel_b_ds = _import_jsonl(
        tmp_path,
        "cat-ub",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{9 + (i % 4)}"] * (i + 1) + ["clean"]),
                "target": "word10",
                "contrast": "word11",
                "group_id": f"ub-{i}",
            }
            for i in range(6)
        ],
    )

    reg_req = CandidateRegressionRequest(
        comparison={
            "model_id": handle.model_id,
            "patch_id": patch_id,
            "resamples": 999,
            "protocol": {
                "max_new_tokens": 1,
                "decision_rule": "requirements",
                "panels": [
                    {
                        "dataset_id": target_ds,
                        "split": "val",
                        "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                    }
                ],
            },
        },
        suite={
            "checks": [
                {
                    "name": "General LM",
                    "category": "general_lm",
                    "dataset_id": lm_ds,
                    "split": "val",
                    "metric": "perplexity",
                    "max_absolute_loss": 50.0,
                },
                {
                    "name": "Neighbourhood",
                    "category": "neighbourhood",
                    "dataset_id": neigh_ds,
                    "split": "val",
                    "metric": "logit_difference",
                    "max_absolute_loss": 1.0,
                },
                {
                    "name": "Unrelated A",
                    "category": "unrelated",
                    "dataset_id": unrel_a_ds,
                    "split": "val",
                    "metric": "logit_difference",
                    "max_absolute_loss": 1.0,
                },
                {
                    "name": "Unrelated B",
                    "category": "unrelated",
                    "dataset_id": unrel_b_ds,
                    "split": "val",
                    "metric": "logit_difference",
                    "max_absolute_loss": 1.0,
                },
            ]
        },
    )
    passed_reg = get_regression_service().run(reg_req)
    assert passed_reg.scientific_gate_passed is True
    return {
        "checkpoint": checkpoint,
        "handle": handle,
        "patch_id": patch_id,
        "passed_reg": passed_reg,
        "reg_req": reg_req,
    }


def test_export_import_and_replay_reaches_r1_r2_r3_and_r4(verified_regression_fixture):
    client = _client()
    fx = verified_regression_fixture
    handle = fx["handle"]

    # 1. Register verified artifact from passed regression_id
    reg_resp = client.post("/api/v1/catalog/register", json={"regression_id": fx["passed_reg"].regression_id})
    assert reg_resp.status_code == 200, reg_resp.text
    record = reg_resp.json()
    catalog_id = record["catalog_id"]
    assert record["verification_status"] == "verified"
    assert record["base_fingerprint"] == handle.base_fingerprint

    # 2. Export as portable .wfpatch zip
    exp_resp = client.get(f"/api/v1/catalog/entries/{catalog_id}/export")
    assert exp_resp.status_code == 200
    wfpatch_bytes = exp_resp.content

    # Revert the active patch on the live model so it is a clean base for replay
    get_rollback_manager().revert(handle.model_id, fx["patch_id"])
    assert handle.verify_state("full") == handle.base_fingerprint

    # 3. Re-import the .wfpatch zip and verify search pagination + real total
    imp_resp = client.post(
        "/api/v1/catalog/import",
        params={"target_model_id": handle.model_id},
        content=wfpatch_bytes,
        headers={"Content-Type": "application/zip"},
    )
    assert imp_resp.status_code == 200, imp_resp.text
    listing = client.get("/api/v1/catalog/entries", params={"limit": 1, "offset": 0}).json()
    assert listing["total"] == 1
    assert len(listing["entries"]) == 1

    # 4. Replay on the same machine & same seed reaches R1 + R2
    r2_resp = client.post(
        f"/api/v1/catalog/entries/{catalog_id}/replay",
        json={"model_id": handle.model_id},
    )
    assert r2_resp.status_code == 200, r2_resp.text
    r2_report = r2_resp.json()
    assert r2_report["weights_r1"] is True
    assert r2_report["outputs_r2"] is True
    assert r2_report["achieved_level"] == "R1+R2"
    assert r2_report["observed_state_id"] == r2_report["expected_state_id"]
    assert r2_report["observed_content_digest"] == r2_report["expected_content_digest"]

    # 5. Cross-device replay (small fp32 numerical delta <= 1e-3) reaches R1 + R3
    r3_resp = client.post(
        f"/api/v1/catalog/entries/{catalog_id}/replay",
        json={"model_id": handle.model_id, "simulate_cross_device_logit_delta": 5e-4},
    )
    assert r3_resp.status_code == 200
    r3_report = r3_resp.json()
    assert r3_report["weights_r1"] is True
    assert r3_report["outputs_r2"] is False
    assert r3_report["outputs_r3"] is True
    assert r3_report["achieved_level"] == "R1+R3"

    # 6. Replay with a seed change reaches R1 + R4 (metrics within original CI)
    r4_resp = client.post(
        f"/api/v1/catalog/entries/{catalog_id}/replay",
        json={"model_id": handle.model_id, "seed": 42},
    )
    assert r4_resp.status_code == 200
    r4_report = r4_resp.json()
    assert r4_report["weights_r1"] is True
    assert r4_report["seed_matched"] is False
    assert r4_report["outputs_r4"] is True
    assert r4_report["achieved_level"] == "R1+R4"


def test_tampered_zip_slipped_oversize_and_mismatched_base_wfpatch_rejected(
    verified_regression_fixture, tmp_path, monkeypatch
):
    client = _client()
    fx = verified_regression_fixture
    handle = fx["handle"]

    reg_resp = client.post("/api/v1/catalog/register", json={"regression_id": fx["passed_reg"].regression_id})
    catalog_id = reg_resp.json()["catalog_id"]
    valid_zip_bytes = client.get(f"/api/v1/catalog/entries/{catalog_id}/export").content

    # Revert live model to clean baseline so any unauthorized mutation would be caught
    get_rollback_manager().revert(handle.model_id, fx["patch_id"])
    clean_digest = handle.verify_state("full")

    # 1. Zip-slip entry (`../evil.json`) rejected with 400 before any weights change
    buf_slip = io.BytesIO()
    with zipfile.ZipFile(buf_slip, "w") as zf:
        zf.writestr("../evil.json", b"{}")
    res_slip = client.post(
        "/api/v1/catalog/import", content=buf_slip.getvalue(), headers={"Content-Type": "application/zip"}
    )
    assert res_slip.status_code == 400
    assert handle.verify_state("full") == clean_digest

    # 2. Pickle entry (`payload.pkl`) rejected with 400
    buf_pkl = io.BytesIO()
    with zipfile.ZipFile(buf_pkl, "w") as zf:
        zf.writestr("payload.pkl", b"cos\nsystem\n")
    res_pkl = client.post(
        "/api/v1/catalog/import", content=buf_pkl.getvalue(), headers={"Content-Type": "application/zip"}
    )
    assert res_pkl.status_code == 400

    # 3. Zip-bomb (compression ratio cap exceeded) rejected with 413
    monkeypatch.setattr(get_settings(), "max_wfpatch_compression_ratio", 2.0)
    buf_bomb = io.BytesIO()
    with zipfile.ZipFile(buf_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", b"0" * 100000)
    res_bomb = client.post(
        "/api/v1/catalog/import", content=buf_bomb.getvalue(), headers={"Content-Type": "application/zip"}
    )
    assert res_bomb.status_code == 413
    monkeypatch.setattr(get_settings(), "max_wfpatch_compression_ratio", 50.0)

    # 4. Tampered payload blob (SHA-256 mismatch) rejected with 409 StateIntegrityError
    buf_tamper = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(valid_zip_bytes), "r") as src, zipfile.ZipFile(buf_tamper, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.endswith(".safetensors"):
                data = data[:-4] + b"XXXX"
            dst.writestr(item.filename, data)
    res_tamper = client.post(
        "/api/v1/catalog/import", content=buf_tamper.getvalue(), headers={"Content-Type": "application/zip"}
    )
    assert res_tamper.status_code == 409
    assert handle.verify_state("full") == clean_digest

    # 5. Mismatched base_fingerprint rejected with 409 Conflict
    other_dir = tmp_path / "other-base"
    analytic_gpt2("planted").save_pretrained(other_dir)
    save_tokenizer(other_dir, 16)
    other_handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(other_dir)))
    res_mismatch = client.post(
        "/api/v1/catalog/import",
        params={"target_model_id": other_handle.model_id},
        content=valid_zip_bytes,
        headers={"Content-Type": "application/zip"},
    )
    assert res_mismatch.status_code == 409
    assert other_handle.verify_state("full") == other_handle.base_fingerprint


def test_failed_or_analysis_only_experiment_archived_and_cannot_acquire_verified_badge(verified_regression_fixture):
    client = _client()
    fx = verified_regression_fixture
    handle = fx["handle"]

    # Create a failed regression report (tight LM threshold = 0.01)
    failed_req = fx["reg_req"].model_copy(deep=True)
    failed_req.suite.checks[0].max_absolute_loss = 0.01
    failed_reg = get_regression_service().run(failed_req)
    assert failed_reg.decision == "blocked"
    assert failed_reg.scientific_gate_passed is False

    # Cannot register a failed regression report into the verified catalog
    bad_reg = client.post("/api/v1/catalog/register", json={"regression_id": failed_reg.regression_id})
    assert bad_reg.status_code == 409

    # Export and re-import the experiment as an unverified experiment archive
    sess_resp = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Negative trial archive", "model_id": handle.model_id},
    )
    session_id = sess_resp.json()["session_id"]

    arch_exp = client.post(
        "/api/v1/catalog/archives/export",
        json={
            "session_id": session_id,
            "regression_id": failed_reg.regression_id,
            "provenance_history_status": "known",
        },
    )
    assert arch_exp.status_code == 200
    archive_bytes = arch_exp.content

    # Re-importing the archive preserves its unverified status and cannot enter the verified catalog
    arch_imp = client.post(
        "/api/v1/catalog/archives/import",
        content=archive_bytes,
        headers={"Content-Type": "application/zip"},
    )
    assert arch_imp.status_code == 200, arch_imp.text
    summary = arch_imp.json()
    assert summary["verification_status"] == "unverified_archive"
    assert summary["catalog_eligible"] is False
    assert summary["provenance_history_status"] == "known"

    detail = client.get(f"/api/v1/catalog/archives/{summary['archive_id']}").json()
    assert detail["regression"]["decision"] == "blocked"

    # Attempting to pass an experiment archive to /api/v1/catalog/import is rejected with 400
    wrong_surface = client.post(
        "/api/v1/catalog/import",
        content=archive_bytes,
        headers={"Content-Type": "application/zip"},
    )
    assert wrong_surface.status_code == 400
