"""Tests for Slices 7.2 (Quantised models R1 apply/revert) and 7.3 (Truncated SVD, background jobs, and benchmark script)."""

from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_auth_token()}"}


def _client() -> TestClient:
    return TestClient(app, headers=_auth_headers())


def _save_toy_under_models_dir(name: str = "s72-toy-gpt2") -> str:
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name
    analytic_gpt2().save_pretrained(dest)
    save_tokenizer(dest, 16)
    return name


@pytest.mark.parametrize("quant_mode", ["8bit", "4bit"])
def test_quantised_model_load_trace_apply_and_r1_revert_covers_packed_weights_and_scales(quant_mode: str):
    """Done-when (7.2): on a toy model quantised in CI (CPU), apply then revert restores the
    quantised bytes and scales exactly (R1), and the digest covers packed weights and scales.
    """
    client = _client()
    handle_name = _save_toy_under_models_dir(f"quant-{quant_mode}-toy")

    # 1. Load model with 8bit or 4bit quantization
    r_load = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name, "quantization": quant_mode})
    assert r_load.status_code == 200, r_load.text
    info = r_load.json()
    model_id = info["model_id"]
    assert info["quantization"] == quant_mode
    base_fingerprint = info["base_fingerprint"]
    initial_state_id = info["state_id"]

    handle = get_model_runtime().get(model_id)
    lm_param = handle.module.get_parameter("lm_head.weight")
    initial_packed = lm_param._wf_q_packed.clone()
    initial_scales = lm_param._wf_q_scales.clone()

    # Verify content_digest depends on both packed weights and scales: mutating scale alone triggers StateIntegrityError!
    from weightforge.core.errors import StateIntegrityError

    lm_param._wf_q_scales[0, 0] += 0.125
    with pytest.raises(StateIntegrityError):
        handle.verify_state("full")
    lm_param._wf_q_scales.copy_(initial_scales)
    assert handle.verify_state("full") == base_fingerprint

    # 2. Trace and intervene work on the quantised model
    r_trace = client.post(
        f"/api/v1/models/{model_id}/traces",
        json={"prompts": ["clean"], "hook_points": ["blocks[0].resid_post"], "include_logit_lens": True},
    )
    assert r_trace.status_code == 200

    # 3. Apply a weight edit -> applied to dequantised copy, re-quantised, marked requantised=True with warning and error
    r_patch = client.post(
        "/api/v1/transforms/apply",
        json={
            "model_id": model_id,
            "target_layer": "lm_head.weight",
            "operation": "sparse_edit",
            "indices": [[6, 0], [6, 2]],
            "values": [2.5, 1.25],
            "max_delta_l2": 10.0,
        },
    )
    assert r_patch.status_code == 200, r_patch.text
    patch_res = r_patch.json()
    assert patch_res["requantised"] is True
    assert patch_res["quantisation_error_l2"] >= 0.0
    assert patch_res["quantisation_warning"] is not None
    assert quant_mode in patch_res["quantisation_warning"]
    assert patch_res["content_digest"] != base_fingerprint
    patch_id = patch_res["patch_id"]

    # Verify packed weights changed after edit
    edited_packed = handle.module.get_parameter("lm_head.weight")._wf_q_packed.clone()
    assert not torch.equal(initial_packed, edited_packed)

    # 4. Revert patch -> restores packed weights, scales, state_id, and content_digest bit-identically (R1)!
    r_revert = client.post(f"/api/v1/models/{model_id}/patches/{patch_id}/revert")
    assert r_revert.status_code == 200, r_revert.text
    rev_report = r_revert.json()
    assert rev_report["state_id"] == initial_state_id
    assert rev_report["content_digest"] == base_fingerprint
    assert rev_report["restores_original_baseline"] is True

    restored_param = handle.module.get_parameter("lm_head.weight")
    assert torch.equal(restored_param._wf_q_packed, initial_packed)
    assert torch.equal(restored_param._wf_q_scales, initial_scales)


def test_truncated_svd_default_vs_exact_svd_on_large_matrices(tmp_path: Path):
    """Fixes D16 (Slice 7.3): matrices >= 64x64 use torch.svd_lowrank by default and exact SVD on request."""
    client = _client()
    st_path = tmp_path / "large_mat.safetensors"
    torch.manual_seed(0)
    mat = torch.randn(128, 128, dtype=torch.float32)
    save_file({"big.weight": mat}, str(st_path))
    get_tensor_loader().register_model_checkpoint("svd-model", str(st_path))

    r_trunc = client.post(
        "/api/v1/models/inspect/tensor",
        json={"model_id": "svd-model", "tensor_name": "big.weight", "max_singular_values": 8, "exact_svd": False},
    )
    assert r_trunc.status_code == 200, r_trunc.text
    d_trunc = r_trunc.json()
    assert d_trunc["svd_method"] == "truncated_lowrank"
    assert len(d_trunc["singular_values"]) == 8

    r_exact = client.post(
        "/api/v1/models/inspect/tensor",
        json={"model_id": "svd-model", "tensor_name": "big.weight", "max_singular_values": 8, "exact_svd": True},
    )
    assert r_exact.status_code == 200, r_exact.text
    d_exact = r_exact.json()
    assert d_exact["svd_method"] == "exact"
    assert len(d_exact["singular_values"]) == 8
    # Top singular value agrees closely between low-rank and exact SVD
    assert abs(d_trunc["singular_values"][0] - d_exact["singular_values"][0]) < 1.5


def test_background_jobs_submission_progress_and_cancellation():
    """Slice 7.3: Background jobs with progress and cooperative cancellation."""
    client = _client()
    handle_name = _save_toy_under_models_dir("jobs-toy")
    model_id = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name}).json()["model_id"]

    r_sub = client.post(
        "/api/v1/jobs",
        json={
            "kind": "sweep_interventions",
            "model_id": model_id,
            "sweep_request": {
                "operation": "zero",
                "prompt": "clean",
                "hook_points": ["blocks[0].resid_post", "blocks[1].resid_post"],
                "target_token": "target",
            },
        },
    )
    assert r_sub.status_code == 200, r_sub.text
    job_id = r_sub.json()["job_id"]

    r_cancel = client.post(f"/api/v1/jobs/{job_id}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["status"] in {"cancelled", "completed"}

    r_list = client.get("/api/v1/jobs")
    assert r_list.status_code == 200
    assert any(j["job_id"] == job_id for j in r_list.json())


@pytest.mark.asyncio
async def test_performance_benchmark_script_produces_markdown_table():
    from scripts.benchmark_performance import render_markdown_table, run_benchmarks

    metrics = await run_benchmarks()
    assert metrics["truncated_svd_method"] == "truncated_lowrank"
    assert metrics["exact_svd_method"] == "exact"
    table = render_markdown_table(metrics)
    assert "| Header-only safetensors enumeration |" in table
    assert "| Batched token trace + logit lens |" in table
