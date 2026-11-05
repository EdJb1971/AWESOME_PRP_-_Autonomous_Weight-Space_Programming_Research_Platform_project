"""Tests for Slice 7.1: Real memory manager, (model_id, tensor) keying, LRU eviction, 409 admission, and pinned retention."""

from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.hardware.memory_guard import HardwareMemoryGuard
from weightforge.hardware.tensor_loader import TensorLoader
from weightforge.main import app


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_auth_token()}"}


def _client() -> TestClient:
    return TestClient(app, headers=_auth_headers())


def _save_toy_under_models_dir(name: str = "s71-toy-gpt2") -> str:
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name
    analytic_gpt2().save_pretrained(dest)
    save_tokenizer(dest, 16)
    return name


def test_loading_toy_model_exceeding_ram_ceiling_returns_409_with_estimate():
    """Done-when criterion: with artificially low ceilings set in settings, loading a toy model
    that exceeds them gives a 409 with an estimate.
    """
    client = _client()
    handle_name = _save_toy_under_models_dir("ceiling-toy")
    settings = get_settings()
    settings.max_ram_mb = 0.001  # artificially low ceiling (1 KB)

    resp = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name})
    assert resp.status_code == 409, resp.text
    data = resp.json()
    assert data["code"] == "conflict"
    assert "estimated" in data["detail"].lower()
    assert "mb" in data["detail"].lower()


@pytest.mark.asyncio
async def test_memory_guard_keyed_by_model_id_and_tensor_and_enforces_lru_eviction(tmp_path: Path):
    """Fixes D10 & D15: guard is keyed by (model_id, tensor) so two models with 'layer1.weight'
    of different shapes never collide, and LRU eviction enforces the cache ceiling.
    """
    loader = TensorLoader()
    f1 = tmp_path / "m1.safetensors"
    f2 = tmp_path / "m2.safetensors"
    save_file({"layer1.weight": torch.ones(4, 4, dtype=torch.float32)}, str(f1))
    save_file({"layer1.weight": torch.zeros(8, 8, dtype=torch.float32)}, str(f2))
    loader.register_model_checkpoint("model-alpha", str(f1))
    loader.register_model_checkpoint("model-beta", str(f2))

    # Set cache ceiling so only ONE 8x8 fp32 tensor (256 bytes) + small margin fits (~0.0003 MB = ~314 bytes)
    guard = HardwareMemoryGuard(
        max_ram_mb=10.0, max_tensor_cache_mb=0.0003, preferred_device="cpu", tensor_loader=loader
    )

    t_alpha = await guard.allocate_tensor_slice(("model-alpha", "layer1.weight"), "cpu")
    assert t_alpha.shape == (4, 4)
    assert guard.has_cached_slice("model-alpha", "layer1.weight")

    t_beta = await guard.allocate_tensor_slice(("model-beta", "layer1.weight"), "cpu")
    assert t_beta.shape == (8, 8)
    assert guard.has_cached_slice("model-beta", "layer1.weight")
    # Because 64B + 256B = 320B > 314B ceiling, LRU evicted ("model-alpha", "layer1.weight")!
    assert not guard.has_cached_slice("model-alpha", "layer1.weight")


def test_on_disk_retention_preserves_pinned_and_referenced_artifacts():
    """Pinned or experiment-referenced activation snapshots and steering vectors survive automatic cache eviction."""
    client = _client()
    handle_name = _save_toy_under_models_dir("retention-toy")
    model_id = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name}).json()["model_id"]

    settings = get_settings()
    settings.max_activation_cache_files = 2  # keep at most 2 unpinned snapshots

    # Create snapshot 1 and pin it
    r1 = client.post(
        f"/api/v1/models/{model_id}/traces",
        json={"prompts": ["clean"], "hook_points": ["blocks[0].resid_post"], "cache_activations": True},
    )
    assert r1.status_code == 200
    trace_1 = r1.json()["trace_id"]

    r_pin = client.post(f"/api/v1/system/caches/activation_cache/{trace_1}/pin", json={"pinned": True})
    assert r_pin.status_code == 200
    assert r_pin.json()["pinned"] is True

    # Create snapshot 2 (unpinned) and snapshot 3 (unpinned) -> total 3 > limit 2, so snapshot 2 is evicted while pinned snapshot 1 survives!
    r2 = client.post(
        f"/api/v1/models/{model_id}/traces",
        json={"prompts": ["corrupt"], "hook_points": ["blocks[0].resid_post"], "cache_activations": True},
    )
    trace_2 = r2.json()["trace_id"]

    r3 = client.post(
        f"/api/v1/models/{model_id}/traces",
        json={"prompts": ["clean corrupt"], "hook_points": ["blocks[0].resid_post"], "cache_activations": True},
    )
    trace_3 = r3.json()["trace_id"]

    listed = client.get("/api/v1/system/caches?kind=activation_cache").json()
    present_ids = {item["artifact_id"] for item in listed}
    assert trace_1 in present_ids  # pinned survived!
    assert trace_3 in present_ids  # newest survived!
    assert trace_2 not in present_ids  # oldest unpinned was evicted!

    # Verify delete endpoint works
    r_del = client.delete(f"/api/v1/models/{model_id}/traces/{trace_3}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
