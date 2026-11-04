"""Pretrained counterpart to the deterministic explorer browser flow."""

import pytest
from fastapi.testclient import TestClient

from weightforge.config import get_settings
from weightforge.main import app

pytestmark = pytest.mark.empirical
AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


def test_gpt2_explorer_api_flow(empirical_report):
    settings = get_settings()
    path = settings.empirical_model_dir
    if path is None or not path.is_dir():
        empirical_report({"available": 0}, seeds=[0])
        pytest.skip("Set WEIGHTFORGE_EMPIRICAL_MODEL_DIR to a local GPT-2 directory")
    settings.allowed_model_dirs.append(path)
    with TestClient(app, headers=AUTH) as client:
        loaded = client.post("/api/v1/models/load", json={"checkpoint_path": str(path), "device": "cpu"})
        measurements = {"available": 1, "load_status": loaded.status_code}
        if loaded.status_code == 200:
            info = loaded.json()
            model_id = info["model_id"]
            structure = client.get(f"/api/v1/models/{model_id}/structure")
            stats = client.post(
                "/api/v1/models/inspect/tensor", json={"model_id": model_id, "tensor_name": "transformer.ln_f.weight"}
            )
            trace = client.post(
                f"/api/v1/models/{model_id}/trace",
                json={"prompt": "The capital of France is", "hook_point": "blocks[0].resid_pre"},
            )
            measurements.update(
                structure_status=structure.status_code,
                tensor_status=stats.status_code,
                trace_status=trace.status_code,
                state_id=info["state_id"],
                content_digest=info["content_digest"],
            )
            if structure.status_code == 200:
                data = structure.json()
                paths = {module["path"] for module in data["modules"]}
                measurements["owner_resolution_fraction"] = sum(
                    p["owner_module"] in paths for p in data["parameters"]
                ) / len(data["parameters"])
            if trace.status_code == 200:
                measurements.update(
                    trace_norm=trace.json()["l2_norm"],
                    trace_shape=trace.json()["shape"],
                    trace_state_id=trace.json()["state_id"],
                    trace_content_digest=trace.json()["content_digest"],
                )
        empirical_report(
            measurements,
            tolerance_band={
                "load_status": [200, 200],
                "structure_status": [200, 200],
                "tensor_status": [200, 200],
                "trace_status": [200, 200],
                "owner_resolution_fraction": [1, 1],
            },
            seeds=[0],
        )
