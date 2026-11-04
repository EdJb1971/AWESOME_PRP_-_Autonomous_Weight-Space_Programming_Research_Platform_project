import pytest
import torch
from safetensors.torch import save_file
from fastapi.testclient import TestClient
from backend.src.main import app
from backend.src.hardware.memory_guard import HardwareMemoryGuard
from backend.src.hardware.tensor_loader import TensorLoader
from backend.src.inspection.model_loader import UniversalModelInspector
from backend.src.inspection.tensor_analyzer import UniversalTensorAnalyzer
from backend.src.hardware.schemas import ExportSpec
from backend.src.hardware.format_converter import ModelFormatAdapter

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def dummy_safetensors_file(tmp_path):
    file_path = tmp_path / "model.safetensors"
    tensors = {
        "layer1.weight": torch.randn(16, 8, dtype=torch.float32),
        "layer1.bias": torch.zeros(16, dtype=torch.float32),
        "layer2.weight": torch.ones(8, 4, dtype=torch.float32),
    }
    save_file(tensors, str(file_path))
    return file_path


def test_auth_enforcement_missing_header():
    response = client.get("/api/v1/system/resources")
    assert response.status_code == 401


def test_auth_enforcement_invalid_header():
    response = client.get("/api/v1/system/resources", headers={"Authorization": "InvalidScheme token"})
    assert response.status_code == 401


def test_path_traversal_model_inspect_rejected():
    response = client.post(
        "/api/v1/models/inspect",
        json={"checkpoint_path": "/etc/passwd"},
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 400


def test_export_path_traversal_prevented():
    response = client.post(
        "/api/v1/models/export",
        json={"model_id": "../../malicious", "target_format": "gguf"},
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 422


def test_system_resources_endpoint():
    response = client.get("/api/v1/system/resources", headers=AUTH_HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert "vram_allocated_mb" in data
    assert "ram_allocated_mb" in data
    assert "active_device" in data
    assert "threshold_exceeded" in data


def test_model_inspect_flow(dummy_safetensors_file):
    response = client.post(
        "/api/v1/models/inspect",
        json={"checkpoint_path": str(dummy_safetensors_file)},
        headers=AUTH_HEADERS,
    )
    assert response.status_code == 200
    data = response.json()
    assert "model_id" in data
    assert data["total_parameters"] > 0
    assert len(data["layers"]) == 3

    model_id = data["model_id"]
    tensor_resp = client.post(
        "/api/v1/models/inspect/tensor",
        json={"model_id": model_id, "tensor_name": "layer1.weight", "max_singular_values": 4},
        headers=AUTH_HEADERS,
    )
    assert tensor_resp.status_code == 200
    tensor_data = tensor_resp.json()
    assert tensor_data["tensor_name"] == "layer1.weight"
    assert tensor_data["shape"] == [16, 8]
    assert "singular_values" in tensor_data
    assert "compact_summary_tokens" in tensor_data
    assert len(tensor_data["singular_values"]) <= 4


def test_model_export_flow(dummy_safetensors_file, tmp_path):
    inspect_resp = client.post(
        "/api/v1/models/inspect",
        json={"checkpoint_path": str(dummy_safetensors_file)},
        headers=AUTH_HEADERS,
    )
    model_id = inspect_resp.json()["model_id"]

    export_resp = client.post(
        "/api/v1/models/export",
        json={"model_id": model_id, "target_format": "gguf", "parity_tolerance": 0.1},
        headers=AUTH_HEADERS,
    )
    assert export_resp.status_code == 200
    res = export_resp.json()
    assert res["format"] == "gguf"
    assert res["verified"] is True


@pytest.mark.asyncio
async def test_memory_guard_eviction():
    guard = HardwareMemoryGuard(max_vram_mb=0.001, preferred_device="cpu")
    dummy_tensor = torch.randn(10, 10)
    allocated = await guard.allocate_tensor_slice("layer1", dummy_tensor, device="cpu")
    assert allocated.shape == (10, 10)
    assert "layer1" in guard._allocated_slices
    evicted = guard.evict_inactive_tensors()
    assert evicted >= 1
    assert len(guard._allocated_slices) == 0
    telemetry = guard.get_system_telemetry()
    assert isinstance(telemetry.threshold_exceeded, bool)


@pytest.mark.asyncio
async def test_memory_guard_allocation_eviction():
    guard = HardwareMemoryGuard(max_vram_mb=0.001, preferred_device="cpu")
    dummy_tensor = torch.randn(10, 10)
    allocated = await guard.allocate_tensor_slice("layer1", dummy_tensor, device="cpu")
    assert allocated.shape == (10, 10)
    evicted = guard.evict_inactive_tensors()
    assert evicted >= 1


@pytest.mark.asyncio
async def test_memory_guard_contract_adapter(dummy_safetensors_file):
    loader = TensorLoader()
    loader.register_model_checkpoint("test_mod", str(dummy_safetensors_file))
    guard = HardwareMemoryGuard(preferred_device="cpu", tensor_loader=loader)
    # Contract signature allocate_tensor_slice(layer_name, device), resolved via the injected loader
    allocated = await guard.allocate_tensor_slice("layer1.weight", "cpu")
    assert allocated.shape == torch.Size([16, 8])
