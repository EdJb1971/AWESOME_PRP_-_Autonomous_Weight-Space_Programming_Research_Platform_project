"""Tests for the test harness itself: isolation and the shared fixtures."""

import pytest
from fastapi.testclient import TestClient

from weightforge.config import get_settings
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.main import app

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


def test_each_test_gets_its_own_data_dir_and_db(isolated_backend, tmp_path):
    settings = get_settings()
    assert settings.data_dir == isolated_backend
    assert settings.data_dir.is_relative_to(tmp_path)
    assert settings.resolved_database_url().endswith(f"{isolated_backend.as_posix()}/test.db")


@pytest.mark.filterwarnings("ignore:A test tried to use socket:UserWarning")
def test_network_access_is_blocked():
    import socket

    from pytest_socket import SocketConnectBlockedError

    with pytest.raises(SocketConnectBlockedError):
        socket.create_connection(("93.184.215.14", 443), timeout=1)


def test_singletons_start_empty():
    assert get_tensor_loader()._registered_models == {}


def test_tiny_gpt2_fixture_is_a_real_loadable_checkpoint(tiny_gpt2):
    assert (tiny_gpt2.path / "config.json").exists()
    assert (tiny_gpt2.path / "model.safetensors").exists()
    response = client.post(
        "/api/v1/models/inspect", json={"checkpoint_path": str(tiny_gpt2.path)}, headers=AUTH_HEADERS
    )
    assert response.status_code == 200, response.text
    manifest = response.json()
    assert manifest["total_parameters"] == tiny_gpt2.num_parameters
    names = {layer["name"] for layer in manifest["layers"]}
    assert any(".h.0." in n for n in names) and any(".h.1." in n for n in names)
