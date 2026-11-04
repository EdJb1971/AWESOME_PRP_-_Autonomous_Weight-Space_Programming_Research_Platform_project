"""Cross-domain contracts, bounded ingress, persistent auth, and safe binding."""

import importlib
import io
import json
import logging
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.config import get_settings
from backend.src.core.auth import get_auth_token
from backend.src.core.errors import BudgetExceeded, Conflict, Invalid, NotFound, NotImplemented
from backend.src.core.http import JsonFormatter, RequestMiddleware, logger
from backend.src.core.singletons import reset_singletons
from backend.src.main import app

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}
OPERATIONS = [
    (method.upper(), path)
    for path, operations in app.openapi()["paths"].items()
    if path.startswith("/api/v1/")
    for method in operations
    if method in {"get", "post"}
]
ROUTES = [
    (
        "inspection",
        "get_tensor_analyzer",
        "analyze_tensor",
        "/api/v1/models/inspect/tensor",
        {"model_id": "missing", "tensor_name": "w"},
    ),
    (
        "activations",
        "get_causal_intervention_engine",
        "patch_and_evaluate",
        "/api/v1/activations/intervene",
        {"model_id": "missing", "base_prompt": "hello", "target_layer": "w", "intervention_type": "ablate"},
    ),
    (
        "transforms",
        "get_rollback_manager",
        "rollback_to_baseline",
        "/api/v1/transforms/rollback",
        {"model_id": "missing", "patch_id": "missing"},
    ),
    (
        "benchmarks",
        "get_benchmark_runner",
        "evaluate_candidate",
        "/api/v1/benchmarks/run",
        {"model_id": "missing", "patch_id": "missing", "benchmark_suite": "suite", "split": "val"},
    ),
    (
        "orchestrator",
        "get_agent_protocol",
        "handle_tool_call",
        "/api/v1/agent/tool_call",
        {"session_id": "missing", "tool_name": "inspect_tensor", "tool_arguments": {}},
    ),
    (
        "catalog",
        "get_catalog_service",
        "register_patch",
        "/api/v1/catalog/register",
        {"session_id": "missing", "patch_id": "missing", "hypothesis": "test"},
    ),
]


@pytest.mark.parametrize("method,path", OPERATIONS)
@pytest.mark.parametrize("authorization", [None, "Basic abc", "Bearer", "Bearer wrong", "Bearer café"])
def test_every_api_operation_requires_the_shared_token(method, path, authorization):
    headers = {} if authorization is None else {"Authorization": authorization.encode("utf-8")}
    response = TestClient(app).request(method, path, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["code"] == "unauthorized"
    assert response.json()["request_id"] == response.headers["x-request-id"]


def test_openapi_declares_bearer_security_and_error_schemas():
    schema = app.openapi()
    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    for method, path in OPERATIONS:
        operation = schema["paths"][path][method.lower()]
        assert operation["security"] == [{"HTTPBearer": []}]
        assert operation["responses"]["404"]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")
        assert not any(p["name"].lower() == "authorization" for p in operation.get("parameters", []))
    assert "security" not in schema["paths"]["/health"]["get"]
    assert TestClient(app).get("/health").status_code == 200


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "failure,status,code",
    [
        (NotFound, 404, "not_found"),
        (Invalid, 400, "invalid"),
        (Conflict, 409, "conflict"),
        (BudgetExceeded, 403, "budget_exceeded"),
        (NotImplemented, 501, "not_implemented"),
    ],
)
def test_domain_error_status_table_is_identical_across_routers(monkeypatch, route, failure, status, code):
    domain, getter, method, path, payload = route

    async def fail(*args, **kwargs):
        raise failure("Known domain failure")

    module = importlib.import_module(f"backend.src.{domain}.router")
    monkeypatch.setattr(module, getter, lambda: SimpleNamespace(**{method: fail}))
    response = TestClient(app).post(path, json=payload, headers=AUTH)
    assert response.status_code == status, response.text
    assert response.json() == {
        "detail": "Known domain failure",
        "code": code,
        "request_id": response.headers["x-request-id"],
    }


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/api/v1/models/inspect/tensor", {"model_id": "missing", "tensor_name": "w"}),
        (
            "/api/v1/transforms/apply",
            {
                "model_id": "missing",
                "patch_id": "p",
                "target_layer": "w",
                "operation": "scalar_scale",
                "scale_factor": 2,
                "l2_budget": 1,
                "transform_type": "CONVENTIONAL",
            },
        ),
        ("/api/v1/transforms/rollback", {"model_id": "missing", "patch_id": "p"}),
        ("/api/v1/agent/tool_call", {"session_id": "missing", "tool_name": "inspect_tensor", "tool_arguments": {}}),
        ("/api/v1/catalog/register", {"session_id": "missing", "patch_id": "p", "hypothesis": "test"}),
    ],
)
def test_real_missing_resources_are_404(path, payload):
    response = TestClient(app).post(path, json=payload, headers=AUTH)
    assert response.status_code == 404, response.text


def test_token_generation_persistence_concurrency_and_permissions(monkeypatch, isolated_backend):
    monkeypatch.delenv("WEIGHTFORGE_AUTH_TOKEN")
    reset_singletons()
    with ThreadPoolExecutor(max_workers=8) as pool:
        tokens = list(pool.map(lambda _: get_auth_token(), range(16)))
    assert len(set(tokens)) == 1
    token = tokens[0]
    assert len(token) >= 43
    path = isolated_backend / "auth-token"
    assert path.read_text().strip() == token
    assert not list(isolated_backend.glob(".auth-*"))
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    reset_singletons()
    assert get_auth_token() == token
    client = TestClient(app)
    assert client.get("/api/v1/system/resources", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert client.get("/api/v1/system/resources", headers=AUTH).status_code == 401


def test_explicit_token_override_does_not_write_a_secret_file(isolated_backend):
    assert get_auth_token() == AUTH["Authorization"].removeprefix("Bearer ")
    assert not (isolated_backend / "auth-token").exists()


@pytest.mark.parametrize("tool", ["inspect_tensor", "apply_patch"])
def test_invalid_tool_arguments_are_client_errors(tool):
    client = TestClient(app)
    created = client.post("/api/v1/agent/session", json={"model_id": "model", "hypothesis": "test"}, headers=AUTH)
    assert created.status_code == 200
    response = client.post(
        "/api/v1/agent/tool_call",
        headers=AUTH,
        json={
            "session_id": created.json()["session_id"],
            "tool_name": tool,
            "tool_arguments": {},
        },
    )
    assert response.status_code == 400, response.text
    assert response.json()["code"] == "invalid"


def test_malformed_checkpoint_is_a_client_error(tmp_path):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(b"broken header")
    response = TestClient(app).post("/api/v1/models/inspect", json={"checkpoint_path": str(path)}, headers=AUTH)
    assert response.status_code == 400
    assert response.json()["code"] == "invalid"


@pytest.mark.parametrize("content", ["", "short", "a" * 5000, "x" * 32 + " with spaces"])
def test_corrupt_token_file_fails_closed(monkeypatch, isolated_backend, content):
    monkeypatch.delenv("WEIGHTFORGE_AUTH_TOKEN")
    reset_singletons()
    isolated_backend.mkdir()
    path = isolated_backend / "auth-token"
    path.write_text(content)
    with pytest.raises(RuntimeError, match="Invalid token file"):
        get_auth_token()
    assert path.read_text() == content


async def ingress(chunks, headers=()):
    """Raw ASGI requests allow testing chunking and dishonest length headers."""
    dispatched = []
    sent = []

    async def downstream(scope, receive, send):
        dispatched.append((await receive())["body"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    messages = [
        {"type": "http.request", "body": body, "more_body": i < len(chunks) - 1} for i, body in enumerate(chunks)
    ]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await RequestMiddleware(downstream)(
        {"type": "http", "method": "POST", "path": "/mutate", "headers": list(headers)}, receive, send
    )
    return sent, dispatched


@pytest.mark.parametrize(
    "chunks,headers,status",
    [
        ([b"12345"], [(b"content-length", b"5")], 200),
        ([b"123", b"45"], [], 200),
        ([b"123", b"456"], [], 413),
        ([b"123456"], [(b"content-length", b"1")], 413),
        ([b"1"], [(b"content-length", b"500")], 413),
        ([b"1"], [(b"content-length", b"9" * 5000)], 413),
        ([b"1"], [(b"content-length", b"-1")], 400),
        ([b"1"], [(b"content-length", b"2")], 400),
        ([b"1"], [(b"content-length", b"1"), (b"content-length", b"1")], 400),
    ],
)
async def test_body_limits_before_any_side_effect(monkeypatch, chunks, headers, status):
    monkeypatch.setenv("WEIGHTFORGE_MAX_REQUEST_BODY_BYTES", "5")
    reset_singletons()
    sent, dispatched = await ingress(chunks, headers)
    assert sent[0]["status"] == status
    assert bool(dispatched) == (status == 200)
    assert dict(sent[0]["headers"])[b"x-request-id"]


async def test_per_endpoint_limit_can_only_tighten_the_global_cap(monkeypatch):
    monkeypatch.setenv("WEIGHTFORGE_MAX_REQUEST_BODY_BYTES", "5")
    monkeypatch.setenv("WEIGHTFORGE_REQUEST_BODY_LIMITS", '{"/mutate": 2}')
    reset_singletons()
    sent, dispatched = await ingress([b"123"])
    assert sent[0]["status"] == 413
    assert not dispatched
    get_settings().request_body_limits["/mutate"] = 100
    sent, dispatched = await ingress([b"123456"])
    assert sent[0]["status"] == 413
    assert not dispatched


def test_unexpected_bugs_are_500_and_logs_never_include_secrets():
    test_app = FastAPI()
    test_app.add_middleware(RequestMiddleware)

    @test_app.get("/bug")
    async def bug():
        raise ValueError("private failure with a secret")

    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        response = TestClient(test_app).get("/bug?token=secret", headers={**AUTH, "X-Request-ID": "untrusted-id"})
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error."
    assert response.headers["x-request-id"] != "untrusted-id"
    event = json.loads(output.getvalue())
    assert event["request_id"] == response.headers["x-request-id"]
    assert event["status"] == 500
    assert "secret" not in output.getvalue()
    assert "private failure" not in response.text


@pytest.mark.parametrize("command", ["serve", "dev"])
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "example.com"])
def test_remote_bind_requires_explicit_cli_flag(monkeypatch, command, host):
    from backend.src import cli

    monkeypatch.setattr(sys, "argv", ["weightforge", command, "--host", host])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "host,flag", [("127.0.0.1", []), ("::1", []), ("localhost", []), ("0.0.0.0", ["--allow-remote"])]
)
def test_allowed_bind_and_startup_token(monkeypatch, capsys, host, flag):
    from backend.src import cli

    calls = []
    monkeypatch.setattr(sys, "argv", ["weightforge", "serve", "--host", host, *flag])
    monkeypatch.setattr(cli.uvicorn, "run", lambda *a, **kw: calls.append(kw))
    cli.main()
    assert calls[0]["host"] == host
    if flag:
        assert "WARNING" in capsys.readouterr().err
    with TestClient(app):
        pass
    assert f"WeightForge bearer token: {get_auth_token()}" in capsys.readouterr().out
