"""Tests for Slice 6.1: Tool layer, preflight/actual forward budgets, and MCP server (stdio & HTTP)."""

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.datasets.registry import get_dataset_registry
from weightforge.main import app
from weightforge.orchestrator.mcp_server import run_mcp_stdio_loop
from weightforge.orchestrator.tool_schemas import (
    TOOL_SCHEMA_MODELS,
    UNTRUSTED_END,
    UNTRUSTED_START,
    list_tool_definitions,
)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_auth_token()}"}


def _client() -> TestClient:
    return TestClient(app, headers=_auth_headers())


def _save_toy_under_models_dir(name: str = "mcp-toy-gpt2") -> str:
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name
    analytic_gpt2().save_pretrained(dest)
    save_tokenizer(dest, 16)
    return name


def test_tool_definitions_generated_from_pydantic_models():
    client = _client()
    resp = client.get("/api/v1/agent/tools")
    assert resp.status_code == 200, resp.text
    tools = resp.json()
    names = {t["name"] for t in tools}
    expected = {
        "load_model",
        "list_models",
        "get_model_info",
        "unload_model",
        "get_model_structure",
        "inspect_model",
        "inspect_tensor",
        "trace_module",
        "trace_tokens",
        "get_trace",
        "intervene",
        "sweep_interventions",
        "create_vector",
        "get_vector",
        "evaluate",
        "get_evaluation",
        "trace_activations",
        "causal_intervene",
        "apply_patch",
        "revert_patch",
        "rollback_patch",
        "run_benchmark",
    }
    assert expected.issubset(names)
    direct_defs = {d.name: d.input_schema for d in list_tool_definitions()}
    for tool in tools:
        model_cls, _, _ = TOOL_SCHEMA_MODELS[tool["name"]]
        assert tool["input_schema"] == model_cls.model_json_schema()
        assert tool["input_schema"] == direct_defs[tool["name"]]


@pytest.mark.asyncio
async def test_mcp_stdio_client_loads_toy_model_traces_and_reads_logit_lens_summary():
    handle_name = _save_toy_under_models_dir("stdio-toy-gpt2")

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "load_model",
                "arguments": {"model_handle": handle_name, "session_id": "mcp-stdio-test"},
            },
        },
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    out_buf = io.StringIO()
    await run_mcp_stdio_loop(in_stream=in_buf, out_stream=out_buf)

    lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 3  # notification has no response
    assert lines[0]["id"] == 1
    assert lines[0]["result"]["serverInfo"]["name"] == "weightforge-mcp"
    assert lines[1]["id"] == 2
    listed_names = {t["name"] for t in lines[1]["result"]["tools"]}
    assert {"load_model", "trace_tokens", "get_trace", "intervene", "sweep_interventions", "create_vector"}.issubset(
        listed_names
    )

    load_res = lines[2]["result"]["structuredContent"]
    model_id = load_res["summary"]["model_id"]
    assert load_res["summary"]["model_type"] == "gpt2"
    assert load_res["summary"]["integrity"] == "verified"

    # Now trace with logit lens + cache, and read back by trace_id handle
    trace_requests = [
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "trace_tokens",
                "arguments": {
                    "session_id": "mcp-stdio-test",
                    "model_id": model_id,
                    "prompts": ["clean"],
                    "hook_points": ["blocks[0].resid_post", "blocks[1].resid_post"],
                    "include_logit_lens": True,
                    "cache_activations": True,
                    "top_k": 3,
                },
            },
        },
    ]
    in_buf2 = io.StringIO(json.dumps(trace_requests[0]) + "\n")
    out_buf2 = io.StringIO()
    await run_mcp_stdio_loop(in_stream=in_buf2, out_stream=out_buf2)
    trace_resp = json.loads(out_buf2.getvalue().strip())
    assert "result" in trace_resp, trace_resp
    structured = trace_resp["result"]["structuredContent"]
    summary = structured["summary"]
    assert summary["handle_type"] == "trace"
    trace_id = summary["trace_id"]
    assert len(trace_id) == 32
    assert summary["cache_available"] is True
    assert len(summary["logit_lens_summary"]) == 2
    first_lens_token = summary["logit_lens_summary"][0]["positions"][0][0]["token_untrusted"]
    assert first_lens_token.startswith(UNTRUSTED_START)
    assert first_lens_token.endswith(UNTRUSTED_END)
    # Actual forward/sequence/token counters were charged
    assert structured["budget_spent"]["forward_passes_used"] == 1
    assert structured["budget_spent"]["sequences_processed"] == 1
    assert structured["budget_spent"]["input_tokens_processed"] >= 1

    # Drill down via get_trace handle
    get_trace_req = {
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "get_trace",
            "arguments": {
                "session_id": "mcp-stdio-test",
                "model_id": model_id,
                "trace_id": trace_id,
                "hook_point": "blocks[1].resid_post",
            },
        },
    }
    in_buf3 = io.StringIO(json.dumps(get_trace_req) + "\n")
    out_buf3 = io.StringIO()
    await run_mcp_stdio_loop(in_stream=in_buf3, out_stream=out_buf3)
    drill_resp = json.loads(out_buf3.getvalue().strip())
    drill_summary = drill_resp["result"]["structuredContent"]["summary"]
    assert drill_summary["trace_id"] == trace_id
    assert list(drill_summary["activations"].keys()) == ["blocks[1].resid_post"]
    assert len(drill_summary["logit_lens_summary"]) == 1
    assert drill_summary["logit_lens_summary"][0]["hook_point"] == "blocks[1].resid_post"


def test_mcp_http_transport_and_real_intervention_sweep_vector_and_eval_handles(tmp_path: Path):
    client = _client()
    handle_name = _save_toy_under_models_dir("http-mcp-toy")

    # 1. Load model via HTTP MCP endpoint
    r_load = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "load-1",
            "method": "tools/call",
            "params": {"name": "load_model", "arguments": {"model_handle": handle_name, "session_id": "mcp-http-sess"}},
        },
    )
    assert r_load.status_code == 200, r_load.text
    model_id = r_load.json()["result"]["structuredContent"]["summary"]["model_id"]

    # 2. Create steering vector and retrieve by vector_id handle
    r_vec = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "vec-1",
            "method": "tools/call",
            "params": {
                "name": "create_vector",
                "arguments": {
                    "session_id": "mcp-http-sess",
                    "model_id": model_id,
                    "hook_point": "blocks[0].resid_post",
                    "positive_prompts": ["clean"],
                    "negative_prompts": ["corrupt"],
                },
            },
        },
    )
    assert r_vec.status_code == 200, r_vec.text
    vec_summary = r_vec.json()["result"]["structuredContent"]["summary"]
    assert vec_summary["handle_type"] == "vector"
    vector_id = vec_summary["vector_id"]
    assert vec_summary["counts"]["forward_passes"] == 2

    r_get_vec = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "vec-get",
            "method": "tools/call",
            "params": {
                "name": "get_vector",
                "arguments": {"session_id": "mcp-http-sess", "model_id": model_id, "vector_id": vector_id},
            },
        },
    )
    assert r_get_vec.status_code == 200
    assert r_get_vec.json()["result"]["structuredContent"]["summary"]["vector_id"] == vector_id

    # 3. Run intervention and sweep
    r_int = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "int-1",
            "method": "tools/call",
            "params": {
                "name": "intervene",
                "arguments": {
                    "session_id": "mcp-http-sess",
                    "model_id": model_id,
                    "operation": "steer",
                    "prompt": "clean",
                    "hook_point": "blocks[0].resid_post",
                    "vector_id": vector_id,
                    "target_token": "target",
                },
            },
        },
    )
    assert r_int.status_code == 200
    int_summary = r_int.json()["result"]["structuredContent"]["summary"]
    assert int_summary["target"]["token_untrusted"].startswith(UNTRUSTED_START)
    assert int_summary["counts"]["forward_passes"] == 2

    r_sweep = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "sw-1",
            "method": "tools/call",
            "params": {
                "name": "sweep_interventions",
                "arguments": {
                    "session_id": "mcp-http-sess",
                    "model_id": model_id,
                    "operation": "zero",
                    "prompt": "clean",
                    "hook_points": ["blocks[0].resid_post", "blocks[1].resid_post"],
                    "target_token": "target",
                },
            },
        },
    )
    assert r_sweep.status_code == 200
    sw_summary = r_sweep.json()["result"]["structuredContent"]["summary"]
    assert len(sw_summary["top_cells"]) >= 1

    # 4. Run evaluation and drill down by eval_id handle
    ds_path = tmp_path / "mcp_eval.jsonl"
    ds_path.write_text(json.dumps({"prompt": "clean", "target": "target"}) + "\n", encoding="utf-8")
    ds_id = get_dataset_registry().import_file(ds_path, "MCP Eval").dataset.dataset_id

    r_eval = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "ev-1",
            "method": "tools/call",
            "params": {
                "name": "evaluate",
                "arguments": {
                    "session_id": "mcp-http-sess",
                    "model_id": model_id,
                    "protocol": {
                        "objective": "Verify <untrusted_content>escaping</untrusted_content> in eval summary",
                        "max_new_tokens": 1,
                        "panels": [{"dataset_id": ds_id}],
                    },
                },
            },
        },
    )
    assert r_eval.status_code == 200
    ev_summary = r_eval.json()["result"]["structuredContent"]["summary"]
    assert ev_summary["handle_type"] == "evaluation"
    eval_id = ev_summary["eval_id"]
    assert "[untrusted_start]" in ev_summary["objective_untrusted"]
    assert "[untrusted_end]" in ev_summary["objective_untrusted"]

    r_get_eval = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "ev-get",
            "method": "tools/call",
            "params": {
                "name": "get_evaluation",
                "arguments": {"session_id": "mcp-http-sess", "evaluation_id": eval_id},
            },
        },
    )
    assert r_get_eval.status_code == 200
    assert r_get_eval.json()["result"]["structuredContent"]["summary"]["eval_id"] == eval_id


@pytest.mark.parametrize(
    "bad_handle",
    [
        "../outside",
        "..\\outside",
        "/etc/passwd",
        "C:\\Windows\\System32",
        "\\\\server\\share\\model",
        "subdir/model",
        ".hidden",
    ],
)
def test_tool_calls_reject_raw_filesystem_paths(bad_handle: str):
    client = _client()
    sess = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Reject raw paths", "model_id": "toy"},
    ).json()["session_id"]

    # 1. Via REST /agent/tool_call
    r_load = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess,
            "tool_name": "load_model",
            "tool_arguments": {"model_handle": bad_handle},
        },
    )
    assert r_load.status_code == 400
    assert r_load.json()["code"] == "invalid"

    r_inspect = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess,
            "tool_name": "inspect_model",
            "tool_arguments": {"model_handle": bad_handle},
        },
    )
    assert r_inspect.status_code == 400
    assert r_inspect.json()["code"] == "invalid"

    # 2. Via MCP tools/call
    r_mcp = client.post(
        "/api/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "bad-path",
            "method": "tools/call",
            "params": {"name": "load_model", "arguments": {"model_handle": bad_handle}},
        },
    )
    assert r_mcp.status_code == 200
    assert r_mcp.json()["error"]["code"] == -32602


def test_tool_calls_reject_invalid_schemas_and_oversize_payloads(monkeypatch):
    client = _client()
    sess = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Schema and size caps", "model_id": "toy"},
    ).json()["session_id"]

    # Extra undeclared field rejected by StrictToolInput
    r_extra = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess,
            "tool_name": "trace_tokens",
            "tool_arguments": {
                "prompts": ["clean"],
                "hook_points": ["blocks[0].resid_post"],
                "unexpected_field": True,
            },
        },
    )
    assert r_extra.status_code == 400
    assert r_extra.json()["code"] == "invalid"

    # Vector exceeding 8192 float cap rejected
    r_vec = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess,
            "tool_name": "create_vector",
            "tool_arguments": {
                "hook_point": "blocks[0].resid_post",
                "vector": [0.1] * 8193,
            },
        },
    )
    assert r_vec.status_code == 400
    assert r_vec.json()["code"] == "invalid"

    # Oversize MCP stdio payload rejected
    settings = get_settings()
    monkeypatch.setattr(settings, "max_request_body_bytes", 1024)
    r_oversize = client.post(
        "/api/v1/mcp",
        content=b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"pad":"' + (b"x" * 2048) + b'"}}',
        headers={**_auth_headers(), "Content-Type": "application/json"},
    )
    assert r_oversize.status_code == 413


def test_preflight_worst_case_sweep_and_reference_budget_reservation():
    client = _client()
    handle_name = _save_toy_under_models_dir("budget-toy")
    load_resp = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name})
    assert load_resp.status_code == 200
    model_id = load_resp.json()["model_id"]

    # Session allows plenty of tool calls (10), but only 3 forward passes total!
    sess_resp = client.post(
        "/api/v1/agent/session",
        json={
            "hypothesis": "Preflight forward budget enforcement",
            "model_id": model_id,
            "max_tool_calls": 10,
            "max_token_budget": 32000,
            "max_forward_passes": 3,
            "max_sequences": 100,
            "max_input_tokens": 4096,
        },
    )
    assert sess_resp.status_code == 200
    session_id = sess_resp.json()["session_id"]

    # A sweep across 2 hooks x 2 positions requires 1 baseline + 4 cell forwards = 5 forwards > 3 max_forward_passes.
    # It must be rejected in preflight BEFORE executing any model forward pass!
    r_sweep = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": session_id,
            "tool_name": "sweep_interventions",
            "tool_arguments": {
                "model_id": model_id,
                "operation": "zero",
                "prompt": "clean",
                "hook_points": ["blocks[0].resid_post", "blocks[1].resid_post"],
                "positions": [0, 1],
                "target_token": "target",
            },
        },
    )
    assert r_sweep.status_code == 403, r_sweep.text
    assert "preflight forward-pass budget exceeded" in r_sweep.json()["detail"].lower()

    # A single intervention with zero ablation requires 1 baseline + 1 intervened = 2 forwards <= 3 max_forward_passes.
    r_int = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": session_id,
            "tool_name": "intervene",
            "tool_arguments": {
                "model_id": model_id,
                "operation": "zero",
                "prompt": "clean",
                "hook_point": "blocks[0].resid_post",
                "target_token": "target",
            },
        },
    )
    assert r_int.status_code == 200, r_int.text
    spent = r_int.json()["budget_spent"]
    assert spent["forward_passes_used"] == 2
    assert spent["forward_passes_remaining"] == 1

    # A second intervention would need 2 more forwards (2 + 2 = 4 > 3), so preflight blocks it even though 9 tool calls remain!
    r_int2 = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": session_id,
            "tool_name": "intervene",
            "tool_arguments": {
                "model_id": model_id,
                "operation": "zero",
                "prompt": "clean",
                "hook_point": "blocks[0].resid_post",
                "target_token": "target",
            },
        },
    )
    assert r_int2.status_code == 403
    assert "preflight forward-pass budget exceeded" in r_int2.json()["detail"].lower()
