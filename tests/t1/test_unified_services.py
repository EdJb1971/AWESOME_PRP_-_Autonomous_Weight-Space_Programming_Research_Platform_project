"""Unified service layer (Slice 4.1): REST routes and agent tools share one execution path and Experiment context."""

import json

from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.core.auth import get_auth_token
from weightforge.datasets.registry import get_dataset_registry
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.services import scratch_session_id


def _client():
    return TestClient(app, headers={"Authorization": f"Bearer {get_auth_token()}"})


def _load_toy(tmp_path, name):
    path = tmp_path / name
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))


def test_same_patch_via_rest_and_agent_produces_identical_lineage_state_id_and_content_digest(tmp_path):
    client = _client()
    model_rest = _load_toy(tmp_path, "model-rest")
    model_agent = _load_toy(tmp_path, "model-agent")
    assert model_rest.base_fingerprint == model_agent.base_fingerprint

    patch_body_rest = {
        "model_id": model_rest.model_id,
        "patch_name": "unified-patch",
        "target_layer": "lm_head.weight",
        "operation": "sparse_edit",
        "indices": [[6, 0], [6, 1]],
        "values": [1.0, -1.0],
        "max_delta_l2": 5.0,
    }
    patch_body_agent = {
        **patch_body_rest,
        "model_id": model_agent.model_id,
    }

    # 1. Apply patch through direct REST route (auto-creates scratch experiment context)
    rest_resp = client.post("/api/v1/transforms/apply", json=patch_body_rest)
    assert rest_resp.status_code == 200, rest_resp.text
    rest_result = rest_resp.json()

    # 2. Apply identical patch through Agent tool_call
    sess_resp = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Agent parity test", "model_id": model_agent.model_id, "max_tool_calls": 10},
    )
    assert sess_resp.status_code == 200
    agent_session_id = sess_resp.json()["session_id"]

    agent_resp = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": agent_session_id,
            "tool_name": "apply_patch",
            "tool_arguments": patch_body_agent,
        },
    )
    assert agent_resp.status_code == 200, agent_resp.text
    agent_result = agent_resp.json()["output"]

    # Both paths produce the exact same logical state_id and measured content_digest (R1)
    assert rest_result["state_id"] == agent_result["state_id"]
    assert rest_result["content_digest"] == agent_result["content_digest"]
    assert rest_result["evaluated_state_id"] == agent_result["evaluated_state_id"]
    assert rest_result["evaluated_content_digest"] == agent_result["evaluated_content_digest"]
    assert rest_result["delta_norm"] == agent_result["delta_norm"]

    # Fetch lineage from the auto-created scratch experiment and from the agent session
    scratch_id = scratch_session_id(model_rest.model_id)
    rest_lineage = client.get(f"/api/v1/experiments/{scratch_id}/lineage").json()
    agent_lineage = client.get(f"/api/v1/experiments/{agent_session_id}/lineage").json()

    assert len(rest_lineage["steps"]) == 1
    assert len(agent_lineage["steps"]) == 1
    rest_step = rest_lineage["steps"][0]
    agent_step = agent_lineage["steps"][0]

    # Lineage records have identical phase, action, metrics, state_id, and content_digest
    assert rest_step["phase"] == agent_step["phase"] == "weight_transformation"
    assert rest_step["action"] == agent_step["action"] == "apply_patch"
    assert rest_step["state_id"] == agent_step["state_id"] == rest_result["state_id"]
    assert rest_step["content_digest"] == agent_step["content_digest"] == rest_result["content_digest"]
    assert rest_step["metrics"] == agent_step["metrics"]

    # Output summaries match across every state/measurement field (differing only in model_id and patch_id)
    rest_summary = {k: v for k, v in rest_step["output_summary"].items() if k not in {"model_id", "patch_id"}}
    agent_summary = {k: v for k, v in agent_step["output_summary"].items() if k not in {"model_id", "patch_id"}}
    assert rest_summary == agent_summary


def test_direct_rest_operations_leave_provenance_in_scratch_experiment(tmp_path):
    client = _client()
    handle = _load_toy(tmp_path, "model-scratch-flow")
    scratch_id = scratch_session_id(handle.model_id)

    # 1. Inspect tensor via REST
    r_inspect = client.post(
        "/api/v1/models/inspect/tensor",
        json={"model_id": handle.model_id, "tensor_name": "lm_head.weight", "max_singular_values": 4},
    )
    assert r_inspect.status_code == 200

    # 2. Trace module via REST
    r_trace = client.post(
        f"/api/v1/models/{handle.model_id}/trace",
        json={"prompt": "clean", "hook_point": "blocks[0].resid_post"},
    )
    assert r_trace.status_code == 200

    # 3. Intervene via REST
    r_intervene = client.post(
        f"/api/v1/models/{handle.model_id}/interventions",
        json={
            "operation": "zero",
            "prompt": "clean",
            "hook_point": "blocks[0].resid_post",
            "target_token": "target",
        },
    )
    assert r_intervene.status_code == 200

    # 4. Dry-run apply_patch does NOT pollute lineage
    r_dry = client.post(
        "/api/v1/transforms/apply",
        json={
            "model_id": handle.model_id,
            "target_layer": "lm_head.weight",
            "operation": "sparse_edit",
            "indices": [[6, 0]],
            "values": [0.5],
            "dry_run": True,
        },
    )
    assert r_dry.status_code == 200

    # 5. Real apply_patch and revert via REST
    r_apply = client.post(
        "/api/v1/transforms/apply",
        json={
            "model_id": handle.model_id,
            "target_layer": "lm_head.weight",
            "operation": "sparse_edit",
            "indices": [[6, 0]],
            "values": [0.5],
        },
    )
    assert r_apply.status_code == 200
    patch_id = r_apply.json()["patch_id"]

    r_revert = client.post(f"/api/v1/models/{handle.model_id}/patches/{patch_id}/revert")
    assert r_revert.status_code == 200

    # 6. Evaluate via REST
    ds_path = tmp_path / "eval.jsonl"
    ds_path.write_text(json.dumps({"prompt": "clean", "target": "target"}) + "\n", encoding="utf-8")
    ds_id = get_dataset_registry().import_file(ds_path, "Scratch Eval").dataset.dataset_id
    r_eval = client.post(
        "/api/v1/evaluations/run",
        json={
            "model_id": handle.model_id,
            "protocol": {"max_new_tokens": 1, "panels": [{"dataset_id": ds_id}]},
        },
    )
    assert r_eval.status_code == 200

    # Check scratch lineage contains all 6 non-dry-run operations in order with verified state_id and content_digest
    lineage = client.get(f"/api/v1/experiments/{scratch_id}/lineage").json()
    actions = [step["action"] for step in lineage["steps"]]
    assert actions == [
        "inspect_tensor",
        "trace_module",
        "intervene",
        "apply_patch",
        "revert_patch",
        "evaluate",
    ]
    # Revert restored baseline state_id and content_digest
    from weightforge.runtime.digests import logical_state_id

    assert lineage["steps"][4]["state_id"] == logical_state_id(handle.base_fingerprint, [])
    assert lineage["steps"][4]["content_digest"] == handle.base_fingerprint
