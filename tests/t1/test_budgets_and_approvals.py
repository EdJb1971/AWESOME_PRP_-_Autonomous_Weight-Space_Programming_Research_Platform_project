"""Tests for Slice 6.2: Atomic budget reservations, evidence policies, session states, and state-bound approvals."""

import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.datasets.registry import get_dataset_registry
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.main import app


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_auth_token()}"}


def _client() -> TestClient:
    return TestClient(app, headers=_auth_headers())


def _save_toy_under_models_dir(name: str = "s62-toy-gpt2") -> str:
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name
    analytic_gpt2().save_pretrained(dest)
    save_tokenizer(dest, 16)
    return name


def test_architecture_8_2_budget_bypass_probe_fails_to_bypass(tmp_path: Path):
    """Regression test for ARCHITECTURE.md §8.2 / D6:
    12 apply_patch agent calls on a 500-token session must NEVER mutate the weight on 403.
    The number of actual weight increments must exactly equal the number of 200 responses,
    and every executed mutation must appear in lineage.
    """
    client = _client()
    loader = get_tensor_loader()
    model_file = tmp_path / "probe_model.safetensors"
    save_file({"layer1.weight": torch.zeros(4, 4, dtype=torch.float32)}, str(model_file))
    model_id = "probe-d6-model"
    loader.register_model_checkpoint(model_id, str(model_file))

    sess_resp = client.post(
        "/api/v1/agent/session",
        json={
            "hypothesis": "ARCHITECTURE.md 8.2 budget-bypass probe",
            "model_id": model_id,
            "max_tool_calls": 20,
            "max_token_budget": 500,
        },
    )
    assert sess_resp.status_code == 200, sess_resp.text
    session_id = sess_resp.json()["session_id"]

    statuses = []
    for _ in range(12):
        resp = client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": session_id,
                "tool_name": "apply_patch",
                "tool_arguments": {
                    "model_id": model_id,
                    "target_layer": "layer1.weight",
                    "operation": "sparse_edit",
                    "indices": [[0, 0]],
                    "values": [1.0],
                    "max_delta_l2": 10.0,
                },
            },
        )
        statuses.append(resp.status_code)

    ok_count = statuses.count(200)
    forbidden_count = statuses.count(403)
    assert ok_count >= 1
    assert forbidden_count >= 1
    assert ok_count + forbidden_count == 12

    # Crucial invariant: the live weight at [0, 0] was incremented ONLY on 200 responses, never on 403!
    live_val = float(loader.parameter(model_id, "layer1.weight")[0, 0].item())
    assert live_val == pytest.approx(float(ok_count))

    # Every single executed patch is recorded in lineage
    lineage = client.get(f"/api/v1/experiments/{session_id}/lineage").json()
    applied_steps = [s for s in lineage["steps"] if s["action"] == "apply_patch"]
    assert len(applied_steps) == ok_count


def test_session_model_scope_binding_blocks_cross_model_access(tmp_path: Path):
    """Fixes D18 / §3.8: a session bound to model A cannot inspect, patch, or intervene on model B."""
    client = _client()
    loader = get_tensor_loader()
    for mid in ("scope-model-a", "scope-model-b"):
        p = tmp_path / f"{mid}.safetensors"
        save_file({"layer1.weight": torch.zeros(4, 4, dtype=torch.float32)}, str(p))
        loader.register_model_checkpoint(mid, str(p))

    sess_id = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Model scope isolation", "model_id": "scope-model-a"},
    ).json()["session_id"]

    # Attempting to patch scope-model-b from scope-model-a's session is rejected with 403
    resp = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess_id,
            "tool_name": "apply_patch",
            "tool_arguments": {
                "model_id": "scope-model-b",
                "target_layer": "layer1.weight",
                "operation": "sparse_edit",
                "indices": [[0, 0]],
                "values": [1.0],
            },
        },
    )
    assert resp.status_code == 403, resp.text
    assert "bound to model 'scope-model-a'" in resp.json()["detail"]
    assert float(loader.parameter("scope-model-b", "layer1.weight")[0, 0].item()) == 0.0


def test_session_states_active_paused_completed_aborted(tmp_path: Path):
    """Sessions support active, paused, completed, and aborted states; non-active sessions refuse tool execution."""
    client = _client()
    loader = get_tensor_loader()
    p = tmp_path / "state_model.safetensors"
    save_file({"layer1.weight": torch.ones(4, 4, dtype=torch.float32)}, str(p))
    loader.register_model_checkpoint("state-model", str(p))

    sess_id = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Session state lifecycle", "model_id": "state-model"},
    ).json()["session_id"]

    # Pause session -> tool call fails with 409 Conflict
    r_pause = client.post(f"/api/v1/agent/sessions/{sess_id}/status", json={"status": "paused"})
    assert r_pause.status_code == 200
    assert r_pause.json()["status"] == "paused"

    r_call_paused = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess_id,
            "tool_name": "inspect_tensor",
            "tool_arguments": {"tensor_name": "layer1.weight"},
        },
    )
    assert r_call_paused.status_code == 409

    # Resume to active -> tool call succeeds
    r_resume = client.post(f"/api/v1/agent/sessions/{sess_id}/status", json={"status": "active"})
    assert r_resume.status_code == 200
    r_call_active = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess_id,
            "tool_name": "inspect_tensor",
            "tool_arguments": {"tensor_name": "layer1.weight"},
        },
    )
    assert r_call_active.status_code == 200

    # Abort session -> terminal state; cannot transition back to active and retains lineage
    r_abort = client.post(f"/api/v1/agent/sessions/{sess_id}/status", json={"status": "aborted"})
    assert r_abort.status_code == 200
    assert r_abort.json()["status"] == "aborted"

    r_reopen = client.post(f"/api/v1/agent/sessions/{sess_id}/status", json={"status": "active"})
    assert r_reopen.status_code == 409

    lineage = client.get(f"/api/v1/experiments/{sess_id}/lineage").json()
    assert lineage["status"] == "aborted"
    assert len(lineage["steps"]) == 1


def test_evidence_policies_and_one_shot_vs_iterative_search_enforcement(tmp_path: Path):
    """Test weights_only, attention_only, activation_access, output_access, and one_shot vs iterative_search."""
    client = _client()
    handle_name = _save_toy_under_models_dir("policy-toy")
    model_id = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name}).json()["model_id"]

    # 1. weights_only: allows inspect_tensor and apply_patch, forbids any forward pass (trace_module, trace_tokens, intervene, evaluate)
    s_weights = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Weights only", "model_id": model_id, "evidence_policy": "weights_only"},
    ).json()["session_id"]

    assert (
        client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": s_weights,
                "tool_name": "inspect_tensor",
                "tool_arguments": {"tensor_name": "lm_head.weight"},
            },
        ).status_code
        == 200
    )
    for forbidden_tool, args in [
        ("trace_module", {"prompt": "clean", "hook_point": "blocks[0].attn.out"}),
        ("trace_tokens", {"prompts": ["clean"], "hook_points": ["blocks[0].resid_post"]}),
        (
            "intervene",
            {"operation": "zero", "prompt": "clean", "hook_point": "blocks[0].resid_post", "target_token": "target"},
        ),
    ]:
        r = client.post(
            "/api/v1/agent/tool_call",
            json={"session_id": s_weights, "tool_name": forbidden_tool, "tool_arguments": args},
        )
        assert r.status_code == 403, f"{forbidden_tool} should be blocked under weights_only"

    # 2. attention_only: allows blocks[0].attn.out trace without logit lens, blocks resid_post and logit lens
    s_attn = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Attention only", "model_id": model_id, "evidence_policy": "attention_only"},
    ).json()["session_id"]

    assert (
        client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": s_attn,
                "tool_name": "trace_tokens",
                "tool_arguments": {
                    "prompts": ["clean"],
                    "hook_points": ["blocks[0].attn.out"],
                    "include_logit_lens": False,
                },
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": s_attn,
                "tool_name": "trace_tokens",
                "tool_arguments": {"prompts": ["clean"], "hook_points": ["blocks[0].resid_post"]},
            },
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": s_attn,
                "tool_name": "trace_tokens",
                "tool_arguments": {
                    "prompts": ["clean"],
                    "hook_points": ["blocks[0].attn.out"],
                    "include_logit_lens": True,
                },
            },
        ).status_code
        == 403
    )

    # 3. activation_access: allows resid_post trace without logit lens, forbids logit_lens, intervene, and evaluate
    s_act = client.post(
        "/api/v1/agent/session",
        json={"hypothesis": "Activation access", "model_id": model_id, "evidence_policy": "activation_access"},
    ).json()["session_id"]

    assert (
        client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": s_act,
                "tool_name": "trace_tokens",
                "tool_arguments": {
                    "prompts": ["clean"],
                    "hook_points": ["blocks[0].resid_post"],
                    "include_logit_lens": False,
                },
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": s_act,
                "tool_name": "trace_tokens",
                "tool_arguments": {
                    "prompts": ["clean"],
                    "hook_points": ["blocks[0].resid_post"],
                    "include_logit_lens": True,
                },
            },
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/agent/tool_call",
            json={
                "session_id": s_act,
                "tool_name": "intervene",
                "tool_arguments": {
                    "operation": "zero",
                    "prompt": "clean",
                    "hook_point": "blocks[0].resid_post",
                    "target_token": "target",
                },
            },
        ).status_code
        == 403
    )

    # 4. one_shot search_mode: allows exactly 1 committed patch and 1 evaluation; blocks a second attempt
    ds_path = tmp_path / "oneshot_eval.jsonl"
    ds_path.write_text(json.dumps({"prompt": "clean", "target": "target"}) + "\n", encoding="utf-8")
    ds_id = get_dataset_registry().import_file(ds_path, "OneShot Eval").dataset.dataset_id

    s_oneshot = client.post(
        "/api/v1/agent/session",
        json={
            "hypothesis": "One-shot edit policy",
            "model_id": model_id,
            "evidence_policy": "output_access",
            "search_mode": "one_shot",
        },
    ).json()["session_id"]

    # First patch succeeds
    r_p1 = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": s_oneshot,
            "tool_name": "apply_patch",
            "tool_arguments": {
                "target_layer": "lm_head.weight",
                "operation": "sparse_edit",
                "indices": [[6, 0]],
                "values": [0.1],
            },
        },
    )
    assert r_p1.status_code == 200

    # Second patch in one_shot mode is blocked with 403
    r_p2 = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": s_oneshot,
            "tool_name": "apply_patch",
            "tool_arguments": {
                "target_layer": "lm_head.weight",
                "operation": "sparse_edit",
                "indices": [[6, 1]],
                "values": [0.1],
            },
        },
    )
    assert r_p2.status_code == 403
    assert "one_shot" in r_p2.json()["detail"]

    # First evaluation succeeds
    r_e1 = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": s_oneshot,
            "tool_name": "evaluate",
            "tool_arguments": {"protocol": {"max_new_tokens": 1, "panels": [{"dataset_id": ds_id}]}},
        },
    )
    assert r_e1.status_code == 200

    # Second evaluation in one_shot mode is blocked with 403, and cannot be bypassed
    r_e2 = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": s_oneshot,
            "tool_name": "evaluate",
            "tool_arguments": {"protocol": {"max_new_tokens": 1, "panels": [{"dataset_id": ds_id}]}},
        },
    )
    assert r_e2.status_code == 403


def test_human_approval_binding_stale_state_rejection_and_publication_permissions():
    """Mutating tools require human approval when configured; approvals bind to state, operation, and scope.
    Stale approvals (after state changes or argument changes) or denied approvals cannot authorize mutations.
    """
    client = _client()
    handle_name = _save_toy_under_models_dir("approval-toy")
    loaded = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name}).json()
    model_id = loaded["model_id"]
    initial_state_id = loaded["state_id"]

    sess_resp = client.post(
        "/api/v1/agent/session",
        json={
            "hypothesis": "State-bound approval test",
            "model_id": model_id,
            "require_approval_for": ["apply_patch", "register_catalog"],
            "publication_permission": "local_export_only",
        },
    )
    assert sess_resp.status_code == 200
    sess_id = sess_resp.json()["session_id"]

    patch_args = {
        "target_layer": "lm_head.weight",
        "operation": "sparse_edit",
        "indices": [[6, 0]],
        "values": [0.25],
    }

    # 1. Calling apply_patch without approval is blocked (403), does NOT mutate model, and creates a pending approval
    r_unapproved = client.post(
        "/api/v1/agent/tool_call",
        json={"session_id": sess_id, "tool_name": "apply_patch", "tool_arguments": patch_args},
    )
    assert r_unapproved.status_code == 403
    assert "requires human approval" in r_unapproved.json()["detail"]
    assert client.get(f"/api/v1/models/{model_id}").json()["state_id"] == initial_state_id

    approvals = client.get(f"/api/v1/agent/sessions/{sess_id}/approvals").json()
    assert len(approvals) == 1
    appr_id = approvals[0]["approval_id"]
    assert approvals[0]["status"] == "pending"
    assert approvals[0]["state_id_before"] == initial_state_id

    # 2. Approve the request
    r_decide = client.post(
        f"/api/v1/agent/sessions/{sess_id}/approvals/{appr_id}/decide",
        json={"decision": "approved", "reason": "Verified sparse edit coordinate"},
    )
    assert r_decide.status_code == 200
    assert r_decide.json()["status"] == "approved"

    # 3. Attempting to use that approval_id with DIFFERENT arguments fails with 409 Conflict (stale/mismatched)
    r_tampered = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess_id,
            "tool_name": "apply_patch",
            "approval_id": appr_id,
            "tool_arguments": {**patch_args, "values": [9.99]},
        },
    )
    assert r_tampered.status_code == 409
    assert client.get(f"/api/v1/models/{model_id}").json()["state_id"] == initial_state_id

    # 4. Executing with the exact approved state and arguments succeeds and consumes the approval
    r_approved = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess_id,
            "tool_name": "apply_patch",
            "approval_id": appr_id,
            "tool_arguments": patch_args,
        },
    )
    assert r_approved.status_code == 200, r_approved.text
    new_state_id = r_approved.json()["output"]["state_id"]
    assert new_state_id != initial_state_id

    # 5. Reusing the consumed approval fails with 409 Conflict
    r_reuse = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess_id,
            "tool_name": "apply_patch",
            "approval_id": appr_id,
            "tool_arguments": patch_args,
        },
    )
    assert r_reuse.status_code == 409

    # 6. External publication scope is rejected when session only permits local_export_only
    r_ext_pub = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess_id,
            "tool_name": "register_catalog",
            "tool_arguments": {
                "regression_id": "0" * 32,
                "publication_scope": "external_publication",
            },
        },
    )
    assert r_ext_pub.status_code == 403
    assert "external_publication" in r_ext_pub.json()["detail"]


def test_stale_approval_rejected_when_model_state_changes_and_arguments_sanitized_in_lineage():
    """Prove that an approval granted on state S0 is rejected with 409 Conflict once the model
    transitions to state S1, and that large vector/value arrays in tool_arguments are sanitized in lineage (D18).
    """
    client = _client()
    handle_name = _save_toy_under_models_dir("stale-state-toy")
    loaded = client.post("/api/v1/models/load", json={"checkpoint_path": handle_name}).json()
    model_id = loaded["model_id"]
    state_s0 = loaded["state_id"]

    sess_id = client.post(
        "/api/v1/agent/session",
        json={
            "hypothesis": "Stale state approval rejection and D18 sanitization",
            "model_id": model_id,
            "require_approval_for": ["apply_patch"],
        },
    ).json()["session_id"]

    patch_args = {
        "target_layer": "lm_head.weight",
        "operation": "sparse_edit",
        "indices": [[i, 0] for i in range(16)] + [[i, 1] for i in range(16)] + [[0, 2]],
        "values": [0.05] * 33,
    }

    # 1. Request patch on state S0 -> 403 approval required
    r_req = client.post(
        "/api/v1/agent/tool_call",
        json={"session_id": sess_id, "tool_name": "apply_patch", "tool_arguments": patch_args},
    )
    assert r_req.status_code == 403
    approvals = client.get(f"/api/v1/agent/sessions/{sess_id}/approvals").json()
    appr_s0 = approvals[0]["approval_id"]
    assert approvals[0]["state_id_before"] == state_s0
    # D18 check: stored tool_arguments on approval and lineage sanitized the 33-element values/indices arrays
    assert approvals[0]["tool_arguments"]["values"]["_sanitized_vector"] is True
    assert approvals[0]["tool_arguments"]["values"]["length"] == 33
    assert len(approvals[0]["tool_arguments"]["values"]["preview"]) == 8

    # 2. Human approves appr_s0 while model is at S0
    assert (
        client.post(
            f"/api/v1/agent/sessions/{sess_id}/approvals/{appr_s0}/decide",
            json={"decision": "approved"},
        ).status_code
        == 200
    )

    # 3. Meanwhile, a direct workbench patch advances the model from S0 to S1!
    r_direct = client.post(
        "/api/v1/transforms/apply",
        json={
            "model_id": model_id,
            "target_layer": "lm_head.weight",
            "operation": "sparse_edit",
            "indices": [[1, 0]],
            "values": [0.5],
        },
    )
    assert r_direct.status_code == 200
    state_s1 = r_direct.json()["state_id"]
    assert state_s1 != state_s0

    # 4. Now the agent tries to execute the exact same patch_args using appr_s0, but the model is on S1!
    # Must be rejected with 409 Conflict because state_id_before/content_digest_before no longer match!
    r_stale = client.post(
        "/api/v1/agent/tool_call",
        json={
            "session_id": sess_id,
            "tool_name": "apply_patch",
            "approval_id": appr_s0,
            "tool_arguments": patch_args,
        },
    )
    assert r_stale.status_code == 409, r_stale.text
    assert "stale or mismatched approval" in r_stale.json()["detail"].lower()
    # Model state remains at S1 (not mutated to S2)
    assert client.get(f"/api/v1/models/{model_id}").json()["state_id"] == state_s1
