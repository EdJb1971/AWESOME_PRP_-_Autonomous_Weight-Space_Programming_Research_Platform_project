"""Closed-form metrics, measured work, state/cache integrity and conversation mechanics."""

import asyncio
import json
import math
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoConfig, AutoModelForCausalLM

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.errors import BudgetExceeded, Invalid, StateIntegrityError
from weightforge.core.singletons import reset_singletons
from weightforge.datasets.registry import get_dataset_registry
from weightforge.evaluation.engine import evaluation_root, get_evaluation_engine
from weightforge.evaluation.schemas import EvaluationRequest
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.transform_engine import get_weight_transform_engine

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}


@pytest.fixture
def handle(tmp_path):
    source = tmp_path / "evaluation-model"
    analytic_gpt2().save_pretrained(source)
    save_tokenizer(source, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(source)))


def dataset(tmp_path, *records):
    path = tmp_path / "eval-input.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return get_dataset_registry().import_file(path, "Evaluation fixture").dataset.dataset_id


def request(handle, dataset_id, metrics=None, **protocol):
    return EvaluationRequest(
        model_id=handle.model_id,
        protocol={
            "max_new_tokens": 1,
            "panels": [
                {
                    "dataset_id": dataset_id,
                    "requirements": [{"metric": name} for name in metrics or ["accuracy", "mean_target_logprob"]],
                }
            ],
            **protocol,
        },
    )


def run(handle, dataset_id, metrics=None, **protocol):
    return get_evaluation_engine().run(request(handle, dataset_id, metrics, **protocol))


def test_all_metrics_equal_independent_closed_form_and_counts(handle, tmp_path):
    dataset_id = dataset(
        tmp_path,
        {"prompt": "clean", "target": "target", "contrast": "word7", "group_id": "related"},
        {"prompt": "clean", "choices": ["word7", "target"], "label": 1, "group_id": "related"},
        {"prompt": "clean target word7", "task": "lm"},
    )
    result = run(handle, dataset_id, ["accuracy", "mean_target_logprob", "logit_difference", "perplexity"])
    logit = 2 / math.sqrt(0.25 + 1e-5)
    log_z = math.log(math.exp(logit) + 15)
    metrics = result.panels[0].metrics
    assert metrics["accuracy"].value == 1
    assert metrics["accuracy"].examples == 2
    assert metrics["mean_target_logprob"].value == pytest.approx(logit - log_z, abs=1e-6)
    assert metrics["mean_target_logprob"].tokens == 2
    assert metrics["logit_difference"].value == pytest.approx(logit, abs=1e-6)
    assert metrics["perplexity"].value == pytest.approx(math.exp((log_z - logit + math.log(16)) / 2), abs=1e-5)
    assert result.counts.forward_invocations == 4  # Five score rows in three batches, one generation batch.
    assert result.counts.sequences == 6
    assert result.counts.input_tokens == 12
    assert result.counts.generated_tokens == 1
    assert len(result.panels[0].groups) == 2
    assert result.panels[0].completion_rate == 0
    assert result.panels[0].token_limit_rate == 1
    assert result.decision == "descriptive"
    assert result.status == "completed"


def test_multi_token_probability_masks_padding_and_choice_scoring(handle, tmp_path):
    dataset_id = dataset(
        tmp_path,
        {"prompt": "clean", "target": "target word7"},
        {"prompt": "clean corrupt clean", "choices": ["target", "target word7"], "label": 0},
    )
    result = run(handle, dataset_id)
    logit = 2 / math.sqrt(0.25 + 1e-5)
    single = logit - math.log(math.exp(logit) + 15)
    assert result.panels[0].metrics["mean_target_logprob"].value == pytest.approx(
        (2 * single - math.log(16)) / 3, abs=1e-6
    )
    assert result.panels[0].examples[0].accuracy == 0
    assert result.panels[0].examples[1].accuracy == 1
    assert result.counts.input_tokens == 3 + 4 + 5 + 1


def test_cache_r2_fresh_runs_and_model_identity(handle, tmp_path, monkeypatch):
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    req = request(handle, dataset_id)
    engine = get_evaluation_engine()
    original_weights = {name: p.clone() for name, p in handle.module.named_parameters()}
    original_state = handle.state_id
    original = engine.run(req)
    cached = engine.run(req)
    assert cached.cache_hit and cached.evaluation_id == original.evaluation_id
    assert cached.request_counts.forward_invocations == 0
    assert cached.counts == original.counts
    repeat = engine.run(req.model_copy(update={"use_cache": False}))
    assert not repeat.cache_hit and repeat.evaluation_id != original.evaluation_id
    assert repeat.panels == original.panels  # Exact R2 per-example scores.
    assert repeat.cache_key == original.cache_key
    assert original_state == handle.state_id
    assert all(
        torch.equal(value, dict(handle.module.named_parameters())[name]) for name, value in original_weights.items()
    )
    changed = req.model_copy(deep=True)
    changed.protocol.max_new_tokens = 2
    assert engine.run(changed).cache_key != original.cache_key
    changed = req.model_copy(deep=True)
    changed.protocol.objective = "A different declared study"
    assert engine.run(changed).cache_key != original.cache_key
    with torch.no_grad():
        handle.module.lm_head.weight[6, 0] += 1
    with pytest.raises(StateIntegrityError):
        engine.run(req)  # Full scan before lookup: no stale cached result.


def test_cache_config_tokenizer_buffers_environment_and_seed(handle, tmp_path, monkeypatch):
    from weightforge.evaluation import engine as engine_module

    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    req = request(handle, dataset_id)
    engine = get_evaluation_engine()
    baseline = engine.run(req)
    handle.config.layer_norm_epsilon = 0.02
    assert engine.run(req).cache_key != baseline.cache_key
    handle.config.layer_norm_epsilon = 1e-5
    handle.tokenizer.padding_side = "left"
    assert engine.run(req).cache_key != baseline.cache_key
    handle.tokenizer.padding_side = "right"
    handle.module.register_buffer("extra_evaluation_buffer", torch.tensor(1.0))
    buffered = engine.run(req)
    assert buffered.cache_key != baseline.cache_key
    assert engine.run(req.model_copy(update={"seed": 1})).cache_key != buffered.cache_key
    monkeypatch.setattr(get_settings(), "max_evaluation_context_tokens", 16)
    assert engine.run(req).cache_key != buffered.cache_key
    original_evidence = engine_module.evidence

    def altered_evidence(h, seed):
        value = original_evidence(h, seed)
        value["environment"]["test_backend_version"] = "another"
        return value

    monkeypatch.setattr(engine_module, "evidence", altered_evidence)
    assert not engine.run(req).cache_hit


@pytest.mark.parametrize(
    "operation,kwargs",
    [("sparse_edit", {"indices": [[6, 0]], "values": [0.25]}), ("scalar_scale", {"scale_factor": 0.5})],
)
def test_same_protocol_for_edit_methods_and_external_base(handle, tmp_path, operation, kwargs):
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    baseline = run(handle, dataset_id)
    patch = PatchManifest(model_id=handle.model_id, target_layer="lm_head.weight", operation=operation, **kwargs)
    asyncio.run(get_weight_transform_engine().apply_patch(patch))
    edited = run(handle, dataset_id)
    assert edited.protocol_digest == baseline.protocol_digest
    assert edited.content_digest != baseline.content_digest
    assert edited.state_id != baseline.state_id
    external = tmp_path / "external"
    handle.module.save_pretrained(external)
    save_tokenizer(external, 16)
    another = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(external)))
    measured = run(another, dataset_id)
    assert measured.protocol_digest == baseline.protocol_digest
    assert measured.content_digest == edited.content_digest
    assert measured.state_id != edited.state_id


@pytest.mark.parametrize("history_policy", ["carry", "reset"])
def test_conversation_uses_generated_not_gold_history_and_reports_turns(handle, tmp_path, monkeypatch, history_policy):
    seen = []

    def scripted_forward(input_ids, attention_mask, use_cache):
        seen.extend([row[mask.bool()].tolist() for row, mask in zip(input_ids, attention_mask)])
        logits = torch.zeros((*input_ids.shape, 16))
        logits[..., 7] = 5
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(handle.module, "forward", scripted_forward)
    dataset_id = dataset(
        tmp_path,
        {
            "task": "conversation",
            "prompt": "clean",
            "history_policy": history_policy,
            "group_id": "PRIVATE_GROUP",
            "turns": [{"user": "clean", "target": "word8"}, {"user": "corrupt", "target": "word8", "challenge": True}],
        },
    )
    result = run(handle, dataset_id)
    assert result.status == "completed"
    assert len(seen) == 4
    assert 8 not in seen[3]  # Gold answer never enters generated history.
    assert (7 in seen[3]) == (history_policy == "carry")
    assert [item.turn for item in result.panels[0].examples] == [1, 2]
    assert result.panels[0].examples[1].challenge is True
    assert result.panels[0].metrics["accuracy"].value == 0
    assert len(result.panels[0].groups) == 1
    assert "PRIVATE_GROUP" not in result.model_dump_json()
    repeated = get_evaluation_engine().run(request(handle, dataset_id).model_copy(update={"use_cache": False}))
    assert repeated.panels == result.panels


def test_eos_counts_and_rng_preserved(handle, tmp_path, monkeypatch):
    def scripted_forward(input_ids, attention_mask, use_cache):
        logits = torch.zeros((*input_ids.shape, 16))
        logits[..., 2] = 9
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(handle.module, "forward", scripted_forward)
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    rng = torch.random.get_rng_state().clone()
    result = run(handle, dataset_id, max_new_tokens=8)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert result.counts.generated_tokens == 1
    assert result.counts.forward_invocations == 2
    assert result.panels[0].completion_rate == 1
    assert result.panels[0].examples[0].stop_reason == "eos"


def test_context_reject_and_explicit_truncation(handle, tmp_path):
    dataset_id = dataset(tmp_path, {"prompt": "clean " * 35, "target": "target"})
    with pytest.raises(Invalid, match="context"):
        run(handle, dataset_id)
    result = run(handle, dataset_id, context_policy="truncate_left")
    assert result.panels[0].examples[0].truncated_context_tokens == 4
    assert result.panels[0].metrics["accuracy"].value == 1


def test_missing_metric_incomplete_not_zero_or_cached_success(handle, tmp_path):
    dataset_id = dataset(tmp_path, {"task": "lm", "prompt": "clean target"})
    first = run(handle, dataset_id, ["accuracy"])
    second = run(handle, dataset_id, ["accuracy"])
    assert first.status == "incomplete" and first.decision == "inconclusive"
    assert first.panels[0].metrics["accuracy"].value is None
    assert first.panels[0].metrics["accuracy"].missing_reason
    assert not second.cache_hit


def test_forward_failure_persisted_sanitized_and_not_cached(handle, tmp_path, monkeypatch):
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})

    def broken(**_):
        raise RuntimeError("PRIVATE_GOLD_SECRET")

    monkeypatch.setattr(handle.module, "forward", broken)
    result = run(handle, dataset_id)
    assert result.status == "failed" and result.error_code == "inference_failed"
    assert result.counts.forward_invocations == 1
    assert "PRIVATE_GOLD_SECRET" not in result.model_dump_json()
    saved = get_evaluation_engine().read(result.evaluation_id)
    assert saved == result
    assert not run(handle, dataset_id).cache_hit


def test_limits_hooks_mode_and_test_split_refuse_execution(handle, tmp_path, monkeypatch):
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    with handle.module.register_forward_hook(lambda *_: None), pytest.raises(Invalid, match="hooks"):
        run(handle, dataset_id)
    handle.module.train()
    with pytest.raises(Invalid, match="eval mode"):
        run(handle, dataset_id)
    handle.module.eval()
    req = request(handle, dataset_id)
    req.protocol.panels[0].split = "test"
    with pytest.raises(BudgetExceeded):
        get_evaluation_engine().run(req)
    monkeypatch.setattr(get_settings(), "max_evaluation_logit_bytes", 1)
    result = run(handle, dataset_id)
    assert result.status == "failed" and result.counts.forward_invocations == 0


def test_api_private_gold_validation_and_persistent_report(handle, tmp_path):
    dataset_id = dataset(
        tmp_path,
        {
            "prompt": "clean",
            "target": "PRIVATE_TARGET",
            "metadata": {"answer": "PRIVATE_METADATA"},
            "example_id": "PRIVATE_ID",
            "group_id": "PRIVATE_GROUP",
        },
    )
    client = TestClient(app, headers=AUTH)
    req = request(handle, dataset_id).model_dump()
    response = client.post("/api/v1/evaluations/run", json=req)
    assert response.status_code == 200, response.text
    for value in ("PRIVATE_TARGET", "PRIVATE_METADATA", "PRIVATE_ID", "PRIVATE_GROUP"):
        assert value not in response.text
    result = response.json()
    reset_singletons()
    assert client.get("/api/v1/evaluations/" + result["evaluation_id"]).json() == result
    req["protocol"]["schema_version"] = 99
    assert client.post("/api/v1/evaluations/run", json=req).status_code == 422
    assert TestClient(app).post("/api/v1/evaluations/run", json=req).status_code == 401
    assert client.get("/api/v1/evaluations/" + "0" * 32).status_code == 404
    assert client.get("/api/v1/evaluations/../escape").status_code == 404


def test_report_and_cache_tamper_refused(handle, tmp_path):
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    result = run(handle, dataset_id)
    path = evaluation_root() / (result.evaluation_id + ".json")
    body = json.loads(path.read_bytes())
    body["report"]["panels"][0]["metrics"]["accuracy"]["value"] = 0
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(StateIntegrityError):
        get_evaluation_engine().read(result.evaluation_id)
    with pytest.raises(StateIntegrityError):
        run(handle, dataset_id)


def test_common_truncated_context_for_teacher_forcing_and_generation(handle, tmp_path, monkeypatch):
    seen = []
    original = handle.module.forward

    def observe(**kwargs):
        seen.append(kwargs["input_ids"][0][kwargs["attention_mask"][0].bool()].tolist())
        return original(**kwargs)

    monkeypatch.setattr(handle.module, "forward", observe)
    dataset_id = dataset(tmp_path, {"prompt": "clean " * 31, "target": "target"})
    result = run(handle, dataset_id, max_new_tokens=4, context_policy="truncate_left")
    assert seen[0][:-1] == seen[1]  # Identical conditioning context for likelihood and first decode step.
    assert result.panels[0].examples[0].truncated_context_tokens == 3


def test_score_batches_retain_scalars_not_full_vocabulary_tensors(handle):
    from weightforge.evaluation.measure import Job, Measurement
    from weightforge.evaluation.schemas import EvaluationProtocol, ExecutionCounts

    protocol = EvaluationProtocol(panels=[{"dataset_id": "0" * 64}])
    scores = Measurement(handle, protocol, ExecutionCounts()).score([Job([4, 6], 1) for _ in range(16)])
    assert all(isinstance(score[0], float) and isinstance(score[1], int) and score[2] is None for score in scores)


def test_parallel_requests_reuse_one_completed_measurement(handle, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    req = request(handle, dataset_id)
    engine = get_evaluation_engine()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: engine.run(req), range(8)))
    assert sum(not result.cache_hit for result in results) == 1
    assert len({result.evaluation_id for result in results}) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"objective": "\ud800"},
        {"schema_version": True},
        {"schema_version": 2},
        {"generation": "sample"},
        {"max_new_tokens": 1000},
        {"panels": [{"dataset_id": "0" * 64, "requirements": [{"metric": "invented_metric"}]}]},
    ],
)
def test_unsupported_protocols_rejected_before_inference(handle, tmp_path, monkeypatch, change):
    def forbidden(**_):
        pytest.fail("Invalid protocol must not invoke a forward pass")

    monkeypatch.setattr(handle.module, "forward", forbidden)
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    body = request(handle, dataset_id).model_dump()
    body["protocol"].update(change)
    assert (
        TestClient(app, headers=AUTH)
        .post(
            "/api/v1/evaluations/run", content=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        .status_code
        == 422
    )


def test_declared_controls_and_requirements_do_not_fabricate_acceptance(handle, tmp_path):
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    result = run(handle, dataset_id, required_controls=["baseline", "random_subspace"], decision_rule="requirements")
    assert result.status == "completed" and result.decision == "inconclusive"
    assert "3.3" in result.limitation


def test_persist_failure_no_cache_or_weights_changed(handle, tmp_path, monkeypatch):
    import weightforge.evaluation.engine as module

    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    before = handle.verify_state("full")

    def fail(*_):
        raise OSError("injected replace failure")

    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(StateIntegrityError):
        run(handle, dataset_id)
    assert handle.verify_state("full") == before
    assert not list(evaluation_root().glob(".write-*"))
    assert not list(evaluation_root().glob("cache-*"))


def test_dataset_v1_canonical_identity_unchanged_and_conversation_validation(tmp_path):
    import hashlib

    original = {"metadata": {}, "prompt": "Q", "schema_version": 1, "split": "dev", "target": "A", "task": "completion"}
    expected = hashlib.sha256((json.dumps(original, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    assert dataset(tmp_path, {"prompt": "Q", "target": "A"}) == expected
    with pytest.raises(Invalid):
        dataset(
            tmp_path,
            {"task": "conversation", "prompt": "Q", "turns": [{"user": "hello", "target": "A", "challenge": "yes"}]},
        )


def test_report_capacity_allows_existing_cache_but_refuses_new_work(handle, tmp_path, monkeypatch):
    from weightforge.core.errors import Conflict

    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    req = request(handle, dataset_id)
    engine = get_evaluation_engine()
    first = engine.run(req)
    monkeypatch.setattr(get_settings(), "max_evaluation_reports", 1)
    assert engine.run(req).evaluation_id == first.evaluation_id
    with pytest.raises(Conflict):
        engine.run(req.model_copy(update={"use_cache": False}))


def test_evaluation_root_symlink_escape_rejected(handle, tmp_path):
    root = evaluation_root()
    outside = tmp_path / "outside-evaluations"
    outside.mkdir()
    try:
        root.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlinks require Developer Mode or admin")
    dataset_id = dataset(tmp_path, {"prompt": "clean", "target": "target"})
    with pytest.raises(Invalid):
        run(handle, dataset_id)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("kind", ["gpt2", "llama", "qwen2"])
def test_real_adapter_batches_and_lm_match_independent_cross_entropy(tmp_path, kind):
    kwargs = (
        {"n_layer": 1, "n_head": 2, "n_embd": 8, "n_positions": 32}
        if kind == "gpt2"
        else {
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "hidden_size": 8,
            "intermediate_size": 16,
            "max_position_embeddings": 32,
        }
    )
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, vocab_size=16, **kwargs)).eval()
    source = tmp_path / kind
    model.save_pretrained(source)
    save_tokenizer(source, 16)
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(source)))
    dataset_id = dataset(tmp_path, {"task": "lm", "prompt": "clean target corrupt"})
    actual = run(handle, dataset_id, ["perplexity"])
    ids = torch.tensor([[4, 6, 5]])
    with torch.inference_mode():
        logits = handle.module(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    expected = torch.nn.functional.cross_entropy(logits[0, :-1].double(), ids[0, 1:])
    assert actual.panels[0].metrics["perplexity"].value == pytest.approx(math.exp(float(expected)), abs=1e-10)
