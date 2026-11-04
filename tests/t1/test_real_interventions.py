import math

import pytest
import torch
from fastapi.testclient import TestClient

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.activations.intervention_metrics import compare_logits, token_metrics
from weightforge.activations.intervention_schemas import InterventionRequest, SweepRequest, VectorRequest
from weightforge.activations.real_interventions import create_vector, intervene, sweep_interventions
from weightforge.config import get_settings
from weightforge.core.errors import Invalid
from weightforge.main import app
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest

AUTH = {"Authorization": "Bearer test-only-token-00000000000000000000000000000000"}
FEATURE = [0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture
def localized(tmp_path):
    path = tmp_path / "localized"
    analytic_gpt2("localized").save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))


def options(**overrides):
    return {
        "operation": "zero",
        "prompt": "corrupt clean",
        "hook_point": "blocks[1].mlp.out",
        "target_token_id": 6,
        "contrast_token_id": 7,
        "positions": [1],
        **overrides,
    }


def expected_logit(amplitude, epsilon=1e-5):
    return 2 * amplitude / math.sqrt((1 + amplitude**2) / 4 + epsilon)


def test_zero_ablation_removes_analytic_feature(localized):
    handle = localized
    original = handle.info()
    result = intervene(handle.model_id, InterventionRequest(**options()))
    amplitude = 1 / math.sqrt(0.25 + handle.config.layer_norm_epsilon)
    assert result.baseline.logit_difference == pytest.approx(expected_logit(amplitude), abs=1e-6)
    assert result.intervened.logit_difference == 0
    assert result.delta_logit_difference == -result.baseline.logit_difference
    assert result.counts.forward_passes == 2
    assert result.state_id == original.state_id
    assert result.content_digest == original.content_digest == handle.info().content_digest
    assert not handle.module.transformer.h[1].mlp._forward_hooks


def test_clean_patch_and_sweep_have_one_localized_cell(localized):
    request = options(operation="patch", prompt="corrupt corrupt", donor_prompt="corrupt clean")
    result = intervene(localized.model_id, InterventionRequest(**request))
    assert result.baseline.logit_difference == 0
    assert result.intervened.logit_difference == result.donor.logit_difference
    assert result.donor_output_position == 1
    sweep_options = {key: value for key, value in request.items() if key not in {"hook_point", "positions"}}
    sweep = sweep_interventions(
        localized.model_id, SweepRequest(**sweep_options, hook_points=["blocks[0].mlp.out", "blocks[1].mlp.out"])
    )
    assert sweep.positions == [0, 1]
    assert sweep.effects[0] == [0, 0]
    assert sweep.effects[1][0] == 0
    assert sweep.effects[1][1] == result.delta_logit_difference
    assert sweep.counts.forward_passes == 6  # baseline, donor, 4 cells
    assert sweep.effect_metric == "delta_logit_difference"


def test_steering_after_final_norm_has_exact_linear_logit_shift(localized):
    result = intervene(
        localized.model_id,
        InterventionRequest(
            **options(operation="steer", hook_point="ln_final", prompt="corrupt corrupt", vector=FEATURE, alpha=0.5)
        ),
    )
    assert result.direction_source == "provided"
    assert result.delta_target_logit == 1.0  # alpha * dot(v, w_target) = .5 * 2
    assert result.delta_logit_difference == 1.0
    assert result.direction_digest is not None


def test_scale_is_separate_and_zero_is_not_replaced_with_one(localized):
    result = intervene(
        localized.model_id, InterventionRequest(**options(operation="scale", hook_point="ln_final", scale_factor=0))
    )
    assert result.baseline.target_logit > 0
    assert result.intervened.target_logit == 0
    assert result.intervened.target_probability == 1 / 16


def test_mean_ablation_pools_actual_reference_tokens(localized):
    result = intervene(
        localized.model_id, InterventionRequest(**options(operation="mean", reference_prompts=["clean", "corrupt"]))
    )
    amplitude = 1 / math.sqrt(0.25 + localized.config.layer_norm_epsilon)
    assert result.intervened.target_logit == pytest.approx(expected_logit(amplitude / 2), abs=1e-6)
    assert result.counts.forward_passes == 3
    assert result.counts.sequences_processed == 4
    assert result.counts.input_tokens_processed == 6


def test_resample_is_seeded_and_preserves_global_rng(localized):
    request = InterventionRequest(**options(operation="resample", reference_prompts=["clean", "corrupt"], seed=0))
    before = torch.random.get_rng_state().clone()
    first = intervene(localized.model_id, request)
    second = intervene(localized.model_id, request)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert first.intervened == second.intervened
    assert first.resample_coordinates == second.resample_coordinates
    b, t, recipient = first.resample_coordinates[0]
    assert t == 0 and recipient == 1 and b in {0, 1}
    expected = first.baseline.target_logit if b == 0 else 0
    assert first.intervened.target_logit == expected


def test_mismatched_prompts_require_explicit_alignment(localized, monkeypatch):
    import weightforge.activations.real_interventions as engine

    request = InterventionRequest(**options(operation="patch", prompt="corrupt corrupt", donor_prompt="clean"))
    with monkeypatch.context() as patch:
        patch.setattr(engine, "capture_forward", lambda *a, **k: pytest.fail("Forward ran before alignment validation"))
        with pytest.raises(Invalid, match="position_map"):
            intervene(localized.model_id, request)
    explicit = options(
        operation="patch", prompt="corrupt corrupt", donor_prompt="clean", positions=None, position_map=[(0, 1)]
    )
    result = intervene(localized.model_id, InterventionRequest(**explicit))
    assert result.positions == [1]
    assert result.position_map == [(0, 1)]
    assert result.intervened.logit_difference == result.donor.logit_difference
    assert result.donor_output_position == 0


def test_stored_difference_direction_matches_inline_and_reloads(localized):
    source = {"hook_point": "ln_final", "positive_prompts": ["clean"], "negative_prompts": ["corrupt"]}
    profile = create_vector(localized.model_id, VectorRequest(**source))
    direct = intervene(
        localized.model_id, InterventionRequest(**options(operation="steer", prompt="corrupt corrupt", **source))
    )
    stored = intervene(
        localized.model_id,
        InterventionRequest(
            **options(operation="steer", prompt="corrupt corrupt", hook_point="ln_final", vector_id=profile.vector_id)
        ),
    )
    assert direct.intervened == stored.intervened
    assert direct.direction_digest == stored.direction_digest == profile.direction_digest
    assert profile.counts.forward_passes == 2
    assert stored.counts.forward_passes == 2
    reloaded = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(localized.checkpoint_path)))
    replay = intervene(
        reloaded.model_id,
        InterventionRequest(
            **options(operation="steer", prompt="corrupt corrupt", hook_point="ln_final", vector_id=profile.vector_id)
        ),
    )
    assert replay.intervened == stored.intervened


def test_full_vocab_kl_and_logit_difference_against_hand_math(localized):
    baseline = torch.tensor([math.log(3), 0.0], dtype=torch.float64)
    changed = torch.zeros(2, dtype=torch.float64)
    metrics = token_metrics(baseline, 0, 1)
    assert metrics.target_probability == pytest.approx(0.75)
    assert metrics.logit_difference == pytest.approx(math.log(3))
    kl, changes = compare_logits(localized, baseline, changed, 2)
    assert kl == pytest.approx(0.75 * math.log(1.5) + 0.25 * math.log(0.5))
    assert sorted(change.probability_delta for change in changes) == pytest.approx([-0.25, 0.25])


@pytest.mark.parametrize(
    "overrides,status",
    [
        ({"operation": "steer", "vector": [0.0]}, 400),
        ({"operation": "steer", "vector": [1e300] * 8}, 400),
        ({"operation": "steer", "vector": [0.0] * 8193}, 422),
        ({"operation": "mean"}, 422),
        ({"operation": "scale"}, 422),
        ({"target_token_id": 999}, 400),
        ({"positions": [99]}, 400),
        ({"positions": [1, 1]}, 422),
        ({"position_map": [[0, 0]]}, 422),
        ({"operation": "patch", "donor_prompt": "clean", "positions": None, "position_map": [[0, 1], [0, 1]]}, 422),
    ],
)
def test_intervention_abuse_inputs(localized, overrides, status):
    with TestClient(app, headers=AUTH) as client:
        response = client.post(f"/api/v1/models/{localized.model_id}/interventions", json=options(**overrides))
        assert response.status_code == status, response.text
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in localized.module.modules())


def test_direction_payload_tampering_refused(localized):
    profile = create_vector(localized.model_id, VectorRequest(hook_point="ln_final", vector=FEATURE))
    path = get_settings().data_dir / "steering-vectors" / f"{profile.vector_id}.safetensors"
    with path.open("ab") as stream:
        stream.write(b"tamper")
    with TestClient(app, headers=AUTH) as client:
        assert client.get(f"/api/v1/models/{localized.model_id}/vectors/{profile.vector_id}").status_code == 409


def test_stored_direction_cannot_move_to_another_hook(localized, monkeypatch):
    import weightforge.activations.real_interventions as engine

    profile = create_vector(localized.model_id, VectorRequest(hook_point="ln_final", vector=FEATURE))
    monkeypatch.setattr(engine, "capture_forward", lambda *a, **k: pytest.fail("Forward ran before vector validation"))
    with pytest.raises(Invalid, match="different canonical hook"):
        intervene(
            localized.model_id,
            InterventionRequest(**options(operation="steer", hook_point="embed", vector_id=profile.vector_id)),
        )


def test_sweep_budget_admitted_before_forward(localized, monkeypatch):
    import weightforge.activations.real_interventions as engine

    monkeypatch.setattr(engine, "capture_forward", lambda *a, **k: pytest.fail("Over-budget sweep ran"))
    with pytest.raises(Invalid, match="256-cell"):
        sweep_interventions(
            localized.model_id,
            SweepRequest(
                operation="zero",
                prompt="clean " * 32,
                hook_points=list(localized.adapter.hook_points(localized.config)),
                target_token_id=6,
            ),
        )


def test_invalid_changed_activation_cleans_up_hook(localized):
    before = localized.info().content_digest
    with pytest.raises(Invalid, match="non-finite activations"):
        intervene(
            localized.model_id,
            InterventionRequest(**options(operation="steer", hook_point="ln_final", vector=[3e38] * 8, alpha=100)),
        )
    assert not localized.module.transformer.ln_f._forward_hooks
    assert localized.info().content_digest == before


def test_stored_direction_symlink_escape(localized, tmp_path):
    from weightforge.activations.intervention_vectors import load_direction

    profile = create_vector(localized.model_id, VectorRequest(hook_point="ln_final", vector=FEATURE))
    path = get_settings().data_dir / "steering-vectors" / f"{profile.vector_id}.safetensors"
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"outside")
    path.unlink()
    try:
        path.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks requires Windows Developer Mode")
    with pytest.raises(Invalid, match="outside permitted"):
        load_direction(localized, profile.vector_id)


def test_stored_direction_requires_matching_base(localized, tmp_path):
    profile = create_vector(localized.model_id, VectorRequest(hook_point="ln_final", vector=FEATURE))
    path = tmp_path / "different-base"
    analytic_gpt2("identity").save_pretrained(path)
    save_tokenizer(path, 16)
    other = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))
    with TestClient(app, headers=AUTH) as client:
        response = client.get(f"/api/v1/models/{other.model_id}/vectors/{profile.vector_id}")
        assert response.status_code == 409
        assert response.json()["code"] == "state_integrity_error"


@pytest.mark.parametrize("model_type", ["llama", "qwen2"])
def test_attention_intervention_preserves_other_adapter_outputs(tmp_path, model_type):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(
        model_type,
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=16,
        max_position_embeddings=32,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    path = tmp_path / model_type
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    save_tokenizer(path, 16)
    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path)))
    result = intervene(handle.model_id, InterventionRequest(**options(hook_point="blocks[0].attn.out")))
    assert math.isfinite(result.intervened.target_logit)
    assert result.content_digest == handle.info().content_digest == handle.base_fingerprint
    assert not any(module._forward_hooks for module in handle.module.modules())
