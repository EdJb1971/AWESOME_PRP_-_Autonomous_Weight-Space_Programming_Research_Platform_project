"""Tests for Phase 9 Frontier research features (Slices 9.1–9.7):
- 9.1 Attribution patching
- 9.2 Linear probes
- 9.3 Sparse autoencoders (SAE)
- 9.4 Rank-one model editing (ROME/MEMIT)
- 9.5 Task arithmetic
- 9.6 Circuit view
- 9.7 Checkpoint comparison and selective restoration
"""

import json
from pathlib import Path

import pytest
from transformers import AutoConfig, AutoModelForCausalLM

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.client import WeightForgeClient
from weightforge.config import get_settings
from weightforge.datasets.registry import get_dataset_registry
from weightforge.main import app


def _save_toy_under_models_dir(name: str = "s9-toy-gpt2", kind: str = "localized") -> Path:
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name
    analytic_gpt2(kind).save_pretrained(dest)
    save_tokenizer(dest, 16)
    return dest


def test_attribution_patching_and_circuit_view_in_two_forward_passes():
    """Slices 9.1 & 9.6: Attribution patching computes gradient-based patching scores across all
    requested hooks and positions in 2 forward passes (1 donor + 1 clean with backward), and
    the legacy Circuit View exposes estimates without asserting causal edges.
    """
    wf = WeightForgeClient(app=app)
    _save_toy_under_models_dir("attr-toy", kind="localized")
    model = wf.load_model("attr-toy")

    attr = wf.attribution_patching(
        model.model_id,
        {
            "prompt": "clean",
            "donor_prompt": "corrupt",
            "hook_points": ["blocks[0].resid_post", "blocks[1].mlp.out", "blocks[1].resid_post"],
            "target_token": "target",
            "contrast_token": "clean",
        },
    )
    assert attr.counts.forward_passes == 2
    assert len(attr.scores) == 3
    assert len(attr.top_cells) >= 1
    # On the localized analytic model, blocks[1].mlp.out / blocks[1].resid_post have non-zero attribution
    assert any(abs(c.score) > 0 for c in attr.top_cells)

    circuit = wf.build_circuit(
        model.model_id,
        {
            "prompt": "clean",
            "donor_prompt": "corrupt",
            "target_token": "target",
            "threshold": 0.0,
        },
    )
    assert len(circuit.nodes) >= 2
    assert circuit.edges == []
    assert circuit.evidence_kind == "first_order_attribution"
    assert all(node.verified_causal_effect is None for node in circuit.nodes)


def test_linear_probes_train_on_cached_activations_and_export_steering_vector():
    """Slice 9.2: Train linear probes on cached activations, report accuracy by layer, and export
    a probe direction as a validated steering vector.
    """
    wf = WeightForgeClient(app=app)
    _save_toy_under_models_dir("probe-toy", kind="identity")
    model = wf.load_model("probe-toy")

    # Trace class 1 ("clean") and class 0 ("corrupt") with cache_activations=True
    t_pos = wf.trace_tokens(
        model.model_id,
        prompts=["clean"],
        hook_points=["blocks[0].resid_post", "blocks[1].resid_post"],
        cache_activations=True,
    )
    t_neg = wf.trace_tokens(
        model.model_id,
        prompts=["corrupt"],
        hook_points=["blocks[0].resid_post", "blocks[1].resid_post"],
        cache_activations=True,
    )

    probe_res = wf.train_linear_probes(
        model.model_id,
        {
            "hook_points": ["blocks[0].resid_post", "blocks[1].resid_post"],
            "samples": [
                {"trace_id": t_pos.trace_id, "prompt_index": 0, "position": 0, "label": 1},
                {"trace_id": t_neg.trace_id, "prompt_index": 0, "position": 0, "label": 0},
            ],
            "export_vector_for_hook": "blocks[1].resid_post",
        },
    )
    assert len(probe_res.layers) == 2
    for layer in probe_res.layers:
        assert layer.train_accuracy == 1.0
    assert probe_res.exported_vector is not None
    vec_id = probe_res.exported_vector.vector_id

    # Use the exported probe vector directly in a steering intervention!
    steer_res = wf.intervene(
        model.model_id,
        {
            "operation": "steer",
            "prompt": "corrupt",
            "hook_point": "blocks[1].resid_post",
            "vector_id": vec_id,
            "alpha": 4.0,
            "target_token": "target",
        },
    )
    assert steer_res.delta_target_logit > 0.0


def test_sparse_autoencoder_register_decompose_and_feature_intervention():
    """Slice 9.3: Register SAE, decompose activations into sparse features, inspect top-activating
    tokens, and steer or ablate by individual feature.
    """
    wf = WeightForgeClient(app=app)
    _save_toy_under_models_dir("sae-toy", kind="planted")
    model = wf.load_model("sae-toy")

    # d_model = 8; construct a 4-feature SAE where feature 0 aligns with [1, -1, 0, ...]
    w_enc = [[0.0] * 4 for _ in range(8)]
    w_enc[0][0] = 1.0
    w_enc[1][0] = -1.0
    w_dec = [[0.0] * 8 for _ in range(4)]
    w_dec[0][0] = 1.0
    w_dec[0][1] = -1.0

    sae_info = wf.register_sae(
        model.model_id,
        {
            "hook_point": "blocks[1].resid_post",
            "n_features": 4,
            "w_enc": w_enc,
            "b_enc": [0.0, 0.0, 0.0, 0.0],
            "w_dec": w_dec,
            "b_dec": [0.0] * 8,
        },
    )
    assert sae_info.d_model == 8
    assert sae_info.n_features == 4

    decomp = wf.decompose_sae(
        model.model_id,
        {
            "sae_id": sae_info.sae_id,
            "prompts": ["clean"],
            "top_k_features": 2,
        },
    )
    assert decomp.top_features[0].feature_index == 0
    assert decomp.top_features[0].activation > 0.0

    # Ablating feature 0 reduces the target token logit!
    ablate_res = wf.intervene_sae(
        model.model_id,
        {
            "sae_id": sae_info.sae_id,
            "feature_index": 0,
            "operation": "ablate_feature",
            "prompt": "clean",
            "target_token": "target",
        },
    )
    assert ablate_res.delta_target_logit < 0.0


def test_rank_one_model_editing_produces_standard_low_rank_patch_and_reverts_r1():
    """The activation outer-product heuristic produces a standard low_rank_update patch
    that increases target logit and reverts cleanly to baseline (R1).
    """
    wf = WeightForgeClient(app=app)
    _save_toy_under_models_dir("rome-toy", kind="localized")
    model = wf.load_model("rome-toy")

    rome_res = wf.rank_one_edit(
        model.model_id,
        {
            "prompt": "clean",
            "target_token": "target",
            "layer_index": 1,
            "strength": 5.0,
            "max_delta_l2": 20.0,
        },
    )
    assert rome_res.patch_result.committed is True
    assert rome_res.patch_result.patch_id is not None
    assert rome_res.delta_target_logit > 0.0
    assert rome_res.method == "activation_outer_product"

    # Revert restores exact R1 baseline
    rev = wf.revert_patch(model.model_id, rome_res.patch_result.patch_id)
    assert rev.state_id == model.state_id
    assert rev.content_digest == model.content_digest


def test_checkpoint_comparison_task_arithmetic_and_selective_restoration_r1(tmp_path: Path):
    """Slices 9.5 & 9.7:
    - Compare independently saved tiny checkpoints with planted sparse/dense changes and tied aliases;
    - Recover exact changed parameter sets and coordinates;
    - Reject incompatible shapes/architectures without silent alignment;
    - Restore selected values via reversible patch and undo at R1 (checking state_id and content_digest);
    - Reverse a planted behavioural effect under selective restoration with the common evaluation engine;
    - Verify no-reference reports never carry a tampering/intent/recovery claim.
    """
    wf = WeightForgeClient(app=app)
    orig_dir = _save_toy_under_models_dir("cmp-original", kind="identity")
    edited_dir = _save_toy_under_models_dir("cmp-edited", kind="identity")

    # Load the edited model into runtime and plant a sparse change on lm_head.weight that flips "clean" -> "word7"
    edited_model = wf.load_model("cmp-edited")
    base_digest = edited_model.content_digest

    # Plant behavioural change on lm_head.weight row 7 (word7) vs row 6 (target)
    plant_patch = wf.apply_patch(
        {
            "model_id": edited_model.model_id,
            "target_layer": "lm_head.weight",
            "operation": "sparse_edit",
            "indices": [[7, 0], [7, 1]],
            "values": [5.0, -5.0],
            "max_delta_l2": 20.0,
        }
    )
    tampered_state_id = plant_patch.state_id
    tampered_digest = plant_patch.content_digest

    # Create evaluation dataset where "clean" expects "target"
    ds_path = tmp_path / "restore_eval.jsonl"
    ds_path.write_text(json.dumps({"prompt": "clean", "target": "target", "split": "dev"}) + "\n", encoding="utf-8")
    ds_id = get_dataset_registry().import_file(ds_path, "Restore Behavioral Check").dataset.dataset_id
    protocol = {"max_new_tokens": 1, "panels": [{"dataset_id": ds_id, "split": "dev"}]}

    # 1. Compare candidate (with planted change) against original checkpoint
    cmp_report = wf.compare_checkpoints(
        {
            "candidate_model_id": edited_model.model_id,
            "reference_checkpoint_path": str(orig_dir),
            "investigation_mode": "trusted_original",
            "behavioural_protocol": protocol,
        }
    )
    assert cmp_report.structural_compatible is True
    assert cmp_report.changed_parameter_count == 1
    changed_params = [p for p in cmp_report.parameter_deltas if p.changed]
    assert len(changed_params) == 1
    assert changed_params[0].parameter_name == "lm_head.weight"
    assert changed_params[0].changed_elements == 2
    assert changed_params[0].sparse_coordinates == [[7, 0], [7, 1]]
    assert cmp_report.tampering_detected_claim is False
    assert cmp_report.intent_inferred_claim is False
    assert cmp_report.guaranteed_recovery_claim is False
    # Before restoration, behavioral accuracy on "clean -> target" is 0.0 (because word7 wins)
    assert cmp_report.behavioural_evaluation is not None
    assert cmp_report.behavioural_evaluation.panels[0].metrics["accuracy"].value == 0.0

    # 2. No-reference investigation mode carries explicit non-claim flags and limitations
    no_ref_report = wf.compare_checkpoints(
        {
            "candidate_model_id": edited_model.model_id,
            "investigation_mode": "no_reference",
        }
    )
    assert no_ref_report.tampering_detected_claim is False
    assert no_ref_report.intent_inferred_claim is False
    assert no_ref_report.guaranteed_recovery_claim is False
    assert "no-reference" in no_ref_report.evidence_limitations.lower()

    # 3. Incompatible checkpoint shape/architecture is reported structurally and rejected on selective restore
    incompat_dir = get_settings().models_dir / "cmp-incompat"
    incompat_dir.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.for_model(
        "gpt2", n_layer=2, n_head=2, n_embd=16, n_positions=32, vocab_size=16, bos_token_id=1, eos_token_id=2
    )
    AutoModelForCausalLM.from_config(cfg).eval().save_pretrained(incompat_dir)
    save_tokenizer(incompat_dir, 16)

    incompat_cmp = wf.compare_checkpoints(
        {
            "candidate_model_id": edited_model.model_id,
            "reference_checkpoint_path": str(incompat_dir),
            "investigation_mode": "related_reference",
        }
    )
    assert incompat_cmp.structural_compatible is False
    assert len(incompat_cmp.structural_differences) >= 1

    with pytest.raises(RuntimeError, match="Incompatible parameter shape"):
        wf.selective_restore(
            edited_model.model_id,
            {
                "reference_checkpoint_path": str(incompat_dir),
                "target_layer": "lm_head.weight",
            },
        )

    # 4. Selective restoration from compatible original checkpoint reverses the planted change at R1!
    restore_res = wf.selective_restore(
        edited_model.model_id,
        {
            "reference_checkpoint_path": str(orig_dir),
            "investigation_mode": "related_reference",
            "target_layer": "lm_head.weight",
            "coordinates": [[7, 0], [7, 1]],
        },
    )
    assert restore_res.content_digest_after == base_digest
    assert restore_res.patch_result.patch_id is not None
    assert "intervention" in restore_res.claim_limitation.lower()

    # Behavioral effect is reversed: "clean -> target" accuracy is now 1.0!
    eval_after_restore = wf.evaluate({"model_id": edited_model.model_id, "protocol": protocol, "use_cache": False})
    assert eval_after_restore.panels[0].metrics["accuracy"].value == 1.0

    # 5. Undoing (reverting) the selective restoration patch restores the pre-restoration state at R1!
    undo_res = wf.revert_patch(edited_model.model_id, restore_res.patch_result.patch_id)
    assert undo_res.state_id == tampered_state_id
    assert undo_res.content_digest == tampered_digest

    # 6. Task arithmetic interpolation (alpha=1.0 toward orig_dir) also restores the reference weights
    ta_res = wf.task_arithmetic(
        edited_model.model_id,
        {
            "reference_checkpoint_path": str(orig_dir),
            "operation": "interpolate",
            "alpha": 1.0,
            "target_layers": ["lm_head.weight"],
        },
    )
    assert ta_res.content_digest_after == base_digest
    _ = edited_dir
