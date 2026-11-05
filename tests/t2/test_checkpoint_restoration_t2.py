"""T2 demonstration (Slice 9.7): External/fine-tuned checkpoint comparison, selective restoration, and collateral effects."""

import json

import pytest
import torch

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.client import WeightForgeClient
from weightforge.config import get_settings
from weightforge.datasets.registry import get_dataset_registry
from weightforge.main import app

pytestmark = pytest.mark.empirical


def test_checkpoint_comparison_and_selective_restoration_t2(empirical_report, tmp_path):
    wf = WeightForgeClient(app=app)
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)

    ref_dir = models_dir / "t2-ref-checkpoint"
    ft_dir = models_dir / "t2-finetuned-checkpoint"
    analytic_gpt2("identity").save_pretrained(ref_dir)
    save_tokenizer(ref_dir, 16)

    ft_model = analytic_gpt2("identity")
    with torch.no_grad():
        ft_model.lm_head.weight[7, 0] += 4.0
        ft_model.lm_head.weight[7, 1] -= 4.0
    ft_model.save_pretrained(ft_dir)
    save_tokenizer(ft_dir, 16)

    loaded = wf.load_model("t2-finetuned-checkpoint")
    ds_path = tmp_path / "t2_restore.jsonl"
    ds_path.write_text(json.dumps({"prompt": "clean", "target": "target", "split": "val"}) + "\n", encoding="utf-8")
    ds_id = get_dataset_registry().import_file(ds_path, "T2 Selective Restore").dataset.dataset_id
    protocol = {"max_new_tokens": 1, "panels": [{"dataset_id": ds_id, "split": "val"}]}

    cmp_before = wf.compare_checkpoints(
        {
            "candidate_model_id": loaded.model_id,
            "reference_checkpoint_path": str(ref_dir),
            "investigation_mode": "related_reference",
            "behavioural_protocol": protocol,
        }
    )
    acc_before = cmp_before.behavioural_evaluation.panels[0].metrics["accuracy"].value

    restore_res = wf.selective_restore(
        loaded.model_id,
        {
            "reference_checkpoint_path": str(ref_dir),
            "investigation_mode": "related_reference",
            "target_layer": "lm_head.weight",
        },
    )
    eval_after = wf.evaluate({"model_id": loaded.model_id, "protocol": protocol, "use_cache": False})
    acc_after = eval_after.panels[0].metrics["accuracy"].value

    empirical_report(
        {
            "changed_parameter_count": cmp_before.changed_parameter_count,
            "total_delta_l2": cmp_before.total_delta_l2,
            "accuracy_before_restore": acc_before,
            "accuracy_after_restore": acc_after,
            "restore_patch_delta_l2": restore_res.patch_result.delta_norm,
        },
        tolerance_band={"changed_parameter_count": [1, 1], "accuracy_after_restore": [1.0, 1.0]},
        seeds=[0],
    )
