"""Trace-guided pretrained edit: full exploratory control evidence, never a success gate."""

import asyncio
import json

import pytest
import torch

from weightforge.activations.real_tracer import capture_forward, prepare_batch
from weightforge.config import get_settings
from weightforge.datasets.registry import get_dataset_registry
from weightforge.datasets.router import import_starter
from weightforge.evaluation.control_schemas import ComparisonRequest
from weightforge.evaluation.controls import get_comparison_service
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.transform_engine import get_weight_transform_engine

pytestmark = pytest.mark.empirical


def test_gpt2_trace_guided_edit_controls(empirical_report, tmp_path):
    settings = get_settings()
    path = settings.empirical_model_dir
    if path is None or not path.is_dir():
        empirical_report({"available": 0}, seeds=list(range(20)))
        pytest.skip("Configure a local GPT-2 small cache to record controlled editing evidence")
    settings.allowed_model_dirs.append(path)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path), device="cpu"))
        if handle.adapter.model_type != "gpt2" or handle.config.num_hidden_layers != 12:
            empirical_report({"available": 1, "wrong_model": True}, seeds=list(range(20)))
            pytest.skip("GPT-2 small is required")
        # Phase-1 real trace workflow: use the actual final normalized representation
        # as a target-row edit direction. No evaluation scores are used to select it.
        with handle.lock, torch.inference_mode():
            ids, mask, _ = prepare_batch(handle, ["The capital of France is"])
            point = "blocks[11].resid_post"
            captured, _ = capture_forward(handle, ids, mask, [point])
            hidden = handle.module.transformer.ln_f(captured[point][0, -1])
            delta = hidden.double() / hidden.double().norm() * 0.05
            target_id = handle.tokenizer.encode(" Paris", add_special_tokens=False)[0]
        patch = asyncio.run(
            get_weight_transform_engine().apply_patch(
                PatchManifest(
                    model_id=handle.model_id,
                    target_layer="lm_head.weight",
                    operation="sparse_edit",
                    indices=[[target_id, index] for index in range(len(delta))],
                    values=delta.tolist(),
                )
            )
        )
        original_dataset = import_starter("factual").dataset.dataset_id
        _, source_records = get_dataset_registry().read_verified(original_dataset)
        records = [
            record.model_dump(mode="json", exclude_none=True) | {"split": "val"}
            for record in source_records
            if record.split in {"dev", "val"}
        ]
        pooled = tmp_path / "exploratory-pooled-facts.jsonl"
        pooled.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
        dataset_id = get_dataset_registry().import_file(pooled, "Exploratory pooled dev/val facts").dataset.dataset_id
        request = ComparisonRequest(
            model_id=handle.model_id,
            patch_id=patch.patch_id,
            feedback_evaluations=1,
            protocol={
                "objective": "Trace-guided exploratory factual edit",
                "max_new_tokens": 1,
                "decision_rule": "requirements",
                "required_controls": ["baseline", "random_subspace", "shuffle", "no_op"],
                "panels": [
                    {
                        "dataset_id": dataset_id,
                        "split": "val",
                        "requirements": [{"metric": "mean_target_logprob", "direction": "maximize"}],
                    }
                ],
            },
        )
        first = get_comparison_service().run(request)
        measurements = {
            "available": 1,
            "source_dataset_hash": original_dataset,
            "pooled_from_splits": ["dev", "val"],
            "test_not_evaluated": True,
            "selection": "Fixed trace-guided direction; pooled convenience examples, not independent confirmation",
            "comparison": first.model_dump(),
            "candidate_repeat_exact": float(first.candidate_r2),
            "no_op_repeat_exact": float(first.no_op_r2),
            "source_unchanged": float(first.source_unchanged),
        }
        empirical_report(
            measurements,
            tolerance_band={"candidate_repeat_exact": [1, 1], "no_op_repeat_exact": [1, 1], "source_unchanged": [1, 1]},
            seeds=list(range(20)),
        )
    finally:
        torch.set_num_threads(previous_threads)
