"""Small authored factual set: measured greedy accuracy, descriptive Wilson CI and R2 repeat."""

import math

import pytest
import torch

from weightforge.config import get_settings
from weightforge.datasets.router import import_starter
from weightforge.evaluation.engine import get_evaluation_engine
from weightforge.evaluation.schemas import EvaluationRequest
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest

pytestmark = pytest.mark.empirical


def test_gpt2_starter_facts_accuracy_and_repeat(empirical_report):
    settings = get_settings()
    path = settings.empirical_model_dir
    if path is None or not path.is_dir():
        empirical_report({"available": 0}, seeds=[0])
        pytest.skip("Configure a local GPT-2 small directory to record factual evaluation")
    settings.allowed_model_dirs.append(path)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path), device="cpu"))
        if handle.adapter.model_type != "gpt2" or handle.config.num_hidden_layers != 12:
            empirical_report({"available": 1, "wrong_model": True}, seeds=[0])
            pytest.skip("This demonstration requires GPT-2 small")
        dataset_id = import_starter("factual").dataset.dataset_id
        request = EvaluationRequest(
            model_id=handle.model_id,
            use_cache=False,
            protocol={
                "max_new_tokens": 8,
                "panels": [
                    {
                        "dataset_id": dataset_id,
                        "split": split,
                        "requirements": [{"metric": "accuracy"}, {"metric": "mean_target_logprob"}],
                    }
                    for split in ("dev", "val")
                ],
            },
        )
        first = get_evaluation_engine().run(request)
        repeat = get_evaluation_engine().run(request)
        scores = [item.accuracy for panel in first.panels for item in panel.examples if item.accuracy is not None]
        measurements = {
            "available": 1,
            "status": first.status,
            "records": len(scores),
            "dataset_hash": dataset_id,
            "protocol_digest": first.protocol_digest,
            "state_id": first.state_id,
            "content_digest": first.content_digest,
            "splits": ["dev", "val"],
            "test_not_evaluated": True,
            "counts": first.counts.model_dump(),
            "panels": [panel.model_dump() for panel in first.panels],
            "limitations": "Six original convenience examples; descriptive binomial interval assumes independent examples. No control comparison or repair claim.",
        }
        if scores:
            n, p, z = len(scores), sum(scores) / len(scores), 1.959963984540054
            centre = (p + z * z / (2 * n)) / (1 + z * z / n)
            radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            measurements.update(
                accuracy=p,
                accuracy_ci95=[0 if p == 0 else max(0, centre - radius), 1 if p == 1 else min(1, centre + radius)],
                repeat_per_example_exact=float(first.panels == repeat.panels),
            )
        empirical_report(
            measurements, tolerance_band={"accuracy": [0, 1], "repeat_per_example_exact": [1, 1]}, seeds=[0]
        )
    finally:
        torch.set_num_threads(previous_threads)
