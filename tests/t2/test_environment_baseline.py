"""T2: record the machine baseline that later empirical reports are compared against."""

import statistics
import time

import pytest
import torch

pytestmark = pytest.mark.empirical


def test_tiny_model_forward_latency(tiny_gpt2, empirical_report):
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained(tiny_gpt2.path).eval()
    input_ids = torch.randint(0, 128, (1, 32), generator=torch.Generator().manual_seed(0))
    timings_ms = []
    with torch.inference_mode():
        model(input_ids)  # warm-up
        for _ in range(20):
            start = time.perf_counter()
            model(input_ids)
            timings_ms.append((time.perf_counter() - start) * 1000)

    path = empirical_report(
        {
            "forward_latency_ms_median": round(statistics.median(timings_ms), 3),
            "forward_latency_ms_p90": round(sorted(timings_ms)[17], 3),
            "threads": torch.get_num_threads(),
        },
        # A broad operational ceiling for this tiny CPU model, not a claim about
        # pretrained-model behaviour. Thread count is reported without a band.
        tolerance_band={"forward_latency_ms_median": [0, 1000], "forward_latency_ms_p90": [0, 1000]},
        seeds=[0],
    )
    assert path.exists()
