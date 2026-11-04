import hashlib
import json
import statistics

import pytest
import torch

from weightforge.activations.real_tracer import RealTraceRequest, trace_real_model
from weightforge.config import get_settings
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest

pytestmark = pytest.mark.empirical
FACTS = [
    ("The capital of France is", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("The capital of Italy is", " Rome"),
    ("The capital of Germany is", " Berlin"),
    ("The capital of Spain is", " Madrid"),
    ("The capital of England is", " London"),
    ("The capital of the United States is", " Washington"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The chemical symbol for gold is", " Au"),
    ("The author of Hamlet was William", " Shakespeare"),
]


def test_gpt2_first_answer_token_enters_lens(empirical_report):
    settings = get_settings()
    path = settings.empirical_model_dir
    if path is None or not path.is_dir():
        empirical_report({"available": 0, "prompts_compared": 0}, seeds=[0])
        pytest.skip("Configure a local GPT-2 small cache to record the logit lens")
    settings.allowed_model_dirs.append(path)
    original_threads = torch.get_num_threads()
    original_deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path), device="cpu"))
        observations = []
        fractions = []
        for prompt, answer in FACTS:
            target = handle.tokenizer.encode(answer, add_special_tokens=False)[0]
            trace = trace_real_model(
                handle.model_id,
                RealTraceRequest(prompts=[prompt], hook_points=["blocks[0].resid_pre"], include_logit_lens=True),
            )
            entered = next(
                (
                    i
                    for i, layer in enumerate(trace.logit_lens)
                    if target in [token.token_id for token in layer.top_tokens[0][-1]]
                ),
                None,
            )
            if entered is not None:
                fractions.append((entered + 1) / handle.config.num_hidden_layers)
            observations.append(
                {
                    "prompt": prompt,
                    "answer": answer,
                    "target_first_token_id": target,
                    "first_layer_zero_based": entered,
                    "last_position_top5_ids": [
                        [token.token_id for token in layer.top_tokens[0][-1]] for layer in trace.logit_lens
                    ],
                }
            )
        measurements = {
            "available": 1,
            "prompts_compared": len(FACTS),
            "found_fraction": len(fractions) / len(FACTS),
            "state_id": trace.state_id,
            "content_digest": trace.content_digest,
            "prompt_set_sha256": hashlib.sha256(json.dumps(FACTS).encode()).hexdigest(),
            "observations": observations,
            "trace_environment": trace.environment,
        }
        bands = {"found_fraction": [0.5, 1]}
        if fractions:
            measurements["mean_first_top5_layer_fraction"] = statistics.mean(fractions)
            bands["mean_first_top5_layer_fraction"] = [settings.empirical_lens_late_min, 1]
        empirical_report(measurements, tolerance_band=bands, seeds=[0])
    finally:
        torch.set_num_threads(original_threads)
        torch.use_deterministic_algorithms(original_deterministic)
