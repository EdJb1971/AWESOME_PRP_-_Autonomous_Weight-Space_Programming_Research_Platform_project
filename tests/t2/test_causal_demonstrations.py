"""Exploratory pretrained evidence; no language-behaviour assertion gates a merge."""

import statistics

import numpy as np
import pytest
import torch

from weightforge.activations.intervention_schemas import InterventionRequest, SweepRequest, VectorRequest
from weightforge.activations.real_interventions import create_vector, intervene, sweep_interventions
from weightforge.config import get_settings
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest

pytestmark = pytest.mark.empirical


@pytest.fixture
def causal_gpt2(empirical_report):
    settings = get_settings()
    path = settings.empirical_model_dir
    if path is None or not path.is_dir():
        empirical_report({"available": 0}, seeds=[0])
        pytest.skip("Configure the local GPT-2 small cache to record real intervention demonstrations")
    settings.allowed_model_dirs.append(path)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path), device="cpu"))
            if handle.adapter.model_type != "gpt2" or handle.config.num_hidden_layers != 12:
                empirical_report({"available": 1, "wrong_model": True}, seeds=[0])
                pytest.skip("This demonstration requires GPT-2 small (12 layers)")
            yield handle
    finally:
        torch.set_num_threads(previous_threads)


def test_factual_activation_patching_sweep(causal_gpt2, empirical_report):
    handle = causal_gpt2
    request = SweepRequest(
        operation="patch",
        prompt="The capital of Germany is",
        donor_prompt="The capital of France is",
        hook_points=[f"blocks[{i}].resid_post" for i in range(handle.config.num_hidden_layers)],
        target_token=" Paris",
        contrast_token=" Berlin",
    )
    result = sweep_interventions(handle.model_id, request)
    values = sorted((abs(value) for row in result.effects for value in row), reverse=True)
    total = sum(values)
    measurements = {
        "available": 1,
        "state_id": result.state_id,
        "content_digest": result.content_digest,
        "effect_abs_sum": total,
        "top_k_cells": 5,
        "sweep": result.model_dump(mode="json"),
    }
    bands = {}
    if total:
        measurements["top5_localization_share"] = sum(values[:5]) / total
        bands["top5_localization_share"] = [0.1, 0.9]
    empirical_report(measurements, tolerance_band=bands, seeds=[0])


def test_difference_of_means_sentiment_shift(causal_gpt2, empirical_report):
    handle = causal_gpt2
    source = VectorRequest(
        hook_point="blocks[5].resid_post",
        positive_prompts=["I feel happy", "This is wonderful", "I am delighted", "What a great day"],
        negative_prompts=["I feel sad", "This is terrible", "I am miserable", "What an awful day"],
    )
    vector = create_vector(handle.model_id, source)
    prompts = [
        "Today I feel",
        "This morning I felt",
        "The experience made me feel",
        "I am feeling",
        "After the meeting I was",
        "The news left me feeling",
        "I have been feeling",
        "My friend seems",
        "The journey made us",
        "I woke up feeling",
        "Everyone at the party was",
        "Thinking about it makes me",
        "The film left me",
        "I remember feeling",
        "We were all feeling",
        "Right now I am",
        "The conversation made her",
        "He returned home feeling",
        "The result made them",
        "At the end I felt",
    ]
    outcomes = [
        intervene(
            handle.model_id,
            InterventionRequest(
                operation="steer",
                prompt=prompt,
                hook_point=source.hook_point,
                vector_id=vector.vector_id,
                alpha=1,
                target_token=" happy",
                contrast_token=" sad",
            ),
        )
        for prompt in prompts
    ]
    deltas = [outcome.delta_target_probability for outcome in outcomes]
    generator = np.random.default_rng(0)
    bootstrap = np.asarray(deltas)[generator.integers(0, len(deltas), size=(2000, len(deltas)))].mean(axis=1)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    empirical_report(
        {
            "available": 1,
            "prompts_compared": len(prompts),
            "state_id": outcomes[0].state_id,
            "content_digest": outcomes[0].content_digest,
            "mean_target_probability_delta": statistics.mean(deltas),
            "ci95_low": float(lower),
            "ci95_high": float(upper),
            "bootstrap_resamples": 2000,
            "bootstrap_unit": "fixed prompt",
            "vector": vector.model_dump(mode="json"),
            "vector_request": source.model_dump(mode="json"),
            "outcomes": [outcome.model_dump(mode="json") for outcome in outcomes],
            "total_forward_passes": vector.counts.forward_passes
            + sum(outcome.counts.forward_passes for outcome in outcomes),
        },
        tolerance_band={"mean_target_probability_delta": [0, 0.1]},
        seeds=[0],
    )
