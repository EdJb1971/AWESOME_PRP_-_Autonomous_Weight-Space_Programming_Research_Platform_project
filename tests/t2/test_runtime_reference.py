"""Offline pretrained comparison: observations are recorded, never a merge gate."""

import hashlib
import json

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from weightforge.config import get_settings
from weightforge.runtime.models import ModelRuntime, content_digest
from weightforge.runtime.schemas import LoadModelRequest

pytestmark = pytest.mark.empirical

PROMPTS = [
    "The capital of France is",
    "The capital of Japan is",
    "Two plus two equals",
    "Water freezes at",
    "The largest planet is",
    "In the beginning",
    "Once upon a time",
    "The quick brown fox",
    "A scientist studies",
    "The sky is",
    "Python is a",
    "To make tea, first",
    "The opposite of hot is",
    "A triangle has",
    "The sun rises in the",
    "Music makes me feel",
    "Research requires",
    "The purpose of an experiment is",
    "In New Zealand",
    "Weight-space programming can",
]


def test_gpt2_greedy_reference(empirical_report):
    settings = get_settings()
    path = settings.empirical_model_dir
    if path is None or not path.is_dir():
        empirical_report({"available": 0, "prompts_compared": 0}, seeds=[0])
        pytest.skip("Set WEIGHTFORGE_EMPIRICAL_MODEL_DIR to a locally cached GPT-2 small directory")
    settings.allowed_model_dirs.append(path)
    original_deterministic = torch.are_deterministic_algorithms_enabled()
    original_threads = torch.get_num_threads()
    try:
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(2)
        runtime = ModelRuntime()
        handle = runtime.load(LoadModelRequest(checkpoint_path=str(path), device="cpu"))
        reference = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="eager"
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        matches = 0
        logits_matches = 0
        outputs = []
        with torch.inference_mode():
            for prompt in PROMPTS:
                inputs = handle.tokenizer(prompt, return_tensors="pt")
                reference_inputs = tokenizer(prompt, return_tensors="pt")
                actual_logits = handle.module(**inputs).logits
                expected_logits = reference(**reference_inputs).logits
                logits_matches += int(torch.equal(actual_logits, expected_logits))
                kwargs = {"do_sample": False, "max_new_tokens": 8, "pad_token_id": tokenizer.eos_token_id}
                actual = handle.module.generate(**inputs, **kwargs)
                expected = reference.generate(**reference_inputs, **kwargs)
                matches += int(torch.equal(actual, expected))
                outputs.append({"prompt": prompt, "actual_ids": actual.tolist(), "reference_ids": expected.tolist()})
        info = handle.info()
        empirical_report(
            {
                "available": 1,
                "prompts_compared": len(PROMPTS),
                "exact_generation_fraction": matches / len(PROMPTS),
                "exact_logits_fraction": logits_matches / len(PROMPTS),
                "state_id": info.state_id,
                "content_digest": info.content_digest,
                "reference_content_digest": content_digest(reference),
                "base_fingerprint": info.base_fingerprint,
                "guarantee_level": "R2",
                "prompt_set_sha256": hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest(),
                "outputs": outputs,
            },
            tolerance_band={"exact_generation_fraction": [1, 1], "exact_logits_fraction": [1, 1]},
            seeds=[0],
        )
    finally:
        torch.use_deterministic_algorithms(original_deterministic)
        torch.set_num_threads(original_threads)
