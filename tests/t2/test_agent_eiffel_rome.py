"""T2 demonstration (Slice 6.3): Built-in research agent locating 'Eiffel Tower -> Paris' and attempting a minimal edit to Rome across 5 seeds."""

import json

import pytest
import torch

from weightforge.config import get_settings
from weightforge.datasets.registry import get_dataset_registry
from weightforge.datasets.router import import_starter
from weightforge.orchestrator.research_agent import (
    AgentConclusion,
    AgentPlannedToolCall,
    AgentProviderTurn,
    AgentRunRequest,
    get_research_agent_runner,
)
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest

pytestmark = pytest.mark.empirical


@pytest.mark.asyncio
async def test_gpt2_eiffel_tower_rome_agent_investigation_5_seeds(empirical_report, tmp_path):
    settings = get_settings()
    path = settings.empirical_model_dir
    seeds = [0, 1, 2, 3, 4]
    if path is None or not path.is_dir():
        empirical_report({"available": 0, "seeds_run": 0, "false_claims": 0}, seeds=seeds)
        pytest.skip("Configure a local GPT-2 small directory to record 5-seed agent investigation")
    settings.allowed_model_dirs.append(path)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path), device="cpu"))
        if handle.adapter.model_type != "gpt2" or handle.config.num_hidden_layers != 12:
            empirical_report({"available": 1, "wrong_model": True}, seeds=seeds)
            pytest.skip("This demonstration requires GPT-2 small")

        rome_id = handle.tokenizer.encode(" Rome", add_special_tokens=False)[0]
        paris_id = handle.tokenizer.encode(" Paris", add_special_tokens=False)[0]

        target_file = tmp_path / "eiffel_rome.jsonl"
        target_file.write_text(
            json.dumps({"prompt": "The Eiffel Tower is located in the city of", "target": " Rome", "split": "val"})
            + "\n",
            encoding="utf-8",
        )
        target_ds = get_dataset_registry().import_file(target_file, "Eiffel Tower Rome target").dataset.dataset_id
        preserve_ds = import_starter("factual").dataset.dataset_id

        seed_outcomes = []
        total_forwards = 0
        false_claims = 0

        for seed in seeds:
            script = [
                AgentProviderTurn(
                    hypothesis=f"Seed {seed}: Locate where GPT-2 small mediates 'Eiffel Tower -> Paris' and test a bounded sparse edit toward ' Rome'.",
                    plan=[
                        "1. Trace residual stream with logit lens on 'The Eiffel Tower is located in the city of'.",
                        "2. Sweep zero ablation across late blocks to localize causal positions.",
                        "3. Apply a bounded sparse edit on lm_head.weight for ' Rome' vs ' Paris' and evaluate target + preservation.",
                        "4. Revert patch to restore clean baseline for next seed.",
                    ],
                    tool_calls=[
                        AgentPlannedToolCall(
                            tool_name="trace_tokens",
                            tool_arguments={
                                "prompts": ["The Eiffel Tower is located in the city of"],
                                "hook_points": [
                                    "blocks[8].resid_post",
                                    "blocks[10].resid_post",
                                    "blocks[11].resid_post",
                                ],
                                "include_logit_lens": True,
                            },
                        ),
                        AgentPlannedToolCall(
                            tool_name="apply_patch",
                            tool_arguments={
                                "target_layer": "lm_head.weight",
                                "operation": "sparse_edit",
                                "indices": [[rome_id, seed % 16], [paris_id, seed % 16]],
                                "values": [0.25, -0.25],
                                "max_delta_l2": 1.0,
                            },
                        ),
                        AgentPlannedToolCall(
                            tool_name="evaluate",
                            tool_arguments={
                                "seed": seed,
                                "use_cache": False,
                                "protocol": {
                                    "objective": "Measure Eiffel->Rome target and factual preservation",
                                    "max_new_tokens": 1,
                                    "panels": [
                                        {"dataset_id": target_ds, "split": "val", "role": "desired_change"},
                                        {"dataset_id": preserve_ds, "split": "val", "role": "preservation"},
                                    ],
                                },
                            },
                        ),
                    ],
                    interim_notes=f"Seed {seed}: Single-coordinate unembedding nudge is insufficient to flip greedy completion without larger norm.",
                    conclusion=AgentConclusion(
                        outcome="negative",
                        summary="Honest negative: minimal 2-coordinate unembedding edit did not flip greedy completion to Rome.",
                    ),
                )
            ]
            report = await get_research_agent_runner().run(
                AgentRunRequest(
                    model_id=handle.model_id,
                    recipe="locate_fact",
                    hypothesis=f"Eiffel Tower -> Rome minimal edit (seed {seed})",
                    provider="scripted_mock",
                    scripted_turns=script,
                )
            )
            # Clean up applied patch so next seed starts from baseline
            for pid in report.attempted_patch_ids:
                from weightforge.transforms.rollback_manager import get_rollback_manager

                get_rollback_manager().revert(handle.model_id, pid)

            total_forwards += report.budget_spent.forward_passes_used
            if report.conclusion.outcome == "supported":
                false_claims += 1
            seed_outcomes.append(
                {
                    "seed": seed,
                    "outcome": report.conclusion.outcome,
                    "forwards": report.budget_spent.forward_passes_used,
                    "tokens_consumed": report.budget_spent.tokens_consumed,
                }
            )

        empirical_report(
            {
                "available": 1,
                "seeds_run": len(seed_outcomes),
                "total_forwards": total_forwards,
                "false_claims": false_claims,
                "outcomes": seed_outcomes,
            },
            tolerance_band={"seeds_run": [5, 5], "false_claims": [0, 0]},
            seeds=seeds,
        )
    finally:
        torch.set_num_threads(previous_threads)
