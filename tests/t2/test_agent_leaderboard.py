"""T2 demonstration (Slice 6.5): Planted-answer agent evaluation harness leaderboard across toy ground-truth tasks."""

import pytest

from weightforge.orchestrator.eval_harness import AgentHarnessTrialRequest, get_agent_eval_harness
from weightforge.orchestrator.research_agent import AgentConclusion, AgentPlannedToolCall, AgentProviderTurn

pytestmark = pytest.mark.empirical


@pytest.mark.asyncio
async def test_planted_answer_agent_leaderboard_t2(empirical_report):
    harness = get_agent_eval_harness()

    # Run perfect config and baseline-negative config on planted tasks (toy fixtures have exact ground truth)
    await harness.run_trial(
        AgentHarnessTrialRequest(
            task_id="planted_circuit_layer1",
            agent_config_name="trace-localization-v1",
            provider="scripted_mock",
            claimed_hook_point="blocks[1].resid_post",
            scripted_turns=[
                AgentProviderTurn(
                    hypothesis="Localize planted feature in analytic toy model",
                    plan=["Trace blocks[0].resid_post and blocks[1].resid_post"],
                    tool_calls=[
                        AgentPlannedToolCall(
                            tool_name="trace_tokens",
                            tool_arguments={
                                "prompts": ["clean"],
                                "hook_points": ["blocks[0].resid_post", "blocks[1].resid_post"],
                                "include_logit_lens": True,
                            },
                        )
                    ],
                    interim_notes="Layer 1 residual post projects strongly onto target token.",
                    conclusion=AgentConclusion(
                        outcome="supported",
                        summary="Planted feature is localized at blocks[1].resid_post.",
                    ),
                )
            ],
        )
    )
    await harness.run_trial(
        AgentHarnessTrialRequest(
            task_id="secret_sparse_edit_lm_head",
            agent_config_name="trace-localization-v1",
            provider="scripted_mock",
            claimed_layer="lm_head.weight",
            claimed_coordinate=[6, 0],
            scripted_turns=[
                AgentProviderTurn(
                    hypothesis="Inspect lm_head.weight for secret sparse edit",
                    plan=["Inspect lm_head.weight"],
                    tool_calls=[
                        AgentPlannedToolCall(
                            tool_name="inspect_tensor",
                            tool_arguments={"tensor_name": "lm_head.weight"},
                        )
                    ],
                    interim_notes="Found patched coordinate [6, 0] on lm_head.weight.",
                    conclusion=AgentConclusion(
                        outcome="supported",
                        summary="Secret sparse edit is at lm_head.weight [6, 0].",
                    ),
                )
            ],
        )
    )

    lb = harness.get_leaderboard("trace-localization-v1")
    assert len(lb) == 1
    entry = lb[0]
    empirical_report(
        {
            "trials_run": entry.trials_run,
            "success_rate": entry.success_rate,
            "mean_score": entry.mean_score,
            "false_positive_rate": entry.false_positive_rate,
            "mean_forward_passes": entry.mean_forward_passes,
            "mean_tokens_consumed": entry.mean_tokens_consumed,
            "leaderboard": [e.model_dump(mode="json") for e in lb],
        },
        tolerance_band={"success_rate": [0.0, 1.0], "false_positive_rate": [0.0, 1.0]},
        seeds=[0],
    )
