"""Calibration on known distributions, grouped weighting and independent permutation ground truth."""

import itertools

import numpy as np
import pytest

from weightforge.evaluation.schemas import ExampleScore, PanelResult
from weightforge.evaluation.statistics import paired_groups, paired_statistics


def test_bootstrap_coverage_and_paired_null_false_positive_over_1000_simulations():
    rng = np.random.default_rng(20261105)
    covered = rejected = 0
    for index in range(1000):
        error = rng.normal(size=128)
        a = np.column_stack([np.zeros(128), np.ones(128)])
        b = np.column_stack([error, np.ones(128)])
        result = paired_statistics(a, b, "logit_difference", seed=index, resamples=999)
        lo, hi = result["ci95"]
        covered += lo <= 0 <= hi
        rejected += result["p_value"] <= 0.05
        # A known +0.5 shift translates a linear mean's basic interval exactly.
        assert (lo <= 0 <= hi) == (lo + 0.5 <= 0.5 <= hi + 0.5)
    assert 0.93 <= covered / 1000 <= 0.97
    assert rejected / 1000 <= 0.05


def test_exact_paired_test_matches_independent_enumeration_and_bonferroni():
    differences = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    a = np.column_stack([np.zeros(6), np.ones(6)])
    b = np.column_stack([differences, np.ones(6)])
    result = paired_statistics(a, b, "logit_difference", seed=9, resamples=999, family=2)
    null = [np.mean(differences * np.array(signs)) for signs in itertools.product([-1, 1], repeat=6)]
    expected = sum(abs(value) >= np.mean(differences) for value in null) / len(null)
    assert result["p_value"] == expected == 2 / 64
    assert result["adjusted_p_value"] == 4 / 64
    assert result["exact_permutations"] is True
    assert result["adjusted_ci"][0] <= result["ci95"][0]
    assert result["adjusted_ci"][1] >= result["ci95"][1]


def test_group_pairs_keep_turns_and_token_weights_together():
    def panel(shift):
        examples = [
            ExampleScore(
                example_id="a",
                group="same-conversation",
                task="conversation",
                turn=i,
                target_logprob_sum=-float(i) + shift,
                target_tokens=i,
            )
            for i in (1, 2)
        ]
        examples.append(
            ExampleScore(
                example_id="b", group="other", task="completion", target_logprob_sum=-3.0 + shift, target_tokens=3
            )
        )
        return PanelResult(
            dataset_id="0" * 64,
            split="dev",
            role="baseline",
            status="completed",
            metrics={},
            examples=examples,
            groups={},
            eligible_records=2,
            completion_rate=None,
            token_limit_rate=None,
        )

    a, b = paired_groups(panel(0), panel(0.1), "mean_target_logprob")
    np.testing.assert_array_equal(a, [[-3, 3], [-3, 3]])
    np.testing.assert_allclose(b, [[-2.8, 3], [-2.9, 3]])
    result = paired_statistics(a, b, "mean_target_logprob", resamples=999)
    assert result["groups"] == 2
    assert result["effect"] == pytest.approx(0.3 / 6)


def test_zero_difference_and_seed_reproducibility():
    values = np.column_stack([np.arange(8), np.ones(8)])
    result = paired_statistics(values, values, "logit_difference", seed=8, resamples=999)
    assert result["effect"] == 0 and result["p_value"] == 1
    assert result["ci95"] == [0, 0]
    assert result == paired_statistics(values, values, "logit_difference", seed=8, resamples=999)
