"""Paired cluster resampling of sufficient statistics; explicit finite-sample assumptions."""

import numpy as np

from weightforge.core.errors import Invalid


def metric_value(sufficient, metric):
    values = sufficient[..., 0] / sufficient[..., 1]
    if metric == "perplexity":
        values = np.exp(values)
    return values


def paired_groups(baseline, candidate, metric):
    def row(item):
        if metric == "accuracy":
            return (item.accuracy, 1) if item.accuracy is not None else None
        if metric == "logit_difference":
            return (item.logit_difference, 1) if item.logit_difference is not None else None
        if metric == "mean_target_logprob":
            return (item.target_logprob_sum, item.target_tokens) if item.target_tokens else None
        return (item.lm_nll_sum, item.lm_tokens) if item.lm_tokens else None

    left = {(item.example_id, item.turn): item for item in baseline.examples}
    right = {(item.example_id, item.turn): item for item in candidate.examples}
    if set(left) != set(right):
        raise Invalid("Paired evaluation coverage differs")
    groups = {}
    for key, first in left.items():
        other = right[key]
        if first.group != other.group or first.task != other.task:
            raise Invalid("Paired evaluation groups/tasks differ")
        a, b = row(first), row(other)
        if (a is None) != (b is None):
            raise Invalid("Paired metric coverage differs")
        if a is not None:
            values = groups.setdefault(first.group, np.zeros((2, 2), dtype=np.float64))
            values[0] += a
            values[1] += b
    if not groups:
        return np.empty((0, 2)), np.empty((0, 2))
    values = np.stack(list(groups.values()))
    return values[:, 0], values[:, 1]


def paired_statistics(a, b, metric, *, seed=0, resamples=1999, alpha=0.05, family=1):
    """Basic bootstrap of whole paired clusters; exact or +1 Monte Carlo label swaps.

    Denominators stay attached to their numerators. No per-turn independent sampling.
    The paired test assumes state labels are exchangeable within independent clusters
    under the sharp null; bootstrap coverage is approximate, not universal.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) < 2:
        raise Invalid("Paired statistics require at least two aligned groups")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a[:, 1] <= 0).any() or (b[:, 1] <= 0).any():
        raise Invalid("Invalid grouped sufficient statistics")
    if not 1 <= family <= 160000 or not 0 < alpha <= 0.05 or not 99 <= resamples <= 9999:
        raise Invalid("Statistical settings exceed bounds")
    rng = np.random.default_rng(seed)
    x, y = float(metric_value(a.sum(0), metric)), float(metric_value(b.sum(0), metric))
    observed = y - x
    samples_a, samples_b, null = [], [], []
    # Bounded working memory even at the maximum dataset group count.
    for begin in range(0, resamples, 64):
        size = min(64, resamples - begin)
        indices = rng.integers(0, len(a), size=(size, len(a)))
        samples_a.extend(metric_value(a[indices].sum(1), metric).tolist())
        samples_b.extend(metric_value(b[indices].sum(1), metric).tolist())
    exact = len(a) <= 12
    permutations = 2 ** len(a) if exact else resamples
    for begin in range(0, permutations, 64):
        size = min(64, permutations - begin)
        if exact:
            swap = ((np.arange(begin, begin + size)[:, None] >> np.arange(len(a))) & 1).astype(bool)
        else:
            swap = rng.integers(0, 2, size=(size, len(a))).astype(bool)
        first = np.where(swap[..., None], a, b).sum(1)
        second = np.where(swap[..., None], b, a).sum(1)
        null.extend((metric_value(second, metric) - metric_value(first, metric)).tolist())
    samples_a, samples_b, null = np.asarray(samples_a), np.asarray(samples_b), np.asarray(null)
    draws = samples_b - samples_a
    if not all(np.isfinite(values).all() for values in (samples_a, samples_b, null, draws)):
        raise Invalid("Statistical resamples produced non-finite metrics")
    tolerance = max(np.finfo(np.float64).tiny, abs(observed) * 1e-12)
    extreme = int(np.count_nonzero(np.abs(null) >= abs(observed) - tolerance))
    pvalue = extreme / permutations if exact else (extreme + 1) / (permutations + 1)

    def interval(values, centre, tail):
        lo, hi = np.quantile(values, [tail / 2, 1 - tail / 2], method="linear")
        return [float(2 * centre - hi), float(2 * centre - lo)]

    adjusted_alpha = alpha / family
    return {
        "baseline": x,
        "candidate": y,
        "effect": observed,
        "ci95": interval(draws, observed, 0.05),
        "adjusted_ci": interval(draws, observed, adjusted_alpha),
        "candidate_ci": interval(samples_b, y, adjusted_alpha),
        "p_value": pvalue,
        "adjusted_p_value": min(1.0, pvalue * family),
        "groups": len(a),
        "exact_permutations": exact,
        "permutations": permutations,
        "adjusted_alpha": adjusted_alpha,
        "bootstrap_resolution_sufficient": resamples * adjusted_alpha / 2 >= 1,
    }
