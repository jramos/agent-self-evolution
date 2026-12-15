"""Tests for the paired-bootstrap helper."""

import functools
import operator
import random

import pytest

from evolution.core.fitness import FitnessScore
from evolution.core.stats import SCORE_TIE_TOLERANCE, above, at_least, paired_bootstrap


class TestPairedBootstrap:
    def test_returns_required_fields(self):
        result = paired_bootstrap([0.5, 0.6, 0.7], [0.6, 0.7, 0.8])
        for key in ("mean", "lower_bound", "upper_bound", "n_examples", "n_resamples", "confidence"):
            assert key in result, f"missing {key}"
        assert isinstance(result["mean"], float)
        assert isinstance(result["lower_bound"], float)
        assert isinstance(result["upper_bound"], float)
        assert result["n_examples"] == 3
        assert result["confidence"] == 0.90

    def test_lower_bound_below_mean_below_upper_bound(self):
        # Variable improvements; bounds should bracket the mean.
        result = paired_bootstrap([0.3, 0.5, 0.6, 0.4, 0.5], [0.4, 0.6, 0.5, 0.5, 0.7])
        assert result["lower_bound"] <= result["mean"] <= result["upper_bound"]

    def test_zero_difference_yields_zero_mean_and_zero_bounds(self):
        same = [0.5, 0.6, 0.7, 0.8]
        result = paired_bootstrap(same, same)
        assert result["mean"] == 0.0
        # Bounds also collapse to 0 because every resampled diff is 0.
        assert result["lower_bound"] == 0.0
        assert result["upper_bound"] == 0.0

    def test_uniformly_positive_diffs_yield_positive_lower_bound(self):
        # Every example improves by exactly +0.1 → resampling is invariant
        # and lower bound = upper bound = 0.1.
        baseline = [0.5, 0.6, 0.7, 0.8, 0.4]
        evolved = [b + 0.1 for b in baseline]
        result = paired_bootstrap(baseline, evolved)
        assert result["mean"] == pytest.approx(0.1)
        assert result["lower_bound"] == pytest.approx(0.1)
        assert result["upper_bound"] == pytest.approx(0.1)

    def test_seed_reproducibility(self):
        baseline = [0.5, 0.6, 0.7, 0.4, 0.5, 0.8]
        evolved = [0.55, 0.65, 0.5, 0.45, 0.7, 0.85]
        a = paired_bootstrap(baseline, evolved, seed=123)
        b = paired_bootstrap(baseline, evolved, seed=123)
        assert a == b
        c = paired_bootstrap(baseline, evolved, seed=999)
        assert c["lower_bound"] != a["lower_bound"]  # different seed → different bound

    def test_raises_on_unequal_lengths(self):
        with pytest.raises(ValueError, match="equal-length"):
            paired_bootstrap([0.5, 0.6], [0.6, 0.7, 0.8])

    def test_raises_on_empty(self):
        with pytest.raises(ValueError, match="non-empty"):
            paired_bootstrap([], [])


def _legacy_paired_bootstrap(baseline_scores, evolved_scores, *, confidence=0.90,
                             n_resamples=2000, seed=42):
    """Verbatim copy of the row-only bootstrap before sessions were supported."""
    import numpy as np
    n = len(baseline_scores)
    diffs = np.asarray(evolved_scores, dtype=float) - np.asarray(baseline_scores, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    resample_means = diffs[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": float(diffs.mean()),
        "lower_bound": float(np.quantile(resample_means, alpha)),
        "upper_bound": float(np.quantile(resample_means, 1.0 - alpha)),
        "n_examples": n,
        "n_resamples": n_resamples,
        "confidence": confidence,
    }


def _sessions(effects: list[float], rows_per: list[int], noise: float = 0.0, seed: int = 0):
    """Baseline/evolved/groups for sessions with per-session effects."""
    import random
    rng = random.Random(seed)
    baseline, evolved, groups = [], [], []
    for i, (effect, k) in enumerate(zip(effects, rows_per)):
        for _ in range(k):
            b = 0.5
            baseline.append(b)
            evolved.append(b + effect + rng.uniform(-noise, noise))
            groups.append(f"s{i}")
    return baseline, evolved, groups


class TestSessionBootstrap:
    def test_ungrouped_matches_the_old_function(self):
        import random
        rng = random.Random(7)
        for _ in range(200):
            n = rng.randint(1, 60)
            seed = rng.randint(0, 10_000)
            b = [rng.random() for _ in range(n)]
            e = [rng.random() for _ in range(n)]
            legacy = _legacy_paired_bootstrap(b, e, seed=seed)
            assert paired_bootstrap(b, e, seed=seed) == legacy
            assert paired_bootstrap(b, e, seed=seed, groups=[None] * n) == legacy
            assert paired_bootstrap(b, e, seed=seed, groups=[f"g{i}" for i in range(n)]) == legacy

    def test_grouped_adds_keys_and_keeps_the_row_mean(self):
        b, e, g = _sessions([0.1, -0.05] * 8, [3] * 16, noise=0.02)
        result = paired_bootstrap(b, e, groups=g)
        legacy = _legacy_paired_bootstrap(b, e)
        assert result["resampled_by"] == "group"
        assert result["n_groups"] == 16 and result["min_groups"] == 15
        assert result["interval_available"] is True
        assert result["mean"] == legacy["mean"]
        assert result["n_examples"] == len(b)

    def test_session_resampling_known_answer(self):
        import numpy as np
        # Unequal sizes, constant within-session deltas: pooled != mean of session means.
        effects = [0.3, -0.1, 0.0, 0.2] * 4
        sizes = [1, 5, 2, 3] * 4
        b, e, g = _sessions(effects, sizes)
        result = paired_bootstrap(b, e, groups=g, seed=11)
        keys = sorted(set(g))
        sums = np.array([sum(ev - bv for ev, bv, gg in zip(e, b, g) if gg == k) for k in keys])
        counts = np.array([sum(1 for gg in g if gg == k) for k in keys])
        draws = np.random.default_rng(11).integers(0, len(keys), size=(2000, len(keys)))
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        assert result["lower_bound"] == pytest.approx(float(np.quantile(means, 0.05)))
        assert result["upper_bound"] == pytest.approx(float(np.quantile(means, 0.95)))

    def test_correlated_holdout_widens_the_interval(self):
        b, e, g = _sessions([0.2, -0.15] * 8, [3] * 16, noise=0.01)
        row = paired_bootstrap(b, e)
        ses = paired_bootstrap(b, e, groups=g)
        assert (ses["upper_bound"] - ses["lower_bound"]) > (row["upper_bound"] - row["lower_bound"])

    def test_below_min_groups_has_no_interval(self):
        b, e, g = _sessions([0.1] * 14, [2] * 14)
        result = paired_bootstrap(b, e, groups=g)
        assert result["lower_bound"] is None and result["upper_bound"] is None
        assert result["interval_available"] is False
        assert result["reason"] == "too_few_groups"
        assert result["n_groups"] == 14

    def test_at_min_groups_has_an_interval(self):
        b, e, g = _sessions([0.1] * 15, [2] * 15)
        result = paired_bootstrap(b, e, groups=g)
        assert result["interval_available"] is True
        assert result["lower_bound"] == pytest.approx(0.1)
        assert "reason" not in result

    def test_one_session_has_no_interval(self):
        b, e, g = _sessions([0.1], [5])
        result = paired_bootstrap(b, e, groups=g)
        assert result["n_groups"] == 1 and result["lower_bound"] is None

    def test_mixed_none_singleton_and_repeated_groups(self):
        b = [0.5] * 6
        e = [0.6, 0.6, 0.7, 0.4, 0.5, 0.9]
        result = paired_bootstrap(b, e, groups=["a", "a", None, None, "b", "c"], min_groups=2)
        assert result["resampled_by"] == "group"
        assert result["n_groups"] == 5

    def test_permuting_named_group_rows_leaves_the_result_unchanged(self):
        import random
        b, e, g = _sessions([0.2, -0.1, 0.05, 0.0] * 4, [2, 3, 1, 4] * 4, noise=0.05, seed=3)
        rows = list(zip(b, e, g))
        random.Random(5).shuffle(rows)
        b2, e2, g2 = (list(x) for x in zip(*rows))
        before, after = paired_bootstrap(b, e, groups=g), paired_bootstrap(b2, e2, groups=g2)
        for key in ("mean", "lower_bound", "upper_bound", "session_mean_delta"):
            assert after[key] == pytest.approx(before[key]), key

    def test_seeded_and_deterministic(self):
        b, e, g = _sessions([0.2, -0.1] * 8, [3] * 16, noise=0.05)
        assert paired_bootstrap(b, e, groups=g, seed=1) == paired_bootstrap(b, e, groups=g, seed=1)
        assert paired_bootstrap(b, e, groups=g, seed=1) != paired_bootstrap(b, e, groups=g, seed=2)

    def test_group_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="groups"):
            paired_bootstrap([0.5, 0.6], [0.6, 0.7], groups=["a"])

    def test_session_mean_delta(self):
        b, e, g = _sessions([0.3, -0.1] * 8, [1, 3] * 8)
        result = paired_bootstrap(b, e, groups=g)
        assert result["session_mean_delta"] == pytest.approx(0.1)
        assert result["mean"] == pytest.approx((0.3 * 8 - 0.1 * 24) / 32)


class TestPairedBootstrapFiniteInput:
    @pytest.mark.parametrize(
        "bad, shown",
        [(float("nan"), "nan"), (float("inf"), "inf"), (float("-inf"), "-inf"), (None, "None")],
    )
    def test_non_finite_baseline_score_raises(self, bad, shown):
        with pytest.raises(ValueError, match=rf"finite scores; baseline_scores\[1\] is {shown}$"):
            paired_bootstrap([0.5, bad, 0.7], [0.6, 0.7, 0.8])

    def test_non_finite_evolved_score_raises_naming_the_array_and_index(self):
        with pytest.raises(ValueError, match=r"finite scores; evolved_scores\[2\] is inf"):
            paired_bootstrap([0.5, 0.6, 0.7], [0.6, 0.7, float("inf")])

    def test_non_finite_score_raises_on_the_grouped_path_too(self):
        with pytest.raises(ValueError, match="finite scores"):
            paired_bootstrap([0.5, float("nan")], [0.6, 0.7], groups=["a", "a"])

    def test_finite_input_result_is_deterministic(self):
        first = paired_bootstrap([0.5, 0.6, 0.7], [0.6, 0.7, 0.8])
        assert first == paired_bootstrap([0.5, 0.6, 0.7], [0.6, 0.7, 0.8])


def _envelope_tie_composites(seed: int = 14, n: int = 4000) -> tuple[list[float], list[float]]:
    """Two arms with equal decimal totals: the evolved arm is a shuffle of the
    baseline with half its rows moving 0.02 of correctness into 0.05 of
    conciseness, which leaves each composite's decimal value unchanged."""
    rng = random.Random(seed)
    b = [
        (rng.randint(2, 100) / 100, rng.randint(0, 100) / 100, rng.randint(0, 95) / 100)
        for _ in range(n)
    ]
    e = b[:]
    rng.shuffle(e)
    e = [
        (round(c - 0.02, 2), p, round(s + 0.05, 2)) if rng.random() < 0.5 else (c, p, s)
        for c, p, s in e
    ]
    return [FitnessScore(*r).composite for r in b], [FitnessScore(*r).composite for r in e]


def _six_place_step_composites(n: int = 10_000) -> tuple[list[float], list[float]]:
    """A real one-row drop of 1e-6 in a six-decimal conciseness score."""
    baseline = [FitnessScore(0.5, 0.5, 0.123456).composite] * n
    evolved = [FitnessScore(0.5, 0.5, 0.123455).composite] + baseline[1:]
    return baseline, evolved


def _left_to_right_mean(xs: list[float]) -> float:
    return functools.reduce(operator.add, xs) / len(xs)


class TestScoreTieTolerance:
    def test_tolerance_value(self):
        assert SCORE_TIE_TOLERANCE == 1e-12

    def test_tie_band(self):
        assert at_least(-1e-13, 0.0)
        assert at_least(-1.0e-12, 0.0)
        assert not at_least(-1.1e-12, 0.0)
        assert not at_least(-1e-9, 0.0)
        assert not above(1e-13, 0.0)
        assert above(1e-9, 0.0)


class TestScoreTieEnvelope:
    def test_n4000_decimal_tie_is_a_tie(self):
        baseline, evolved = _envelope_tie_composites()
        naive = _left_to_right_mean(evolved) - _left_to_right_mean(baseline)
        assert naive == -2.4424906541753444e-15
        assert at_least(naive, 0.0)
        assert at_least(paired_bootstrap(baseline, evolved, n_resamples=10)["mean"], 0.0)

    def test_six_place_step_at_n10000_is_real(self):
        baseline, evolved = _six_place_step_composites()
        mean = paired_bootstrap(baseline, evolved, n_resamples=10)["mean"]
        assert not at_least(mean, 0.0)
