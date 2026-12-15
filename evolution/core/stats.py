"""Statistical helpers used by the deploy-gate decision logic.

Score-tie policy: judge scores are decimals computed in binary floats, so two
arms with the same decimal total can differ by float rounding alone. A
judge-score value within ``SCORE_TIE_TOLERANCE`` (1e-12) of a gate threshold
counts as meeting it (``at_least``) and not as clearing it (``above``).

- Tie guarantee: a decimal tie over n ≤ 4,000 rows lands inside the
  tolerance, so it is never read as a regression.
- Resolution guarantee: for a judge reporting d decimal places, the
  smallest nonzero real mean difference is one decimal step in one row's
  sub-score, w_min·10^-d/n, where w_min ≥ 0.1 is the smallest nonzero
  composite weight (the profile weights have one decimal). It stays at
  least 10× above the tolerance while n·10^(d+1) ≤ 10^11. The bound covers
  sub-scores with a nonzero weight; a zero-weight sub-score never moves the
  composite. Past that bound a real mean difference under 1e-12 is treated
  as a tie.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import Optional

import numpy as np

SCORE_TIE_TOLERANCE: float = 1e-12


def at_least(value: float, threshold: float) -> bool:
    """Whether ``value`` meets ``threshold`` under the score-tie policy."""
    return value >= threshold - SCORE_TIE_TOLERANCE


def above(value: float, threshold: float) -> bool:
    """Whether ``value`` clears ``threshold`` by more than a score tie."""
    return value > threshold + SCORE_TIE_TOLERANCE


def paired_bootstrap(
    baseline_scores: list[float],
    evolved_scores: list[float],
    *,
    confidence: float = 0.90,
    n_resamples: int = 2000,
    seed: int = 42,
    groups: Optional[Sequence[Optional[str]]] = None,
    min_groups: int = 15,
) -> dict:
    """Paired bootstrap on per-example score differences.

    Resamples the per-example improvement vector (evolved - baseline)
    `n_resamples` times and returns mean + lower/upper percentile bounds
    at the given two-sided confidence level (plain percentile interval).

    When ``groups`` puts more than one row in some group (rows mined from
    one session are correlated), sessions are resampled instead of rows:
    each resample draws as many sessions as there are, with replacement,
    and takes the mean of every delta in the drawn sessions, so the point
    estimate stays the row mean. With fewer than ``min_groups`` sessions
    there is no interval (``lower_bound``/``upper_bound`` are ``None``):
    a session interval over so few sessions undercovers. ``None`` group
    entries are their own sessions; with no repeated group the row
    resampling runs exactly as without ``groups``.

    Args:
        baseline_scores: per-example scores of the baseline candidate.
        evolved_scores: per-example scores of the evolved candidate.
            Must be the same length as baseline_scores; element i in
            both arrays must come from the same example (paired).
        confidence: two-sided confidence level. Bounds are at the
            (1-confidence)/2 and (1+confidence)/2 percentiles of the
            bootstrap distribution.
        n_resamples: number of bootstrap iterations.
        seed: RNG seed for reproducibility.
        groups: optional session key per example (same length).
        min_groups: fewest sessions that still get an interval.

    Raises:
        ValueError: on empty or unequal-length arrays, a ``groups`` length
            mismatch, or a non-finite score (NaN, infinity, or ``None``).

    Returns:
        Dict with mean (sample mean of improvements), lower_bound,
        upper_bound, n_examples, n_resamples, confidence; for session
        resampling also resampled_by, n_groups, min_groups,
        session_mean_delta, interval_available and, without an interval,
        reason.
    """
    if len(baseline_scores) != len(evolved_scores):
        raise ValueError(
            f"paired bootstrap requires equal-length score arrays; "
            f"got {len(baseline_scores)} baseline vs {len(evolved_scores)} evolved"
        )
    n = len(baseline_scores)
    if n == 0:
        raise ValueError("paired bootstrap requires non-empty score arrays")
    if groups is not None and len(groups) != n:
        raise ValueError(
            f"paired bootstrap groups must match the scores; got {len(groups)} groups for {n} scores"
        )

    baseline = np.asarray(baseline_scores, dtype=float)
    evolved = np.asarray(evolved_scores, dtype=float)
    for name, raw, array in (
        ("baseline_scores", baseline_scores, baseline),
        ("evolved_scores", evolved_scores, evolved),
    ):
        bad = np.flatnonzero(~np.isfinite(array))
        if bad.size:
            i = int(bad[0])
            shown = None if raw[i] is None else float(array[i])
            raise ValueError(f"paired bootstrap requires finite scores; {name}[{i}] is {shown}")

    diffs = evolved - baseline
    named = [g for g in groups if g is not None] if groups is not None else []
    if len(set(named)) < len(named):
        return _session_bootstrap(
            diffs, list(groups), confidence=confidence, n_resamples=n_resamples,
            seed=seed, min_groups=min_groups,
        )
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


def _session_bootstrap(
    diffs: np.ndarray,
    groups: list[Optional[str]],
    *,
    confidence: float,
    n_resamples: int,
    seed: int,
    min_groups: int,
) -> dict:
    """Resample sessions; sessions are ordered by sorted key, then ungrouped
    rows in row order, so permuting rows among named sessions changes nothing."""
    keys = sorted({g for g in groups if g is not None})
    index = {k: i for i, k in enumerate(keys)}
    session_of = []
    n_named = len(keys)
    for g in groups:
        if g is None:
            session_of.append(n_named)
            n_named += 1
        else:
            session_of.append(index[g])
    n_groups = n_named
    session_of = np.asarray(session_of)
    sums = np.bincount(session_of, weights=diffs, minlength=n_groups)
    counts = np.bincount(session_of, minlength=n_groups).astype(float)
    result = {
        "mean": float(diffs.mean()),
        "lower_bound": None,
        "upper_bound": None,
        "n_examples": len(diffs),
        "n_resamples": n_resamples,
        "confidence": confidence,
        "resampled_by": "group",
        "n_groups": n_groups,
        "min_groups": min_groups,
        "session_mean_delta": float((sums / counts).mean()),
        "interval_available": n_groups >= min_groups,
    }
    if n_groups < min_groups:
        result["reason"] = "too_few_groups"
        return result
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    resample_means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    alpha = (1.0 - confidence) / 2.0
    result["lower_bound"] = float(np.quantile(resample_means, alpha))
    result["upper_bound"] = float(np.quantile(resample_means, 1.0 - alpha))
    return result


def _z(p: float) -> float:
    """Standard-normal quantile. Stdlib only — scipy is not a dependency here."""
    return NormalDist().inv_cdf(p)


def _one_sided_alpha(confidence: float) -> float:
    """The alpha the surrounding gate actually operates at.

    Derived rather than hardcoded so the diagnostic describes the decision it
    sits beside: :func:`paired_bootstrap` returns a two-sided interval at
    ``confidence``, and the gate consumes only its *lower* bound — a one-sided
    decision at (1 - confidence) / 2. Hardcoding a two-sided 0.05 against a 0.90
    interval would inflate the reported effect by about 13% — the z-terms
    differ by 19%, but the power term is common to both.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1); got {confidence}")
    return (1.0 - confidence) / 2.0


def min_detectable_effect_paired(
    diffs: list[float],
    *,
    confidence: float = 0.90,
    power: float = 0.80,
    ddof: int = 1,
) -> dict:
    """Smallest paired mean difference a sample of ``n`` could reliably detect.

    The honesty primitive. A gate can certify a win, or enforce a regression
    floor, while its sample size was never capable of detecting the effect it
    claims to police; this states that bound explicitly instead of leaving it
    implicit in a passing verdict.

    It models **the rule this gate actually runs**, which is not a textbook
    t-test. ``paired_bootstrap`` returns a *percentile* interval whose spread is
    the divisor-n resample sd with no t-correction, and the gate rejects on its
    lower bound alone — equivalent to requiring ``t > z_{1-alpha} * sqrt((n-1)/n)``.
    That threshold is below the nominal one, so the rule is anti-conservative at
    small n (its real one-sided error rate is about 0.08 at n=8, against a nominal
    0.05). Computing against the nominal quantile instead would describe a test
    that is not being run, and would report a detectable effect larger than the
    rule's own.

    Still a normal approximation, so it is approximate in both directions and
    claims no bound: against an exact paired t-test it understates by roughly 11%
    at n=8, while the gate's own rule sits on the other side. ``method`` records
    that rather than asserting a direction the number cannot support.

    Takes the raw per-example differences rather than a precomputed spread, so
    ``ddof`` genuinely applies: at n=8 the choice moves the spread by about 7%,
    the same order as the effects being judged, and a recorded-but-unused knob
    would let the payload misreport its own provenance.

    Deliberately covers the continuous regime only. A paired-binary companion was
    written and withdrawn: |p01 - p10| <= p01 + p10 is a hard algebraic bound, and
    the normal approximation violates it whenever n * discordance < 6.18 — this
    project's whole operating range. Note the obvious remedy does not work either:
    Connor's sample-size form is itself a normal approximation and breaks the same
    bound whenever the discordance falls below the squared effect, which covers
    most of that range again. Doing it properly needs an exact conditional
    binomial (exact McNemar) over real pass/fail counts, not thresholded score
    differences.
    """
    n = len(diffs)
    if n <= 1:
        raise ValueError(f"minimum detectable effect needs n > 1; got {n}")
    if ddof >= n:
        raise ValueError(f"ddof must be less than n; got ddof={ddof}, n={n}")
    mean = sum(diffs) / n
    sd_diff = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - ddof))
    alpha = _one_sided_alpha(confidence)
    # The percentile interval's spread uses the divisor-n resample sd, so the
    # gate's effective threshold is below the nominal quantile. Model that, not
    # the textbook test.
    critical = _z(1.0 - alpha) * math.sqrt((n - 1) / n)
    mde = (critical + _z(power)) * sd_diff / math.sqrt(n)
    return {
        "mde": float(mde),
        "n": n,
        "sd_diff": float(sd_diff),
        "alpha_one_sided": alpha,
        "critical_multiplier": float(critical),
        "power": power,
        "ddof": ddof,
        "method": "normal-approximation",
        "models_rule": "paired-bootstrap percentile lower bound (the gate's own rule)",
    }
