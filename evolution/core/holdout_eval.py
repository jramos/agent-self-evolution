"""Score a module on a holdout split: one mean plus per-example scores.

Drives dspy's ParallelExecutor directly rather than going through
dspy.Evaluate, so that a forward or metric failure is attributable to the row
it happened on. Every attempt returns a terminal record instead of raising,
so when the executor resubmits a straggler it can safely store whichever
attempt finishes first.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import dspy
from dspy.utils.parallelizer import ParallelExecutor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Scored:
    score: float


@dataclass(frozen=True)
class _Unscored:
    exception_type: str


def _score_row(
    module: Callable[..., Any],
    metric: Callable[[Any, Any], Any],
) -> Callable[[tuple[int, Any]], _Scored | _Unscored]:
    def score(item: tuple[int, Any]) -> _Scored | _Unscored:
        index, example = item
        try:
            result = metric(example, module(**example.inputs()))
            return _Scored(float(getattr(result, "score", result)))
        except Exception as exc:
            logger.warning(
                "Holdout row %d could not be scored: %s: %s",
                index, type(exc).__name__, exc,
            )
            return _Unscored(type(exc).__name__)

    return score


def score_holdout(
    module: Callable[..., Any],
    examples: Sequence[Any],
    metric: Callable[[Any, Any], Any],
    lm: Any,
    *,
    num_threads: int = 4,
) -> tuple[float, list[float]]:
    """Score `module` on `examples`; returns (mean, per_example) in devset order."""
    if not examples:
        raise ValueError("score_holdout needs at least one example")
    with dspy.context(lm=lm):
        records = ParallelExecutor(
            num_threads=num_threads, disable_progress_bar=True,
        ).execute(_score_row(module, metric), list(enumerate(examples)))
    per_example = [r.score if isinstance(r, _Scored) else 0.0 for r in records]
    # dspy.Evaluate reports a percentage rounded to two places; keep that
    # precision so means stay comparable across runs.
    return round(100 * sum(per_example) / len(per_example), 2) / 100.0, per_example
