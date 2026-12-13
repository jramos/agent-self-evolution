"""Score a module on a holdout split: one mean plus per-example scores.

Drives `ParallelExecutor` directly rather than `dspy.Evaluate` so a forward or
metric failure is attributable to its row. The row function returns a record
instead of raising `Exception`, so a straggler resubmission can store
whichever attempt finishes first.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Sequence, TypeAlias, get_args

import dspy
from dspy.utils.parallelizer import ParallelExecutor

logger = logging.getLogger(__name__)


OnUnscored: TypeAlias = Literal["raise", "score_zero"]
HoldoutArm: TypeAlias = Literal["baseline", "evolved"]


class HoldoutIncomplete(Exception):
    """Raised when one or more holdout rows could not be scored."""

    def __init__(
        self,
        *,
        n_total: int,
        failed_indices: Sequence[int],
        exception_types: Mapping[str, int],
    ) -> None:
        indices = tuple(failed_indices)
        if not indices:
            raise ValueError("failed_indices must not be empty")
        if list(indices) != sorted(set(indices)):
            raise ValueError(f"failed_indices must be sorted and unique, got {list(indices)}")
        if any(i not in range(n_total) for i in indices):
            raise ValueError(f"failed_indices must lie in range({n_total}), got {list(indices)}")
        if sum(exception_types.values()) != len(indices):
            raise ValueError(
                f"exception_types counts {sum(exception_types.values())} rows, "
                f"failed_indices has {len(indices)}"
            )
        self.n_total = n_total
        self.failed_indices: tuple[int, ...] = indices
        self.exception_types: Mapping[str, int] = MappingProxyType(dict(exception_types))
        super().__init__(
            f"{self.n_failed} of {n_total} holdout rows could not be scored: "
            + ", ".join(f"{k}={v}" for k, v in self.exception_types.items())
        )

    @property
    def n_failed(self) -> int:
        return len(self.failed_indices)

    def as_record(self) -> dict[str, Any]:
        return {
            "n_failed": self.n_failed,
            "n_total": self.n_total,
            "failed_indices": list(self.failed_indices),
            "exception_types": dict(self.exception_types),
        }


@dataclass(frozen=True)
class _Scored:
    score: float


@dataclass(frozen=True)
class _Unscored:
    exception_type: str


def _unscored(
    index: int,
    exception_type: str,
    detail: str,
    *,
    label: str | None,
    exc: BaseException | None = None,
) -> _Unscored:
    logger.warning(
        "Holdout row %d%s could not be scored: %s: %s",
        index, f" ({label})" if label else "", exception_type, detail,
        exc_info=exc,
    )
    return _Unscored(exception_type)


def _score_row(
    module: Callable[..., Any],
    metric: Callable[[Any, Any], Any],
    label: str | None,
) -> Callable[[tuple[int, Any]], _Scored | _Unscored]:
    def score(item: tuple[int, Any]) -> _Scored | _Unscored:
        index, example = item
        try:
            result = metric(example, module(**example.inputs()))
            value = float(getattr(result, "score", result))
        except Exception as exc:
            return _unscored(index, type(exc).__name__, str(exc), label=label, exc=exc)
        if not math.isfinite(value):
            return _unscored(index, "NonFiniteScore", repr(value), label=label)
        return _Scored(value)

    return score


def score_holdout(
    module: Callable[..., Any],
    examples: Sequence[Any],
    metric: Callable[[Any, Any], Any],
    lm: Any,
    *,
    on_unscored: OnUnscored,
    num_threads: int = 4,
    label: str | None = None,
) -> tuple[float, list[float]]:
    """Score `module` on `examples`; returns (mean, per_example) in devset order.

    A row is unscored when its forward pass or metric raised, or its metric
    value is not a finite number. `on_unscored="raise"` raises
    HoldoutIncomplete if any row is unscored; `"score_zero"` scores those rows
    0.0, so a NaN or infinite metric value becomes 0.0. BaseException is never
    caught and propagates as-is. `label` names the pass in each unscored row's
    log line.

    Raises ValueError on empty examples or an unknown policy.
    """
    if on_unscored not in get_args(OnUnscored):
        raise ValueError(f"on_unscored must be one of {get_args(OnUnscored)}, got {on_unscored!r}")
    if not examples:
        raise ValueError("score_holdout needs at least one example")
    with dspy.context(lm=lm):
        slots = ParallelExecutor(
            num_threads=num_threads, disable_progress_bar=True,
        ).execute(_score_row(module, metric, label), list(enumerate(examples)))
    # The row function never raises, so a missing or empty slot should be
    # impossible; treat one as unscored rather than trusting it.
    records = [
        slots[i] if i < len(slots) and slots[i] is not None
        else _unscored(i, "NotExecuted", "no result from executor", label=label)
        for i in range(len(examples))
    ]
    failed = [(i, r.exception_type) for i, r in enumerate(records) if isinstance(r, _Unscored)]
    if failed and on_unscored == "raise":
        raise HoldoutIncomplete(
            n_total=len(examples),
            failed_indices=[i for i, _ in failed],
            exception_types=dict(sorted(Counter(t for _, t in failed).items())),
        )
    per_example = [r.score if isinstance(r, _Scored) else 0.0 for r in records]
    # dspy.Evaluate reports a percentage rounded to two places; keep that
    # precision so means stay comparable across runs.
    return round(100 * sum(per_example) / len(per_example), 2) / 100.0, per_example
