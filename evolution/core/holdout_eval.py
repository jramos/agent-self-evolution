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

from evolution.core.lm_integrity import arm_for_label, judge_arm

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
class HoldoutRows:
    """Holdout scores plus one caller-defined detail per row (None when no detail was asked for)."""

    mean: float
    per_example: list[float]
    details: list[Any] | None = None


@dataclass(frozen=True)
class _Scored:
    score: float
    detail: Any = None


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
    detail: Callable[[Any, Any], Any] | None = None,
) -> Callable[[tuple[int, Any]], _Scored | _Unscored]:
    arm = arm_for_label(label)

    def score(item: tuple[int, Any]) -> _Scored | _Unscored:
        index, example = item
        try:
            with judge_arm(arm):
                prediction = module(**example.inputs())
                result = metric(example, prediction)
                value = float(getattr(result, "score", result))
                extra = detail(example, prediction) if detail is not None else None
        except Exception as exc:
            return _unscored(index, type(exc).__name__, str(exc), label=label, exc=exc)
        if not math.isfinite(value):
            return _unscored(index, "NonFiniteScore", repr(value), label=label)
        return _Scored(value, extra)

    return score


def score_holdout_rows(
    module: Callable[..., Any],
    examples: Sequence[Any],
    metric: Callable[[Any, Any], Any],
    lm: Any,
    *,
    on_unscored: OnUnscored,
    detail: Callable[[Any, Any], Any] | None = None,
    num_threads: int = 4,
    label: str | None = None,
) -> HoldoutRows:
    """Score `module` on `examples`; returns mean, per_example and optional details in devset order.

    `detail(example, prediction)` runs in the same attempt as the metric, so a
    resubmitted straggler cannot pair one attempt's score with another's
    detail. A `detail` that raises makes its row unscored. `details` is None
    when `detail` is None, else aligned to `examples`; a row left unscored
    under `on_unscored="score_zero"` scores 0.0 and has detail None.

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
        raise ValueError("score_holdout_rows needs at least one example")
    with dspy.context(lm=lm):
        slots = ParallelExecutor(
            num_threads=num_threads, disable_progress_bar=True,
        ).execute(_score_row(module, metric, label, detail), list(enumerate(examples)))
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
    details = (
        [r.detail if isinstance(r, _Scored) else None for r in records]
        if detail is not None else None
    )
    return HoldoutRows(
        round(100 * sum(per_example) / len(per_example), 2) / 100.0, per_example, details,
    )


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

    See `score_holdout_rows` for the unscored-row policy.
    """
    rows = score_holdout_rows(
        module, examples, metric, lm,
        on_unscored=on_unscored, num_threads=num_threads, label=label,
    )
    return rows.mean, rows.per_example
