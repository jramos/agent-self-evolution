"""Count the abstained reps behind a closed-loop task result.

A result from the validator's rep loop carries ``n_abstained``, the reps that
errored instead of producing a verdict. A result whose rep counts are unset
(None or 0), such as a single run, has only the ``abstained`` flag, and an
abstained one stands for exactly one missing rep. Results are duck-typed
because ``TaskResult`` lives in ``evolution.validation``, which core must not
import.
"""

from __future__ import annotations

from typing import Any, Iterable


def abstained_reps(result: Any) -> int:
    """``n_abstained`` when set, else 1 if ``abstained``, else 0."""
    n_abstained = getattr(result, "n_abstained", None)
    if n_abstained:
        return n_abstained
    return 1 if result.abstained else 0


def abstained_task_reps(results: Iterable[Any]) -> dict[str, int]:
    """Task id to abstained-rep count, for tasks with at least one, in input order."""
    counts: dict[str, int] = {}
    for result in results:
        n = abstained_reps(result)
        if n:
            counts[result.task_id] = n
    return counts
