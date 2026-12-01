"""Decide whether a candidate lost a closed-loop task the baseline reliably passes.

At a handful of reps the only honest notion of "reliable" is unanimity: a
task is a guard when the baseline passes every rep, and the candidate
vetoes the deploy only when it fails every rep of a guard. Anything in
between is reported, not acted on, and a task with any abstained rep in
either arm proves nothing either way.
"""

from __future__ import annotations

from typing import Any


def evaluate_regression_guard(
    baseline: dict[str, tuple[int, int]],
    candidate: dict[str, tuple[int, int]],
    *,
    reps: int,
) -> dict[str, Any]:
    """Classify each baseline task from ``(passed, scored)`` rep counts.

    Returns ``guards``, ``vetoing``, ``partial_drops`` and ``inconclusive``
    as sorted task-id lists, plus ``per_task`` counts and ``reps``.
    """
    guards: list[str] = []
    vetoing: list[str] = []
    partial_drops: list[str] = []
    inconclusive: list[str] = []
    per_task: dict[str, dict[str, list[int]]] = {}

    for task_id in sorted(baseline):
        base_passed, base_scored = baseline[task_id]
        cand = candidate.get(task_id)
        per_task[task_id] = {
            "baseline": [base_passed, base_scored],
            "candidate": list(cand) if cand is not None else [],
        }
        if cand is None or base_scored < reps or cand[1] < reps:
            inconclusive.append(task_id)
            continue
        if base_passed < reps:
            continue
        guards.append(task_id)
        cand_passed = cand[0]
        if cand_passed == 0:
            vetoing.append(task_id)
        elif cand_passed < reps:
            partial_drops.append(task_id)

    return {
        "reps": reps,
        "guards": guards,
        "vetoing": vetoing,
        "partial_drops": partial_drops,
        "inconclusive": inconclusive,
        "per_task": per_task,
    }
