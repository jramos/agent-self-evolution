"""Decide whether a candidate lost a closed-loop task the baseline reliably passes.

At a handful of reps the only honest notion of "reliable" is unanimity: a
task is a guard when the baseline passes every rep, and the candidate
vetoes the deploy only when it fails every rep of a guard. Anything in
between is reported, not acted on, and a task with any abstained rep in
either arm proves nothing either way.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Callable, Optional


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


def run_regression_guard(
    *,
    validator,
    suite_path: Path,
    artifact_name: str,
    baseline_text: str,
    candidate_text: str,
    reps: int,
    artifact_writer: Optional[Callable[[str, Path], None]] = None,
    artifact_suffix: str = ".md",
) -> dict[str, Any]:
    """Run the baseline and candidate artifacts over the full suite and return
    the guard block (``ran``, the unanimity-rule fields, ``suite_sha256``).

    ``artifact_writer`` stages each text in the form the validator's installer
    consumes (default: the text unchanged, e.g. a whole SKILL.md); the suffix
    matters because installers dispatch on it. The suite is read from disk, so
    every task can act as a guard.
    """
    if reps < 1:
        raise ValueError(f"regression guard reps must be >= 1, got {reps}")

    from evolution.core.closed_loop_feedback import write_text_artifact
    from evolution.validation.task import TaskSuite
    from evolution.validation.validator import ValidationInputs

    write = artifact_writer or write_text_artifact
    suite = TaskSuite.from_jsonl(suite_path)
    with tempfile.TemporaryDirectory(prefix="regression_guard_") as tmp:
        baseline_path = Path(tmp) / f"baseline{artifact_suffix}"
        candidate_path = Path(tmp) / f"candidate{artifact_suffix}"
        write(baseline_text, baseline_path)
        write(candidate_text, candidate_path)
        report = validator.validate(ValidationInputs(
            tool_name=artifact_name,
            suite=suite,
            baseline_artifact=baseline_path,
            evolved_artifact=candidate_path,
        ))

    def counts(phase) -> dict[str, tuple[int, int]]:
        missing = [t.task_id for t in phase.tasks if t.n_passed is None or t.n_scored is None]
        if missing:
            raise ValueError(
                f"regression guard needs per-task rep counts; the validator returned "
                f"none for {', '.join(missing)}"
            )
        return {t.task_id: (t.n_passed, t.n_scored) for t in phase.tasks}

    return {
        "ran": True,
        **evaluate_regression_guard(counts(report.baseline), counts(report.evolved), reps=reps),
        "suite_sha256": suite.sha256,
    }
