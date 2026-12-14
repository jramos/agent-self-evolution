"""Decide whether a candidate lost a closed-loop task the baseline reliably passes.

At a handful of reps the only honest notion of "reliable" is unanimity: a
task is a guard when the baseline passes every rep, and the candidate
vetoes the deploy only when it fails every rep of a guard. Anything in
between is reported, not acted on. A task with an abstained rep is
undecided when filling the missing reps could still make it a veto, and
inconclusive otherwise.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from evolution.validation.task import TaskSuite


def evaluate_regression_guard(
    baseline: dict[str, tuple[int, int]],
    candidate: dict[str, tuple[int, int]],
    *,
    reps: int,
) -> dict[str, Any]:
    """Classify each baseline task from ``(passed, scored)`` rep counts.

    Returns ``guards``, ``vetoing``, ``partial_drops``, ``undecided`` and
    ``inconclusive`` as sorted task-id lists, plus ``per_task`` counts and
    ``reps``. ``undecided`` and ``inconclusive`` are disjoint.
    """
    guards: list[str] = []
    vetoing: list[str] = []
    partial_drops: list[str] = []
    undecided: list[str] = []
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
            cand_passed = cand[0] if cand is not None else 0
            if base_passed == base_scored and cand_passed == 0:
                undecided.append(task_id)
            else:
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
        "undecided": undecided,
        "inconclusive": inconclusive,
        "per_task": per_task,
    }


def run_regression_guard(
    *,
    validator,
    artifact_name: str,
    baseline_text: str,
    candidate_text: str,
    reps: int,
    suite: Optional[TaskSuite] = None,
    suite_path: Optional[Path] = None,
    artifact_writer: Optional[Callable[[str, Path], None]] = None,
    artifact_suffix: str = ".md",
) -> dict[str, Any]:
    """Run the baseline and candidate artifacts over the full suite and return
    the guard block (``ran``, the unanimity-rule fields, ``suite_sha256``).

    Pass exactly one of ``suite`` (an already-loaded full suite) or
    ``suite_path``. Either way it must be the whole suite, not a split, so
    every task can act as a guard. ``artifact_writer`` stages each text in the
    form the validator's installer consumes (default: the text unchanged, e.g.
    a whole SKILL.md); the suffix matters because installers dispatch on it.
    """
    if reps < 1:
        raise ValueError(f"regression guard reps must be >= 1, got {reps}")
    if (suite is None) == (suite_path is None):
        raise ValueError("regression guard needs exactly one of suite or suite_path")

    from evolution.core.closed_loop_feedback import write_text_artifact
    from evolution.validation.task import TaskSuite
    from evolution.validation.validator import ValidationInputs

    write = artifact_writer or write_text_artifact
    if suite is None:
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
