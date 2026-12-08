"""Routing summary for a skill-routing gate: counts per arm and paired deltas.

``routing_summary`` reads the holdout tasks and the deploy gate's
``ValidationReport`` and returns the block persisted as
``gate_decision.json["routing"]``: per arm (baseline/evolved) and class
(positive: some skill should be invoked first; negative: none should be), the
rep counts and per-task pass rates, plus a 90% paired bootstrap over tasks of
the accuracy delta (positives) and the false-trigger delta (negatives).
"""
from __future__ import annotations

from typing import Optional, Sequence

from evolution.core.stats import paired_bootstrap
from evolution.validation.agent_runner import CANDIDATE_PLUGIN_NAME
from evolution.validation.report import INVALID_SKILL, TaskResult, ValidationReport
from evolution.validation.task import Task

MAX_ABSTENTION_RATE = 0.05
MAX_UNPAIRED_FRACTION = 0.10
_CONFIDENCE = 0.90
_N_RESAMPLES = 2000
_SEED = 42
_CLASSES = ("positive", "negative")


def _class_of(task: Task) -> str:
    return "positive" if task.acceptable_skills else "negative"


def _is_builtin(name: str) -> bool:
    return name != INVALID_SKILL and not name.startswith(f"{CANDIDATE_PLUGIN_NAME}:")


def _scored(r: Optional[TaskResult]) -> int:
    return (r.n_scored or 0) if r is not None else 0


def _arm_stats(task_ids: list[str], results: dict[str, TaskResult]) -> dict:
    attempted = scored = abstained = passed = builtin = 0
    per_task: dict[str, Optional[float]] = {}
    for task_id in task_ids:
        r = results.get(task_id)
        n_scored = _scored(r)
        n_abstained = (r.n_abstained or 0) if r is not None else 0
        attempted += n_scored + n_abstained
        scored += n_scored
        abstained += n_abstained
        passed += (r.n_passed or 0) if r is not None else 0
        if r is not None:
            builtin += sum(1 for rep in r.skill_calls_per_rep for n in rep if _is_builtin(n))
        per_task[task_id] = r.pass_rate if n_scored else None
    return {
        "tasks": len(task_ids),
        "attempted_reps": attempted,
        "scored_reps": scored,
        "abstained_reps": abstained,
        "abstention_rate": abstained / attempted if attempted else None,
        "passed_reps": passed,
        "builtin_calls": builtin,
        "per_task": per_task,
    }


def _delta(task_ids: list[str], base: dict[str, TaskResult], evo: dict[str, TaskResult],
           metric: str) -> dict:
    pairs_b, pairs_e = [], []
    one_arm = both_arms = 0
    for task_id in task_ids:
        b_ok, e_ok = _scored(base.get(task_id)) > 0, _scored(evo.get(task_id)) > 0
        if b_ok and e_ok:
            b, e = base[task_id].pass_rate, evo[task_id].pass_rate
            if metric == "false_trigger_rate":
                b, e = 1.0 - b, 1.0 - e
            pairs_b.append(b)
            pairs_e.append(e)
        elif b_ok or e_ok:
            one_arm += 1
        else:
            both_arms += 1
    out = {"metric": metric, "pairs": len(pairs_b), "dropped_one_arm": one_arm,
           "dropped_both_arms": both_arms, "mean": None, "lower_bound": None,
           "upper_bound": None}
    if pairs_b:
        ci = paired_bootstrap(pairs_b, pairs_e, confidence=_CONFIDENCE,
                              n_resamples=_N_RESAMPLES, seed=_SEED)
        out.update(mean=ci["mean"], lower_bound=ci["lower_bound"],
                   upper_bound=ci["upper_bound"])
    return out


def _validity(arms: dict, deltas: dict) -> dict:
    reasons = []
    for arm in ("baseline", "evolved"):
        for cls in _CLASSES:
            rate = arms[arm][cls]["abstention_rate"]
            if rate is not None and rate > MAX_ABSTENTION_RATE:
                reasons.append(
                    f"{arm} {cls} abstention rate {rate:.3f} > {MAX_ABSTENTION_RATE}"
                )
    for cls in _CLASSES:
        if deltas[cls]["pairs"] == 0:
            reasons.append(f"{cls}: no paired tasks, so no interval")
        n_tasks = arms["baseline"][cls]["tasks"]
        unpaired = deltas[cls]["dropped_one_arm"] + deltas[cls]["dropped_both_arms"]
        if n_tasks and unpaired / n_tasks > MAX_UNPAIRED_FRACTION:
            reasons.append(
                f"{cls}: {unpaired} of {n_tasks} tasks unpaired "
                f"(> {MAX_UNPAIRED_FRACTION:.0%})"
            )
    return {"valid": not reasons, "reasons": reasons,
            "max_abstention_rate": MAX_ABSTENTION_RATE,
            "max_unpaired_fraction": MAX_UNPAIRED_FRACTION}


def routing_summary(
    holdout_tasks: Sequence[Task], report: ValidationReport
) -> Optional[dict]:
    """The ``routing`` gate-decision block, or None when the holdout has no
    skill_select task. A task enters a delta only when both arms scored at
    least one rep; the others are counted as dropped, not scored as 0."""
    routing = [t for t in holdout_tasks if t.expected_action == "skill_select"]
    if not routing:
        return None
    ids = {cls: [t.task_id for t in routing if _class_of(t) == cls] for cls in _CLASSES}
    base = {r.task_id: r for r in report.baseline.tasks}
    evo = {r.task_id: r for r in report.evolved.tasks}
    arms = {
        arm: {cls: _arm_stats(ids[cls], results) for cls in _CLASSES}
        for arm, results in (("baseline", base), ("evolved", evo))
    }
    deltas = {
        "positive": _delta(ids["positive"], base, evo, "accuracy"),
        "negative": _delta(ids["negative"], base, evo, "false_trigger_rate"),
    }
    return {
        "arms": arms,
        "deltas": deltas,
        "validity": _validity(arms, deltas),
        "bootstrap": {"confidence": _CONFIDENCE, "n_resamples": _N_RESAMPLES, "seed": _SEED},
    }
