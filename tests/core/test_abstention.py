"""Tests for evolution.core.abstention — abstained-rep counting."""

from __future__ import annotations

from types import SimpleNamespace

from evolution.core.abstention import abstained_reps, abstained_task_reps
from evolution.validation.report import TaskResult


def _scored(task_id: str) -> TaskResult:
    return TaskResult(task_id, True, False, [], 0.0, n_passed=1, n_scored=1, n_abstained=0)


class TestAbstainedReps:
    def test_counts_from_rep_loop(self):
        result = TaskResult(
            "t", True, False, [], 0.0, n_passed=4, n_scored=4, n_abstained=1,
        )
        assert abstained_reps(result) == 1

    def test_countless_abstained_is_one_rep(self):
        assert abstained_reps(TaskResult("t", False, True, [], 0.0)) == 1

    def test_scored_is_zero(self):
        assert abstained_reps(_scored("t")) == 0
        assert abstained_reps(TaskResult("t", True, False, [], 0.0)) == 0

    def test_result_without_rep_count_attribute_reads_the_flag(self):
        assert abstained_reps(SimpleNamespace(task_id="t", abstained=True)) == 1
        assert abstained_reps(SimpleNamespace(task_id="t", abstained=False)) == 0

    def test_task_reps_keeps_order_and_skips_zero(self):
        results = [
            TaskResult("t2", False, True, [], 0.0, n_passed=0, n_scored=0, n_abstained=2),
            _scored("t1"),
            TaskResult("t0", False, True, [], 0.0),
        ]
        counts = abstained_task_reps(results)
        assert counts == {"t2": 2, "t0": 1}
        assert list(counts) == ["t2", "t0"]
