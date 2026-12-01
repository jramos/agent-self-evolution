"""A task the baseline passes every rep must not fail every rep on the candidate."""

from evolution.core.regression_guard import evaluate_regression_guard


def _evaluate(baseline: dict, candidate: dict, reps: int = 3) -> dict:
    return evaluate_regression_guard(baseline, candidate, reps=reps)


class TestUnanimityRule:
    def test_unanimous_pass_then_unanimous_fail_vetoes(self):
        result = _evaluate({"t1": (3, 3)}, {"t1": (0, 3)})
        assert result["guards"] == ["t1"]
        assert result["vetoing"] == ["t1"]

    def test_held_guard_does_not_veto(self):
        result = _evaluate({"t1": (3, 3)}, {"t1": (3, 3)})
        assert (result["guards"], result["vetoing"]) == (["t1"], [])

    def test_partial_drop_is_reported_not_vetoed(self):
        result = _evaluate({"t1": (3, 3)}, {"t1": (1, 3)})
        assert result["vetoing"] == []
        assert result["partial_drops"] == ["t1"]

    def test_task_without_a_unanimous_baseline_is_not_a_guard(self):
        result = _evaluate({"t1": (2, 3)}, {"t1": (0, 3)})
        assert result["guards"] == [] and result["vetoing"] == []
        assert result["partial_drops"] == []

    def test_candidate_abstention_is_inconclusive(self):
        result = _evaluate({"t1": (3, 3)}, {"t1": (0, 2)})
        assert result["vetoing"] == [] and result["guards"] == []
        assert result["inconclusive"] == ["t1"]

    def test_baseline_abstention_is_inconclusive(self):
        result = _evaluate({"t1": (2, 2)}, {"t1": (0, 3)})
        assert result["guards"] == [] and result["vetoing"] == []
        assert result["inconclusive"] == ["t1"]

    def test_task_missing_from_candidate_is_inconclusive(self):
        result = _evaluate({"t1": (3, 3)}, {})
        assert result["inconclusive"] == ["t1"] and result["vetoing"] == []

    def test_single_rep(self):
        assert _evaluate({"t1": (1, 1)}, {"t1": (0, 1)}, reps=1)["vetoing"] == ["t1"]

    def test_lists_are_sorted_and_counts_echoed(self):
        result = _evaluate(
            {"b": (3, 3), "a": (3, 3), "c": (3, 3)},
            {"b": (0, 3), "a": (0, 3), "c": (3, 3)},
        )
        assert result["reps"] == 3
        assert result["guards"] == ["a", "b", "c"]
        assert result["vetoing"] == ["a", "b"]
        assert result["per_task"]["a"] == {"baseline": [3, 3], "candidate": [0, 3]}
