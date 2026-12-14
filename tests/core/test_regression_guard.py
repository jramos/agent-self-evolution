"""A task the baseline passes every rep must not fail every rep on the candidate."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from evolution.core.regression_guard import evaluate_regression_guard, run_regression_guard
from evolution.validation.report import PhaseResult, TaskResult, ValidationReport, WinLoss
from evolution.validation.task import TaskSuite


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

    def test_candidate_abstention_on_a_guard_is_undecided(self):
        result = _evaluate({"t1": (3, 3)}, {"t1": (0, 2)})
        assert result["vetoing"] == [] and result["guards"] == []
        assert result["undecided"] == ["t1"]
        assert result["inconclusive"] == []

    def test_fully_abstained_candidate_on_a_held_guard_is_undecided(self):
        result = _evaluate({"t1": (3, 3)}, {"t1": (0, 0)})
        assert result["undecided"] == ["t1"]
        assert result["vetoing"] == []

    def test_baseline_abstention_leaves_a_veto_undecided(self):
        result = _evaluate({"t1": (2, 2)}, {"t1": (0, 3)})
        assert result["guards"] == [] and result["vetoing"] == []
        assert result["undecided"] == ["t1"]

    def test_task_missing_from_candidate_is_undecided(self):
        result = _evaluate({"t1": (3, 3)}, {})
        assert result["undecided"] == ["t1"] and result["vetoing"] == []
        assert result["per_task"]["t1"]["candidate"] == []

    def test_scored_pass_cannot_veto_so_stays_inconclusive(self):
        result = _evaluate({"t1": (3, 3)}, {"t1": (2, 2)})
        assert result["inconclusive"] == ["t1"] and result["undecided"] == []

    def test_unguarded_baseline_stays_inconclusive(self):
        for candidate in ({"t1": (0, 2)}, {}):
            result = _evaluate({"t1": (2, 3)}, candidate)
            assert result["inconclusive"] == ["t1"] and result["undecided"] == []

    def test_fully_abstained_baseline_is_undecided(self):
        result = _evaluate({"t1": (0, 0)}, {"t1": (0, 3)})
        assert result["undecided"] == ["t1"] and result["inconclusive"] == []

    def test_veto_and_undecided_coexist(self):
        result = _evaluate(
            {"t1": (3, 3), "t2": (3, 3)}, {"t1": (0, 3), "t2": (0, 2)},
        )
        assert result["vetoing"] == ["t1"] and result["undecided"] == ["t2"]

    def test_key_order(self):
        assert list(_evaluate({"t1": (3, 3)}, {"t1": (3, 3)})) == [
            "reps", "guards", "vetoing", "partial_drops", "undecided",
            "inconclusive", "per_task",
        ]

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


def _suite(tmp_path: Path) -> Path:
    path = tmp_path / "suite.jsonl"
    path.write_text(json.dumps({"task_id": "t1", "user_message": "x",
                                "expected_tools": ["patch"]}) + "\n")
    return path


def _phase(counts: dict, *, with_counts: bool = True) -> PhaseResult:
    tasks = [
        TaskResult(task_id=tid, passed=p > 0, abstained=s == 0, tool_calls_seq=[],
                   duration_seconds=0.0,
                   n_passed=p if with_counts else None,
                   n_scored=s if with_counts else None)
        for tid, (p, s) in counts.items()
    ]
    passed = sum(1 for t in tasks if t.passed)
    return PhaseResult(pass_rate=passed / max(1, len(tasks)), n_passed=passed,
                       n_failed=len(tasks) - passed, n_abstained=0, tasks=tasks)


def _report(baseline: dict, candidate: dict, *, candidate_counts: bool = True) -> ValidationReport:
    return ValidationReport(
        schema_version="1", tool="t", task_suite_path="s", task_suite_sha256="sha",
        baseline=_phase(baseline), evolved=_phase(candidate, with_counts=candidate_counts),
        delta=WinLoss(0, 0, 0, 0.0), decision="pass", decision_reasons=[],
    )


class TestRunRegressionGuard:
    def test_a_unanimous_drop_vetoes_through_the_real_validator(self, tmp_path):
        """The real validator at reps=3 feeding the real rule: only the agent is
        stubbed, so a guard that silently ran one rep would show up here."""
        from evolution.validation.agent_runner import AgentRunResult
        from evolution.validation.validator import ClosedLoopValidator

        target = tmp_path / "installed" / "SKILL.md"
        target.parent.mkdir()
        target.write_text("seed")

        class _Installer:
            target_path = target

            def install(self, artifact_source):
                import hashlib
                target.write_bytes(artifact_source.read_bytes())
                return hashlib.sha256(target.read_bytes()).hexdigest()

            def verify_backup(self, backup_path):
                pass

        class _Runner:
            def run(self, ctx):
                kept = "Always run the linter." in target.read_text()
                return AgentRunResult(tool_calls_seq=["patch"] if kept else [],
                                      final_text_tail="", duration_seconds=0.0)

        block = run_regression_guard(
            validator=ClosedLoopValidator(_Installer(), _Runner(), reps=3),
            suite_path=_suite(tmp_path), artifact_name="demo-skill",
            baseline_text="---\nname: d\n---\n\nAlways run the linter.\n",
            candidate_text="---\nname: d\n---\n\nBe brief.\n", reps=3,
        )
        assert block["ran"] is True
        assert block["vetoing"] == ["t1"]
        assert block["per_task"]["t1"] == {"baseline": [3, 3], "candidate": [0, 3]}

    def test_a_result_without_rep_counts_is_a_bug(self, tmp_path):
        validator = MagicMock()
        validator.validate.return_value = _report(
            {"t1": (3, 3)}, {"t1": (3, 3)}, candidate_counts=False,
        )
        with pytest.raises(ValueError, match="rep counts"):
            run_regression_guard(
                validator=validator, suite_path=_suite(tmp_path), artifact_name="x",
                baseline_text="a", candidate_text="b", reps=3,
            )

    def test_writer_and_suffix_reach_the_validator(self, tmp_path):
        seen = {}

        class _Validator:
            def validate(self, inputs):
                seen["b"] = (inputs.baseline_artifact.suffix, inputs.baseline_artifact.read_text())
                seen["c"] = (inputs.evolved_artifact.suffix, inputs.evolved_artifact.read_text())
                seen["name"] = inputs.tool_name
                return _report({"t1": (1, 1)}, {"t1": (1, 1)})

        suite = _suite(tmp_path)
        block = run_regression_guard(
            validator=_Validator(), suite_path=suite, artifact_name="x",
            baseline_text="B", candidate_text="C", reps=1,
            artifact_writer=lambda text, path: path.write_text(f"<{text}>"),
            artifact_suffix=".json",
        )
        assert seen == {"b": (".json", "<B>"), "c": (".json", "<C>"), "name": "x"}
        assert block["suite_sha256"] == TaskSuite.from_jsonl(suite).sha256

    def test_default_staging_is_the_text_unchanged_as_md(self, tmp_path):
        seen = {}

        class _Validator:
            def validate(self, inputs):
                seen["b"] = (inputs.baseline_artifact.suffix, inputs.baseline_artifact.read_text())
                return _report({"t1": (1, 1)}, {"t1": (1, 1)})

        run_regression_guard(
            validator=_Validator(), suite_path=_suite(tmp_path), artifact_name="x",
            baseline_text="B", candidate_text="C", reps=1,
        )
        assert seen["b"] == (".md", "B")

    def test_reps_below_one_raises_before_validating(self, tmp_path):
        validator = MagicMock()
        with pytest.raises(ValueError, match="reps"):
            run_regression_guard(
                validator=validator, suite_path=_suite(tmp_path), artifact_name="x",
                baseline_text="B", candidate_text="C", reps=0,
            )
        validator.validate.assert_not_called()


class TestSuiteSource:
    def test_a_loaded_suite_reaches_the_validator_without_a_read(self, tmp_path, monkeypatch):
        suite = TaskSuite.from_jsonl(_suite(tmp_path))
        seen = {}

        class _Validator:
            def validate(self, inputs):
                seen["suite"] = inputs.suite
                return _report({"t1": (1, 1)}, {"t1": (1, 1)})

        def _no_parse(_path):
            raise AssertionError("suite re-parsed")

        monkeypatch.setattr(TaskSuite, "from_jsonl", staticmethod(_no_parse))
        block = run_regression_guard(
            validator=_Validator(), suite=suite, artifact_name="x",
            baseline_text="B", candidate_text="C", reps=1,
        )
        assert seen["suite"] is suite
        assert block["suite_sha256"] == suite.sha256

    @pytest.mark.parametrize("both", [True, False])
    def test_exactly_one_of_suite_and_suite_path_is_required(self, tmp_path, both):
        path = _suite(tmp_path)
        kwargs = {"suite": TaskSuite.from_jsonl(path), "suite_path": path} if both else {}
        with pytest.raises(ValueError, match="exactly one"):
            run_regression_guard(
                validator=MagicMock(), artifact_name="x",
                baseline_text="B", candidate_text="C", reps=1, **kwargs,
            )
