"""routing_summary: per-arm routing counts and paired deltas for the gate record."""

from __future__ import annotations

import pytest

from evolution.core.stats import paired_bootstrap
from evolution.validation.report import (
    TaskResult,
    ValidationReport,
    compute_win_loss,
    decide,
    summarize_phase,
)
from evolution.validation.routing import routing_summary
from evolution.validation.task import Task


def _pos(task_id: str) -> Task:
    return Task(task_id=task_id, user_message="m", expected_action="skill_select",
                acceptable_skills=("a",))


def _neg(task_id: str) -> Task:
    return Task(task_id=task_id, user_message="m", expected_action="skill_select",
                acceptable_skills=())


def _tr(task_id, *, passed, scored, abstained=0, calls=None) -> TaskResult:
    rate = passed / scored if scored else 0.0
    return TaskResult(
        task_id=task_id, passed=rate >= 0.5, abstained=scored == 0, tool_calls_seq=[],
        duration_seconds=0.0, pass_rate=rate, n_passed=passed, n_scored=scored,
        n_abstained=abstained,
        skill_calls_per_rep=calls if calls is not None else [[] for _ in range(scored)],
    )


def _report(baseline: list[TaskResult], evolved: list[TaskResult]) -> ValidationReport:
    b, e = summarize_phase(baseline), summarize_phase(evolved)
    wl = compute_win_loss(b, e)
    decision, reasons = decide(b, e, wl)
    return ValidationReport(
        schema_version="1", tool="S", task_suite_path="s.jsonl", task_suite_sha256="0",
        baseline=b, evolved=e, delta=wl, decision=decision, decision_reasons=reasons,
    )


def test_none_without_routing_tasks():
    task = Task(task_id="t", user_message="m", expected_tools=("Read",))
    report = _report([_tr("t", passed=1, scored=1)], [_tr("t", passed=1, scored=1)])
    assert routing_summary([task], report) is None


def test_counts_per_arm_and_class():
    tasks = [_pos("p1"), _pos("p2"), _neg("n1"), _neg("n2")]
    report = _report(
        [_tr("p1", passed=2, scored=4, abstained=1), _tr("p2", passed=5, scored=5),
         _tr("n1", passed=5, scored=5), _tr("n2", passed=4, scored=5)],
        [_tr("p1", passed=5, scored=5), _tr("p2", passed=5, scored=5),
         _tr("n1", passed=3, scored=5), _tr("n2", passed=5, scored=5)],
    )
    s = routing_summary(tasks, report)
    bp = s["arms"]["baseline"]["positive"]
    assert (bp["tasks"], bp["attempted_reps"], bp["scored_reps"], bp["abstained_reps"],
            bp["passed_reps"]) == (2, 10, 9, 1, 7)
    assert bp["abstention_rate"] == pytest.approx(0.1)
    assert bp["per_task"] == {"p1": 0.5, "p2": 1.0}
    en = s["arms"]["evolved"]["negative"]
    assert (en["tasks"], en["passed_reps"], en["abstention_rate"]) == (2, 8, 0.0)


def test_builtin_calls_exclude_catalog_and_invalid():
    tasks = [_pos("p1")]
    report = _report(
        [_tr("p1", passed=1, scored=2, calls=[["init", "cl-candidate:a"], ["<invalid>"]])],
        [_tr("p1", passed=1, scored=2)],
    )
    assert routing_summary(tasks, report)["arms"]["baseline"]["positive"]["builtin_calls"] == 1


def test_pairs_drop_one_arm_abstained_task():
    tasks = [_pos("p1"), _pos("p2"), _pos("p3")]
    report = _report(
        [_tr("p1", passed=1, scored=5), _tr("p2", passed=3, scored=5),
         _tr("p3", passed=0, scored=0, abstained=5)],
        [_tr("p1", passed=5, scored=5), _tr("p2", passed=0, scored=0, abstained=5),
         _tr("p3", passed=0, scored=0, abstained=5)],
    )
    s = routing_summary(tasks, report)
    d = s["deltas"]["positive"]
    assert (d["pairs"], d["dropped_one_arm"], d["dropped_both_arms"]) == (1, 1, 1)
    assert s["arms"]["evolved"]["positive"]["per_task"]["p2"] is None


def test_positive_delta_matches_paired_bootstrap():
    tasks = [_pos(f"p{i}") for i in range(6)]
    b_passed, e_passed = [0, 1, 5, 5, 2, 4], [5, 1, 5, 4, 5, 5]
    report = _report([_tr(f"p{i}", passed=k, scored=5) for i, k in enumerate(b_passed)],
                     [_tr(f"p{i}", passed=k, scored=5) for i, k in enumerate(e_passed)])
    expected = paired_bootstrap([k / 5 for k in b_passed], [k / 5 for k in e_passed],
                                confidence=0.90, n_resamples=2000, seed=42)
    d = routing_summary(tasks, report)["deltas"]["positive"]
    assert d["metric"] == "accuracy"
    assert (d["mean"], d["lower_bound"], d["upper_bound"]) == pytest.approx(
        (expected["mean"], expected["lower_bound"], expected["upper_bound"]))


def test_negative_delta_is_false_trigger_rate():
    tasks = [_neg("n1"), _neg("n2")]
    report = _report([_tr("n1", passed=4, scored=4), _tr("n2", passed=4, scored=4)],
                     [_tr("n1", passed=2, scored=4), _tr("n2", passed=2, scored=4)])
    d = routing_summary(tasks, report)["deltas"]["negative"]
    assert d["metric"] == "false_trigger_rate"
    assert d["mean"] == pytest.approx(0.5)


def test_class_without_tasks_has_null_delta():
    tasks = [_pos("p1")]
    report = _report([_tr("p1", passed=1, scored=1)], [_tr("p1", passed=1, scored=1)])
    s = routing_summary(tasks, report)
    assert s["arms"]["baseline"]["negative"]["tasks"] == 0
    assert s["arms"]["baseline"]["negative"]["abstention_rate"] is None
    d = s["deltas"]["negative"]
    assert d["pairs"] == 0 and d["mean"] is None and d["lower_bound"] is None


def test_single_pair_has_finite_bounds():
    tasks = [_pos("p1")]
    report = _report([_tr("p1", passed=1, scored=5)], [_tr("p1", passed=4, scored=5)])
    d = routing_summary(tasks, report)["deltas"]["positive"]
    assert d["pairs"] == 1
    assert d["lower_bound"] == pytest.approx(0.6) and d["upper_bound"] == pytest.approx(0.6)


class TestValidity:
    def test_abstention_over_bound_is_invalid(self):
        tasks = [_pos("p1"), _pos("p2")]
        report = _report(
            [_tr("p1", passed=4, scored=4, abstained=1), _tr("p2", passed=5, scored=5)],
            [_tr("p1", passed=5, scored=5), _tr("p2", passed=5, scored=5)],
        )
        v = routing_summary(tasks, report)["validity"]
        assert v["valid"] is False
        assert any("baseline" in r and "positive" in r for r in v["reasons"])

    def test_unpaired_over_bound_is_invalid(self):
        tasks = [_neg(f"n{i}") for i in range(5)]
        base = [_tr(f"n{i}", passed=5, scored=5) for i in range(5)]
        evo = [_tr(f"n{i}", passed=5, scored=5) for i in range(4)] + [
            _tr("n4", passed=0, scored=0, abstained=1)]
        v = routing_summary(tasks, _report(base, evo))["validity"]
        assert v["valid"] is False
        assert any("negative" in r and "unpaired" in r for r in v["reasons"])

    def test_clean_run_is_valid(self):
        tasks = [_pos("p1"), _neg("n1")]
        report = _report([_tr("p1", passed=5, scored=5), _tr("n1", passed=5, scored=5)],
                         [_tr("p1", passed=5, scored=5), _tr("n1", passed=5, scored=5)])
        v = routing_summary(tasks, report)["validity"]
        assert v == {"valid": True, "reasons": [], "max_abstention_rate": 0.05,
                     "max_unpaired_fraction": 0.10}


class TestValidityEdges:
    def test_exactly_at_thresholds_is_valid(self):
        tasks = [_pos(f"p{i}") for i in range(40)]
        base = [_tr(f"p{i}", passed=5, scored=5) for i in range(36)]
        base += [_tr(f"p{i}", passed=0, scored=0, abstained=5) for i in range(36, 38)]
        base += [_tr(f"p{i}", passed=5, scored=5) for i in range(38, 40)]
        evo = [_tr(f"p{i}", passed=5, scored=5) for i in range(36)]
        evo += [_tr(f"p{i}", passed=5, scored=5) for i in range(36, 38)]
        evo += [_tr(f"p{i}", passed=0, scored=0, abstained=5) for i in range(38, 40)]
        s = routing_summary(tasks + [_neg("n1")], _report(
            base + [_tr("n1", passed=5, scored=5)], evo + [_tr("n1", passed=5, scored=5)]))
        assert s["arms"]["baseline"]["positive"]["abstention_rate"] == pytest.approx(0.05)
        assert s["deltas"]["positive"]["dropped_one_arm"] == 4
        assert s["validity"]["valid"] is True, s["validity"]["reasons"]

    def test_just_over_thresholds_is_invalid(self):
        tasks = [_pos(f"p{i}") for i in range(40)]
        base = [_tr(f"p{i}", passed=5, scored=5) for i in range(35)]
        base += [_tr(f"p{i}", passed=0, scored=0, abstained=5) for i in range(35, 40)]
        evo = [_tr(f"p{i}", passed=5, scored=5) for i in range(40)]
        s = routing_summary(tasks + [_neg("n1")], _report(
            base + [_tr("n1", passed=5, scored=5)], evo + [_tr("n1", passed=5, scored=5)]))
        reasons = " ".join(s["validity"]["reasons"])
        assert s["validity"]["valid"] is False
        assert "abstention" in reasons and "unpaired" in reasons

    def test_both_arm_drops_count_toward_unpaired(self):
        tasks = [_neg(f"n{i}") for i in range(5)] + [_pos("p1")]
        res = [_tr(f"n{i}", passed=5, scored=5) for i in range(4)]
        res_b = res + [_tr("n4", passed=0, scored=0, abstained=1), _tr("p1", passed=5, scored=5)]
        res_e = res + [_tr("n4", passed=0, scored=0, abstained=1), _tr("p1", passed=5, scored=5)]
        s = routing_summary(tasks, _report(res_b, res_e))
        assert s["deltas"]["negative"]["dropped_both_arms"] == 1
        assert s["validity"]["valid"] is False

    def test_empty_class_is_invalid(self):
        s = routing_summary([_pos("p1")], _report([_tr("p1", passed=5, scored=5)],
                                                   [_tr("p1", passed=5, scored=5)]))
        assert s["validity"]["valid"] is False
        assert any("negative" in r and "no paired" in r for r in s["validity"]["reasons"])

    def test_delta_uses_pass_rate_over_scored_reps(self):
        s = routing_summary([_pos("p1"), _neg("n1")], _report(
            [_tr("p1", passed=4, scored=4, abstained=1), _tr("n1", passed=5, scored=5)],
            [_tr("p1", passed=4, scored=5), _tr("n1", passed=5, scored=5)]))
        assert s["deltas"]["positive"]["mean"] == pytest.approx(-0.2)

    def test_task_absent_from_one_arm_report_is_dropped(self):
        tasks = [_pos("p1"), _pos("p2"), _neg("n1")]
        s = routing_summary(tasks, _report(
            [_tr("p1", passed=5, scored=5), _tr("p2", passed=5, scored=5),
             _tr("n1", passed=5, scored=5)],
            [_tr("p1", passed=5, scored=5), _tr("n1", passed=5, scored=5)]))
        assert s["deltas"]["positive"]["dropped_one_arm"] == 1
        assert s["arms"]["evolved"]["positive"]["per_task"]["p2"] is None
        assert s["arms"]["evolved"]["positive"]["attempted_reps"] == 5

    def test_mixed_holdout_counts_only_skill_select(self):
        other = Task(task_id="o1", user_message="m", expected_tools=("Read",))
        tasks = [_pos("p1"), _neg("n1"), other]
        res = [_tr("p1", passed=5, scored=5), _tr("n1", passed=5, scored=5),
               _tr("o1", passed=0, scored=5)]
        s = routing_summary(tasks, _report(res, res))
        assert s["arms"]["baseline"]["negative"]["tasks"] == 1
        assert "o1" not in s["arms"]["baseline"]["negative"]["per_task"]


def test_routing_summary_from_real_validator(tmp_path):
    from evolution.validation.agent_runner import AgentRunResult
    from evolution.validation.validator import ClosedLoopValidator

    class _Installer:
        def __init__(self, target):
            self.target_path = target

        def install(self, src):
            self.target_path.write_bytes(src.read_bytes())
            import hashlib
            return hashlib.sha256(self.target_path.read_bytes()).hexdigest()

        def verify_backup(self, backup_path):
            pass

    class _Runner:
        supports_skill_routing = True

        def __init__(self):
            self.n = 0

        def run(self, ctx):
            self.n += 1
            if self.n == 2:
                return AgentRunResult(tool_calls_seq=[], final_text_tail="", duration_seconds=0,
                                      error="timed out")
            calls = [{"name": "Skill", "arguments": {"skill": "cl-candidate:a"}},
                     {"name": "Skill", "arguments": {"skill": "init"}},
                     {"name": "Skill", "arguments": {"skill": 7}}]
            return AgentRunResult(tool_calls_seq=["Skill"] * 3, final_text_tail="ok",
                                  duration_seconds=0, tool_calls_with_args=calls)

    target = tmp_path / "artifact.txt"
    target.write_text("x")
    b, e = tmp_path / "b.txt", tmp_path / "e.txt"
    b.write_text("b")
    e.write_text("e")
    task = _pos("p1")
    validator = ClosedLoopValidator(_Installer(target), _Runner(), reps=2)
    validator.installer.skills_src = None
    report = validator.validate(__import__("evolution.validation.validator", fromlist=["x"])
                                .ValidationInputs(tool_name="t", suite=_suite_of(tmp_path, task),
                                                  baseline_artifact=b, evolved_artifact=e))
    s = routing_summary([task], report)
    arm = s["arms"]["baseline"]["positive"]
    assert (arm["attempted_reps"], arm["scored_reps"], arm["abstained_reps"]) == (2, 1, 1)
    assert arm["builtin_calls"] == 1


def _suite_of(tmp_path, task):
    import json

    from evolution.validation.task import TaskSuite

    catalog = tmp_path / "cat"
    (catalog / "a").mkdir(parents=True)
    (catalog / "a" / "SKILL.md").write_text("---\nname: a\n---\nb\n")
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"task_id": task.task_id, "user_message": "m",
                             "expected_action": "skill_select", "acceptable_skills": ["a"],
                             "skills_src": "cat"}) + "\n")
    return TaskSuite.from_jsonl(p)
