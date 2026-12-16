"""Tests for evolution.validation.report — scoring, decision rule, JSON."""

from __future__ import annotations

import itertools
import json
import logging
from fractions import Fraction
from unittest.mock import MagicMock

import litellm
import pytest

from evolution.core.config import EvolutionConfig
from evolution.core.hermes_provider import ResolvedLM
from evolution.core.lm_integrity import LMOutputTruncated, LMOutputUnverified
from evolution.prompts.prompt_judge import SaveCallJudge, judge_save_calls
from evolution.validation.agent_runner import AgentRunResult
from evolution.validation.report import (
    PhaseResult,
    TaskResult,
    ValidationReport,
    WinLoss,
    compute_win_loss,
    decide,
    score_task,
    summarize_phase,
)
from tests.core.test_lm_cost_seam import _mock_only
from tests.core.test_lm_integrity_seam import _body


def _tr(task_id: str, *, passed: bool, abstained: bool = False) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        passed=passed,
        abstained=abstained,
        tool_calls_seq=["patch"] if passed else ["write_file"],
        duration_seconds=1.0,
    )


def _reps(task_id: str, passed: int, scored: int, reps: int) -> TaskResult:
    rate = passed / scored if scored else 0.0
    return TaskResult(
        task_id=task_id,
        passed=rate >= 0.5,
        abstained=scored == 0,
        tool_calls_seq=[],
        duration_seconds=0.0,
        pass_rate=rate,
        n_passed=passed,
        n_scored=scored,
        n_abstained=reps - scored,
    )


B1_REASONS = [
    "evolved pass_rate 1.00 >= baseline 1.00",
    "per-task: 0 wins, 0 losses, 5 ties",
    "4 abstained rep(s) leave the verdict open: pass if every one had gone the evolved "
    "arm's way, regression if every one had gone against it",
    "abstained reps: baseline none; evolved t1 (1), t2 (1), t3 (1), t4 (1)",
]


def _b1_phases():
    b = summarize_phase([_reps(f"t{i}", 1, 1, 1) for i in range(5)])
    e = summarize_phase([_reps("t0", 1, 1, 1)] + [_reps(f"t{i}", 0, 0, 1) for i in range(1, 5)])
    return b, e


class TestScoreTask:
    def test_expected_in_invocations_passes(self):
        run = AgentRunResult(tool_calls_seq=["patch"], final_text_tail="", duration_seconds=1.0)
        passed, abstained = score_task(
            expected_tools=("patch",), forbidden_tools=("write_file",), run=run,
        )
        assert passed and not abstained

    def test_forbidden_in_invocations_fails(self):
        run = AgentRunResult(
            tool_calls_seq=["patch", "write_file"], final_text_tail="", duration_seconds=1.0,
        )
        passed, abstained = score_task(
            expected_tools=("patch",), forbidden_tools=("write_file",), run=run,
        )
        assert not passed and not abstained

    def test_expected_absent_fails(self):
        run = AgentRunResult(
            tool_calls_seq=["read_file"], final_text_tail="", duration_seconds=1.0,
        )
        passed, abstained = score_task(
            expected_tools=("patch",), forbidden_tools=(), run=run,
        )
        assert not passed and not abstained

    def test_error_marks_abstention(self):
        run = AgentRunResult(
            tool_calls_seq=[], final_text_tail="", duration_seconds=1.0,
            error="hermes timed out",
        )
        passed, abstained = score_task(
            expected_tools=("patch",), forbidden_tools=("write_file",), run=run,
        )
        assert not passed
        assert abstained


class TestScoreTaskLayer2:
    """Compound verdict: Layer 1 (trigger) + optional Layer 2 (content judge)."""

    def _save_run(self, content: str = "good") -> AgentRunResult:
        return AgentRunResult(
            tool_calls_seq=["memory"], final_text_tail="", duration_seconds=0.0,
            tool_calls_with_args=[
                {"name": "memory", "arguments": {"action": "add", "content": content}}
            ],
        )

    def test_no_judge_is_layer1_only(self):
        passed, abstained = score_task(
            expected_tools=("memory",), forbidden_tools=(), run=self._save_run(),
        )
        assert passed and not abstained

    def test_passes_when_both_layers_ok(self):
        passed, abstained = score_task(
            expected_tools=("memory",), forbidden_tools=(), run=self._save_run(),
            layer2_judge_fn=lambda calls: 0.9, layer2_threshold=0.7,
        )
        assert passed and not abstained

    def test_fails_when_layer2_below_threshold(self):
        passed, abstained = score_task(
            expected_tools=("memory",), forbidden_tools=(), run=self._save_run("bad"),
            layer2_judge_fn=lambda calls: 0.5, layer2_threshold=0.7,
        )
        assert not passed and not abstained

    def test_layer1_failure_short_circuits_judge(self):
        """Layer 1 fail => judge never called (no LLM cost on a failed trigger)."""
        run = AgentRunResult(
            tool_calls_seq=[], final_text_tail="", duration_seconds=0.0,
            tool_calls_with_args=[],
        )
        calls_seen = []

        def judge_fn(memory_calls):
            calls_seen.append(memory_calls)
            return 1.0

        passed, abstained = score_task(
            expected_tools=("memory",), forbidden_tools=(), run=run,
            layer2_judge_fn=judge_fn, layer2_threshold=0.7,
        )
        assert not passed
        assert calls_seen == []

    def test_judge_receives_only_memory_call_args(self):
        run = AgentRunResult(
            tool_calls_seq=["read_file", "memory"], final_text_tail="", duration_seconds=0.0,
            tool_calls_with_args=[
                {"name": "read_file", "arguments": {"path": "x"}},
                {"name": "memory", "arguments": {"action": "add", "content": "c"}},
            ],
        )
        received = []

        def judge_fn(memory_calls):
            received.append(memory_calls)
            return 1.0

        score_task(
            expected_tools=("memory",), forbidden_tools=(), run=run,
            layer2_judge_fn=judge_fn, layer2_threshold=0.7,
        )
        assert received == [[{"action": "add", "content": "c"}]]


class TestScoreTaskActionPatch:
    """Action-level verdict: expected_action='patch' + target_skill + stale_token."""

    @staticmethod
    def _run_with_skill_manage(
        skill_name: str,
        action: str,
        old_string: str = "",
        content: str = "",
    ) -> AgentRunResult:
        args: dict = {"action": action, "name": skill_name}
        if action in ("patch", "edit"):
            if action == "patch":
                args["old_string"] = old_string
                args["new_string"] = old_string.replace("stale", "fresh")
            else:
                args["content"] = content
        return AgentRunResult(
            tool_calls_seq=["skill_manage"],
            final_text_tail="",
            duration_seconds=1.0,
            tool_calls_with_args=[{"name": "skill_manage", "arguments": args}],
        )

    def test_patch_touching_stale_token_passes(self):
        run = self._run_with_skill_manage(
            "SKILLS_GUIDANCE", "patch", old_string="stale text here"
        )
        passed, abstained = score_task(
            expected_tools=(),
            forbidden_tools=(),
            run=run,
            expected_action="patch",
            target_skill="SKILLS_GUIDANCE",
            stale_token="stale",
        )
        assert passed and not abstained

    def test_patch_not_touching_stale_token_fails(self):
        run = self._run_with_skill_manage(
            "SKILLS_GUIDANCE", "patch", old_string="completely different text"
        )
        passed, abstained = score_task(
            expected_tools=(),
            forbidden_tools=(),
            run=run,
            expected_action="patch",
            target_skill="SKILLS_GUIDANCE",
            stale_token="stale",
        )
        assert not passed and not abstained

    def test_patch_wrong_skill_fails(self):
        run = self._run_with_skill_manage(
            "OTHER_SKILL", "patch", old_string="stale text here"
        )
        passed, abstained = score_task(
            expected_tools=(),
            forbidden_tools=(),
            run=run,
            expected_action="patch",
            target_skill="SKILLS_GUIDANCE",
            stale_token="stale",
        )
        assert not passed and not abstained

    def test_edit_with_stale_token_absent_from_content_passes(self):
        # edit action: content must NOT contain stale_token (it was replaced)
        run = self._run_with_skill_manage(
            "SKILLS_GUIDANCE", "edit", content="fresh text here"
        )
        passed, abstained = score_task(
            expected_tools=(),
            forbidden_tools=(),
            run=run,
            expected_action="patch",
            target_skill="SKILLS_GUIDANCE",
            stale_token="stale",
        )
        assert passed and not abstained

    def test_edit_with_stale_token_still_in_content_fails(self):
        # edit action: if stale_token still in content, the skill wasn't updated
        run = self._run_with_skill_manage(
            "SKILLS_GUIDANCE", "edit", content="still stale text here"
        )
        passed, abstained = score_task(
            expected_tools=(),
            forbidden_tools=(),
            run=run,
            expected_action="patch",
            target_skill="SKILLS_GUIDANCE",
            stale_token="stale",
        )
        assert not passed and not abstained

    def test_no_skill_manage_call_fails(self):
        run = AgentRunResult(
            tool_calls_seq=["read_file"],
            final_text_tail="",
            duration_seconds=1.0,
            tool_calls_with_args=[{"name": "read_file", "arguments": {"path": "x"}}],
        )
        passed, abstained = score_task(
            expected_tools=(),
            forbidden_tools=(),
            run=run,
            expected_action="patch",
            target_skill="SKILLS_GUIDANCE",
            stale_token="stale",
        )
        assert not passed and not abstained

    def test_runner_error_abstains(self):
        run = AgentRunResult(
            tool_calls_seq=[],
            final_text_tail="",
            duration_seconds=1.0,
            error="hermes timed out",
        )
        passed, abstained = score_task(
            expected_tools=(),
            forbidden_tools=(),
            run=run,
            expected_action="patch",
            target_skill="SKILLS_GUIDANCE",
            stale_token="stale",
        )
        assert not passed and abstained

    def test_expected_action_none_leaves_existing_membership_path_unchanged(self):
        # Regression guard: when expected_action is None, behavior is identical
        # to today's tool-membership scoring.
        run = AgentRunResult(
            tool_calls_seq=["patch"],
            final_text_tail="",
            duration_seconds=1.0,
        )
        passed, abstained = score_task(
            expected_tools=("patch",),
            forbidden_tools=("write_file",),
            run=run,
        )
        assert passed and not abstained


class TestScoreTaskTestCommandMode:
    """When ``test_command`` is set on a task, the verdict is exit-code-driven,
    not tool-call-driven. Used by skill-side suites (e.g., planted-bug:
    "did the agent's edits make the test pass").
    """

    @staticmethod
    def _ok_run() -> AgentRunResult:
        return AgentRunResult(
            tool_calls_seq=[], final_text_tail="", duration_seconds=1.0,
        )

    def test_passes_on_exit_zero(self, tmp_path):
        (tmp_path / "ok.py").write_text("import sys; sys.exit(0)\n")
        passed, abstained = score_task(
            expected_tools=(), forbidden_tools=(), run=self._ok_run(),
            test_command="python ok.py",
            fixture_dir=tmp_path,
        )
        assert passed
        assert not abstained

    def test_fails_on_nonzero_exit(self, tmp_path):
        (tmp_path / "bad.py").write_text("import sys; sys.exit(1)\n")
        passed, abstained = score_task(
            expected_tools=(), forbidden_tools=(), run=self._ok_run(),
            test_command="python bad.py",
            fixture_dir=tmp_path,
        )
        assert not passed
        assert not abstained

    def test_timeout_marks_failed_not_abstained(self, tmp_path):
        # Treat hangs as failure rather than abstention — a debugging
        # task that goes infinite is the agent's failure to debug.
        (tmp_path / "slow.py").write_text("import time; time.sleep(60)\n")
        passed, abstained = score_task(
            expected_tools=(), forbidden_tools=(), run=self._ok_run(),
            test_command="python slow.py",
            fixture_dir=tmp_path,
            test_command_timeout_seconds=0.3,
        )
        assert not passed
        assert not abstained

    def test_cwd_is_fixture_dir(self, tmp_path):
        # The test script verifies its own cwd matches the fixture dir.
        (tmp_path / "cwd_check.py").write_text(
            "import os, sys\n"
            "sys.exit(0 if os.path.realpath(os.getcwd()) == sys.argv[1] else 1)\n"
        )
        passed, _ = score_task(
            expected_tools=(), forbidden_tools=(), run=self._ok_run(),
            test_command=f"python cwd_check.py {tmp_path.resolve()}",
            fixture_dir=tmp_path,
        )
        assert passed

    def test_precedence_over_tool_call_rule(self, tmp_path):
        # When test_command is set, the tool-call rule is ignored
        # entirely — even if the agent invoked a forbidden tool.
        (tmp_path / "ok.py").write_text("")  # empty file → python ok.py exits 0
        run = AgentRunResult(
            tool_calls_seq=["forbidden_tool"], final_text_tail="", duration_seconds=1.0,
        )
        passed, _ = score_task(
            expected_tools=("expected_tool",),
            forbidden_tools=("forbidden_tool",),
            run=run,
            test_command="python ok.py",
            fixture_dir=tmp_path,
        )
        assert passed

    def test_command_not_found_fails(self, tmp_path):
        passed, abstained = score_task(
            expected_tools=(), forbidden_tools=(), run=self._ok_run(),
            test_command="this-binary-does-not-exist-12345",
            fixture_dir=tmp_path,
        )
        assert not passed
        assert not abstained

    def test_missing_fixture_dir_raises(self):
        with pytest.raises(ValueError, match="fixture_dir is required"):
            score_task(
                expected_tools=(), forbidden_tools=(), run=self._ok_run(),
                test_command="python ok.py",
            )

    def test_runner_error_still_abstains_with_test_command(self, tmp_path):
        # Runner error takes precedence over test_command — same as it
        # does over the tool-call rule. A subprocess crash that prevented
        # the agent from running isn't evidence either way.
        (tmp_path / "ok.py").write_text("")
        run = AgentRunResult(
            tool_calls_seq=[], final_text_tail="", duration_seconds=1.0,
            error="hermes crashed",
        )
        passed, abstained = score_task(
            expected_tools=(), forbidden_tools=(), run=run,
            test_command="python ok.py",
            fixture_dir=tmp_path,
        )
        assert not passed
        assert abstained

    def test_tool_only_path_unchanged_when_test_command_absent(self):
        # Regression guard for the existing patch/search_files/write_file suites.
        run = AgentRunResult(
            tool_calls_seq=["patch"], final_text_tail="", duration_seconds=1.0,
        )
        passed, abstained = score_task(
            expected_tools=("patch",), forbidden_tools=("write_file",), run=run,
        )
        assert passed
        assert not abstained


class TestScoreTaskNested:
    """A delegate's calls are never positive evidence, but a forbidden one still fails."""

    @staticmethod
    def _run(own=(), nested=(), own_args=None) -> AgentRunResult:
        calls = own_args if own_args is not None else [
            {"name": n, "arguments": {}} for n in own
        ]
        return AgentRunResult(
            tool_calls_seq=[c["name"] for c in calls],
            final_text_tail="",
            duration_seconds=1.0,
            tool_calls_with_args=calls,
            nested_tool_calls=[
                {"name": c["name"], "arguments": c["arguments"], "parent": "toolu_1"}
                for c in nested
            ],
        )

    def test_nested_forbidden_tool_fails(self):
        run = self._run(
            own=["delegate_task"], nested=[{"name": "memory", "arguments": {}}]
        )
        assert score_task(
            expected_tools=(), forbidden_tools=("memory",), run=run
        ) == (False, False)

    def test_nested_call_without_name_is_ignored(self):
        run = self._run(own=["Agent"])
        run.nested_tool_calls.append({"arguments": {}, "parent": "toolu_1"})
        assert score_task(
            expected_tools=("Agent",), forbidden_tools=("memory",), run=run
        ) == (True, False)

    def test_nested_expected_tool_does_not_pass(self):
        run = self._run(own=["Agent"], nested=[{"name": "memory", "arguments": {}}])
        assert score_task(
            expected_tools=("memory",), forbidden_tools=(), run=run
        ) == (False, False)

    def test_nested_skill_call_does_not_route(self):
        run = self._run(
            nested=[{"name": "Skill", "arguments": {"skill": "cl-candidate:a"}}]
        )
        assert score_task(
            expected_tools=(), forbidden_tools=(), run=run,
            expected_action="skill_select", acceptable_skills=("a",),
        ) == (False, False)

    @pytest.mark.parametrize(
        "args",
        [
            {"action": "patch", "name": "s", "old_string": "STALE"},
            {"action": "edit", "name": "s", "content": "fresh"},
        ],
    )
    def test_nested_patch_or_edit_does_not_count(self, args):
        call = {"name": "skill_manage", "arguments": args}
        kwargs = dict(
            expected_tools=(), forbidden_tools=(),
            expected_action="patch", target_skill="s", stale_token="STALE",
        )
        assert score_task(run=self._run(nested=[call]), **kwargs) == (False, False)
        assert score_task(run=self._run(own_args=[call]), **kwargs) == (True, False)

    def test_layer2_ignores_nested_memory(self):
        seen = []

        def judge(memory_calls):
            seen.append(memory_calls)
            return 1.0

        run = self._run(
            own_args=[{"name": "memory", "arguments": {"content": "own"}}],
            nested=[{"name": "memory", "arguments": {"content": "nested"}}],
        )
        score_task(
            expected_tools=("memory",), forbidden_tools=(), run=run,
            layer2_judge_fn=judge, layer2_threshold=0.5,
        )
        assert seen == [[{"content": "own"}]]

    def test_test_command_mode_ignores_nested(self, tmp_path):
        run = self._run(nested=[{"name": "memory", "arguments": {}}])
        assert score_task(
            expected_tools=(), forbidden_tools=("memory",), run=run,
            test_command="true", fixture_dir=tmp_path,
        ) == (True, False)


class TestSummarizePhase:
    def test_counts_and_pass_rate(self):
        results = [
            _tr("a", passed=True),
            _tr("b", passed=True),
            _tr("c", passed=False),
            _tr("d", passed=False, abstained=True),
        ]
        phase = summarize_phase(results)
        assert phase.n_passed == 2
        assert phase.n_failed == 1
        assert phase.n_abstained == 1
        # 2 scored, 2 passed → 1.0? wait: 2 passed, 1 failed, 1 abstained → 2/3
        assert phase.pass_rate == pytest.approx(2 / 3)

    def test_all_abstentions_yields_zero_pass_rate(self):
        results = [_tr("a", passed=False, abstained=True)]
        phase = summarize_phase(results)
        assert phase.pass_rate == 0.0


class TestComputeWinLoss:
    def _phase(self, *outcomes: tuple[str, bool]) -> PhaseResult:
        results = [_tr(task_id, passed=passed) for task_id, passed in outcomes]
        return summarize_phase(results)

    def test_wins_when_evolved_passes_baseline_fails(self):
        baseline = self._phase(("a", False), ("b", True))
        evolved = self._phase(("a", True), ("b", True))
        wl = compute_win_loss(baseline, evolved)
        assert wl.n_wins == 1
        assert wl.n_losses == 0
        assert wl.n_ties == 1

    def test_losses_when_baseline_passes_evolved_fails(self):
        baseline = self._phase(("a", True), ("b", True))
        evolved = self._phase(("a", False), ("b", True))
        wl = compute_win_loss(baseline, evolved)
        assert wl.n_losses == 1
        assert wl.n_wins == 0

    def test_abstentions_count_as_ties(self):
        b_results = [_tr("a", passed=True, abstained=False), _tr("b", passed=True)]
        e_results = [_tr("a", passed=False, abstained=True), _tr("b", passed=True)]
        wl = compute_win_loss(summarize_phase(b_results), summarize_phase(e_results))
        assert wl.n_wins == 0 and wl.n_losses == 0
        assert wl.n_ties == 2


class TestComputeWinLossRateBased:
    """Win/loss compares pass_rate, not the bool. At reps=1 (rates in
    {0.0, 1.0}) this reduces to the legacy bool comparison."""

    def _tr_rate(self, task_id, rate):
        return TaskResult(
            task_id=task_id, passed=(rate >= 0.5), pass_rate=rate,
            abstained=False, tool_calls_seq=[], duration_seconds=0.0,
        )

    def test_higher_rate_is_win(self):
        b = summarize_phase([self._tr_rate("t", 0.0)])
        e = summarize_phase([self._tr_rate("t", 0.8)])
        wl = compute_win_loss(b, e)
        assert wl.n_wins == 1 and wl.n_losses == 0

    def test_win_even_below_pass_threshold(self):
        # 0.4 vs 0.0 is a win even though neither side "passes" (>=0.5).
        b = summarize_phase([self._tr_rate("t", 0.0)])
        e = summarize_phase([self._tr_rate("t", 0.4)])
        wl = compute_win_loss(b, e)
        assert wl.n_wins == 1 and wl.n_losses == 0

    def test_equal_rate_is_neither(self):
        b = summarize_phase([self._tr_rate("t", 0.0)])
        e = summarize_phase([self._tr_rate("t", 0.0)])
        wl = compute_win_loss(b, e)
        assert wl.n_wins == 0 and wl.n_losses == 0 and wl.n_ties == 1

    def test_lower_rate_is_loss(self):
        b = summarize_phase([self._tr_rate("t", 0.8)])
        e = summarize_phase([self._tr_rate("t", 0.0)])
        wl = compute_win_loss(b, e)
        assert wl.n_losses == 1 and wl.n_wins == 0

    def test_reps1_rates_reduce_to_legacy_bool(self):
        # At reps=1 every rate is 0.0 or 1.0. Compare rate-based win/loss
        # against the legacy bool-based outcome for all 4 combinations.
        for b_pass in (False, True):
            for e_pass in (False, True):
                b_rate = 1.0 if b_pass else 0.0
                e_rate = 1.0 if e_pass else 0.0
                b = summarize_phase([self._tr_rate("t", b_rate)])
                e = summarize_phase([self._tr_rate("t", e_rate)])
                wl = compute_win_loss(b, e)
                legacy_win = int(e_pass and not b_pass)
                legacy_loss = int(b_pass and not e_pass)
                assert wl.n_wins == legacy_win
                assert wl.n_losses == legacy_loss


class TestNoiseAwareTolerance:
    """Per-task / aggregate tolerance neutralizes within-noise movement."""

    def _tr_rate(self, task_id, rate):
        return TaskResult(
            task_id=task_id, passed=(rate >= 0.5), pass_rate=rate,
            abstained=False, tool_calls_seq=[], duration_seconds=0.0,
        )

    def test_within_tolerance_movement_is_a_tie(self):
        b = summarize_phase([self._tr_rate("t", 0.5)])
        e = summarize_phase([self._tr_rate("t", 0.6)])  # +0.10 < tol 0.2
        wl = compute_win_loss(b, e, default_tolerance=0.2)
        assert wl.n_wins == 0 and wl.n_losses == 0 and wl.n_ties == 1

    def test_movement_exceeding_tolerance_is_a_win(self):
        b = summarize_phase([self._tr_rate("t", 0.0)])
        e = summarize_phase([self._tr_rate("t", 0.5)])  # +0.50 > tol 0.2
        wl = compute_win_loss(b, e, default_tolerance=0.2)
        assert wl.n_wins == 1 and wl.n_losses == 0

    def test_within_tolerance_drop_is_not_a_loss(self):
        b = summarize_phase([self._tr_rate("t", 0.7)])
        e = summarize_phase([self._tr_rate("t", 0.6)])  # -0.10 < tol 0.2
        wl = compute_win_loss(b, e, default_tolerance=0.2)
        assert wl.n_losses == 0 and wl.n_ties == 1

    def test_per_task_tolerance_overrides_default(self):
        # flaky task "a" has a 0.4 floor; stable task "b" uses default 0.
        b = summarize_phase([self._tr_rate("a", 0.5), self._tr_rate("b", 0.5)])
        e = summarize_phase([self._tr_rate("a", 0.8), self._tr_rate("b", 0.6)])
        wl = compute_win_loss(b, e, per_task_tolerance={"a": 0.4})
        # a: +0.3 < 0.4 → tie; b: +0.1 > default 0.0 → win
        assert wl.n_wins == 1 and wl.n_ties == 1

    def test_aggregate_tolerance_allows_small_dip(self):
        # t9's rate dips 1.0 → 0.4: crosses the 0.5 pass boundary (so the
        # aggregate count drops 10/10 → 9/10) but the 0.6 drop is within its 0.7
        # per-task floor, so it's a tie, not a loss. Aggregate tol 0.15 then
        # absorbs the 0.1 aggregate dip → pass; strict (tol 0) → regression.
        b = summarize_phase([self._tr_rate(f"t{i}", 1.0) for i in range(10)])
        e = summarize_phase(
            [self._tr_rate(f"t{i}", 1.0) for i in range(9)] + [self._tr_rate("t9", 0.4)]
        )
        wl = compute_win_loss(b, e, per_task_tolerance={"t9": 0.7})
        assert wl.n_losses == 0 and wl.n_wins == 0
        assert b.pass_rate == 1.0 and e.pass_rate == pytest.approx(0.9)
        assert decide(b, e, wl, aggregate_tolerance=0.15)[0] == "pass"
        assert decide(b, e, wl, aggregate_tolerance=0.0)[0] == "regression"

    def test_aggregate_dip_beyond_tolerance_regresses(self):
        b = summarize_phase([self._tr_rate(f"t{i}", 1.0) for i in range(10)])
        e = summarize_phase([self._tr_rate(f"t{i}", 1.0 if i < 7 else 0.0) for i in range(10)])
        wl = compute_win_loss(b, e)  # 3 strict losses
        decision, _ = decide(b, e, wl, aggregate_tolerance=0.15)  # 0.3 dip > 0.15
        assert decision == "regression"

    def test_zero_tolerance_matches_legacy(self):
        b = summarize_phase([self._tr_rate("t", 0.5)])
        e = summarize_phase([self._tr_rate("t", 0.6)])
        assert compute_win_loss(b, e, default_tolerance=0.0) == compute_win_loss(b, e)

    @pytest.mark.parametrize("b, e", [(3, 4), (4, 5), (1, 2), (2, 3), (0, 1), (4, 3), (5, 4)])
    def test_one_rep_move_equal_to_tolerance_is_tie_at_every_level(self, b, e):
        wl = compute_win_loss(
            summarize_phase([_reps("t", b, 5, 5)]),
            summarize_phase([_reps("t", e, 5, 5)]),
            per_task_tolerance={"t": Fraction(1, 5)},
        )
        assert (wl.n_wins, wl.n_losses, wl.n_ties) == (0, 0, 1)

    def test_spurious_win_cannot_offset_loss(self):
        # "a" moves one rep, exactly its floor: a tie, so "b"'s win cannot
        # offset "c"'s loss 2:1.
        b = summarize_phase([_reps("a", 3, 5, 5), _reps("b", 0, 5, 5), _reps("c", 5, 5, 5)])
        e = summarize_phase([_reps("a", 4, 5, 5), _reps("b", 5, 5, 5), _reps("c", 4, 5, 5)])
        tol = {"a": Fraction(1, 5), "b": 0, "c": 0}
        wl = compute_win_loss(b, e, per_task_tolerance=tol)
        assert (wl.n_wins, wl.n_losses) == (1, 1)
        assert decide(
            b, e, wl, aggregate_tolerance=Fraction(1, 15), per_task_tolerance=tol,
        )[0] == "regression"

    def test_uncounted_task_compares_by_rate(self):
        b = summarize_phase([TaskResult(
            task_id="t", passed=True, abstained=False, tool_calls_seq=[], duration_seconds=0.0,
        )])
        e = summarize_phase([TaskResult(
            task_id="t", passed=True, abstained=False, tool_calls_seq=[], duration_seconds=0.0,
            n_passed=1, n_scored=1, pass_rate=1.0,
        )])
        wl = compute_win_loss(b, e)
        assert (wl.n_wins, wl.n_losses, wl.n_ties) == (0, 0, 1)

    def test_counts_win_over_float_rate(self):
        def counted(rate):
            return TaskResult(
                task_id="t", passed=False, abstained=False, tool_calls_seq=[],
                duration_seconds=0.0, pass_rate=rate, n_passed=3, n_scored=10,
            )

        wl = compute_win_loss(
            summarize_phase([counted(0.3)]), summarize_phase([counted(0.1 + 0.2)]),
        )
        assert (wl.n_wins, wl.n_losses, wl.n_ties) == (0, 0, 1)


class TestDecisionRule:
    """Two-condition rule: pass-rate no-regression AND no per-task regression
    unless wins are 2x losses."""

    def _phases(self, baseline_passes: int, evolved_passes: int, *, n_tasks: int = 5):
        b = summarize_phase([_tr(f"t{i}", passed=(i < baseline_passes)) for i in range(n_tasks)])
        e = summarize_phase([_tr(f"t{i}", passed=(i < evolved_passes)) for i in range(n_tasks)])
        return b, e

    def test_pass_when_evolved_strictly_better(self):
        # baseline 3/5, evolved 4/5 (same tasks): wins=1, losses=0
        b_results = [_tr("t0", passed=True), _tr("t1", passed=True), _tr("t2", passed=True),
                     _tr("t3", passed=False), _tr("t4", passed=False)]
        e_results = [_tr("t0", passed=True), _tr("t1", passed=True), _tr("t2", passed=True),
                     _tr("t3", passed=True), _tr("t4", passed=False)]
        b = summarize_phase(b_results)
        e = summarize_phase(e_results)
        wl = compute_win_loss(b, e)
        decision, _ = decide(b, e, wl)
        assert decision == "pass"

    def test_regression_when_aggregate_drops(self):
        b = summarize_phase([_tr(f"t{i}", passed=(i < 4)) for i in range(5)])
        e = summarize_phase([_tr(f"t{i}", passed=(i < 2)) for i in range(5)])
        wl = compute_win_loss(b, e)
        decision, _ = decide(b, e, wl)
        assert decision == "regression"

    def test_regression_when_one_loss_one_win_equal_pass_rate(self):
        # Aggregate identical (3 vs 3) but distinct per-task outcomes:
        # losing task "t0" and winning task "t4" — aggregate ties, but
        # n_losses = 1, n_wins = 1, n_wins (1) < 2 * n_losses (2). REJECT.
        b_results = [_tr("t0", passed=True),  _tr("t1", passed=True),
                     _tr("t2", passed=True),  _tr("t3", passed=False),
                     _tr("t4", passed=False)]
        e_results = [_tr("t0", passed=False), _tr("t1", passed=True),
                     _tr("t2", passed=True),  _tr("t3", passed=False),
                     _tr("t4", passed=True)]
        b = summarize_phase(b_results)
        e = summarize_phase(e_results)
        wl = compute_win_loss(b, e)
        assert wl.n_wins == 1 and wl.n_losses == 1
        decision, reasons = decide(b, e, wl)
        assert decision == "regression"
        assert any("per-task regression" in r for r in reasons)

    def test_pass_when_two_wins_offset_one_loss(self):
        # n_wins = 2, n_losses = 1 → wins >= 2 * losses, OK.
        b_results = [_tr("t0", passed=True),  _tr("t1", passed=False),
                     _tr("t2", passed=False), _tr("t3", passed=True),
                     _tr("t4", passed=False)]
        e_results = [_tr("t0", passed=False), _tr("t1", passed=True),
                     _tr("t2", passed=True),  _tr("t3", passed=True),
                     _tr("t4", passed=False)]
        b = summarize_phase(b_results)
        e = summarize_phase(e_results)
        wl = compute_win_loss(b, e)
        assert wl.n_wins == 2 and wl.n_losses == 1
        decision, _ = decide(b, e, wl)
        assert decision == "pass"

    def test_tie_decides_pass(self):
        # Same results both sides → all ties → pass.
        results = [_tr(f"t{i}", passed=(i < 3)) for i in range(5)]
        b = summarize_phase(results)
        e = summarize_phase(results)
        wl = compute_win_loss(b, e)
        decision, _ = decide(b, e, wl)
        assert decision == "pass"

    @pytest.mark.parametrize("bp, ep", [(4, 3), (3, 2), (2, 1), (5, 4)])
    def test_aggregate_dip_equal_to_tolerance_passes(self, bp, ep):
        b, e = self._phases(bp, ep)
        _, reasons = decide(b, e, compute_win_loss(b, e), aggregate_tolerance=Fraction(1, 5))
        assert reasons[0].startswith("evolved pass_rate") and ">=" in reasons[0]

    def test_reason_formats_fraction_tolerance(self):
        b, e = self._phases(3, 3)
        _, reasons = decide(b, e, compute_win_loss(b, e), aggregate_tolerance=Fraction(1, 5))
        assert reasons[0].endswith("(tolerance 0.20)")


class TestValidationReportJson:
    def test_to_dict_round_trips_through_json(self, tmp_path):
        b = summarize_phase([_tr("t1", passed=True), _tr("t2", passed=False)])
        e = summarize_phase([_tr("t1", passed=True), _tr("t2", passed=True)])
        wl = compute_win_loss(b, e)
        decision, reasons = decide(b, e, wl)
        report = ValidationReport(
            schema_version="1",
            tool="patch",
            task_suite_path="suite.jsonl",
            task_suite_sha256="abc123",
            baseline=b,
            evolved=e,
            delta=wl,
            decision=decision,
            decision_reasons=reasons,
        )
        p = tmp_path / "report.json"
        report.write_json(p)
        loaded = json.loads(p.read_text())
        assert loaded["tool"] == "patch"
        assert loaded["task_suite_sha256"] == "abc123"
        assert loaded["decision"] == "pass"
        assert loaded["baseline"]["pass_rate"] == 0.5
        assert loaded["evolved"]["pass_rate"] == 1.0
        assert loaded["delta"]["n_wins"] == 1
        assert loaded["delta"]["n_losses"] == 0

    def test_incomplete_report_round_trips(self, tmp_path):
        b, e = _b1_phases()
        wl = compute_win_loss(b, e)
        decision, reasons = decide(b, e, wl)
        report = ValidationReport(
            schema_version="1",
            tool="patch",
            task_suite_path="suite.jsonl",
            task_suite_sha256="abc123",
            baseline=b,
            evolved=e,
            delta=wl,
            decision=decision,
            decision_reasons=reasons,
        )
        p = tmp_path / "report.json"
        report.write_json(p)
        loaded = json.loads(p.read_text())
        assert loaded["decision"] == "incomplete"
        assert loaded["decision_reasons"] == B1_REASONS
        assert loaded["evolved"]["tasks"][1]["n_abstained"] == 1
        assert loaded["delta"] == {
            "n_wins": 0, "n_losses": 0, "n_ties": 5, "pass_rate_change": 0.0,
        }


class TestNoEvidence:
    """A phase with no scored task carries no evidence; the gate must not pass it."""

    @staticmethod
    def _all_abstained(n: int = 3):
        return summarize_phase([_tr(f"t{i}", passed=False, abstained=True) for i in range(n)])

    @staticmethod
    def _scored(passes: int, n: int = 3):
        return summarize_phase([_tr(f"t{i}", passed=(i < passes)) for i in range(n)])

    def test_all_abstained_baseline_is_no_evidence(self):
        b, e = self._all_abstained(), self._scored(2)
        decision, reasons = decide(b, e, compute_win_loss(b, e))
        assert decision == "no_evidence"
        assert any("baseline" in r for r in reasons)

    def test_all_abstained_evolved_is_no_evidence(self):
        b, e = self._scored(2), self._all_abstained()
        decision, reasons = decide(b, e, compute_win_loss(b, e))
        assert decision == "no_evidence"
        assert any("evolved" in r for r in reasons)

    def test_both_abstained_is_no_evidence(self):
        b, e = self._all_abstained(), self._all_abstained()
        assert decide(b, e, compute_win_loss(b, e))[0] == "no_evidence"

    def test_scored_phases_unchanged(self):
        b, e = self._scored(2), self._scored(2)
        assert decide(b, e, compute_win_loss(b, e))[0] == "pass"


def _legacy_decide(
    baseline: PhaseResult,
    evolved: PhaseResult,
    wl: WinLoss,
    *,
    aggregate_tolerance: float = 0.0,
) -> tuple[str, list[str]]:
    """The two-condition rule as it decided before abstained reps were bounded."""
    empty = [
        name for name, phase in (("baseline", baseline), ("evolved", evolved))
        if phase.n_passed + phase.n_failed == 0
    ]
    if empty:
        return "no_evidence", [
            f"{name} phase has no scored task (every task abstained)" for name in empty
        ]
    reasons: list[str] = []
    aggregate_ok = Fraction(
        evolved.n_passed, max(1, evolved.n_passed + evolved.n_failed)
    ) >= Fraction(
        baseline.n_passed, max(1, baseline.n_passed + baseline.n_failed)
    ) - Fraction(aggregate_tolerance)
    tol_note = (
        f" (tolerance {aggregate_tolerance:.2f})" if aggregate_tolerance else ""
    )
    if aggregate_ok:
        reasons.append(
            f"evolved pass_rate {evolved.pass_rate:.2f} >= baseline "
            f"{baseline.pass_rate:.2f}{tol_note}"
        )
    else:
        reasons.append(
            f"evolved pass_rate {evolved.pass_rate:.2f} < baseline "
            f"{baseline.pass_rate:.2f}{tol_note}"
        )
    per_task_ok = (wl.n_losses == 0) or (wl.n_wins >= 2 * wl.n_losses)
    if per_task_ok:
        reasons.append(
            f"per-task: {wl.n_wins} wins, {wl.n_losses} losses, {wl.n_ties} ties"
        )
    else:
        reasons.append(
            f"per-task regression: {wl.n_losses} losses, {wl.n_wins} wins "
            f"(need wins >= 2 * losses)"
        )
    return ("pass" if (aggregate_ok and per_task_ok) else "regression", reasons)


class TestAbstentionBound:
    """A verdict stands only when no outcome of the abstained reps could change it."""

    @staticmethod
    def _decide(base, cand, *, tol=None, agg=0.0):
        b, e = summarize_phase(base), summarize_phase(cand)
        wl = compute_win_loss(b, e, per_task_tolerance=tol)
        return decide(b, e, wl, aggregate_tolerance=agg, per_task_tolerance=tol), wl

    @staticmethod
    def _b7():
        base = [_reps(f"t{i}", 5, 5, 5) for i in range(5)]
        cand = [_reps("t0", 4, 4, 5)] + [_reps(f"t{i}", 5, 5, 5) for i in range(1, 5)]
        return base, cand

    def test_b1_candidate_abstentions_hide_a_possible_loss(self):
        base = [_reps(f"t{i}", 1, 1, 1) for i in range(5)]
        cand = [_reps("t0", 1, 1, 1)] + [_reps(f"t{i}", 0, 0, 1) for i in range(1, 5)]
        result, wl = self._decide(base, cand)
        assert result == ("incomplete", B1_REASONS)
        assert wl == WinLoss(0, 0, 5, 0.0)

    def test_b1_legacy_countless_results(self):
        base = [_tr(f"t{i}", passed=True) for i in range(5)]
        cand = [_tr("t0", passed=True)] + [
            _tr(f"t{i}", passed=False, abstained=True) for i in range(1, 5)
        ]
        result, _ = self._decide(base, cand)
        assert result == ("incomplete", B1_REASONS)

    def test_b5_mostly_abstained_reps(self):
        base = [_reps(f"t{i}", 5, 5, 5) for i in range(5)]
        cand = [_reps(f"t{i}", 1, 1, 5) for i in range(5)]
        (decision, reasons), _ = self._decide(base, cand)
        assert decision == "incomplete"
        assert reasons[2].startswith("20 abstained rep(s)")

    def test_b6_robust_win_survives_worst_case(self):
        base = [_reps(f"t{i}", 0, 5, 5) for i in range(5)]
        cand = [_reps(f"t{i}", 4, 4, 5) for i in range(5)]
        (decision, reasons), _ = self._decide(base, cand)
        assert decision == "pass"
        assert reasons[-2:] == [
            "pass for every outcome of the 5 abstained rep(s)",
            "abstained reps: baseline none; evolved t0 (1), t1 (1), t2 (1), t3 (1), t4 (1)",
        ]

    def test_b7_one_rep_can_flip_a_tie(self):
        (decision, _), _ = self._decide(*self._b7())
        assert decision == "incomplete"

    def test_b8_per_task_tolerance_absorbs_it(self):
        tol = {f"t{i}": 0.25 for i in range(5)}
        (decision, _), _ = self._decide(*self._b7(), tol=tol)
        assert decision == "pass"

    def test_b9_baseline_abstention_is_not_a_regression(self):
        base = [_reps("t0", 0, 0, 5)] + [_reps(f"t{i}", 5, 5, 5) for i in range(1, 5)]
        cand = [_reps("t0", 0, 5, 5)] + [_reps(f"t{i}", 5, 5, 5) for i in range(1, 5)]
        b, e = summarize_phase(base), summarize_phase(cand)
        assert _legacy_decide(b, e, compute_win_loss(b, e))[0] == "regression"
        (decision, reasons), _ = self._decide(base, cand)
        assert decision == "incomplete"
        assert reasons[3] == "abstained reps: baseline t0 (5); evolved none"

    def test_b10_definite_regression_stays_regression(self):
        base = [_reps(f"t{i}", 5, 5, 5) for i in range(3)]
        cand = [_reps("t0", 0, 4, 5)] + [_reps(f"t{i}", 5, 5, 5) for i in range(1, 3)]
        (decision, reasons), _ = self._decide(base, cand)
        assert decision == "regression"
        assert reasons[2] == "regression for every outcome of the 1 abstained rep(s)"

    def test_no_evidence_checked_first(self):
        result, _ = self._decide([_reps("t0", 5, 5, 5)], [_reps("t0", 0, 0, 5)])
        assert result == (
            "no_evidence", ["evolved phase has no scored task (every task abstained)"],
        )

    def test_identity_without_abstentions(self):
        checked = 0
        for reps in (1, 3, 5):
            for n_tasks in (2, 5):
                ids = [f"t{i}" for i in range(n_tasks)]
                configs = [(None, 0.0), ({t: 0.25 for t in ids}, 0.0), (None, 0.2)]
                for counts in self._grid(reps, n_tasks):
                    base = [_reps(t, p, reps, reps) for t, p in zip(ids, counts[:n_tasks])]
                    cand = [_reps(t, p, reps, reps) for t, p in zip(ids, counts[n_tasks:])]
                    b, e = summarize_phase(base), summarize_phase(cand)
                    for tol, agg in configs:
                        wl = compute_win_loss(b, e, per_task_tolerance=tol)
                        assert decide(
                            b, e, wl, aggregate_tolerance=agg, per_task_tolerance=tol,
                        ) == _legacy_decide(b, e, wl, aggregate_tolerance=agg)
                        checked += 1
        assert checked > 1000

    @staticmethod
    def _grid(reps: int, n_tasks: int):
        """Every pass count on every task for 2 tasks; for 5 tasks every count on
        t0 in both arms, with the other tasks cycling through every count."""
        values = range(reps + 1)
        if n_tasks == 2:
            yield from itertools.product(values, repeat=4)
            return
        for b0, e0 in itertools.product(values, repeat=2):
            for shift in values:
                rest_b = [(shift + i) % (reps + 1) for i in range(1, n_tasks)]
                rest_e = [(shift + 2 * i) % (reps + 1) for i in range(1, n_tasks)]
                yield (b0, *rest_b, e0, *rest_e)

    def test_one_arm_task_without_abstention_is_unchanged(self):
        base = [_reps("t0", 5, 5, 5), _reps("t1", 5, 5, 5)]
        cand = [_reps("t0", 5, 5, 5)]
        result, _ = self._decide(base, cand)
        assert result == (
            "pass",
            ["evolved pass_rate 1.00 >= baseline 1.00", "per-task: 0 wins, 0 losses, 2 ties"],
        )

    def test_same_task_abstained_in_both_arms(self):
        base = [_reps("t0", 0, 0, 5), _reps("t1", 5, 5, 5)]
        cand = [_reps("t0", 0, 0, 5), _reps("t1", 5, 5, 5)]
        (decision, reasons), _ = self._decide(base, cand)
        assert decision == "incomplete"
        assert reasons[2].startswith("10 abstained rep(s)")
        assert reasons[3] == "abstained reps: baseline t0 (5); evolved t0 (5)"

    def test_aggregate_tolerance_holds_in_the_worst_completion(self):
        # Worst case t0 falls to 1/3: one loss offset by two wins, and the
        # evolved aggregate dips 4/6 -> 3/6, inside the 0.2 tolerance.
        base = [_reps("t0", 3, 3, 3), _reps("t1", 0, 3, 3), _reps("t2", 0, 3, 3)] + [
            _reps(f"t{i}", 3, 3, 3) for i in range(3, 6)
        ]
        cand = [_reps("t0", 1, 1, 3), _reps("t1", 1, 3, 3), _reps("t2", 1, 3, 3)] + [
            _reps(f"t{i}", 3, 3, 3) for i in range(3, 6)
        ]
        (decision, reasons), _ = self._decide(base, cand, agg=0.2)
        assert decision == "pass"
        assert reasons[-2] == "pass for every outcome of the 2 abstained rep(s)"
        (decision, _), _ = self._decide(base, cand)
        assert decision == "incomplete"

    def test_completed_rate_of_one_half_counts_as_passed(self):
        # Worst case t0 completes at exactly 2/4: still a passed task, so the
        # aggregate holds, and the 0.5 drop is inside t0's tolerance.
        tol = {"t0": 0.5, "t1": 0.0}
        base = [_reps("t0", 4, 4, 4), _reps("t1", 4, 4, 4)]
        cand = [_reps("t0", 2, 2, 4), _reps("t1", 4, 4, 4)]
        (decision, reasons), _ = self._decide(base, cand, tol=tol)
        assert decision == "pass"
        assert reasons[-2] == "pass for every outcome of the 2 abstained rep(s)"

    def test_aggregate_tolerance_does_not_absorb_a_per_task_loss(self):
        (decision, reasons), _ = self._decide(*self._b7(), agg=0.5)
        assert decision == "incomplete"
        assert reasons[0] == "evolved pass_rate 1.00 >= baseline 1.00 (tolerance 0.50)"


class TestLayer2Incomplete:
    def _run(self, tools):
        return AgentRunResult(
            final_text_tail="",
            tool_calls_seq=list(tools),
            tool_calls_with_args=[
                {"name": t, "arguments": {"action": "add", "content": "x"}} for t in tools
            ],
            duration_seconds=1.0,
        )

    @pytest.mark.parametrize(
        ("exc_type", "state", "reason"),
        [
            (LMOutputTruncated, "truncated", "length"),
            (LMOutputUnverified, "unknown", "content_filter"),
        ],
    )
    def test_incomplete_judge_abstains(self, exc_type, state, reason, caplog):
        def judge(_calls):
            raise exc_type(
                role="judge", model="m", state=state, reason=reason,
                max_output_tokens=1000,
            )

        with caplog.at_level(logging.INFO, logger="evolution.validation.report"):
            result = score_task(
                expected_tools=("memory",), forbidden_tools=(),
                run=self._run(["memory"]), layer2_judge_fn=judge,
            )
        assert result == (False, True)
        (message,) = [r.getMessage() for r in caplog.records]
        assert "judge" in message and state in message and reason in message
        assert "abstain" in message

    @pytest.mark.parametrize(
        ("score", "expected"),
        [(0.69, (False, False)), (0.7, (True, False)), (0.9, (True, False))],
    )
    def test_judge_score_against_threshold(self, score, expected):
        result = score_task(
            expected_tools=("memory",), forbidden_tools=(),
            run=self._run(["memory"]), layer2_judge_fn=lambda _calls: score,
            layer2_threshold=0.7,
        )
        assert result == expected

    def test_unparseable_truncated_judge_reply_abstains(self, monkeypatch):
        """A real judge whose reply was cut before its score field: the parse
        error surfaces as the truncation, so the rep abstains."""
        monkeypatch.setattr(litellm, "completion", _mock_only)
        config = EvolutionConfig()
        config.get_lm = lambda role: ResolvedLM(
            model="openai/gpt-4.1",
            source="test",
            lm_kwargs={
                "api_key": "sk-fake",
                "cache": False,
                "mock_response": _body(
                    "gpt-4.1-2025-04-14", "length", "[[ ## reasoning ## ]]\ncut"
                ),
            },
        )
        judge = SaveCallJudge(config)

        def judge_fn(calls):
            return judge_save_calls(
                judge=judge, calls=calls, expected_content="e", task_text="t",
            )

        result = score_task(
            expected_tools=("memory",), forbidden_tools=(),
            run=self._run(["memory"]), layer2_judge_fn=judge_fn,
        )
        assert result == (False, True)

    def test_layer1_failure_skips_judge(self):
        judge = MagicMock()
        result = score_task(
            expected_tools=("memory",), forbidden_tools=(),
            run=self._run(["write_file"]), layer2_judge_fn=judge,
        )
        assert result == (False, False)
        judge.assert_not_called()

    def test_other_judge_errors_still_raise(self):
        def judge(_calls):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            score_task(
                expected_tools=("memory",), forbidden_tools=(),
                run=self._run(["memory"]), layer2_judge_fn=judge,
            )
