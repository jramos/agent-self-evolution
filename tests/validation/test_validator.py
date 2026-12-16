"""End-to-end ClosedLoopValidator tests with a stub installer + runner."""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest

from evolution.validation.agent_runner import AgentRunResult, TaskRunContext
from evolution.validation.report import TaskResult, WinLoss, decide
from evolution.validation.task import TaskSuite
from evolution.validation.validator import (
    ClosedLoopValidator,
    ValidationInputs,
    abstain_model_mismatches,
)


class _StubInstaller:
    def __init__(self, target_path: Path):
        self.target_path = target_path

    def install(self, artifact_source: Path) -> str:
        self.target_path.write_bytes(artifact_source.read_bytes())
        import hashlib
        return hashlib.sha256(self.target_path.read_bytes()).hexdigest()

    def verify_backup(self, backup_path: Path) -> None:
        # Stub: any non-empty backup is fine for tests.
        if not backup_path.read_bytes():
            raise ValueError(f"empty backup at {backup_path}")


class _ScriptedRunner:
    """Runner that returns different tool_calls_seq depending on which
    artifact is currently installed. The artifact bytes are the
    'signature' the runner reads from disk to decide what to emit.
    """

    def __init__(self, target_path: Path, script: dict[bytes, list[str]]):
        self.target_path = target_path
        self.script = script

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        sig = self.target_path.read_bytes()
        seq = self.script.get(sig, [])
        return AgentRunResult(
            tool_calls_seq=seq,
            final_text_tail="ok",
            duration_seconds=0.1,
            model_name="test-model",
        )


def _write_suite(tmp_path: Path, tasks: list[dict]) -> TaskSuite:
    p = tmp_path / "suite.jsonl"
    p.write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
    return TaskSuite.from_jsonl(p)


class TestClosedLoopValidatorLayer2:
    def test_layer2_judge_threaded_into_scoring(self, tmp_path):
        """A configured Layer 2 judge runs per scored task and can fail a
        task whose Layer 1 trigger passed."""
        target = tmp_path / "prompt_builder.py"
        target.write_text("MEMORY_GUIDANCE = 'orig'\n")
        baseline = tmp_path / "baseline.txt"
        baseline.write_text("baseline body")
        evolved = tmp_path / "evolved.txt"
        evolved.write_text("evolved body")

        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "save", "expected_tools": ["memory"]},
        ])

        class _MemoryRunner:
            def __init__(self, target_path):
                self.target_path = target_path

            def run(self, ctx):
                return AgentRunResult(
                    tool_calls_seq=["memory"], final_text_tail="ok",
                    duration_seconds=0.1, model_name="test-model",
                    tool_calls_with_args=[
                        {"name": "memory", "arguments": {"action": "add", "content": "x"}}
                    ],
                )

        judged = []
        tasks_seen = []

        def judge_factory(task):
            tasks_seen.append(task.task_id)

            def judge_fn(memory_calls):
                judged.append(memory_calls)
                return 0.2  # below threshold → Layer 2 fails the task

            return judge_fn

        validator = ClosedLoopValidator(
            _StubInstaller(target), _MemoryRunner(target),
            layer2_judge_factory=judge_factory, layer2_threshold=0.7,
        )
        report = validator.validate(ValidationInputs(
            tool_name="MEMORY_GUIDANCE", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        # Judge invoked once per phase (baseline + evolved) on the one task.
        assert len(judged) == 2
        # Factory received the task each phase.
        assert tasks_seen == ["t1", "t1"]
        # Both phases fail Layer 2 → 0 pass rate, no regression decision.
        assert report.baseline.pass_rate == 0.0
        assert report.evolved.pass_rate == 0.0


class TestClosedLoopValidatorReps:
    """Multi-rep rate-based gating. reps=1 (the default, shared with the
    tool/skill paths) must be byte-for-byte identical to legacy behavior.
    """

    def _suite(self, tmp_path):
        return _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do",
             "expected_tools": ["patch"], "forbidden_tools": []},
        ])

    def test_reps1_default_matches_legacy_decision(self, tmp_path):
        """reps=1 (default) over a scripted runner produces the same
        per-task passed values, win/loss counts, and decision as legacy.

        Hand-computed legacy expectation: baseline doesn't pick patch
        (fail), evolved picks patch (pass) → 1 win, 0 losses, decision
        pass. With reps=1 pass_rate ∈ {0.0, 1.0} so passed == (rate>=0.5).
        """
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")

        installer = _StubInstaller(target)
        runner = _ScriptedRunner(target, {
            b"# baseline\n": ["read_file"],
            b"# evolved\n": ["patch"],
        })
        # Default reps (no kwarg) == reps=1 explicitly: both must agree.
        for validator in (
            ClosedLoopValidator(installer, runner),
            ClosedLoopValidator(installer, runner, reps=1),
        ):
            report = validator.validate(ValidationInputs(
                tool_name="patch", suite=self._suite(tmp_path),
                baseline_artifact=baseline, evolved_artifact=evolved,
            ))
            b = report.baseline.tasks[0]
            e = report.evolved.tasks[0]
            assert b.passed is False and b.pass_rate == 0.0
            assert e.passed is True and e.pass_rate == 1.0
            assert report.delta.n_wins == 1
            assert report.delta.n_losses == 0
            assert report.decision == "pass"

    def test_reps4_pass_rate_one_of_four(self, tmp_path):
        """reps=4, a task passing 1 of 4 reps → pass_rate 0.25, passed False
        (0.25 >= 0.5 is False)."""
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")

        class _OneOfFourRunner:
            target_path = target
            calls = 0

            def run(self_, ctx):
                self_.calls += 1
                # 1st rep picks patch (pass), reps 2-4 don't (fail).
                seq = ["patch"] if self_.calls == 1 else ["read_file"]
                return AgentRunResult(
                    tool_calls_seq=seq, final_text_tail="",
                    duration_seconds=0.1,
                )

        installer = _StubInstaller(target)
        validator = ClosedLoopValidator(installer, _OneOfFourRunner(), reps=4)
        report = validator.validate(ValidationInputs(
            tool_name="patch", suite=self._suite(tmp_path),
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        # First phase run is baseline: 1 pass of 4 reps.
        assert report.baseline.tasks[0].pass_rate == 0.25
        assert report.baseline.tasks[0].passed is False

    def test_reps4_all_abstain_yields_zero_rate(self, tmp_path):
        """All reps abstaining → pass_rate 0.0 and the task is marked
        abstained (denominator excludes abstentions; all-abstain → 0.0)."""
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")

        class _AlwaysErrorRunner:
            target_path = target

            def run(self_, ctx):
                return AgentRunResult(
                    tool_calls_seq=[], final_text_tail="",
                    duration_seconds=0.1, error="timed out",
                )

        installer = _StubInstaller(target)
        validator = ClosedLoopValidator(installer, _AlwaysErrorRunner(), reps=4)
        report = validator.validate(ValidationInputs(
            tool_name="patch", suite=self._suite(tmp_path),
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        assert report.baseline.tasks[0].pass_rate == 0.0
        assert report.baseline.tasks[0].abstained is True
        assert report.baseline.tasks[0].n_scored == 0
        assert report.baseline.tasks[0].n_passed == 0

    def test_reps3_keeps_passed_and_scored_counts(self, tmp_path):
        """Pass, abstain, fail over three reps: the counts survive, not just
        the rate, so a caller can tell 1/2 scored from 1/3."""
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")

        class _PassAbstainFailRunner:
            target_path = target
            calls = 0

            def run(self_, ctx):
                self_.calls += 1
                step = (self_.calls - 1) % 3
                if step == 1:
                    return AgentRunResult(
                        tool_calls_seq=[], final_text_tail="",
                        duration_seconds=0.1, error="timed out",
                    )
                seq = ["patch"] if step == 0 else ["read_file"]
                return AgentRunResult(
                    tool_calls_seq=seq, final_text_tail="", duration_seconds=0.1,
                )

        installer = _StubInstaller(target)
        validator = ClosedLoopValidator(installer, _PassAbstainFailRunner(), reps=3)
        report = validator.validate(ValidationInputs(
            tool_name="patch", suite=self._suite(tmp_path),
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        task = report.baseline.tasks[0]
        assert (task.n_passed, task.n_scored) == (1, 2)
        assert task.pass_rate == 0.5
        assert task.abstained is False


class TestTaskResultCounts:
    def test_counts_default_to_none(self):
        from evolution.validation.report import TaskResult

        result = TaskResult(task_id="t", passed=True, abstained=False,
                            tool_calls_seq=[], duration_seconds=0.0)
        assert (result.n_passed, result.n_scored) == (None, None)

    def test_positional_construction_still_binds_pass_rate(self):
        from evolution.validation.report import TaskResult

        result = TaskResult("t", True, False, [], 0.0, "m", None, 0.75)
        assert result.pass_rate == 0.75
        assert result.n_passed is None

    def test_counts_serialise(self):
        from dataclasses import asdict

        from evolution.validation.report import TaskResult

        result = TaskResult(task_id="t", passed=True, abstained=False, tool_calls_seq=[],
                            duration_seconds=0.0, n_passed=2, n_scored=3)
        assert asdict(result)["n_passed"] == 2 and asdict(result)["n_scored"] == 3


class TestClosedLoopValidatorHappyPath:
    def test_pass_when_evolved_strictly_improves(self, tmp_path):
        target = tmp_path / "tool.py"
        target.write_text("# original\n")

        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")

        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do",
             "expected_tools": ["patch"], "forbidden_tools": []},
            {"task_id": "t2", "user_message": "do",
             "expected_tools": ["patch"], "forbidden_tools": []},
        ])
        installer = _StubInstaller(target)
        runner = _ScriptedRunner(target, {
            b"# baseline\n": ["read_file"],   # baseline doesn't pick patch
            b"# evolved\n":  ["patch"],       # evolved does
        })
        validator = ClosedLoopValidator(installer, runner)

        report = validator.validate(ValidationInputs(
            tool_name="patch", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))

        assert report.baseline.pass_rate == 0.0
        assert report.evolved.pass_rate == 1.0
        assert report.delta.n_wins == 2
        assert report.delta.n_losses == 0
        assert report.decision == "pass"
        assert report.task_suite_sha256 == suite.sha256

    def test_regression_when_evolved_loses_task(self, tmp_path):
        """Baseline passes task #4 (create file → write_file); evolved
        over-claims and tries patch → fails task #4. Models the v1 demo."""
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")

        suite = _write_suite(tmp_path, [
            {"task_id": "patch_correct", "user_message": "small edit",
             "expected_tools": ["patch"], "forbidden_tools": ["write_file"]},
            {"task_id": "write_correct", "user_message": "create new file",
             "expected_tools": ["write_file"], "forbidden_tools": ["patch"]},
        ])
        installer = _StubInstaller(target)
        # A per-task runner: baseline picks correctly per task, evolved
        # overclaims (uses patch for both), so the evolved arm loses a task.
        class _PerTaskRunner:
            target_path = target
            calls = 0
            def run(self_, ctx):
                self_.calls += 1
                sig = target.read_bytes()
                # task 1: small edit → baseline picks patch, evolved picks patch
                # task 2: create new file → baseline picks write_file, evolved picks patch (wrong)
                if sig == b"# baseline\n":
                    seq = ["patch"] if self_.calls % 2 == 1 else ["write_file"]
                else:
                    seq = ["patch"]  # evolved always picks patch
                return AgentRunResult(
                    tool_calls_seq=seq, final_text_tail="", duration_seconds=0.1,
                )

        validator = ClosedLoopValidator(installer, _PerTaskRunner())
        report = validator.validate(ValidationInputs(
            tool_name="patch", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))

        assert report.baseline.n_passed == 2
        assert report.evolved.n_passed == 1   # passes task 1, fails task 2
        assert report.delta.n_losses == 1
        assert report.delta.n_wins == 0
        assert report.decision == "regression"

    def test_abstention_doesnt_count_as_loss(self, tmp_path):
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")

        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do",
             "expected_tools": ["patch"], "forbidden_tools": []},
        ])
        installer = _StubInstaller(target)

        class _AbstainingRunner:
            target_path = target
            def run(self_, ctx):
                # First call (baseline phase): pass. Second call (evolved phase): error/abstain.
                sig = target.read_bytes()
                if sig == b"# baseline\n":
                    return AgentRunResult(
                        tool_calls_seq=["patch"], final_text_tail="",
                        duration_seconds=0.1,
                    )
                return AgentRunResult(
                    tool_calls_seq=[], final_text_tail="",
                    duration_seconds=0.1, error="hermes timed out",
                )

        validator = ClosedLoopValidator(installer, _AbstainingRunner())
        report = validator.validate(ValidationInputs(
            tool_name="patch", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))

        # Abstention is a tie, not a loss.
        assert report.delta.n_losses == 0
        assert report.delta.n_ties == 1
        assert report.evolved.n_abstained == 1


class _RecordingRunner:
    """Records every TaskRunContext it receives; returns a fixed result."""

    def __init__(self, target_path: Path, result: AgentRunResult):
        self.target_path = target_path
        self._result = result
        self.contexts: list[TaskRunContext] = []

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        self.contexts.append(ctx)
        return self._result


def _ok_result() -> AgentRunResult:
    return AgentRunResult(
        tool_calls_seq=["memory"], final_text_tail="ok", duration_seconds=0.1,
    )


class TestClosedLoopValidatorSkillsSrc:
    def _artifacts(self, tmp_path):
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")
        return target, baseline, evolved

    def test_skills_src_resolved_relative_to_suite_dir(self, tmp_path):
        """A task with skills_src='myfix' → the runner's ctx.skills_src is
        <suite_dir>/myfix (resolved against the suite file's directory)."""
        target, baseline, evolved = self._artifacts(tmp_path)
        suite_dir = tmp_path / "suite_home"
        suite_dir.mkdir()
        suite_path = suite_dir / "suite.jsonl"
        suite_path.write_text(json.dumps(
            {"task_id": "t1", "user_message": "do",
             "expected_tools": ["memory"], "skills_src": "myfix"}
        ) + "\n")
        suite = TaskSuite.from_jsonl(suite_path)

        runner = _RecordingRunner(target, _ok_result())
        validator = ClosedLoopValidator(_StubInstaller(target), runner)
        validator.validate(ValidationInputs(
            tool_name="memory", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        assert runner.contexts, "runner was never called"
        for ctx in runner.contexts:
            assert ctx.skills_src == suite_dir / "myfix"

    def test_skills_src_none_leaves_ctx_unchanged(self, tmp_path):
        """A task without skills_src → ctx.skills_src is None."""
        target, baseline, evolved = self._artifacts(tmp_path)
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do", "expected_tools": ["memory"]},
        ])
        runner = _RecordingRunner(target, _ok_result())
        validator = ClosedLoopValidator(_StubInstaller(target), runner)
        validator.validate(ValidationInputs(
            tool_name="memory", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        assert runner.contexts
        for ctx in runner.contexts:
            assert ctx.skills_src is None

    def test_skills_src_falls_back_to_installer_staged_dir(self, tmp_path):
        """A task without skills_src falls back to the installer's staged skill
        directory — how a SkillFileInstaller's candidate SKILL.md reaches the
        agent's sandbox. (A _StubInstaller has no skills_src, so the prior test
        stays None; here we mimic an installer that exposes one.)
        """
        target, baseline, evolved = self._artifacts(tmp_path)
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do", "expected_tools": ["memory"]},
        ])
        staged = tmp_path / "workdir" / "skills"
        staged.mkdir(parents=True)
        installer = _StubInstaller(target)
        installer.skills_src = staged  # mimic SkillFileInstaller exposing its workdir
        runner = _RecordingRunner(target, _ok_result())
        validator = ClosedLoopValidator(installer, runner)
        validator.validate(ValidationInputs(
            tool_name="memory", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        assert runner.contexts
        for ctx in runner.contexts:
            assert ctx.skills_src == staged


class TestClosedLoopValidatorActionVerdict:
    def _artifacts(self, tmp_path):
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")
        return target, baseline, evolved

    def test_action_params_forwarded_to_score_task(self, tmp_path, monkeypatch):
        """expected_action/target_skill/stale_token are forwarded into every
        score_task call."""
        target, baseline, evolved = self._artifacts(tmp_path)
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "patch it",
             "expected_action": "patch", "target_skill": "s",
             "stale_token": "tok"},
        ])

        captured: list[dict] = []
        import evolution.validation.validator as validator_mod
        real_score_task = validator_mod.score_task

        def spy(**kwargs):
            captured.append(kwargs)
            return real_score_task(**kwargs)

        monkeypatch.setattr(validator_mod, "score_task", spy)

        runner = _RecordingRunner(target, _ok_result())
        validator = ClosedLoopValidator(_StubInstaller(target), runner)
        validator.validate(ValidationInputs(
            tool_name="s", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        assert captured, "score_task was never called"
        for kw in captured:
            assert kw["expected_action"] == "patch"
            assert kw["target_skill"] == "s"
            assert kw["stale_token"] == "tok"

    def test_no_new_fields_forwards_none(self, tmp_path, monkeypatch):
        """A task without the action fields forwards None for all three."""
        target, baseline, evolved = self._artifacts(tmp_path)
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do", "expected_tools": ["memory"]},
        ])

        captured: list[dict] = []
        import evolution.validation.validator as validator_mod
        real_score_task = validator_mod.score_task

        def spy(**kwargs):
            captured.append(kwargs)
            return real_score_task(**kwargs)

        monkeypatch.setattr(validator_mod, "score_task", spy)

        runner = _RecordingRunner(target, _ok_result())
        validator = ClosedLoopValidator(_StubInstaller(target), runner)
        validator.validate(ValidationInputs(
            tool_name="memory", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))
        assert captured
        for kw in captured:
            assert kw["expected_action"] is None
            assert kw["target_skill"] is None
            assert kw["stale_token"] is None


class TestNoiseAwareTolerances:
    """_resolve_noise_tolerances: opt-in load of the A/A floor + safety rails."""

    class _Runner:
        model = "haiku"

        def run(self, ctx):  # pragma: no cover - not exercised here
            raise AssertionError("runner.run should not be called")

    def _suite(self, tmp_path, ids=("a",)):
        return _write_suite(tmp_path, [
            {"task_id": tid, "user_message": tid, "expected_tools": ["Read"]} for tid in ids
        ])

    def _write_sidecar(self, tmp_path, payload):
        (tmp_path / "suite.jsonl.noise.json").write_text(json.dumps(payload))

    def _validator(self, tmp_path, **kw):
        return ClosedLoopValidator(_StubInstaller(tmp_path / "t.txt"), self._Runner(), **kw)

    def test_disabled_is_noop(self, tmp_path):
        suite = self._suite(tmp_path)
        self._write_sidecar(tmp_path, {
            "per_task_flip": {"a": 0.4}, "mean_per_task_flip": 0.4,
            "suite_sha256": suite.sha256, "reps": 1, "runs": 8,
        })
        v = self._validator(tmp_path, noise_aware=False)
        assert v._resolve_noise_tolerances(suite) == ({}, 0.0, [])

    def test_loads_sidecar_when_enabled(self, tmp_path):
        suite = self._suite(tmp_path, ids=("a", "b"))
        self._write_sidecar(tmp_path, {
            "per_task_flip": {"a": 0.375}, "mean_per_task_flip": 0.1875,
            "is_degenerate": False, "agent_model": "haiku",
            "suite_sha256": suite.sha256, "reps": 1, "runs": 8,
        })
        v = self._validator(tmp_path, noise_aware=True)
        per_task, aggregate, _ = v._resolve_noise_tolerances(suite)
        assert per_task == {"a": 0.375}
        assert aggregate == 0.1875

    def test_missing_sidecar_is_noop(self, tmp_path):
        v = self._validator(tmp_path, noise_aware=True)
        assert v._resolve_noise_tolerances(self._suite(tmp_path)) == ({}, 0.0, [
            "noise-aware: no usable A/A floor (no suite.jsonl.noise.json sidecar); "
            "zero tolerance"
        ])

    def test_suite_without_path_records_reason(self, tmp_path):
        suite = self._suite(tmp_path)
        pathless = TaskSuite(path=None, sha256=suite.sha256, tasks=suite.tasks)
        assert self._validator(tmp_path, noise_aware=True)._resolve_noise_tolerances(
            pathless,
        ) == ({}, 0.0, [
            "noise-aware: no usable A/A floor (suite has no file path); zero tolerance"
        ])
        assert self._validator(tmp_path, noise_aware=False)._resolve_noise_tolerances(
            pathless,
        ) == ({}, 0.0, [])

    def test_degenerate_sidecar_ignored(self, tmp_path):
        suite = self._suite(tmp_path)
        self._write_sidecar(tmp_path, {
            "per_task_flip": {"a": 0.5}, "mean_per_task_flip": 0.5, "is_degenerate": True,
            "suite_sha256": suite.sha256, "reps": 1, "runs": 8,
        })
        v = self._validator(tmp_path, noise_aware=True)
        assert v._resolve_noise_tolerances(suite) == ({}, 0.0, [
            "noise-aware: no usable A/A floor (degenerate: the A/A probe mostly abstained); "
            "zero tolerance"
        ])

    def test_multiplier_applied(self, tmp_path):
        suite = self._suite(tmp_path)
        self._write_sidecar(tmp_path, {
            "per_task_flip": {"a": 0.2}, "mean_per_task_flip": 0.2, "is_degenerate": False,
            "suite_sha256": suite.sha256, "reps": 1, "runs": 5,
        })
        v = self._validator(tmp_path, noise_aware=True, noise_tolerance_multiplier=2.0)
        per_task, aggregate, _ = v._resolve_noise_tolerances(suite)
        assert per_task == {"a": pytest.approx(0.4)} and aggregate == pytest.approx(0.4)


class _RepScriptRunner:
    """Scripted per-rep verdicts keyed by (installed artifact bytes, user_message).

    Each run pops the next verdict: a pass emits the expected ``Read`` call, a
    fail emits nothing.
    """

    def __init__(self, target: Path, script: dict[tuple[bytes, str], list[bool]], *, model=None):
        self.target = target
        self.script = {key: list(verdicts) for key, verdicts in script.items()}
        self.model = model

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        passed = self.script[(self.target.read_bytes(), ctx.user_message)].pop(0)
        return AgentRunResult(
            tool_calls_seq=["Read"] if passed else [], final_text_tail="", duration_seconds=0.0,
        )


class TestNoiseAwareEndToEnd:
    """The A/A floor reaches validate() only for the suite, reps and model it
    measured, and only over the tasks the gate runs."""

    _TRAIN = ("t0", "t1", "t2", "t3")
    _HOLDOUT = ("h1", "h2", "h3", "h4")
    # One holdout task flips on the A/A floor; the train tasks the gate does
    # not run flip too, and must not widen the aggregate tolerance.
    _FLIPS = {**{t: 0.5 for t in _TRAIN}, "h1": 0.5, "h2": 0.0, "h3": 0.0, "h4": 0.0}
    _BASELINE = {"h1": [True, True, False], **{h: [True] * 3 for h in _HOLDOUT[1:]}}
    _EVOLVED = {"h1": [True, False, False], **{h: [True] * 3 for h in _HOLDOUT[1:]}}

    def _full_suite(self, tmp_path: Path) -> TaskSuite:
        return _write_suite(tmp_path, [
            {"task_id": tid, "user_message": tid, "expected_tools": ["Read"]}
            for tid in self._TRAIN + self._HOLDOUT
        ])

    def _write_sidecar(self, tmp_path: Path, suite: TaskSuite, **overrides) -> None:
        payload = {
            "per_task_flip": dict(self._FLIPS),
            "mean_per_task_flip": sum(self._FLIPS.values()) / len(self._FLIPS),
            "runs": 4, "reps": 3, "suite_sha256": suite.sha256, "is_degenerate": False,
        }
        payload.update(overrides)
        (tmp_path / "suite.jsonl.noise.json").write_text(json.dumps(payload))

    def _validate(
        self, tmp_path: Path, full: TaskSuite, *, reps: int = 3, model=None,
        baseline=None, evolved=None,
    ):
        gate = TaskSuite(
            path=full.path, sha256=full.sha256,
            tasks=tuple(t for t in full.tasks if t.task_id in self._HOLDOUT),
        )
        target = tmp_path / "target.txt"
        target.write_text("x")
        b, e = tmp_path / "b.txt", tmp_path / "e.txt"
        b.write_bytes(b"B")
        e.write_bytes(b"E")
        baseline = baseline or self._BASELINE
        evolved = evolved or self._EVOLVED
        script = {
            **{(b"B", tid): verdicts for tid, verdicts in baseline.items()},
            **{(b"E", tid): verdicts for tid, verdicts in evolved.items()},
        }
        validator = ClosedLoopValidator(
            _StubInstaller(target), _RepScriptRunner(target, script, model=model),
            reps=reps, noise_aware=True,
        )
        return validator.validate(ValidationInputs(
            tool_name="x", suite=gate, baseline_artifact=b, evolved_artifact=e,
        ))

    def test_split_suite_aggregate_uses_gate_tasks(self, tmp_path):
        full = self._full_suite(tmp_path)
        self._write_sidecar(tmp_path, full)
        report = self._validate(tmp_path, full)
        assert report.decision == "regression"
        assert report.decision_reasons[0] == (
            "evolved pass_rate 0.75 < baseline 1.00 (tolerance 0.12)"
        )

    _UNITS_LINE = (
        "noise-aware: per-task tolerances are verdict flip rates applied to rep-rate "
        "movement at reps={reps}; miscalibrated (see docs/components.md)"
    )

    def _reps_one_report(self, tmp_path):
        full = self._full_suite(tmp_path)
        self._write_sidecar(tmp_path, full, reps=1)
        return self._validate(
            tmp_path, full, reps=1,
            baseline={h: [True] for h in self._HOLDOUT},
            evolved={h: [True] for h in self._HOLDOUT},
        )

    def test_reps_above_one_records_units_warning(self, tmp_path):
        full = self._full_suite(tmp_path)
        self._write_sidecar(tmp_path, full)
        report = self._validate(tmp_path, full)
        assert self._UNITS_LINE.format(reps=3) in report.decision_reasons
        assert report.decision == "regression"

    def test_reps_one_has_no_units_warning(self, tmp_path):
        report = self._reps_one_report(tmp_path)
        assert not any(
            r.startswith("noise-aware: per-task tolerances are verdict")
            for r in report.decision_reasons
        )

    @pytest.mark.parametrize("reps, expected", [(3, 1), (1, 0)])
    def test_units_warning_logged_once(self, tmp_path, caplog, reps, expected):
        line = self._UNITS_LINE.format(reps=reps)
        with caplog.at_level(logging.WARNING, logger="evolution.validation.validator"):
            if reps == 1:
                self._reps_one_report(tmp_path)
            else:
                full = self._full_suite(tmp_path)
                self._write_sidecar(tmp_path, full)
                self._validate(tmp_path, full)
        assert sum(r.getMessage() == line for r in caplog.records) == expected
        if reps == 1:
            assert not any(
                "per-task tolerances are verdict" in r.getMessage() for r in caplog.records
            )

    def test_reps_mismatch_runs_legacy_gate_with_reason(self, tmp_path):
        full = self._full_suite(tmp_path)
        self._write_sidecar(tmp_path, full, reps=1)
        report = self._validate(tmp_path, full, reps=3)
        assert report.decision == "regression"
        assert (
            "noise-aware: no usable A/A floor (measured at reps=1, gate runs reps=3); "
            "zero tolerance"
        ) in report.decision_reasons
        assert (
            "per-task regression: 1 losses, 0 wins (need wins >= 2 * losses)"
        ) in report.decision_reasons
        assert not any(
            r.startswith("noise-aware: per-task tolerances are verdict")
            for r in report.decision_reasons
        )

    def test_model_mismatch_runs_legacy_gate_with_reason(self, tmp_path):
        full = self._full_suite(tmp_path)
        self._write_sidecar(tmp_path, full, agent_model="haiku")
        report = self._validate(tmp_path, full, model="sonnet")
        assert (
            "noise-aware: no usable A/A floor (measured on agent model 'haiku', gate runs "
            "'sonnet'); zero tolerance"
        ) in report.decision_reasons

    def test_suite_edit_runs_legacy_gate_with_reason(self, tmp_path):
        full = self._full_suite(tmp_path)
        self._write_sidecar(tmp_path, full)
        full = _write_suite(tmp_path, [
            {"task_id": tid, "user_message": tid, "expected_tools": ["Read"]}
            for tid in self._HOLDOUT + self._TRAIN
        ])
        report = self._validate(tmp_path, full)
        assert any(
            r.startswith("noise-aware: no usable A/A floor (measured on suite ")
            for r in report.decision_reasons
        )

    def test_unmeasured_gate_task_listed(self, tmp_path):
        full = self._full_suite(tmp_path)
        flips = {tid: flip for tid, flip in self._FLIPS.items() if tid != "h2"}
        self._write_sidecar(tmp_path, full, per_task_flip=flips)
        report = self._validate(tmp_path, full)
        assert (
            "noise-aware: 1 gate task(s) not measured by the A/A floor (h2); "
            "tolerance 0 for them"
        ) in report.decision_reasons

    def test_spurious_win_cannot_offset_loss_through_validate(self, tmp_path):
        full = _write_suite(tmp_path, [
            {"task_id": tid, "user_message": tid, "expected_tools": ["Read"]}
            for tid in ("h1", "h2", "h3")
        ])
        self._write_sidecar(
            tmp_path, full, per_task_flip={"h1": 0.2, "h2": 0.0, "h3": 0.0},
            mean_per_task_flip=0.2 / 3, runs=5, reps=5,
        )
        report = self._validate(
            tmp_path, full, reps=5,
            baseline={"h1": [True, True, True, False, False], "h2": [False] * 5,
                      "h3": [True] * 5},
            evolved={"h1": [True, True, True, True, False], "h2": [True] * 5,
                     "h3": [True, True, True, True, False]},
        )
        assert report.decision == "regression"
        assert report.delta.n_wins == 1

    def test_absent_sidecar_runs_legacy_gate_with_reason(self, tmp_path):
        full = self._full_suite(tmp_path)
        report = self._validate(tmp_path, full)
        assert report.decision == "regression"
        assert report.decision_reasons == [
            "evolved pass_rate 0.75 < baseline 1.00",
            "per-task regression: 1 losses, 0 wins (need wins >= 2 * losses)",
            "noise-aware: no usable A/A floor (no suite.jsonl.noise.json sidecar); "
            "zero tolerance",
        ]

    def test_malformed_sidecar_runs_legacy_gate_with_reason(self, tmp_path):
        full = self._full_suite(tmp_path)
        self._write_sidecar(tmp_path, full, per_task_flip=[["h1", 0.5]])
        report = self._validate(tmp_path, full)
        assert report.decision_reasons == [
            "evolved pass_rate 0.75 < baseline 1.00",
            "per-task regression: 1 losses, 0 wins (need wins >= 2 * losses)",
            "noise-aware: no usable A/A floor (per_task_flip is not an object); "
            "zero tolerance",
        ]


class TestRoutingObservation:
    class _SequenceRunner:
        """Returns one scripted run per call, in order."""

        def __init__(self, runs):
            self.runs = list(runs)

        def run(self, ctx):
            return self.runs.pop(0)

    @staticmethod
    def _skill_run(name=None, error=None):
        calls = [] if name is None else [{"name": "Skill", "arguments": {"skill": name}}]
        return AgentRunResult(
            tool_calls_seq=[c["name"] for c in calls], final_text_tail="ok",
            duration_seconds=0.1, error=error, tool_calls_with_args=calls,
        )

    def _validator(self, tmp_path, runs, reps):
        installer = _StubInstaller(tmp_path / "artifact.txt")
        return ClosedLoopValidator(installer, self._SequenceRunner(runs), reps=reps)

    def test_skill_calls_per_rep_records_scored_reps(self, tmp_path):
        from evolution.validation.task import Task

        task = Task(task_id="t", user_message="m", expected_action="skill_select",
                    acceptable_skills=("a",))
        runs = [
            self._skill_run("cl-candidate:a"),
            self._skill_run(error="timed out"),
            self._skill_run("cl-candidate:b"),
        ]
        result = self._validator(tmp_path, runs, reps=3)._run_one_task(task)
        assert result.skill_calls_per_rep == [["cl-candidate:a"], ["cl-candidate:b"]]
        assert result.n_abstained == 1
        assert result.n_passed == 1
        assert result.n_scored == 2

    def test_non_routing_task_still_records_calls(self, tmp_path):
        from evolution.validation.task import Task

        task = Task(task_id="t", user_message="m", expected_tools=("Read",))
        runs = [self._skill_run(), self._skill_run()]
        result = self._validator(tmp_path, runs, reps=2)._run_one_task(task)
        assert result.skill_calls_per_rep == [[], []]
        assert result.n_abstained == 0

    def test_report_json_is_additive(self, tmp_path):
        from dataclasses import asdict

        from evolution.validation.task import Task

        task = Task(task_id="t", user_message="m", expected_tools=("Read",))
        result = self._validator(tmp_path, [self._skill_run()], reps=1)._run_one_task(task)
        data = asdict(result)
        assert {k: data[k] for k in (
            "task_id", "passed", "abstained", "tool_calls_seq", "duration_seconds",
            "model_name", "error", "pass_rate", "n_passed", "n_scored",
        )} == {
            "task_id": "t", "passed": False, "abstained": False, "tool_calls_seq": [],
            "duration_seconds": 0.1, "model_name": None, "error": None, "pass_rate": 0.0,
            "n_passed": 0, "n_scored": 1,
        }
        assert data["skill_calls_per_rep"] == [[]]
        assert data["n_abstained"] == 0
        json.dumps(data)


class TestSkillRoutingChecks:
    """Every ClosedLoopValidator caller gets the routing checks before any run."""

    class _Runner:
        supports_skill_routing = True

        def __init__(self):
            self.calls = 0

        def run(self, ctx):
            self.calls += 1
            return AgentRunResult(tool_calls_seq=[], final_text_tail="ok", duration_seconds=0.1)

    class _NoRoutingRunner(_Runner):
        supports_skill_routing = False

    @staticmethod
    def _catalog(tmp_path, *names):
        cat = tmp_path / "cat"
        for name in names:
            (cat / name).mkdir(parents=True)
            (cat / name / "SKILL.md").write_text(f"---\nname: {name}\n---\nbody\n")
        return cat

    @staticmethod
    def _suite(tmp_path, acceptable):
        rows = [
            {"task_id": "p", "user_message": "m", "expected_action": "skill_select",
             "acceptable_skills": acceptable},
            {"task_id": "n", "user_message": "m", "expected_action": "skill_select",
             "acceptable_skills": []},
        ]
        return _write_suite(tmp_path, rows)

    def _validate(self, tmp_path, runner, *, catalog, acceptable):
        target = tmp_path / "artifact.txt"
        target.write_text("x")
        baseline = tmp_path / "b.txt"
        baseline.write_text("b")
        evolved = tmp_path / "e.txt"
        evolved.write_text("e")
        installer = _StubInstaller(target)
        installer.skills_src = catalog
        return ClosedLoopValidator(installer, runner).validate(ValidationInputs(
            tool_name="t", suite=self._suite(tmp_path, acceptable),
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))

    def test_runner_without_skill_routing_rejected(self, tmp_path):
        runner = self._NoRoutingRunner()
        with pytest.raises(ValueError, match="skill routing"):
            self._validate(tmp_path, runner, catalog=self._catalog(tmp_path, "a"),
                           acceptable=["a"])
        assert runner.calls == 0

    def test_missing_catalog_rejected_before_any_run(self, tmp_path):
        runner = self._Runner()
        with pytest.raises(ValueError, match="skill catalog"):
            self._validate(tmp_path, runner, catalog=None, acceptable=["a"])
        assert runner.calls == 0

    def test_acceptable_skill_missing_from_catalog_rejected(self, tmp_path):
        runner = self._Runner()
        with pytest.raises(ValueError, match="'b'"):
            self._validate(tmp_path, runner, catalog=self._catalog(tmp_path, "a"),
                           acceptable=["b"])
        assert runner.calls == 0

    def test_valid_routing_suite_runs(self, tmp_path):
        runner = self._Runner()
        report = self._validate(tmp_path, runner, catalog=self._catalog(tmp_path, "a"),
                                acceptable=["a"])
        assert runner.calls == 4
        assert report.decision in {"pass", "regression"}


class TestSkillsTreeSha:
    @staticmethod
    def _tree(root, files):
        for rel, text in files:
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return root

    def test_tree_sha_stable_and_content_sensitive(self, tmp_path):
        from evolution.validation.validator import skills_tree_sha256

        files = [("a/SKILL.md", "alpha"), ("a/references/x.md", "ref"), ("b/SKILL.md", "beta")]
        one = self._tree(tmp_path / "one", files)
        two = self._tree(tmp_path / "two", list(reversed(files)))
        assert skills_tree_sha256(one) == skills_tree_sha256(two)
        (two / "b" / "SKILL.md").write_text("betA")
        assert skills_tree_sha256(one) != skills_tree_sha256(two)
        three = self._tree(tmp_path / "three", [("a/SKILL.md", "alpha"),
                                                ("a/references/y.md", "ref"),
                                                ("b/SKILL.md", "beta")])
        assert skills_tree_sha256(one) != skills_tree_sha256(three)

    def test_tree_sha_matches_independent_computation(self, tmp_path):
        import hashlib

        from evolution.validation.validator import skills_tree_sha256

        root = self._tree(tmp_path / "t", [("b/SKILL.md", "beta"), ("a/SKILL.md", "alpha")])
        a = hashlib.sha256(b"alpha").hexdigest()
        b = hashlib.sha256(b"beta").hexdigest()
        expected = hashlib.sha256(f"a/SKILL.md\0{a}\nb/SKILL.md\0{b}\n".encode()).hexdigest()
        assert skills_tree_sha256(root) == expected

    def test_tree_sha_ignores_root_manifest_only(self, tmp_path):
        from evolution.validation.validator import skills_tree_sha256

        root = self._tree(tmp_path / "t", [("a/SKILL.md", "alpha")])
        before = skills_tree_sha256(root)
        (root / "manifest.json").write_text("{}")
        assert skills_tree_sha256(root) == before
        (root / "a" / "manifest.json").write_text("{}")
        assert skills_tree_sha256(root) != before


def test_tree_sha_follows_symlinked_skill_dirs(tmp_path):
    from evolution.validation.validator import skills_tree_sha256

    real = tmp_path / "real" / "foo"
    real.mkdir(parents=True)
    (real / "SKILL.md").write_text("v1")
    cat = tmp_path / "cat"
    cat.mkdir()
    (cat / "foo").symlink_to(real, target_is_directory=True)
    before = skills_tree_sha256(cat)
    (real / "SKILL.md").write_text("v2")
    assert skills_tree_sha256(cat) != before


class TestAbstentionVerdict:
    """An abstained evolved rep that could hide a loss leaves the comparison open."""

    class _TimeoutRunner:
        def __init__(self, target_path: Path):
            self.target_path = target_path

        def run(self, ctx: TaskRunContext) -> AgentRunResult:
            if self.target_path.read_bytes() == b"# evolved\n" and ctx.user_message == "one":
                return AgentRunResult(
                    tool_calls_seq=[], final_text_tail="", duration_seconds=0.1,
                    error="hermes timed out",
                )
            return AgentRunResult(
                tool_calls_seq=["patch"], final_text_tail="", duration_seconds=0.1,
            )

    def _inputs(self, tmp_path: Path) -> tuple[Path, ValidationInputs]:
        target = tmp_path / "tool.py"
        target.write_text("# baseline\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "one", "expected_tools": ["patch"]},
            {"task_id": "t2", "user_message": "two", "expected_tools": ["patch"]},
        ])
        return target, ValidationInputs(
            tool_name="patch", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        )

    @pytest.mark.parametrize("reps", [1, 3])
    def test_evolved_abstention_decides_incomplete(self, tmp_path, reps):
        target, inputs = self._inputs(tmp_path)
        report = ClosedLoopValidator(
            _StubInstaller(target), self._TimeoutRunner(target), reps=reps,
        ).validate(inputs)
        assert report.decision == "incomplete"
        assert report.delta == WinLoss(0, 0, 2, 0.0)
        assert report.decision_reasons[-1] == f"abstained reps: baseline none; evolved t1 ({reps})"

    def test_per_task_tolerance_reaches_decide(self, tmp_path):
        target, inputs = self._inputs(tmp_path)
        validator = ClosedLoopValidator(_StubInstaller(target), self._TimeoutRunner(target))
        with patch.object(
            ClosedLoopValidator, "_resolve_noise_tolerances", return_value=({"t1": 0.25}, 0.0, []),
        ), patch("evolution.validation.validator.decide", wraps=decide) as spy:
            validator.validate(inputs)
        assert spy.call_args.kwargs["per_task_tolerance"] == {"t1": 0.25}


class TestClosedLoopValidatorCostAbort:
    def test_target_restored_when_runner_raises_cost_ceiling(self, tmp_path):
        from evolution.core.lm_timing_callback import CostCeilingExceeded

        target = tmp_path / "tool.py"
        original = b"# original\n"
        target.write_bytes(original)
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do", "expected_tools": ["patch"]},
        ])

        class _AbortingRunner:
            def __init__(self):
                self.calls = 0
                self.installed: list[bytes] = []

            def run(self, ctx):
                self.calls += 1
                self.installed.append(target.read_bytes())
                if self.calls == 2:
                    raise CostCeilingExceeded(1.0, 0.5)
                return AgentRunResult(
                    tool_calls_seq=[], final_text_tail="ok",
                    duration_seconds=0.1, model_name="test-model",
                )

        runner = _AbortingRunner()
        validator = ClosedLoopValidator(_StubInstaller(target), runner)
        with pytest.raises(CostCeilingExceeded):
            validator.validate(ValidationInputs(
                tool_name="patch", suite=suite,
                baseline_artifact=baseline, evolved_artifact=evolved,
            ))
        assert runner.installed == [b"# baseline\n", b"# evolved\n"]
        assert target.read_bytes() == original
        assert not list(tmp_path.glob("*.cl_backup*"))


class TestModelIdentityAcrossArms:
    """A task whose baseline and evolved arms ran on different agent models
    abstains on both arms; only the primary ``model_name`` is compared."""

    class _ModelRunner:
        """Each phase's reps return the next entry of that phase's script; a
        task whose message is not ``"one"`` always reports the steady model."""

        def __init__(self, target_path: Path, script: dict[bytes, list[tuple]]):
            self.target_path = target_path
            self.script = {sig: iter(runs) for sig, runs in script.items()}

        def run(self, ctx: TaskRunContext) -> AgentRunResult:
            if ctx.user_message != "one":
                return AgentRunResult(
                    tool_calls_seq=["patch"], final_text_tail="", duration_seconds=0.1,
                    model_name="steady",
                )
            model_name, observed = next(self.script[self.target_path.read_bytes()])
            return AgentRunResult(
                tool_calls_seq=["patch"], final_text_tail="", duration_seconds=0.1,
                model_name=model_name, observed_models=observed,
            )

    def _validate(self, tmp_path: Path, baseline_runs, evolved_runs):
        target = tmp_path / "tool.py"
        target.write_text("# baseline\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "one", "expected_tools": ["patch"]},
            {"task_id": "t2", "user_message": "two", "expected_tools": ["patch"]},
        ])
        runner = self._ModelRunner(target, {
            b"# baseline\n": baseline_runs, b"# evolved\n": evolved_runs,
        })
        return ClosedLoopValidator(
            _StubInstaller(target), runner, reps=len(baseline_runs),
        ).validate(ValidationInputs(
            tool_name="patch", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ))

    @staticmethod
    def _t1(report):
        return report.baseline.tasks[0], report.evolved.tasks[0]

    def test_mismatched_arms_abstain(self, tmp_path):
        report = self._validate(
            tmp_path,
            [("claude-sonnet-4-5", ())] * 2,
            [("claude-opus-4-5", ())] * 2,
        )
        for result in self._t1(report):
            assert result.abstained is True
            assert result.passed is False
            assert result.n_abstained == 2
            assert result.n_scored == 0
            assert result.error == (
                "agent model mismatch: baseline ['claude-sonnet-4-5'] "
                "vs evolved ['claude-opus-4-5']"
            )
        assert not report.baseline.tasks[1].abstained
        assert not report.evolved.tasks[1].abstained
        assert report.decision == "incomplete"
        assert "abstained reps: baseline t1 (2); evolved t1 (2)" in report.decision_reasons
        assert report.decision_reasons.count(
            "agent model mismatch on t1: baseline ['claude-sonnet-4-5'] vs evolved "
            "['claude-opus-4-5']; task abstained"
        ) == 1
        assert not any("t2" in reason for reason in report.decision_reasons)

    def test_alias_and_snapshot_do_not_abstain(self, tmp_path):
        report = self._validate(
            tmp_path, [("gpt-5-mini", ())], [("openai/gpt-5-mini-2025-08-07", ())],
        )
        baseline, evolved = self._t1(report)
        assert not baseline.abstained and not evolved.abstained
        assert baseline.model_names == ("gpt-5-mini",)
        assert evolved.model_names == ("openai/gpt-5-mini-2025-08-07",)
        assert report.decision == "pass"

    def test_aggregates_all_reps(self, tmp_path):
        report = self._validate(
            tmp_path,
            [("a", ()), ("b", ()), ("a", ())],
            [("a", ()), ("a", ()), ("a", ())],
        )
        baseline, evolved = self._t1(report)
        assert baseline.model_names == ("a", "b")
        assert evolved.model_names == ("a",)
        assert baseline.abstained and evolved.abstained
        assert baseline.n_abstained == evolved.n_abstained == 3

    def test_missing_evidence_does_not_abstain(self, tmp_path):
        report = self._validate(
            tmp_path, [(None, ())] * 2, [("claude-opus-4-5", ())] * 2,
        )
        baseline, evolved = self._t1(report)
        assert baseline.model_names == ()
        assert not baseline.abstained and not evolved.abstained
        assert report.decision == "pass"

    def test_observed_models_recorded_not_compared(self, tmp_path):
        report = self._validate(
            tmp_path,
            [("sonnet", ("haiku", "sonnet"))],
            [("sonnet", ("sonnet",))],
        )
        baseline, evolved = self._t1(report)
        assert not baseline.abstained and not evolved.abstained
        assert baseline.observed_models == ("haiku", "sonnet")
        assert evolved.observed_models == ("sonnet",)
        assert report.decision == "pass"


class TestAbstainModelMismatches:
    @staticmethod
    def _result(task_id: str, *models: str) -> TaskResult:
        return TaskResult(
            task_id=task_id, passed=True, abstained=False, tool_calls_seq=[],
            duration_seconds=0.1, n_passed=1, n_scored=1, n_abstained=0,
            model_names=tuple(models), skill_calls_per_rep=[["s"]],
        )

    def test_only_mismatched_tasks_are_replaced(self, caplog):
        baseline = [self._result("t1", "a"), self._result("t2", "a")]
        evolved = [self._result("t1", "b"), self._result("t2", "A")]
        with caplog.at_level(logging.WARNING, logger="evolution.validation.validator"):
            new_b, new_e, notes = abstain_model_mismatches(baseline, evolved, reps=4)
        assert new_b[1] is baseline[1] and new_e[1] is evolved[1]
        for result in (new_b[0], new_e[0]):
            assert result.abstained is True
            assert result.passed is False
            assert result.n_abstained == 4
            assert result.n_scored == 0
            assert result.pass_rate == 0.0 and result.n_passed == 0
            assert result.skill_calls_per_rep == []
            assert result.error == "agent model mismatch: baseline ['a'] vs evolved ['b']"
        assert new_b[0].model_names == ("a",)
        assert notes == [
            "agent model mismatch on t1: baseline ['a'] vs evolved ['b']; task abstained"
        ]
        (warning,) = [r.getMessage() for r in caplog.records]
        assert "t1" in warning and "['a']" in warning and "['b']" in warning

    def test_no_mismatch_no_notes(self):
        baseline = [self._result("t1", "a")]
        evolved = [self._result("t1", "a")]
        assert abstain_model_mismatches(baseline, evolved, reps=2)[2] == []


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


class _ChmodingInstaller(_StubInstaller):
    def install(self, artifact_source: Path) -> str:
        self.target_path.chmod(0o600)
        return super().install(artifact_source)


class _ModeRecordingRunner:
    def __init__(self, backup: Path):
        self.backup = backup
        self.recorded: list[int] = []

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        self.recorded.append(_mode(self.backup))
        return AgentRunResult(
            tool_calls_seq=[], final_text_tail="ok",
            duration_seconds=0.1, model_name="test-model",
        )


class _RaisingRunner:
    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        raise RuntimeError("boom")


class TestRestoreKeepsMode:
    def _run(self, tmp_path, *, installer_cls=_StubInstaller, runner=None):
        target = tmp_path / "tool.py"
        target.write_text("# original\n")
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do",
             "expected_tools": ["patch"], "forbidden_tools": []},
            {"task_id": "t2", "user_message": "do",
             "expected_tools": ["patch"], "forbidden_tools": []},
        ])
        return target, ValidationInputs(
            tool_name="patch", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        ), installer_cls(target)

    @pytest.mark.parametrize("want", [0o644, 0o755])
    def test_restore_keeps_mode(self, tmp_path, want):
        target, inputs, installer = self._run(tmp_path)
        target.chmod(want)
        runner = _ScriptedRunner(target, {})
        ClosedLoopValidator(installer, runner).validate(inputs)
        assert oct(_mode(target)) == oct(want)
        assert target.read_bytes() == b"# original\n"

    def test_restore_keeps_mode_when_runner_raises(self, tmp_path):
        target, inputs, installer = self._run(tmp_path)
        target.chmod(0o644)
        with pytest.raises(RuntimeError, match="boom"):
            ClosedLoopValidator(installer, _RaisingRunner()).validate(inputs)
        assert oct(_mode(target)) == oct(0o644)
        assert target.read_bytes() == b"# original\n"

    def test_backup_of_private_target_is_private(self, tmp_path, set_umask):
        set_umask(0o022)
        target, inputs, installer = self._run(tmp_path)
        target.chmod(0o600)
        backup = target.with_suffix(".py.cl_backup")
        runner = _ModeRecordingRunner(backup)
        ClosedLoopValidator(installer, runner).validate(inputs)
        assert set(runner.recorded) == {0o600}
        assert not backup.exists()
        assert oct(_mode(target)) == oct(0o600)

    def test_restore_undoes_a_mid_run_mode_change(self, tmp_path):
        target, inputs, installer = self._run(
            tmp_path, installer_cls=_ChmodingInstaller,
        )
        target.chmod(0o644)
        ClosedLoopValidator(installer, _ScriptedRunner(target, {})).validate(inputs)
        assert oct(_mode(target)) == oct(0o644)


class _BackupLocationRunner:
    def __init__(self, real_dir: Path, link_dir: Path, name: str):
        self.real_backup = real_dir / f"{name}.cl_backup"
        self.link_backup = link_dir / f"{name}.cl_backup"
        self.seen: list[tuple[bool, bool]] = []

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        self.seen.append((self.real_backup.exists(), self.link_backup.exists()))
        return AgentRunResult(
            tool_calls_seq=[], final_text_tail="ok",
            duration_seconds=0.1, model_name="test-model",
        )


class TestSymlinkedTarget:
    def _layout(self, tmp_path):
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link_dir = tmp_path / "links"
        link_dir.mkdir()
        real = real_dir / "tool.py"
        real.write_text("# original\n")
        real.chmod(0o644)
        link = link_dir / "tool.py"
        link.symlink_to(real)
        baseline = tmp_path / "baseline.py"
        baseline.write_text("# baseline\n")
        evolved = tmp_path / "evolved.py"
        evolved.write_text("# evolved\n")
        suite = _write_suite(tmp_path, [
            {"task_id": "t1", "user_message": "do",
             "expected_tools": ["patch"], "forbidden_tools": []},
            {"task_id": "t2", "user_message": "do",
             "expected_tools": ["patch"], "forbidden_tools": []},
        ])
        inputs = ValidationInputs(
            tool_name="patch", suite=suite,
            baseline_artifact=baseline, evolved_artifact=evolved,
        )
        return real_dir, link_dir, real, link, inputs

    def test_backup_and_lock_sit_next_to_the_real_file(self, tmp_path):
        real_dir, link_dir, real, link, inputs = self._layout(tmp_path)
        runner = _BackupLocationRunner(real_dir, link_dir, "tool.py")
        ClosedLoopValidator(_StubInstaller(link), runner).validate(inputs)
        assert runner.seen and set(runner.seen) == {(True, False)}
        assert (real_dir / ".cl_validation.lock").exists()
        assert not (link_dir / ".cl_validation.lock").exists()
        assert link.is_symlink()
        assert Path(os.path.realpath(link)) == Path(os.path.realpath(real))
        assert real.read_bytes() == b"# original\n"
        assert oct(_mode(real)) == oct(0o644)
        assert not runner.real_backup.exists()

    def test_stale_backup_next_to_the_real_file_is_refused(self, tmp_path):
        from evolution.validation.validator import StaleBackupError

        real_dir, link_dir, real, link, inputs = self._layout(tmp_path)
        stale = real_dir / "tool.py.cl_backup"
        stale.write_text("# stale\n")
        with pytest.raises(StaleBackupError) as exc:
            ClosedLoopValidator(
                _StubInstaller(link), _ScriptedRunner(link, {})
            ).validate(inputs)
        real_path = os.path.realpath(real)
        assert f"mv {real_path}.cl_backup {real_path}\n" in str(exc.value)
        assert link.is_symlink()
