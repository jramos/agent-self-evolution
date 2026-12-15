"""Tests for the closed-loop integration on the skill-evolution path.

Exercises the integration seams independently of GEPA: SkillModule's
behavioral branch, the cache-construction helper, the behavioral-example
loader's task_input shape, and the gate_mode policy. End-to-end behavior
is exercised by the manual smoke harness at
``tests/manual/skill_closed_loop_smoke.py`` (heavy, real LM spend).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from evolution.core.behavioral_example import build_behavioral_examples
from evolution.skills.evolve_skill import (
    _load_behavioral_examples_from_suite,
    _maybe_build_closed_loop_cache_skill,
    _should_use_cl_primary,
)
from evolution.skills.skill_module import SkillModule
from evolution.validation.task import TaskSuite


_SUITE_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "evolution"
    / "validation"
    / "suites"
    / "systematic_debugging.jsonl"
)


@pytest.fixture
def fake_skill_path(tmp_path):
    src = tmp_path / "systematic_debugging"
    src.mkdir()
    md = src / "SKILL.md"
    md.write_text(
        "---\nname: systematic_debugging\n---\n\n# Weak baseline\n\nTry stuff.\n"
    )
    return md


# ---------------------------------------------------------------------------
# SkillModule.forward behavioral branch
# ---------------------------------------------------------------------------


class TestSkillModuleBehavioralBranch:
    def test_normal_branch_calls_predictor(self):
        # closed_loop_task_id absent → take the LM path. We mock the
        # predictor to avoid a real LM call.
        module = SkillModule("body")
        with patch.object(module, "predictor") as mock_pred:
            mock_pred.return_value = type("R", (), {"output": "hello"})()
            result = module.forward(task_input="do X")
        assert result.output == "hello"
        mock_pred.assert_called_once_with(task_input="do X")

    def test_behavioral_branch_skips_predictor(self):
        # closed_loop_task_id present → no LM call; marker fields are
        # stuffed onto the Prediction for the metric to route. Real
        # SkillModule (no mock) because the behavioral branch must not
        # touch the predictor at all — if it did, this test would hang
        # waiting for a non-existent LM configuration.
        module = SkillModule("evolved body text")
        result = module.forward(
            task_input="placeholder",
            closed_loop_task_id="t1",
        )
        assert result._closed_loop_task_id == "t1"
        assert result._candidate_text == "evolved body text"
        assert result.output == ""


# ---------------------------------------------------------------------------
# Behavioral-example loader (skill-side task_input shape)
# ---------------------------------------------------------------------------


class TestBehavioralExampleLoader:
    def test_skill_examples_use_task_input_field(self, tmp_path):
        suite_path = tmp_path / "s.jsonl"
        suite_path.write_text(
            '{"task_id": "a", "user_message": "debug a", "test_command": "python t.py"}\n'
            '{"task_id": "b", "user_message": "debug b", "test_command": "python t.py"}\n'
        )
        examples = _load_behavioral_examples_from_suite(suite_path)
        assert len(examples) == 2
        # Skill modules take `task_input`; the loader must use that field name.
        assert "task_input" in examples[0].inputs()
        assert "closed_loop_task_id" in examples[0].inputs()
        assert examples[0].task_input == "debug a"

    def test_tool_side_default_still_uses_task_field(self, tmp_path):
        # build_behavioral_examples default preserves tool-path shape.
        suite_path = tmp_path / "s.jsonl"
        suite_path.write_text(
            '{"task_id": "a", "user_message": "do a", "expected_tools": ["patch"]}\n'
        )
        examples = build_behavioral_examples(TaskSuite.from_jsonl(suite_path))
        assert "task" in examples[0].inputs()
        assert examples[0].task == "do a"

    def test_suite_override_restricts_examples_to_train_split(self, tmp_path):
        # The --compile-floor leakage guard: GEPA's behavioral examples must come
        # ONLY from the train split, never the floor's holdout — else the evolved
        # arm has seen the holdout it's gated on.
        from evolution.validation.task import split_train_holdout

        suite_path = tmp_path / "s.jsonl"
        suite_path.write_text(
            "\n".join(
                f'{{"task_id": "t{i}", "user_message": "m{i}", "test_command": "python t.py"}}'
                for i in range(10)
            ) + "\n"
        )
        full = TaskSuite.from_jsonl(suite_path)
        train, holdout = split_train_holdout(full.tasks, holdout_ratio=0.3, seed=42)
        train_suite = TaskSuite(path=full.path, sha256=full.sha256, tasks=tuple(train))
        examples = _load_behavioral_examples_from_suite(
            suite_path, suite_override=train_suite
        )
        ex_ids = {e.closed_loop_task_id for e in examples}
        train_ids = {t.task_id for t in train}
        holdout_ids = {t.task_id for t in holdout}
        assert ex_ids == train_ids
        assert not (ex_ids & holdout_ids)  # no holdout task leaked into training


# ---------------------------------------------------------------------------
# Cache construction helper
# ---------------------------------------------------------------------------


class TestMaybeBuildClosedLoopCacheSkill:
    def test_none_suite_returns_none(self, fake_skill_path):
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=None,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
        )
        assert cache is None

    def test_constructs_cache_with_skill_installer_and_md_suffix(
        self, fake_skill_path
    ):
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="baseline body text",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
        )
        assert cache is not None
        # Baseline written as the whole SKILL.md deploy would write (no JSON envelope).
        from evolution.skills.skill_module import reassemble_skill

        baseline_text = cache._baseline_path.read_text()
        assert baseline_text == reassemble_skill("name: systematic_debugging", "baseline body text")
        # Suffix is .md for skill artifacts (not the default .json).
        assert cache._baseline_path.suffix == ".md"

    def test_suite_override_scopes_cache_to_holdout(self, fake_skill_path):
        # Under --compile-floor the cache scores baseline/evolved/floor on the
        # holdout split, so the cache's suite must be the override, not the file.
        full = TaskSuite.from_jsonl(_SUITE_FIXTURE)
        holdout = TaskSuite(
            path=full.path, sha256=full.sha256, tasks=full.tasks[:1]
        )
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
            suite_override=holdout,
        )
        assert cache is not None
        assert cache._suite.tasks == holdout.tasks
        assert len(cache._suite.tasks) == 1 < len(full.tasks)
        # Default gate_mode for skills is "sampled" — caller passes "always"
        # only when wiring trainset mode.
        assert cache.gate_mode == "sampled"

    def test_gate_mode_always_propagates(self, fake_skill_path):
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
            gate_mode="always",
        )
        assert cache.gate_mode == "always"

    def test_agent_model_plumbed_into_runner(self, fake_skill_path):
        # The closed-loop validator's runner picks up the agent_model
        # override so `hermes -z -m MODEL` runs instead of using the
        # user's ~/.hermes/config.yaml default.
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
            agent_model="gpt-4o-mini",
        )
        assert cache._validator.runner.model == "gpt-4o-mini"

    def test_agent_model_none_leaves_runner_model_none(self, fake_skill_path):
        # No override → runner.model is None and hermes uses config default.
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
        )
        assert cache._validator.runner.model is None

    def test_agent_timeout_seconds_plumbed_into_runner(self, fake_skill_path):
        # Slow reasoning models (o1/o3-family) need more than the 120s default.
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
            agent_timeout_seconds=300,
        )
        assert cache._validator.runner.timeout_seconds == 300

    def test_default_backend_is_hermes_runner(self, fake_skill_path):
        from evolution.validation.hermes_runner import HermesAgentRunner

        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
        )
        assert isinstance(cache._validator.runner, HermesAgentRunner)

    def test_claude_backend_uses_claude_runner(self, fake_skill_path):
        # agent_backend="claude" swaps in the Claude Code runner (delivers the
        # candidate skill as a plugin to `claude -p`); installer + cache unchanged.
        from evolution.validation.claude_runner import ClaudeCodeAgentRunner

        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
            agent_backend="claude",
            agent_model="opus",
            agent_timeout_seconds=420,
        )
        assert isinstance(cache._validator.runner, ClaudeCodeAgentRunner)
        assert cache._validator.runner.model == "opus"
        assert cache._validator.runner.timeout_seconds == 420

    def test_claude_backend_defaults_model_when_unset(self, fake_skill_path):
        # Unlike Hermes (model=None → config default), the Claude runner has its
        # own "sonnet" default; passing None must NOT clobber it.
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
            agent_backend="claude",
        )
        assert cache._validator.runner.model == "sonnet"


class TestShouldUseClPrimary:
    """The deploy gate routes to the closed-loop behavioral oracle when this is
    True (else it gates on the synthetic-judge holdout)."""

    def test_weak_signal_band_uses_cl_primary(self):
        assert _should_use_cl_primary(
            gate_primary=False, band="weak_signal",
            cl_per_example=[0.0, 1.0], has_cache=True) is True

    def test_other_band_without_flag_does_not(self):
        assert _should_use_cl_primary(
            gate_primary=False, band="no_headroom",
            cl_per_example=[0.0, 0.0], has_cache=True) is False

    def test_gate_primary_forces_cl_primary_off_band(self):
        # The new flag: force the behavioral gate even when the band is not
        # weak_signal (e.g. a binary convention oracle stuck at 0.0).
        assert _should_use_cl_primary(
            gate_primary=True, band="no_headroom",
            cl_per_example=[0.0, 0.0], has_cache=True) is True

    def test_gate_primary_needs_cl_vector(self):
        # Forcing the flag without a baseline CL vector (no pre-flight CL) must
        # NOT silently route to a gate that has no data — falls back to False.
        assert _should_use_cl_primary(
            gate_primary=True, band="healthy",
            cl_per_example=None, has_cache=True) is False
        assert _should_use_cl_primary(
            gate_primary=True, band="healthy",
            cl_per_example=[], has_cache=True) is False

    def test_gate_primary_needs_cache(self):
        assert _should_use_cl_primary(
            gate_primary=True, band="weak_signal",
            cl_per_example=[1.0], has_cache=False) is False

    def test_agent_timeout_none_keeps_runner_default(self, fake_skill_path):
        # No override → runner uses its DEFAULT_TASK_TIMEOUT_SECONDS (120s).
        from evolution.validation.hermes_runner import DEFAULT_TASK_TIMEOUT_SECONDS

        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
        )
        assert cache._validator.runner.timeout_seconds == DEFAULT_TASK_TIMEOUT_SECONDS

    def test_installer_skills_src_is_under_workdir(self, fake_skill_path):
        # The cache's validator holds an installer with skills_src — confirming
        # the wiring is intact so the runner sees the candidate.
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=fake_skill_path,
            baseline_skill_body="body",
            frontmatter="name: systematic_debugging",
            suite_path=_SUITE_FIXTURE,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
        )
        installer = cache._validator.installer
        assert installer.skills_src.name == "skills"
        # The baseline skill was copied into the installer's workdir.
        target = installer.skills_src / "systematic_debugging" / "SKILL.md"
        assert target.is_file()
        # The user's original SKILL.md is untouched.
        assert "Weak baseline" in fake_skill_path.read_text()


_FM = "name: systematic_debugging"


class _RecordingRunner:
    """Reads the staged SKILL.md while each task runs — after validate()
    returns, the validator has already restored the staged copy."""

    def __init__(self, *args, **kwargs):
        self.seen: list[str] = []

    def run(self, ctx):
        from evolution.validation.agent_runner import AgentRunResult

        staged = Path(ctx.skills_src) / "systematic_debugging" / "SKILL.md"
        self.seen.append(staged.read_text())
        return AgentRunResult(tool_calls_seq=["x"], final_text_tail="", duration_seconds=0.0)


@pytest.fixture
def one_task_suite(tmp_path) -> Path:
    import json

    path = tmp_path / "one_task.jsonl"
    path.write_text(json.dumps({"task_id": "t1", "user_message": "go", "expected_tools": ["x"]}) + "\n")
    return path


def _cache_with_recorder(skill_path: Path, suite: Path, frontmatter: str = _FM, **kwargs):
    runner = _RecordingRunner()
    with patch("evolution.validation.hermes_runner.HermesAgentRunner", return_value=runner):
        cache = _maybe_build_closed_loop_cache_skill(
            skill_name="systematic_debugging",
            skill_path=skill_path,
            baseline_skill_body="baseline body text",
            frontmatter=frontmatter,
            suite_path=suite,
            saturation_threshold=0.95,
            min_iters=3,
            window_size=8,
            **kwargs,
        )
    return cache, runner


class TestArtifactFormatProvenance:
    """run_inputs marks skill runs whose closed-loop installs are whole files,
    so they can be told apart from earlier body-only runs."""

    def _run(self, tmp_path, monkeypatch, evolved_body, suite):
        from unittest.mock import MagicMock

        from tests.skills.test_evolve_skill_cl_aware_gate import (
            _healthy_report,
            _latest_gate_decision,
            _patch_stack,
            _run_evolve,
        )

        skills_root = tmp_path / "skills"
        (skills_root / "demo-skill").mkdir(parents=True)
        (skills_root / "demo-skill" / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
        )
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body=evolved_body,
            holdout_evolved_mean=0.5,
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.5, [0.5] * 10),
        ):
            _run_evolve(skill_dir=skills_root, extra_kwargs={"closed_loop_suite_path": suite})
        return _latest_gate_decision(tmp_path)

    def test_recorded_on_the_main_path(self, tmp_path, monkeypatch):
        payload = self._run(tmp_path, monkeypatch, "Do X carefully.", _SUITE_FIXTURE)
        assert payload["run_inputs"]["closed_loop_artifact_format"] == "whole_file"

    def test_recorded_on_an_early_reject(self, tmp_path, monkeypatch):
        payload = self._run(tmp_path, monkeypatch, "Do X.", _SUITE_FIXTURE)
        assert payload["reason"] == "unchanged_candidate"
        assert payload["run_inputs"]["closed_loop_artifact_format"] == "whole_file"

    def test_absent_without_a_suite(self, tmp_path, monkeypatch):
        payload = self._run(tmp_path, monkeypatch, "Do X carefully.", None)
        assert "closed_loop_artifact_format" not in payload["run_inputs"]


def _recorder(cache):
    calls: list[dict] = []

    def build(**kwargs):
        calls.append(kwargs)
        return cache if kwargs.get("suite_path") is not None else None

    return calls, build


class TestEvolveWiresTheRunFrontmatter:
    """The harness fakes the cache builder, so assert what evolve() passes it:
    a wrong frontmatter here would install the wrong file on every arm."""

    _FRONTMATTER = "name: demo-skill\ndescription: a test skill"

    def test_the_cache_gets_the_run_frontmatter(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        from tests.skills.test_evolve_skill_cl_aware_gate import (
            _healthy_report,
            _patch_stack,
            _run_evolve,
        )

        skills_root = tmp_path / "skills"
        (skills_root / "demo-skill").mkdir(parents=True)
        (skills_root / "demo-skill" / "SKILL.md").write_text(
            f"---\n{self._FRONTMATTER}\n---\n\nDo X.\n"
        )
        monkeypatch.chdir(tmp_path)
        calls, build = _recorder(MagicMock())
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body="Do X well.",
            holdout_evolved_mean=0.5,
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.5, [0.5] * 10),
        ), patch(
            "evolution.skills.evolve_skill._maybe_build_closed_loop_cache_skill", side_effect=build,
        ):
            _run_evolve(skill_dir=skills_root)

        assert calls and all(c["frontmatter"] == self._FRONTMATTER for c in calls)
        assert all(c["baseline_skill_body"] == "Do X." for c in calls)

    def test_both_compile_floor_caches_share_the_snapshot(self, tmp_path, monkeypatch):
        from tests.skills.test_evolve_skill_cl_aware_gate import (
            _fake_validation_report,
            _patch_stack,
            _run_evolve,
        )
        from tests.skills.test_evolve_skill_unchanged_candidate import (
            _compiled_floor,
            _floor_report,
        )
        from unittest.mock import MagicMock

        skills_root = tmp_path / "skills"
        (skills_root / "demo-skill").mkdir(parents=True)
        (skills_root / "demo-skill" / "SKILL.md").write_text(
            f"---\n{self._FRONTMATTER}\n---\n\nDo X.\n"
        )
        monkeypatch.chdir(tmp_path)
        cache = MagicMock()
        cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True] * 5 + [False] * 2,
            evolved_pass=[True] * 5 + [False] * 2,
        )
        calls, build = _recorder(cache)
        with _patch_stack(
            sat_report=_floor_report([1.0] * 7), fake_cache=cache, evolved_body="Do X well.",
        ), _compiled_floor(), patch(
            "evolution.skills.evolve_skill._maybe_build_closed_loop_cache_skill", side_effect=build,
        ):
            _run_evolve(skill_dir=skills_root, extra_kwargs={"compile_floor": True})

        assert len(calls) == 2
        assert all(c["frontmatter"] == self._FRONTMATTER for c in calls)

    def test_compile_floor_honours_pinned_suite(self, tmp_path, monkeypatch):
        import json
        from unittest.mock import MagicMock

        from tests.skills.test_evolve_skill_cl_aware_gate import (
            _patch_stack,
            _run_evolve,
        )
        from tests.skills.test_evolve_skill_unchanged_candidate import _floor_report

        skills_root = tmp_path / "skills"
        (skills_root / "demo-skill").mkdir(parents=True)
        (skills_root / "demo-skill" / "SKILL.md").write_text(
            f"---\n{self._FRONTMATTER}\n---\n\nDo X.\n"
        )
        suite = tmp_path / "pinned.jsonl"
        sides = ["train", "holdout", "train", "holdout", "train"]
        suite.write_text("".join(
            json.dumps({"task_id": f"t{i}", "user_message": "m", "expected_tools": ["Read"],
                        "split": side}) + "\n"
            for i, side in enumerate(sides)
        ))
        monkeypatch.chdir(tmp_path)
        cache = MagicMock()
        cache.force_run.return_value = _report_over(
            ["t1", "t3"], baseline_pass=[True] * 2, evolved_pass=[True] * 2,
        )
        _, build = _recorder(cache)
        floor_inputs = []

        def record_floor(train_tasks):
            floor_inputs.append([t.task_id for t in train_tasks])
            return ""

        with _patch_stack(
            sat_report=_floor_report([1.0] * 2), fake_cache=cache, evolved_body="Do X well.",
        ), patch(
            "evolution.validation.suite_compiler.compile_suite_floor", side_effect=record_floor,
        ), patch(
            "evolution.skills.evolve_skill._maybe_build_closed_loop_cache_skill", side_effect=build,
        ):
            _run_evolve(skill_dir=skills_root, extra_kwargs={
                "compile_floor": True, "closed_loop_suite_path": suite,
            })

        assert floor_inputs == [["t0", "t2", "t4"]]


_DEMO_SKILL = "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"


def _demo_skill_root(tmp_path: Path) -> Path:
    skills_root = tmp_path / "skills"
    (skills_root / "demo-skill").mkdir(parents=True)
    (skills_root / "demo-skill" / "SKILL.md").write_text(_DEMO_SKILL)
    return skills_root


def _write_suite(path: Path, n: int, sides: "list[str] | None" = None) -> Path:
    import json

    rows = []
    for i in range(n):
        row = {"task_id": f"t{i}", "user_message": "m", "expected_tools": ["Read"]}
        if sides is not None:
            row["split"] = sides[i]
        rows.append(json.dumps(row) + "\n")
    path.write_text("".join(rows))
    return path


def _expected_split(suite: Path):
    from evolution.validation.task import split_train_holdout

    return split_train_holdout(TaskSuite.from_jsonl(suite).tasks, holdout_ratio=0.2, seed=42)


def _report_over(task_ids: list[str], *, baseline_pass: list[bool], evolved_pass: list[bool]):
    """A gate report whose two arms list ``task_ids``."""
    import dataclasses

    from tests.skills.test_evolve_skill_cl_aware_gate import _fake_validation_report

    rpt = _fake_validation_report(baseline_pass=baseline_pass, evolved_pass=evolved_pass)

    def _rename(phase):
        return dataclasses.replace(phase, tasks=[
            dataclasses.replace(t, task_id=tid) for t, tid in zip(phase.tasks, task_ids)
        ])

    return dataclasses.replace(rpt, baseline=_rename(rpt.baseline), evolved=_rename(rpt.evolved))


def _gate_primary_sat_report(n_gate: int, **overrides):
    import dataclasses

    from tests.skills.test_evolve_skill_cl_aware_gate import _weak_signal_report

    return dataclasses.replace(
        _weak_signal_report(),
        closed_loop_per_example=[1.0] * n_gate, closed_loop_n=n_gate, **overrides,
    )


class TestGatePrimarySplit:
    """--closed-loop-gate-primary splits the suite as --compile-floor does: the
    gate scores a holdout cache GEPA never searched against."""

    def _run(self, tmp_path, *, cache, sat_report, extra_kwargs, extra_patches=()):
        import contextlib

        from tests.skills.test_evolve_skill_cl_aware_gate import _patch_stack, _run_evolve

        calls, build = _recorder(cache)
        with contextlib.ExitStack() as stack:
            stack.enter_context(_patch_stack(
                sat_report=sat_report, fake_cache=cache, evolved_body="Do X well.",
            ))
            stack.enter_context(patch(
                "evolution.skills.evolve_skill._maybe_build_closed_loop_cache_skill",
                side_effect=build,
            ))
            for p in extra_patches:
                stack.enter_context(p)
            _run_evolve(skill_dir=_demo_skill_root(tmp_path), extra_kwargs=extra_kwargs)
        return calls

    def _cache(self, ho, *, baseline_pass, evolved_pass, is_cached=False):
        from unittest.mock import MagicMock

        cache = MagicMock()
        cache.is_cached.return_value = is_cached
        cache.force_run.return_value = _report_over(
            [t.task_id for t in ho], baseline_pass=baseline_pass, evolved_pass=evolved_pass,
        )
        return cache

    def test_gate_primary_builds_holdout_and_train_caches(self, tmp_path, monkeypatch):
        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        tr, ho = _expected_split(suite)
        monkeypatch.chdir(tmp_path)
        cache = self._cache(ho, baseline_pass=[False] * len(ho), evolved_pass=[False] * len(ho))

        calls = self._run(
            tmp_path, cache=cache, sat_report=_gate_primary_sat_report(len(ho)),
            extra_kwargs={"closed_loop_gate_primary": True, "closed_loop_suite_path": suite},
        )

        assert len(calls) == 2
        assert [t.task_id for t in calls[0]["suite_override"].tasks] == [t.task_id for t in ho]
        assert [t.task_id for t in calls[1]["suite_override"].tasks] == [t.task_id for t in tr]

    def test_gate_primary_behavioral_examples_are_train_only(self, tmp_path, monkeypatch):
        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        tr, ho = _expected_split(suite)
        monkeypatch.chdir(tmp_path)
        cache = self._cache(ho, baseline_pass=[False] * len(ho), evolved_pass=[False] * len(ho))
        overrides = []

        def load(path, *, suite_override=None):
            overrides.append(suite_override)
            return []

        self._run(
            tmp_path, cache=cache, sat_report=_gate_primary_sat_report(len(ho)),
            extra_kwargs={
                "closed_loop_gate_primary": True, "closed_loop_suite_path": suite,
                "closed_loop_mode": "trainset",
            },
            extra_patches=[patch(
                "evolution.skills.evolve_skill._load_behavioral_examples_from_suite",
                side_effect=load,
            )],
        )

        assert len(overrides) == 1
        assert [t.task_id for t in overrides[0].tasks] == [t.task_id for t in tr]

    def test_gate_primary_payload_scope_and_disclosure(self, tmp_path, monkeypatch, capsys):
        from evolution.core.quality_gate import cl_null_false_pass
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        tr, ho = _expected_split(suite)
        monkeypatch.chdir(tmp_path)
        cache = self._cache(ho, baseline_pass=[False] * len(ho), evolved_pass=[True] * len(ho))

        self._run(
            tmp_path, cache=cache, sat_report=_gate_primary_sat_report(len(ho)),
            extra_kwargs={"closed_loop_gate_primary": True, "closed_loop_suite_path": suite},
        )

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        assert payload["closed_loop_gate_scope"] == {
            "split": "holdout", "n_gate_tasks": len(ho), "n_train_tasks": len(tr),
            "holdout_ratio": 0.2,
        }
        assert payload["evolved_cl_draw_provenance"] == "fresh_gate_draw"
        assert payload["cl_gate_null_false_pass"]["rate"] == cl_null_false_pass(
            len(ho), payload["cl_required_gain"]
        )
        assert payload["holdout_looks"]["surfaces"]["closed_loop"]["n"] == len(ho)
        assert "CL-primary gate null false-pass" in capsys.readouterr().out

    def test_gate_primary_sanity_record_matches_gate(self, tmp_path, monkeypatch):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        monkeypatch.chdir(tmp_path)
        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        _, ho = _expected_split(suite)
        cache = self._cache(ho, baseline_pass=[False] * len(ho), evolved_pass=[True] * len(ho))

        self._run(
            tmp_path, cache=cache, sat_report=_gate_primary_sat_report(len(ho)),
            extra_kwargs={"closed_loop_gate_primary": True, "closed_loop_suite_path": suite},
            extra_patches=[patch(
                "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
                return_value=(0.70, [0.70] * 10),
            )],
        )

        payload = _latest_gate_decision(tmp_path)
        sanity = payload["synthetic_sanity_check"]
        assert payload["decision"] == "deploy"
        assert sanity["neutralized"] is True
        assert sanity["passed"] is True
        assert sanity["evolved_mean"] == pytest.approx(0.70)
        assert sanity["baseline_mean"] == pytest.approx(0.95)

    def test_gate_report_over_other_tasks_raises(self, tmp_path, monkeypatch):
        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        tr, ho = _expected_split(suite)
        monkeypatch.chdir(tmp_path)
        cache = self._cache(tr, baseline_pass=[False] * len(tr), evolved_pass=[True] * len(tr))

        with pytest.raises(ValueError, match="gate report tasks differ"):
            self._run(
                tmp_path, cache=cache, sat_report=_gate_primary_sat_report(len(ho)),
                extra_kwargs={"closed_loop_gate_primary": True, "closed_loop_suite_path": suite},
            )

    def test_pinned_suite_records_no_holdout_ratio(self, tmp_path, monkeypatch):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        suite = _write_suite(
            tmp_path / "pinned.jsonl", 5, sides=["train", "holdout", "train", "holdout", "train"],
        )
        monkeypatch.chdir(tmp_path)
        ho = TaskSuite.from_jsonl(suite).tasks[1::2]
        cache = self._cache(ho, baseline_pass=[False] * 2, evolved_pass=[False] * 2)

        self._run(
            tmp_path, cache=cache, sat_report=_gate_primary_sat_report(2),
            extra_kwargs={"closed_loop_gate_primary": True, "closed_loop_suite_path": suite},
        )

        assert _latest_gate_decision(tmp_path)["closed_loop_gate_scope"] == {
            "split": "holdout", "n_gate_tasks": 2, "n_train_tasks": 3, "holdout_ratio": None,
        }

    def test_gate_primary_without_preflight_is_refused(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        from tests.skills.test_evolve_skill_cl_aware_gate import _fake_skill_dataset

        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        monkeypatch.chdir(tmp_path)
        builder = MagicMock()
        builder.return_value.generate.return_value = _fake_skill_dataset()

        with pytest.raises(ValueError, match="--no-saturation-check"):
            self._run(
                tmp_path, cache=MagicMock(), sat_report=_gate_primary_sat_report(1),
                extra_kwargs={
                    "closed_loop_gate_primary": True, "closed_loop_suite_path": suite,
                    "skip_saturation_check": True,
                },
                extra_patches=[patch(
                    "evolution.skills.evolve_skill.SyntheticDatasetBuilder", builder,
                )],
            )

        builder.assert_not_called()

    def test_band_path_without_gate_primary_keeps_one_cache(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        from tests.skills.test_evolve_skill_cl_aware_gate import (
            _fake_validation_report,
            _latest_gate_decision,
            _weak_signal_report,
        )

        monkeypatch.chdir(tmp_path)
        cache = MagicMock()
        cache.is_cached.return_value = False
        cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True] + [False] * 6, evolved_pass=[True] + [False] * 6,
        )

        calls = self._run(tmp_path, cache=cache, sat_report=_weak_signal_report(), extra_kwargs={})

        assert len(calls) == 1
        payload = _latest_gate_decision(tmp_path)
        assert payload["decision_signal"] == "closed_loop"
        assert payload["closed_loop_gate_scope"]["split"] == "whole_suite"

    def test_gate_primary_preflight_cache_hit_label(self, tmp_path, monkeypatch):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        _, ho = _expected_split(suite)
        monkeypatch.chdir(tmp_path)
        cache = self._cache(
            ho, baseline_pass=[False] * len(ho), evolved_pass=[False] * len(ho), is_cached=True,
        )

        self._run(
            tmp_path, cache=cache, sat_report=_gate_primary_sat_report(len(ho)),
            extra_kwargs={"closed_loop_gate_primary": True, "closed_loop_suite_path": suite},
        )

        assert _latest_gate_decision(tmp_path)["evolved_cl_draw_provenance"] == (
            "cache_hit_of_preflight_draw"
        )

    def test_gate_primary_needs_two_tasks(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        from tests.skills.test_evolve_skill_cl_aware_gate import _fake_skill_dataset

        suite = _write_suite(tmp_path / "one.jsonl", 1)
        monkeypatch.chdir(tmp_path)
        builder = MagicMock()
        builder.return_value.generate.return_value = _fake_skill_dataset()

        with pytest.raises(ValueError, match="at least 2 closed-loop tasks"):
            self._run(
                tmp_path, cache=MagicMock(), sat_report=_gate_primary_sat_report(1),
                extra_kwargs={"closed_loop_gate_primary": True, "closed_loop_suite_path": suite},
                extra_patches=[patch(
                    "evolution.skills.evolve_skill.SyntheticDatasetBuilder", builder,
                )],
            )

        builder.assert_not_called()

    def test_gate_primary_with_compile_floor_splits_once(self, tmp_path, monkeypatch):
        from tests.skills.test_evolve_skill_unchanged_candidate import _floor_report

        suite = _write_suite(
            tmp_path / "pinned.jsonl", 5, sides=["train", "holdout", "train", "holdout", "train"],
        )
        monkeypatch.chdir(tmp_path)
        cache = self._cache(
            TaskSuite.from_jsonl(suite).tasks[1::2],
            baseline_pass=[True] * 2, evolved_pass=[True] * 2,
        )
        floor_inputs = []

        def record_floor(train_tasks):
            floor_inputs.append([t.task_id for t in train_tasks])
            return ""

        calls = self._run(
            tmp_path, cache=cache, sat_report=_floor_report([1.0] * 2),
            extra_kwargs={
                "closed_loop_gate_primary": True, "compile_floor": True,
                "closed_loop_suite_path": suite,
            },
            extra_patches=[patch(
                "evolution.validation.suite_compiler.compile_suite_floor", side_effect=record_floor,
            )],
        )

        assert len(calls) == 2
        assert [t.task_id for t in calls[0]["suite_override"].tasks] == ["t1", "t3"]
        assert [t.task_id for t in calls[1]["suite_override"].tasks] == ["t0", "t2", "t4"]
        assert floor_inputs == [["t0", "t2", "t4"]]

    def _noise_run(self, tmp_path, monkeypatch, sidecar_for, *, gate_model=None, reps=1):
        """A CL-primary gate-primary run under --noise-aware-gate whose sidecar
        loader returns ``sidecar_for(suite_path)`` and whose gate runner runs
        ``gate_model`` at ``reps``; returns (payload, suite sha)."""
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        _, ho = _expected_split(suite)
        monkeypatch.chdir(tmp_path)
        cache = self._cache(ho, baseline_pass=[False] * len(ho), evolved_pass=[True] * len(ho))
        cache.reps = reps
        cache.agent_model = gate_model

        self._run(
            tmp_path, cache=cache, sat_report=_gate_primary_sat_report(len(ho)),
            extra_kwargs={
                "closed_loop_gate_primary": True, "closed_loop_suite_path": suite,
                "noise_aware_gate": True, "closed_loop_agent_model": None,
            },
            extra_patches=[patch(
                "evolution.validation.noise_calibration.load_noise_sidecar",
                side_effect=sidecar_for,
            )],
        )
        return _latest_gate_decision(tmp_path), TaskSuite.from_jsonl(suite).sha256

    @staticmethod
    def _sidecar(**overrides):
        sidecar = {
            "per_task_flip": {f"t{i}": 0.5 for i in range(5)}, "mean_per_task_flip": 0.5,
            "is_degenerate": False, "reps": 1, "runs": 4,
        }
        sidecar.update(overrides)
        return sidecar

    def test_stale_sidecar_floor_ignored_and_recorded(self, tmp_path, monkeypatch, capsys):
        payload, sha = self._noise_run(
            tmp_path, monkeypatch, lambda p: self._sidecar(suite_sha256="0" * 64),
        )

        reason = f"measured on suite {'0' * 12}, gate runs suite {sha[:12]}"
        assert payload["noise_floor_ignored_reason"] == reason
        assert payload["cl_noise_floor_passes"] == 0.0
        assert (
            f"⚠ noise sidecar ignored ({reason}); the CL-primary gate uses the +1 rule"
            in " ".join(capsys.readouterr().out.split())
        )

    def test_absent_sidecar_reason_recorded(self, tmp_path, monkeypatch):
        payload, _ = self._noise_run(tmp_path, monkeypatch, lambda p: None)

        assert payload["noise_floor_ignored_reason"] == "no suite.jsonl.noise.json sidecar"
        assert payload["cl_noise_floor_passes"] == 0.0

    def test_sidecar_model_checked_against_the_model_the_gate_runs(
        self, tmp_path, monkeypatch,
    ):
        payload, _ = self._noise_run(
            tmp_path, monkeypatch,
            lambda p: self._sidecar(
                agent_model="haiku", suite_sha256=TaskSuite.from_jsonl(p).sha256,
            ),
            gate_model="sonnet",
        )

        assert payload["noise_floor_ignored_reason"] == (
            "measured on agent model 'haiku', gate runs 'sonnet'"
        )
        assert payload["cl_noise_floor_passes"] == 0.0

    def test_sidecar_reps_checked_against_the_reps_the_gate_runs(
        self, tmp_path, monkeypatch,
    ):
        payload, _ = self._noise_run(
            tmp_path, monkeypatch,
            lambda p: self._sidecar(reps=1, suite_sha256=TaskSuite.from_jsonl(p).sha256),
            reps=3,
        )

        assert payload["noise_floor_ignored_reason"] == "measured at reps=1, gate runs reps=3"
        assert payload["cl_noise_floor_passes"] == 0.0

    def test_degenerate_sidecar_reason_recorded(self, tmp_path, monkeypatch):
        payload, _ = self._noise_run(
            tmp_path, monkeypatch,
            lambda p: self._sidecar(
                is_degenerate=True, suite_sha256=TaskSuite.from_jsonl(p).sha256,
            ),
        )

        assert payload["noise_floor_ignored_reason"] == (
            "degenerate: the A/A probe mostly abstained"
        )
        assert payload["cl_noise_floor_passes"] == 0.0

    def test_exact_integer_floor_rejects_plus_one(self, tmp_path, monkeypatch):
        import json

        from evolution.validation.noise_calibration import noise_sidecar_path
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_run_dir
        from tests.validation.test_noise_calibration import FLIPS_SUMMING_TO_ONE

        suite = _write_suite(
            tmp_path / "suite.jsonl", 8, sides=["train", "train"] + ["holdout"] * 6,
        )
        ho = TaskSuite.from_jsonl(suite).tasks[2:]
        assert [t.task_id for t in ho] == [f"t{i}" for i in range(2, 8)]
        noise_sidecar_path(suite).write_text(json.dumps({
            "per_task_flip": dict(zip([t.task_id for t in ho], FLIPS_SUMMING_TO_ONE)),
            "is_degenerate": False, "runs": 3, "reps": 1,
            "suite_sha256": TaskSuite.from_jsonl(suite).sha256,
        }))
        monkeypatch.chdir(tmp_path)
        cache = self._cache(ho, baseline_pass=[False] * 6, evolved_pass=[True] + [False] * 5)
        cache.reps = 1
        cache.agent_model = None

        self._run(
            tmp_path, cache=cache, sat_report=_gate_primary_sat_report(6),
            extra_kwargs={
                "closed_loop_gate_primary": True, "closed_loop_suite_path": suite,
                "noise_aware_gate": True,
            },
        )

        payload = json.loads((_latest_run_dir(tmp_path) / "gate_decision.json").read_text())
        assert payload["decision"] == "reject"
        assert payload["cl_required_gain"] == 2
        assert payload["cl_noise_floor_passes"] == 1.0


@pytest.mark.parametrize("band", ["healthy", "no_headroom", "uniform_failure", "weak_signal"])
class TestGatePrimaryDataFlow:
    """Under gate-primary every band routes to the CL-primary gate; GEPA's
    search sees only the train split and the gate only the holdout."""

    def _run(
        self, tmp_path, monkeypatch, band, *,
        gate_baseline_pass=None, gate_evolved_pass=None,
        sat_overrides=None, extra_kwargs=None, extra_patches=(),
    ):
        import contextlib
        import dataclasses
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import evolution.skills.evolve_skill as evolve_skill_mod
        from tests.skills.test_evolve_skill_cl_aware_gate import (
            _make_fake_gepa,
            _patch_stack,
            _run_evolve,
            _weak_signal_report,
        )

        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        tr, ho = _expected_split(suite)
        monkeypatch.chdir(tmp_path)
        n = len(ho)

        gate_cache, metric_cache = MagicMock(name="gate_cache"), MagicMock(name="metric_cache")
        for c in (gate_cache, metric_cache):
            c.is_cached.return_value = False
        gate_cache.reps = 1
        gate_cache.agent_model = None
        gate_cache.force_run.return_value = _report_over(
            [t.task_id for t in ho],
            baseline_pass=gate_baseline_pass or [False] * n,
            evolved_pass=gate_evolved_pass or [False] * n,
        )
        built = iter([gate_cache, metric_cache])
        calls: list[dict] = []

        def build(**kwargs):
            calls.append(kwargs)
            return next(built)

        sat_report = dataclasses.replace(
            _weak_signal_report(), band=band,
            closed_loop_per_example=[1.0] * n, closed_loop_n=n, **(sat_overrides or {}),
        )
        preflight_kwargs: dict = {}

        def preflight(**kwargs):
            preflight_kwargs.update(kwargs)
            return sat_report

        gepa: dict = {}
        _BaseGEPA = _make_fake_gepa("Do X well.")

        class _CapturingGEPA(_BaseGEPA):
            def compile(self, baseline_module, *, trainset, valset):
                gepa["trainset"], gepa["valset"] = list(trainset), list(valset)
                return super().compile(baseline_module, trainset=trainset, valset=valset)

        kwargs = {
            "closed_loop_gate_primary": True, "closed_loop_suite_path": suite,
            "closed_loop_mode": "trainset", "closed_loop_in_valset": True,
        }
        kwargs.update(extra_kwargs or {})
        with contextlib.ExitStack() as stack:
            stack.enter_context(_patch_stack(
                sat_report=sat_report, fake_cache=gate_cache, evolved_body="Do X well.",
            ))
            stack.enter_context(patch(
                "evolution.skills.evolve_skill._maybe_build_closed_loop_cache_skill",
                side_effect=build,
            ))
            stack.enter_context(patch(
                "evolution.skills.evolve_skill.saturation_preflight", side_effect=preflight,
            ))
            stack.enter_context(patch(
                "evolution.skills.evolve_skill.dspy.GEPA", new=_CapturingGEPA,
            ))
            metric_mock = stack.enter_context(patch(
                "evolution.skills.evolve_skill.make_skill_fitness_metric",
                wraps=evolve_skill_mod.make_skill_fitness_metric,
            ))
            for p in extra_patches:
                stack.enter_context(p)
            _run_evolve(skill_dir=_demo_skill_root(tmp_path), extra_kwargs=kwargs)

        return SimpleNamespace(
            tr=tr, ho=ho, calls=calls, gate_cache=gate_cache, metric_cache=metric_cache,
            metric_kwargs=metric_mock.call_args.kwargs, preflight_kwargs=preflight_kwargs,
            gepa=gepa, suite=suite,
        )

    def test_train_only_into_search_holdout_only_into_gate(self, tmp_path, monkeypatch, band):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        r = self._run(tmp_path, monkeypatch, band)
        tr, ho = r.tr, r.ho

        def ids(s):
            return [t.task_id for t in s.tasks]

        def cl_ids(xs):
            return sorted(
                x.closed_loop_task_id for x in xs if getattr(x, "closed_loop_task_id", None)
            )

        assert ids(r.calls[0]["suite_override"]) == [t.task_id for t in ho]
        assert ids(r.calls[1]["suite_override"]) == [t.task_id for t in tr]
        assert r.metric_kwargs["closed_loop_cache"] is r.metric_cache
        assert r.preflight_kwargs["closed_loop_cache"] is r.gate_cache
        assert cl_ids(r.gepa["trainset"]) == sorted(t.task_id for t in tr)
        assert cl_ids(r.gepa["valset"]) == sorted(t.task_id for t in tr)
        r.gate_cache.force_run.assert_called_once()
        r.metric_cache.force_run.assert_not_called()
        assert set(cl_ids(r.gepa["trainset"]) + cl_ids(r.gepa["valset"])).isdisjoint(
            t.task_id for t in ho
        )
        payload = _latest_gate_decision(tmp_path)
        assert payload["decision_signal"] == "closed_loop"
        assert (payload["evolved_cl_draw_provenance"], payload["baseline_cl_pairing"]) == (
            "fresh_gate_draw", "gate_paired",
        )
        # The pre-flight passed every gate task; the paired gate draw passed none.
        assert payload["baseline_closed_loop_per_example"] == [0.0] * len(ho)
        assert payload["cl_tasks_gained"] == 0

    def test_floor_compares_against_its_own_draw(self, tmp_path, monkeypatch, band):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        floor_inputs: list = []

        def compile_floor(train_tasks):
            floor_inputs.append([t.task_id for t in train_tasks])
            return "FLOOR"

        suite_tasks = _expected_split(_write_suite(tmp_path / "suite.jsonl", 5))
        n = len(suite_tasks[1])
        r = self._run(
            tmp_path, monkeypatch, band,
            sat_overrides={
                "floor_per_example": [1.0] * n, "floor_baseline_per_example": [0.0] * n,
            },
            extra_kwargs={"compile_floor": True},
            extra_patches=[
                patch(
                    "evolution.validation.suite_compiler.compile_suite_floor",
                    side_effect=compile_floor,
                ),
                patch("evolution.validation.suite_compiler.assert_no_holdout_leakage"),
            ],
        )

        payload = _latest_gate_decision(tmp_path)
        assert payload["cl_tasks_gained"] == 0
        assert payload["deployed_artifact"] == "compiled_floor"
        assert payload["floor_fallback"]["baseline_cl_passes"] == 0
        assert floor_inputs == [[t.task_id for t in r.tr]]

    def test_noise_floor_counts_gate_tasks_only(self, tmp_path, monkeypatch, band):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        sidecar = {
            "per_task_flip": {f"t{i}": 0.5 for i in range(5)},
            "mean_per_task_flip": 0.5,
            "is_degenerate": False,
        }
        r = self._run(
            tmp_path, monkeypatch, band,
            extra_kwargs={"noise_aware_gate": True},
            extra_patches=[patch(
                "evolution.validation.noise_calibration.load_noise_sidecar",
                side_effect=lambda p: {
                    **sidecar, "suite_sha256": TaskSuite.from_jsonl(p).sha256,
                    "reps": 1, "runs": 4,
                },
            )],
        )

        payload = _latest_gate_decision(tmp_path)
        assert payload["cl_noise_floor_passes"] == 0.5 * len(r.ho)
        assert "noise_floor_ignored_reason" not in payload

    def test_gate_tasks_missing_from_the_sidecar_are_recorded(
        self, tmp_path, monkeypatch, band, capsys,
    ):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        suite = _write_suite(tmp_path / "suite.jsonl", 5)
        _, ho = _expected_split(suite)
        missing = ho[0].task_id
        sidecar = {
            "per_task_flip": {f"t{i}": 0.5 for i in range(5) if f"t{i}" != missing},
            "mean_per_task_flip": 0.5,
            "is_degenerate": False,
        }
        self._run(
            tmp_path, monkeypatch, band,
            extra_kwargs={"noise_aware_gate": True},
            extra_patches=[patch(
                "evolution.validation.noise_calibration.load_noise_sidecar",
                side_effect=lambda p: {
                    **sidecar, "suite_sha256": TaskSuite.from_jsonl(p).sha256,
                    "reps": 1, "runs": 4,
                },
            )],
        )

        payload = _latest_gate_decision(tmp_path)
        assert payload["noise_floor_missing_task_ids"] == [missing]
        assert "missing from the noise sidecar" in " ".join(capsys.readouterr().out.split())

    def test_no_missing_ids_key_when_the_sidecar_covers_the_gate(
        self, tmp_path, monkeypatch, band,
    ):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision

        sidecar = {
            "per_task_flip": {f"t{i}": 0.5 for i in range(5)},
            "mean_per_task_flip": 0.5,
            "is_degenerate": False,
        }
        self._run(
            tmp_path, monkeypatch, band,
            extra_kwargs={"noise_aware_gate": True},
            extra_patches=[patch(
                "evolution.validation.noise_calibration.load_noise_sidecar",
                side_effect=lambda p: {
                    **sidecar, "suite_sha256": TaskSuite.from_jsonl(p).sha256,
                    "reps": 1, "runs": 4,
                },
            )],
        )

        assert "noise_floor_missing_task_ids" not in _latest_gate_decision(tmp_path)


class TestSaturationLedgerFormat:
    def test_skill_runs_with_a_suite_mark_the_ledger_row(self, tmp_path, monkeypatch):
        import json
        from unittest.mock import MagicMock

        from tests.skills.test_evolve_skill_cl_aware_gate import (
            _healthy_report,
            _patch_stack,
            _run_evolve,
        )

        skills_root = tmp_path / "skills"
        (skills_root / "demo-skill").mkdir(parents=True)
        (skills_root / "demo-skill" / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
        )
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body="Do X well.",
            holdout_evolved_mean=0.5,
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.5, [0.5] * 10),
        ):
            _run_evolve(skill_dir=skills_root)

        rows = [json.loads(line) for line in
                (tmp_path / "output" / "saturation_ledger.jsonl").read_text().splitlines()]
        assert rows[-1]["closed_loop_artifact_format"] == "whole_file"


class TestWholeFileDelivery:
    def test_force_run_installs_whole_files_for_both_arms(self, fake_skill_path, one_task_suite):
        from evolution.skills.skill_module import reassemble_skill

        cache, runner = _cache_with_recorder(fake_skill_path, one_task_suite)
        cache.force_run("candidate body")
        assert runner.seen == [
            reassemble_skill(_FM, "baseline body text"),
            reassemble_skill(_FM, "candidate body"),
        ]

    def test_get_or_run_installs_whole_files(self, fake_skill_path, one_task_suite):
        from evolution.skills.skill_module import reassemble_skill

        cache, runner = _cache_with_recorder(fake_skill_path, one_task_suite, gate_mode="always")
        assert cache.get_or_run("candidate body") is not None
        assert runner.seen[-1] == reassemble_skill(_FM, "candidate body")

    def test_a_mimicked_frontmatter_installs_as_body_text(self, fake_skill_path, one_task_suite):
        cache, runner = _cache_with_recorder(fake_skill_path, one_task_suite)
        mimic = "---\nname: fake\n---\n\nreal body"
        cache.force_run(mimic)
        assert runner.seen[-1] == f"---\n{_FM}\n---\n\n{mimic}\n"

    def test_the_floor_probe_text_carries_the_frontmatter(self, fake_skill_path, one_task_suite):
        from evolution.skills.skill_module import reassemble_skill

        cache, runner = _cache_with_recorder(fake_skill_path, one_task_suite)
        floor = "baseline body text\n\nAlways do X."
        cache.force_run(floor)
        assert runner.seen[-1] == reassemble_skill(_FM, floor)

    def test_the_staged_copy_is_restored_after_the_run(self, fake_skill_path, one_task_suite):
        cache, _ = _cache_with_recorder(fake_skill_path, one_task_suite)
        target = cache._validator.installer.target_path
        staged_before = target.read_bytes()
        cache.force_run("candidate body")
        assert target.read_bytes() == staged_before

    def test_the_cache_key_is_still_the_body(self, fake_skill_path, one_task_suite):
        cache, _ = _cache_with_recorder(fake_skill_path, one_task_suite)
        cache.force_run("candidate body")
        assert cache.is_cached("candidate body")

    def test_the_run_snapshot_wins_over_a_later_edit_of_the_file(self, fake_skill_path, one_task_suite):
        cache, runner = _cache_with_recorder(fake_skill_path, one_task_suite)
        fake_skill_path.write_text("---\nname: edited\n---\n\nnew body\n")
        cache.force_run("candidate body")
        assert runner.seen[-1].startswith(f"---\n{_FM}\n---\n")

    def test_a_source_without_frontmatter_installs_as_deploy_would(self, fake_skill_path, one_task_suite):
        from evolution.skills.skill_module import reassemble_skill

        cache, runner = _cache_with_recorder(fake_skill_path, one_task_suite, frontmatter="")
        cache.force_run("candidate body")
        assert runner.seen[-1] == reassemble_skill("", "candidate body")

    def test_frontmatter_is_required(self, fake_skill_path):
        with pytest.raises(TypeError):
            _maybe_build_closed_loop_cache_skill(  # type: ignore[call-arg]
                skill_name="systematic_debugging", skill_path=fake_skill_path,
                baseline_skill_body="b", suite_path=None,
                saturation_threshold=0.95, min_iters=3, window_size=8,
            )

    def test_the_claude_plugin_staging_keeps_the_frontmatter(self, fake_skill_path, tmp_path):
        from evolution.skills.evolve_skill import _skill_artifact_writer
        from evolution.validation.artifact_installer import SkillFileInstaller
        from evolution.validation.claude_runner import ClaudeCodeAgentRunner

        workdir = tmp_path / "work"
        workdir.mkdir()
        installer = SkillFileInstaller(
            skill_source_path=fake_skill_path, skill_name="systematic_debugging", workdir=workdir,
        )
        artifact = tmp_path / "candidate.md"
        _skill_artifact_writer(_FM)("candidate body", artifact)
        installer.install(artifact)
        home = tmp_path / "home"
        home.mkdir()
        plugin = ClaudeCodeAgentRunner(require_sandbox=False)._stage_skill_plugin(home, installer.skills_src)
        staged = (plugin / "skills" / "systematic_debugging" / "SKILL.md").read_text()
        assert staged.startswith(f"---\n{_FM}\n---\n")


class TestGatePrimaryCliBoundary:
    def _invoke(self, tmp_path, n_tasks, *extra):
        from click.testing import CliRunner

        from evolution.skills.evolve_skill import main

        suite = _write_suite(tmp_path / "suite.jsonl", n_tasks)
        with patch("evolution.skills.evolve_skill.evolve") as ev:
            result = CliRunner().invoke(main, [
                "--skill", "x", "--closed-loop-during-evolution", str(suite),
                "--closed-loop-gate-primary", *extra,
            ])
        return result, ev

    def test_one_task_suite_is_a_usage_error(self, tmp_path):
        result, ev = self._invoke(tmp_path, 1)
        assert result.exit_code == 2, result.output
        assert "needs at least 2 closed-loop tasks (got 1)" in " ".join(result.output.split())
        ev.assert_not_called()

    def test_skipped_preflight_is_a_usage_error(self, tmp_path):
        result, ev = self._invoke(tmp_path, 5, "--no-saturation-check")
        assert result.exit_code == 2, result.output
        assert "--no-saturation-check" in result.output
        ev.assert_not_called()

    def test_valid_gate_primary_reaches_evolve(self, tmp_path):
        result, ev = self._invoke(tmp_path, 5)
        assert result.exit_code == 0, result.output
        assert ev.call_args.kwargs["closed_loop_gate_primary"] is True
