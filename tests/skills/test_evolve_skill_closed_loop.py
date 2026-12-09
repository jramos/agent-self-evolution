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


class TestEvolveWiresTheRunFrontmatter:
    """The harness fakes the cache builder, so assert what evolve() passes it:
    a wrong frontmatter here would install the wrong file on every arm."""

    _FRONTMATTER = "name: demo-skill\ndescription: a test skill"

    def _recorder(self, cache):
        calls: list[dict] = []

        def build(**kwargs):
            calls.append(kwargs)
            return cache if kwargs.get("suite_path") is not None else None

        return calls, build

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
        calls, build = self._recorder(MagicMock())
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
        calls, build = self._recorder(cache)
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
            _fake_validation_report,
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
        cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True] * 2, evolved_pass=[True] * 2,
        )
        _, build = self._recorder(cache)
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
