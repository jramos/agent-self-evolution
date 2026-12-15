"""With --closed-loop-regression-guard, a skill candidate that would deploy is
rejected when it fails every rep of a closed-loop task the baseline passes
every rep. Reuses the real ``evolve()`` harness; the guard's validator is
replaced with a fake that returns chosen per-task rep counts.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.core.lm_timing_callback import COST_LEDGER, CostCeilingExceeded
from evolution.skills.evolve_skill import evolve, main
from evolution.skills.skill_module import reassemble_skill
from evolution.validation.report import PhaseResult, TaskResult, ValidationReport, WinLoss
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _BASELINE_BODY,
    _BASELINE_RAW,
    _SKILL_FRONTMATTER,
    _fake_validation_report,
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _patch_stack,
    _run_evolve,
    _weak_signal_report,
    skill_dir,  # noqa: F401 — pytest fixture, used by name
)
from tests.skills.test_evolve_skill_unchanged_candidate import (
    _FLOOR_TEXT,
    _compiled_floor,
    _floor_report,
)

_EVOLVED = "Do X carefully."


def _phase(counts: dict[str, tuple[int, int]]) -> PhaseResult:
    tasks = [
        TaskResult(task_id=tid, passed=s > 0 and p / s >= 0.5, abstained=s == 0,
                   tool_calls_seq=[], duration_seconds=0.1,
                   pass_rate=(p / s) if s else 0.0, n_passed=p, n_scored=s)
        for tid, (p, s) in counts.items()
    ]
    passed = sum(1 for t in tasks if t.passed)
    return PhaseResult(pass_rate=passed / max(1, len(tasks)), n_passed=passed,
                       n_failed=len(tasks) - passed, n_abstained=0, tasks=tasks)


class _FakeGuardValidator:
    def __init__(self, baseline: dict, candidate: dict, error: Optional[BaseException] = None,
                 agent_cost: float = 0.0):
        self.baseline, self.candidate, self.error = baseline, candidate, error
        self.agent_cost = agent_cost
        self.calls: list[dict] = []

    def validate(self, inputs):
        self.calls.append({
            "baseline": inputs.baseline_artifact.read_text(),
            "candidate": inputs.evolved_artifact.read_text(),
            "n_tasks": len(inputs.suite.tasks),
        })
        if self.agent_cost:
            COST_LEDGER.record_agent_cost(self.agent_cost)
        if self.error is not None:
            raise self.error
        return ValidationReport(
            schema_version="1", tool="t", task_suite_path="s", task_suite_sha256="sha",
            baseline=_phase(self.baseline), evolved=_phase(self.candidate),
            delta=WinLoss(0, 0, 0, 0.0), decision="pass", decision_reasons=[],
        )


@pytest.fixture
def suite_file(tmp_path: Path) -> Path:
    path = tmp_path / "suite.jsonl"
    path.write_text("\n".join(json.dumps({
        "task_id": tid, "user_message": "do it", "test_command": "true",
    }) for tid in ("t1", "t2")) + "\n")
    return path


def _guard(fake: _FakeGuardValidator):
    return patch(
        "evolution.skills.evolve_skill._build_closed_loop_validator_skill",
        return_value=fake,
    )


def _run_healthy(skills_root: Path, suite: Path, fake: _FakeGuardValidator, *,
                 evolved_mean: float = 0.5, flag: Optional[bool] = True, body: str = _EVOLVED,
                 **extra_kwargs) -> None:
    with _patch_stack(
        sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body=body,
        holdout_evolved_mean=evolved_mean,
    ), patch(
        "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
        return_value=(evolved_mean, [evolved_mean] * 10),
    ), _guard(fake):
        _run_evolve(skill_dir=skills_root, extra_kwargs={
            "closed_loop_suite_path": suite, "regression_guard": flag, **extra_kwargs,
        })


_HELD = {"t1": (3, 3), "t2": (3, 3)}


class TestHealthyBand:
    def test_losing_a_guard_rejects(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, {"t1": (0, 3), "t2": (3, 3)})
        _run_healthy(skill_dir, suite_file, fake)

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("reject", "regression_guard")
        assert payload["regression_guard"]["vetoing"] == ["t1"]
        assert payload["regression_guard"]["ran"] is True
        run_dir = _latest_run_dir(tmp_path)
        assert (run_dir / "evolved_FAILED.md").exists()
        assert not (run_dir / "evolved_skill.md").exists()
        assert payload["regression_guard"]["artifact"] == "evolved"

    def test_both_arms_are_full_skill_files_with_frontmatter(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, _HELD)
        _run_healthy(skill_dir, suite_file, fake)

        call = fake.calls[0]
        assert call["baseline"] == _BASELINE_RAW
        assert call["candidate"].startswith(f"---\n{_SKILL_FRONTMATTER}\n---\n")
        assert call["candidate"] == (_latest_run_dir(tmp_path) / "evolved_skill.md").read_text()

    def test_a_guard_crash_writes_an_aborted_decision(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, _HELD, error=RuntimeError("sandbox unavailable"))
        _run_healthy(skill_dir, suite_file, fake)

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("aborted", "regression_guard_failed")
        assert "sandbox unavailable" in payload["regression_guard_exception"]
        assert payload["run_inputs"]["regression_guard_reps"] == 3
        run_dir = _latest_run_dir(tmp_path)
        assert (run_dir / "evolved_FAILED.md").exists()
        assert not (run_dir / "evolved_skill.md").exists()

    def test_a_guard_that_tested_nothing_warns_instead_of_passing(self, skill_dir, suite_file, tmp_path, monkeypatch, capsys):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(
            {"t1": (2, 3), "t2": (2, 3)}, {"t1": (0, 0), "t2": (0, 0)},
        ))

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        out = " ".join(capsys.readouterr().out.split())
        assert "✓ regression_guard" not in out
        assert "did not test this candidate" in out

    def test_the_validator_gets_the_configured_reps_and_agent(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        builder = MagicMock(return_value=_FakeGuardValidator(_HELD, {"t1": (5, 5), "t2": (5, 5)}))
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body=_EVOLVED,
            holdout_evolved_mean=0.5,
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.5, [0.5] * 10),
        ), patch("evolution.skills.evolve_skill._build_closed_loop_validator_skill", builder):
            _run_evolve(skill_dir=skill_dir, extra_kwargs={
                "closed_loop_suite_path": suite_file, "regression_guard": True,
                "regression_guard_reps": 5, "closed_loop_agent_backend": "claude",
                "closed_loop_task_timeout_seconds": 77,
            })

        kwargs = builder.call_args.kwargs
        assert kwargs["reps"] == 5
        assert kwargs["agent_backend"] == "claude"
        assert kwargs["agent_model"] == "openai/gpt-5-mini"
        assert kwargs["agent_timeout_seconds"] == 77
        assert kwargs["workdir"].name.startswith("cl_guard_workdir_")

    def test_held_guards_deploy(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, _HELD))

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        assert payload["regression_guard"]["guards"] == ["t1", "t2"]
        assert payload["regression_guard"]["vetoing"] == []
        assert payload["regression_guard"]["suite_sha256"]
        assert "cost_usd" in payload["regression_guard"]

    def test_partial_drop_is_reported_and_deploys(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (1, 3), "t2": (3, 3)}))

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        assert payload["regression_guard"]["partial_drops"] == ["t1"]

    def test_undecided_guard_aborts(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (0, 2), "t2": (3, 3)}))

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"], payload["decision_signal"]) == (
            "aborted", "regression_guard_incomplete", "synthetic",
        )
        assert payload["regression_guard"]["undecided"] == ["t1"]
        assert payload["regression_guard"]["artifact"] == "evolved"
        assert "run_inputs" in payload
        run_dir = _latest_run_dir(tmp_path)
        assert (run_dir / "evolved_FAILED.md").exists()
        assert not (run_dir / "evolved_skill.md").exists()
        assert not (run_dir / "metrics.json").exists()

    def test_fully_abstained_candidate_aborts(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (0, 0), "t2": (0, 0)}))

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("aborted", "regression_guard_incomplete")
        assert payload["regression_guard"]["undecided"] == ["t1", "t2"]

    def test_undecided_guard_abort_tells_apply_why_and_logs_it(self, skill_dir, suite_file, tmp_path, monkeypatch, capsys, caplog):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        with caplog.at_level(logging.ERROR, logger="evolution.skills.evolve_skill"):
            _run_healthy(
                skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (0, 2), "t2": (3, 3)}),
                apply_in_place=True,
            )

        assert (
            "--apply skipped: no gate verdict (decision: aborted, "
            "reason: regression_guard_incomplete)"
        ) in capsys.readouterr().err
        assert (
            "Run aborted: regression_guard_incomplete: abstained reps leave a veto open "
            "on 1 task(s): t1"
        ) in [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]

    def test_veto_outranks_undecided(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (0, 3), "t2": (0, 2)}))

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("reject", "regression_guard")
        assert payload["regression_guard"]["vetoing"] == ["t1"]
        assert payload["regression_guard"]["undecided"] == ["t2"]

    def test_scored_pass_with_abstention_still_deploys(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (2, 2), "t2": (3, 3)}))

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        assert payload["regression_guard"]["inconclusive"] == ["t1"]

    def test_a_rejected_candidate_spends_nothing_on_guards(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, _HELD)
        _run_healthy(skill_dir, suite_file, fake, evolved_mean=0.0)

        payload = _latest_gate_decision(tmp_path)
        assert payload["reason"] == "growth_quality_gate"
        assert payload["regression_guard"] == {"ran": False, "reps": 3}
        assert fake.calls == []

    def test_opt_out_runs_nothing_and_records_false(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, {"t1": (0, 3), "t2": (0, 3)})
        _run_healthy(skill_dir, suite_file, fake, flag=False)

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        assert "regression_guard" not in payload
        assert payload["run_inputs"]["regression_guard"] is False
        assert "regression_guard_reps" not in payload["run_inputs"]
        assert fake.calls == []

    def test_guard_cost_includes_agent_spend(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, _HELD, agent_cost=0.40)
        _run_healthy(skill_dir, suite_file, fake)

        block = _latest_gate_decision(tmp_path)["regression_guard"]
        assert block["cost_usd"] == pytest.approx(0.40)

    def test_failed_guard_cost_includes_agent_spend(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, _HELD, error=RuntimeError("sandbox unavailable"), agent_cost=0.40)
        _run_healthy(skill_dir, suite_file, fake)

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "aborted"
        assert payload["regression_guard"]["cost_usd"] == pytest.approx(0.40)

    def test_cost_ceiling_during_the_guard_aborts_the_run(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, _HELD, error=CostCeilingExceeded(5.1, 5.0))
        _run_healthy(skill_dir, suite_file, fake)

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("aborted", "cost_ceiling_exceeded")
        saved = (_latest_run_dir(tmp_path) / "evolved_FAILED.md").read_bytes()
        assert saved == reassemble_skill(_SKILL_FRONTMATTER, _EVOLVED).encode()
        assert payload["candidate_preserved"] is True
        assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()

    def test_console_names_the_vetoing_tasks(self, skill_dir, suite_file, tmp_path, monkeypatch, capsys):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (0, 3), "t2": (3, 3)}))
        out = " ".join(capsys.readouterr().out.split())
        assert "regression_guard" in out and "t1" in out


class TestDefault:
    def test_on_by_default_with_a_suite(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, {"t1": (0, 3), "t2": (3, 3)})
        _run_healthy(skill_dir, suite_file, fake, flag=None)

        payload = _latest_gate_decision(tmp_path)
        assert payload["reason"] == "regression_guard"
        assert fake.calls
        assert payload["run_inputs"]["regression_guard"] is True

    def test_off_by_default_without_a_suite(self, skill_dir, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body=_EVOLVED,
            holdout_evolved_mean=0.5,
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.5, [0.5] * 10),
        ), patch("evolution.skills.evolve_skill._build_closed_loop_validator_skill") as builder:
            _run_evolve(skill_dir=skill_dir, extra_kwargs={
                "closed_loop_suite_path": None, "regression_guard": None,
            })

        payload = _latest_gate_decision(tmp_path)
        assert "regression_guard" not in payload
        assert "regression_guard" not in payload["run_inputs"]
        builder.assert_not_called()


class TestRunInputs:
    def test_opt_out_is_recorded_on_an_early_reject(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, _HELD), flag=False, body="word " * 4000)

        payload = _latest_gate_decision(tmp_path)
        assert payload["reason"] == "static_constraint_failure"
        assert payload["run_inputs"]["regression_guard"] is False

    def test_opt_out_is_recorded_on_an_unchanged_candidate(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, _HELD), flag=False, body=_BASELINE_BODY)

        payload = _latest_gate_decision(tmp_path)
        assert payload["reason"] == "unchanged_candidate"
        assert payload["run_inputs"]["regression_guard"] is False

    def test_opt_out_is_recorded_on_a_cost_ceiling_abort(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body=_EVOLVED,
            holdout_evolved_mean=0.5,
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            side_effect=CostCeilingExceeded(5.1, 5.0),
        ):
            _run_evolve(skill_dir=skill_dir, extra_kwargs={
                "closed_loop_suite_path": suite_file, "regression_guard": False,
            })

        payload = _latest_gate_decision(tmp_path)
        assert payload["reason"] == "cost_ceiling_exceeded"
        assert payload["run_inputs"]["regression_guard"] is False

    def test_flag_is_recorded_on_an_early_reject(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, _HELD), body="word " * 4000)

        payload = _latest_gate_decision(tmp_path)
        assert payload["reason"] == "static_constraint_failure"
        assert payload["run_inputs"]["regression_guard"] is True
        assert payload["run_inputs"]["regression_guard_reps"] == 3

    def test_flag_is_recorded_on_the_main_path(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, _HELD))
        assert _latest_gate_decision(tmp_path)["run_inputs"]["regression_guard_reps"] == 3


def _cl_cache(evolved_pass: list[bool]) -> MagicMock:
    cache = MagicMock()
    cache.force_run.return_value = _fake_validation_report(
        baseline_pass=[True, True, True, True, True, False, False],
        evolved_pass=evolved_pass,
    )
    return cache


class TestClosedLoopPrimary:
    def test_a_net_gain_cannot_hide_a_lost_guard(self, skill_dir, tmp_path, monkeypatch, capsys):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        held = {"task_0": (3, 3), "task_1": (3, 3)}
        fake = _FakeGuardValidator(held, {"task_0": (0, 3), "task_1": (3, 3)})
        with _patch_stack(
            sat_report=_weak_signal_report(),
            fake_cache=_cl_cache([True, True, True, True, False, True, True]),
            evolved_body=_EVOLVED,
        ), _guard(fake):
            _run_evolve(skill_dir=skill_dir, extra_kwargs={"regression_guard": True})

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision_signal"] == "closed_loop"
        assert (payload["decision"], payload["reason"]) == ("reject", "regression_guard")
        out = " ".join(capsys.readouterr().out.split())
        assert "Evolution rejected: CL gain" not in out
        assert "regression_guard" in out and "task_0" in out


class TestCompiledFloor:
    def _run_floor(self, skills_root, fake, *, evolved_body=_EVOLVED):
        with _patch_stack(
            sat_report=_floor_report([1.0] * 7),
            fake_cache=_cl_cache([True, True, True, True, True, False, False]),
            evolved_body=evolved_body,
        ), _compiled_floor(), _guard(fake):
            _run_evolve(skill_dir=skills_root, extra_kwargs={
                "compile_floor": True, "regression_guard": True,
            })

    def test_the_floor_is_what_gets_checked_over_the_full_suite(self, skill_dir, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator({"t1": (3, 3), "t2": (3, 3)}, {"t1": (3, 3), "t2": (3, 3)})
        self._run_floor(skill_dir, fake)

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("deploy", "floor_fallback")
        assert _FLOOR_TEXT in fake.calls[0]["candidate"]
        assert fake.calls[0]["n_tasks"] == 8  # the stub suite: 1 train + 7 holdout
        assert payload["regression_guard"]["artifact"] == "compiled_floor"

    def test_a_vetoed_floor_is_saved_as_the_failed_artifact(self, skill_dir, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        self._run_floor(skill_dir, _FakeGuardValidator({"t1": (3, 3)}, {"t1": (0, 3)}))

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("reject", "regression_guard")
        run_dir = _latest_run_dir(tmp_path)
        assert not (run_dir / "evolved_skill.md").exists()
        assert _FLOOR_TEXT in (run_dir / "evolved_FAILED.md").read_text()

    def test_an_unchanged_candidate_whose_floor_is_vetoed_reports_the_veto(self, skill_dir, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        self._run_floor(
            skill_dir, _FakeGuardValidator({"t1": (3, 3)}, {"t1": (0, 3)}),
            evolved_body=_BASELINE_BODY,
        )
        assert _latest_gate_decision(tmp_path)["reason"] == "regression_guard"


class TestMisuse:
    def test_cli_requires_a_suite(self):
        result = CliRunner().invoke(main, ["--skill", "x", "--closed-loop-regression-guard"])
        assert result.exit_code != 0
        assert "--closed-loop-regression-guard requires --closed-loop-during-evolution" in result.output

    def test_cli_default_passes_none(self, tmp_path):
        suite = tmp_path / "suite.jsonl"
        suite.write_text("")
        with patch("evolution.skills.evolve_skill.evolve") as ev:
            result = CliRunner().invoke(main, ["--skill", "x", "--closed-loop-during-evolution", str(suite)])
        assert result.exit_code == 0, result.output
        assert ev.call_args.kwargs["regression_guard"] is None

    def test_cli_opt_out_passes_false(self, tmp_path):
        suite = tmp_path / "suite.jsonl"
        suite.write_text("")
        with patch("evolution.skills.evolve_skill.evolve") as ev:
            result = CliRunner().invoke(main, [
                "--skill", "x", "--closed-loop-during-evolution", str(suite),
                "--no-closed-loop-regression-guard",
            ])
        assert result.exit_code == 0, result.output
        assert ev.call_args.kwargs["regression_guard"] is False

    def test_cli_opt_out_without_a_suite_is_not_an_error(self):
        with patch("evolution.skills.evolve_skill.evolve") as ev:
            result = CliRunner().invoke(main, ["--skill", "x", "--no-closed-loop-regression-guard"])
        assert result.exit_code == 0, result.output
        assert ev.call_args.kwargs["regression_guard"] is False

    def test_evolve_requires_a_suite(self):
        with pytest.raises(ValueError, match="regression_guard"):
            evolve(skill_name="x", regression_guard=True, closed_loop_suite_path=None)


def _skill_on_disk(tmp_path: Path) -> Path:
    skill = tmp_path / "skills" / "demo-skill" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(_BASELINE_RAW)
    return skill


class TestValidatorBuilder:
    @pytest.mark.parametrize(
        "backend, runner_path, model, timeout, expected",
        [
            ("hermes", "evolution.validation.hermes_runner.HermesAgentRunner", None, None,
             {"model": None}),
            ("hermes", "evolution.validation.hermes_runner.HermesAgentRunner", "m", 9,
             {"model": "m", "timeout_seconds": 9}),
            ("claude", "evolution.validation.claude_runner.ClaudeCodeAgentRunner", None, None, {}),
            ("claude", "evolution.validation.claude_runner.ClaudeCodeAgentRunner", "opus", 9,
             {"model": "opus", "timeout_seconds": 9}),
        ],
    )
    def test_runner_kwargs_and_reps(self, tmp_path, backend, runner_path, model, timeout, expected):
        from evolution.skills.evolve_skill import _build_closed_loop_validator_skill
        from evolution.validation.artifact_installer import SkillFileInstaller

        workdir = tmp_path / "work"
        workdir.mkdir()
        with patch(runner_path) as runner_cls:
            validator = _build_closed_loop_validator_skill(
                skill_name="demo-skill", skill_path=_skill_on_disk(tmp_path),
                workdir=workdir, agent_backend=backend, agent_model=model,
                agent_timeout_seconds=timeout, reps=3,
            )
        assert runner_cls.call_args.kwargs == expected
        assert validator.reps == 3
        assert isinstance(validator.installer, SkillFileInstaller)

    def test_the_feedback_cache_keeps_a_single_rep_validator(self, tmp_path):
        from evolution.skills.evolve_skill import _maybe_build_closed_loop_cache_skill

        suite = tmp_path / "suite.jsonl"
        suite.write_text(json.dumps({"task_id": "t1", "user_message": "x", "test_command": "true"}) + "\n")
        with patch("evolution.validation.hermes_runner.HermesAgentRunner"):
            cache = _maybe_build_closed_loop_cache_skill(
                skill_name="demo-skill", skill_path=_skill_on_disk(tmp_path),
                baseline_skill_body=_BASELINE_BODY, frontmatter=_SKILL_FRONTMATTER, suite_path=suite,
                saturation_threshold=0.95, min_iters=3, window_size=8,
            )
        assert cache._validator.reps == 1
