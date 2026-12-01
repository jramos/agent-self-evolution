"""With --closed-loop-regression-guard, a skill candidate that would deploy is
rejected when it fails every rep of a closed-loop task the baseline passes
every rep. Reuses the real ``evolve()`` harness; the guard's validator is
replaced with a fake that returns chosen per-task rep counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.core.lm_timing_callback import CostCeilingExceeded
from evolution.skills.evolve_skill import evolve, main
from evolution.validation.report import PhaseResult, TaskResult, ValidationReport, WinLoss
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _BASELINE_BODY,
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
    def __init__(self, baseline: dict, candidate: dict, error: Optional[BaseException] = None):
        self.baseline, self.candidate, self.error = baseline, candidate, error
        self.calls: list[dict] = []

    def validate(self, inputs):
        self.calls.append({
            "baseline": inputs.baseline_artifact.read_text(),
            "candidate": inputs.evolved_artifact.read_text(),
            "n_tasks": len(inputs.suite.tasks),
        })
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
                 evolved_mean: float = 0.5, flag: bool = True, body: str = _EVOLVED) -> None:
    with _patch_stack(
        sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body=body,
        holdout_evolved_mean=evolved_mean,
    ), patch(
        "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
        return_value=(evolved_mean, [evolved_mean] * 10),
    ), _guard(fake):
        _run_evolve(skill_dir=skills_root, extra_kwargs={
            "closed_loop_suite_path": suite, "regression_guard": flag,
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
        assert fake.calls[0]["candidate"] == _EVOLVED
        assert fake.calls[0]["baseline"] == _BASELINE_BODY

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

    def test_abstention_is_inconclusive_and_deploys(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (0, 2), "t2": (3, 3)}))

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

    def test_flag_off_runs_nothing_and_records_nothing(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, {"t1": (0, 3), "t2": (0, 3)})
        _run_healthy(skill_dir, suite_file, fake, flag=False)

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        assert "regression_guard" not in payload
        assert "regression_guard" not in payload["run_inputs"]
        assert fake.calls == []

    def test_cost_ceiling_during_the_guard_aborts_the_run(self, skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, _HELD, error=CostCeilingExceeded(5.1, 5.0))
        _run_healthy(skill_dir, suite_file, fake)

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("aborted", "cost_ceiling_exceeded")

    def test_console_names_the_vetoing_tasks(self, skill_dir, suite_file, tmp_path, monkeypatch, capsys):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, suite_file, _FakeGuardValidator(_HELD, {"t1": (0, 3), "t2": (3, 3)}))
        out = " ".join(capsys.readouterr().out.split())
        assert "regression_guard" in out and "t1" in out


class TestRunInputs:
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
    def test_a_net_gain_cannot_hide_a_lost_guard(self, skill_dir, suite_file, tmp_path, monkeypatch, capsys):  # noqa: F811
        monkeypatch.chdir(tmp_path)
        fake = _FakeGuardValidator(_HELD, {"t1": (0, 3), "t2": (3, 3)})
        with _patch_stack(
            sat_report=_weak_signal_report(),
            fake_cache=_cl_cache([True, True, True, True, False, True, True]),
            evolved_body=_EVOLVED,
        ), _guard(fake):
            _run_evolve(skill_dir=skill_dir, extra_kwargs={
                "closed_loop_suite_path": suite_file, "regression_guard": True,
            })

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision_signal"] == "closed_loop"
        assert (payload["decision"], payload["reason"]) == ("reject", "regression_guard")
        out = " ".join(capsys.readouterr().out.split())
        assert "Evolution rejected: CL gain" not in out
        assert "regression_guard" in out and "t1" in out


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
        assert fake.calls[0]["n_tasks"] == 2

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

    def test_evolve_requires_a_suite(self):
        with pytest.raises(ValueError, match="regression_guard"):
            evolve(skill_name="x", regression_guard=True, closed_loop_suite_path=None)
