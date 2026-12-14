"""Skill verdicts record holdout looks in gate_decision.json."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.skills.test_evolve_skill_cl_aware_gate import (
    _fake_validation_report,
    _healthy_report,
    _latest_gate_decision,
    _patch_stack,
    _run_evolve,
    _weak_signal_report,
    _BASELINE_BODY,
    _BASELINE_RAW,
)

@pytest.fixture
def skill_dir(tmp_path: Path) -> Path:
    skill_path = tmp_path / "skills" / "demo-skill"
    skill_path.mkdir(parents=True)
    (skill_path / "SKILL.md").write_text(_BASELINE_RAW)
    return tmp_path / "skills"


LEDGER = Path("output") / "holdout_looks.jsonl"


def _healthy_run(
    skill_dir: Path,
    output_dir: Path | None = None,
    *,
    evolved_body: str | None = None,
    **extra,
) -> None:
    kwargs = {"closed_loop_suite_path": None, **extra}
    if output_dir is not None:
        kwargs["output_dir"] = output_dir
    stack_kw = {} if evolved_body is None else {"evolved_body": evolved_body}
    with _patch_stack(sat_report=_healthy_report(), fake_cache=None, **stack_kw):
        _run_evolve(skill_dir=skill_dir, extra_kwargs=kwargs)


def test_second_verdict_on_same_holdout_counts_one(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
):
    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "output" / "demo-skill"
    _healthy_run(skill_dir, runs / "r1")
    first = json.loads((runs / "r1" / "gate_decision.json").read_text())["holdout_looks"]
    assert first["surfaces"]["synthetic"]["prior_looks"] == 0
    assert "Holdout reused" not in capsys.readouterr().out

    _healthy_run(skill_dir, runs / "r2")
    looks = json.loads((runs / "r2" / "gate_decision.json").read_text())["holdout_looks"]
    assert looks["ledger_scope"] == "shared" and looks["counter"] == "local_ledger"
    assert looks["surfaces"]["synthetic"]["prior_looks"] == 1
    assert looks["surfaces"]["synthetic"]["n"] == 10
    assert "Holdout reused: synthetic" in capsys.readouterr().out


def test_cl_primary_records_closed_loop_surface(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.chdir(tmp_path)
    fake_cache = MagicMock()
    fake_cache.force_run.return_value = _fake_validation_report(
        baseline_pass=[True, True, True, True, True, False, False],
        evolved_pass=[True, True, True, True, True, True, True],
    )
    from tests.skills.test_evolve_skill_cl_aware_gate import _LOW_GROWTH_BODY

    with _patch_stack(
        sat_report=_weak_signal_report(), fake_cache=fake_cache,
        evolved_body=_LOW_GROWTH_BODY,
    ):
        _run_evolve(skill_dir=skill_dir)

    payload = _latest_gate_decision(tmp_path)
    assert payload["decision"] == "deploy"
    surfaces = payload["holdout_looks"]["surfaces"]
    assert set(surfaces) == {"synthetic", "closed_loop"}
    assert surfaces["closed_loop"]["n"] == 7


def test_aborts_record_no_look(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.chdir(tmp_path)
    fake_cache = MagicMock()
    fake_cache.force_run.return_value = _fake_validation_report(
        baseline_pass=[True, True, True, True, True, False, False],
        evolved_pass=[True, True, False, True, True, True, True],
        evolved_abstain=[False, False, True, False, False, False, False],
    )
    with _patch_stack(sat_report=_weak_signal_report(), fake_cache=fake_cache):
        _run_evolve(skill_dir=skill_dir)

    assert _latest_gate_decision(tmp_path)["reason"] == "cl_eval_incomplete"
    assert not (tmp_path / LEDGER).exists()


def test_unwritable_ledger_keeps_the_verdict(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / LEDGER).mkdir(parents=True)
    _healthy_run(skill_dir)

    payload = _latest_gate_decision(tmp_path)
    assert payload["decision"] == "deploy"
    looks = payload["holdout_looks"]
    assert looks["ledger_error"] == "IsADirectoryError"
    assert looks["surfaces"]["synthetic"]["prior_looks"] is None


@pytest.mark.parametrize("body, reason", [
    pytest.param(_BASELINE_BODY, "unchanged_candidate", id="unchanged"),
    pytest.param("word " * 4000, "static_constraint_failure", id="static"),
])
def test_early_rejects_record_no_look(
    body: str, reason: str, skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.chdir(tmp_path)
    _healthy_run(skill_dir, evolved_body=body)

    payload = _latest_gate_decision(tmp_path)
    assert payload["reason"] == reason
    assert "holdout_looks" not in payload
    assert not (tmp_path / LEDGER).exists()


def test_dry_run_records_no_look(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.chdir(tmp_path)
    _healthy_run(skill_dir, dry_run=True)

    assert not (tmp_path / "output").exists()


def test_pr_automation_receives_the_looks(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from unittest.mock import patch

    from evolution.core.pr_automation import PRResult

    sent: list[dict] = []

    def snapshot(**kwargs):
        sent.append(json.loads(json.dumps(kwargs["gate_decision"])))
        return PRResult(status="skipped", reason="test")

    monkeypatch.chdir(tmp_path)
    with patch("evolution.skills.evolve_skill.create_pr", side_effect=snapshot):
        _healthy_run(skill_dir, create_pr_flag=True)

    assert sent[0]["holdout_looks"]["surfaces"]["synthetic"]["prior_looks"] == 0
