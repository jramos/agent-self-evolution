"""A skill run parses the closed-loop suite once and hands that one object (or
the train/holdout view derived from it) to every consumer; the regression
guard always gets the full suite."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evolution.skills import evolve_skill
from evolution.validation.report import PhaseResult, TaskResult, ValidationReport, WinLoss
from evolution.validation.task import TaskSuite, split_train_holdout
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _healthy_report,
    _latest_gate_decision,
    _patch_stack,
    _run_evolve,
    skill_dir,  # noqa: F401 — pytest fixture, used by name
)
from tests.skills.test_evolve_skill_closed_loop import _report_over
from tests.skills.test_evolve_skill_unchanged_candidate import _floor_report

_IDS = ("t1", "t2", "t3", "t4")


@pytest.fixture
def suite_file(tmp_path: Path) -> Path:
    path = tmp_path / "suite.jsonl"
    path.write_text("\n".join(json.dumps({
        "task_id": tid, "user_message": f"do {tid}", "test_command": "true",
    }) for tid in _IDS) + "\n")
    return path


@contextlib.contextmanager
def suite_reads(suite_path: Path):
    """Record every ``TaskSuite.from_jsonl`` result and every raw
    ``Path.read_text`` of ``suite_path``."""
    real_parse, real_read = TaskSuite.from_jsonl, Path.read_text
    parsed: list[TaskSuite] = []
    raw_reads: list[Path] = []

    def parse(path):
        suite = real_parse(path)
        parsed.append(suite)
        return suite

    def read_text(self, *args, **kwargs):
        if Path(self) == suite_path:
            raw_reads.append(self)
        return real_read(self, *args, **kwargs)

    with patch("evolution.validation.task.TaskSuite.from_jsonl", side_effect=parse), \
            patch.object(Path, "read_text", read_text):
        yield parsed, raw_reads


class _GuardValidator:
    """Holds every task on both arms and records the suite it was given."""

    def __init__(self):
        self.suites: list = []

    def validate(self, inputs):
        self.suites.append(inputs.suite)
        tasks = [TaskResult(task_id=t.task_id, passed=True, abstained=False, tool_calls_seq=[],
                            duration_seconds=0.1, pass_rate=1.0, n_passed=3, n_scored=3)
                 for t in inputs.suite.tasks]
        phase = PhaseResult(pass_rate=1.0, n_passed=len(tasks), n_failed=0, n_abstained=0, tasks=tasks)
        return ValidationReport(
            schema_version="1", tool="t", task_suite_path="s", task_suite_sha256="sha",
            baseline=phase, evolved=phase, delta=WinLoss(0, 0, 0, 0.0),
            decision="pass", decision_reasons=[],
        )


def _ids(suite) -> set[str]:
    return {t.task_id for t in suite.tasks}


def _run(skills_root: Path, suite: Path, *, sat_report, cache, extra=None):
    builds: list[dict] = []
    guard = _GuardValidator()

    def build(**kwargs):
        builds.append(kwargs)
        return cache

    with _patch_stack(sat_report=sat_report, fake_cache=cache, evolved_body="Do X carefully.",
                      holdout_evolved_mean=0.5), \
            patch("evolution.skills.evolve_skill._holdout_evaluate_with_metric",
                  return_value=(0.5, [0.5] * 10)), \
            patch("evolution.skills.evolve_skill._maybe_build_closed_loop_cache_skill", side_effect=build), \
            patch("evolution.skills.evolve_skill._load_behavioral_examples_from_suite",
                  wraps=evolve_skill._load_behavioral_examples_from_suite) as loader, \
            patch("evolution.skills.evolve_skill._build_closed_loop_validator_skill", return_value=guard), \
            suite_reads(suite) as (parsed, raw_reads):
        _run_evolve(skill_dir=skills_root, extra_kwargs={
            "closed_loop_suite_path": suite, "regression_guard": True, "closed_loop_mode": "both",
            **(extra or {}),
        })
    return parsed, raw_reads, builds, loader, guard


def test_a_plain_run_parses_once_and_shares_the_suite(skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    parsed, raw_reads, builds, loader, guard = _run(
        skill_dir, suite_file, sat_report=_healthy_report(), cache=MagicMock(),
    )
    assert len(parsed) == 1 and raw_reads == []
    loaded = parsed[0]
    assert builds[0]["suite_override"] is loaded
    assert loader.call_args.kwargs["suite_override"] is loaded
    assert guard.suites == [loaded]
    assert guard.suites[0] is loaded
    assert _latest_gate_decision(tmp_path)["regression_guard"]["ran"] is True


def test_a_compile_floor_run_derives_both_views_from_the_one_parse(skill_dir, suite_file, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    _, gate_tasks = split_train_holdout(
        TaskSuite.from_jsonl(suite_file).tasks, holdout_ratio=0.2, seed=42
    )
    cache = MagicMock()
    cache.force_run.return_value = _report_over(
        [t.task_id for t in gate_tasks],
        baseline_pass=[True] * len(gate_tasks), evolved_pass=[True] * len(gate_tasks),
    )
    with patch("evolution.validation.suite_compiler.compile_suite_floor", return_value="Always run X."), \
            patch("evolution.validation.suite_compiler.assert_no_holdout_leakage"):
        parsed, raw_reads, builds, loader, guard = _run(
            skill_dir, suite_file, sat_report=_floor_report([1.0] * 7),
            cache=cache, extra={"compile_floor": True},
        )
    assert len(parsed) == 1 and raw_reads == []
    loaded = parsed[0]
    holdout, train = builds[0]["suite_override"], builds[1]["suite_override"]
    assert _ids(holdout) | _ids(train) == set(_IDS) and not _ids(holdout) & _ids(train)
    assert holdout.sha256 == train.sha256 == loaded.sha256
    assert loader.call_args.kwargs["suite_override"] is train
    assert guard.suites[0] is loaded
    assert _latest_gate_decision(tmp_path)["reason"] == "floor_fallback"
