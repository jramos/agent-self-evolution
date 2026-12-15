"""The GEPA scorer and the deploy gate resolve a task's skill catalog the same way."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock

import pytest

from evolution.prompts.backend import PromptBackend
from evolution.prompts.evolve_prompt_section import _make_score_task_id, _run_one_task_score
from evolution.validation.agent_runner import AgentRunResult, TaskRunContext
from evolution.validation.artifact_installer import ClaudeAppendPromptInstaller
from evolution.validation.task import Task
from evolution.validation.validator import ClosedLoopValidator


class _RecordingRunner:
    def __init__(self) -> None:
        self.seen: list[Optional[Path]] = []

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        self.seen.append(ctx.skills_src)
        return AgentRunResult(tool_calls_seq=[], final_text_tail="ok", duration_seconds=0.1)


def _task(row_catalog: Optional[str]) -> Task:
    return Task(task_id="t", user_message="m", expected_action="skill_select",
                acceptable_skills=(), skills_src=row_catalog)


@pytest.mark.parametrize("row_catalog", ["row_cat", None])
@pytest.mark.parametrize("run_wide", [True, False])
def test_gepa_and_gate_see_same_catalog(tmp_path, row_catalog, run_wide):
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    cat = tmp_path / "cat" if run_wide else None
    task = _task(row_catalog)

    gepa = _RecordingRunner()
    _run_one_task_score(task, runner=gepa, layer2_factory=lambda t: None,
                        layer2_threshold=0.7, reps=1, suite_dir=suite_dir,
                        default_skills_src=cat)

    workdir = tmp_path / "work"
    workdir.mkdir()
    gate = _RecordingRunner()
    installer = ClaudeAppendPromptInstaller(workdir=workdir, baseline_text="x", skills_src=cat)
    ClosedLoopValidator(installer, gate)._run_one_task(task, suite_dir=suite_dir)

    expected = suite_dir / row_catalog if row_catalog else cat
    assert gepa.seen == [expected]
    assert gate.seen == [expected]


def test_real_gepa_closure_uses_installer_catalog(tmp_path):
    workdir = tmp_path / "work"
    workdir.mkdir()
    cat = tmp_path / "cat"
    runner = _RecordingRunner()
    backend = PromptBackend(
        source=MagicMock(),
        installer=ClaudeAppendPromptInstaller(workdir=workdir, baseline_text="x", skills_src=cat),
        runner=runner,
        baseline_text="x",
        deploy_target=tmp_path / "CLAUDE.md",
        target_region_sha256=None,
    )
    score_task_id = _make_score_task_id(
        backend, tasks_by_id={"t": _task(None)}, layer2_factory=lambda t: None,
        layer2_threshold=0.7, reps=1, suite_dir=tmp_path,
    )
    score_task_id("t")
    assert runner.seen == [cat]
