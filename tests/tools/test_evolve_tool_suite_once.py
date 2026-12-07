"""A tool run parses the closed-loop suite once and hands that one object to
the feedback cache, the behavioural loader and the regression guard."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from evolution.tools import evolve_tool
from evolution.tools.evolve_tool import _maybe_build_closed_loop_cache
from evolution.validation.task import TaskSuite
from tests.skills.test_evolve_skill_suite_once import _GuardValidator, suite_reads
from tests.tools.test_evolve_tool_cl_aware_gate import FIXTURES, _healthy_report, _patch_stack, _run_evolve


def _suite(tmp_path: Path) -> Path:
    path = tmp_path / "suite.jsonl"
    path.write_text("\n".join(json.dumps({
        "task_id": tid, "user_message": f"find {tid}", "expected_tools": ["search_files"],
    }) for tid in ("t1", "t2", "t3")) + "\n")
    return path


def test_a_run_parses_once_and_shares_the_suite(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text((FIXTURES / "multiple_tools.json").read_text())
    suite = _suite(tmp_path)
    run_dir = tmp_path / "run"
    builds: list[dict] = []
    cache = MagicMock()
    guard = _GuardValidator()

    def build(**kwargs):
        builds.append(kwargs)
        return cache

    with _patch_stack(sat_report=_healthy_report(), fake_cache=cache), \
            patch("evolution.tools.evolve_tool._maybe_build_closed_loop_cache", side_effect=build), \
            patch("evolution.tools.evolve_tool._load_behavioral_examples_from_suite",
                  wraps=evolve_tool._load_behavioral_examples_from_suite) as loader, \
            patch("evolution.tools.evolve_tool._build_closed_loop_validator_tool", return_value=guard), \
            suite_reads(suite) as (parsed, raw_reads):
        _run_evolve(manifest_path=manifest, output_dir=run_dir, extra_kwargs={
            "closed_loop_suite_path": suite, "regression_guard": True, "closed_loop_mode": "both",
        })
    assert len(parsed) == 1 and raw_reads == []
    loaded = parsed[0]
    assert builds[0]["suite"] is loaded
    assert loader.call_args.kwargs["suite"] is loaded
    assert guard.suites[0] is loaded
    assert json.loads((run_dir / "gate_decision.json").read_text())["regression_guard"]["ran"] is True


def test_the_cache_builder_uses_a_given_suite_without_parsing(tmp_path):
    loaded = TaskSuite.from_jsonl(_suite(tmp_path))
    with patch("evolution.tools.evolve_tool._build_closed_loop_validator_tool", return_value=MagicMock()), \
            patch("evolution.validation.task.TaskSuite.from_jsonl",
                  side_effect=AssertionError("suite re-parsed")):
        cache = _maybe_build_closed_loop_cache(
            tool_name="search_files", baseline_description="Find files.",
            suite_path=loaded.path, suite=loaded, hermes_repo=tmp_path,
            saturation_threshold=0.95, min_iters=3, window_size=8,
        )
    assert cache._suite is loaded


def test_the_behavioural_loader_uses_a_given_suite_without_parsing(tmp_path):
    loaded = TaskSuite.from_jsonl(_suite(tmp_path))
    with patch("evolution.validation.task.TaskSuite.from_jsonl",
               side_effect=AssertionError("suite re-parsed")):
        examples = evolve_tool._load_behavioral_examples_from_suite(loaded.path, suite=loaded)
    assert len(examples) == 3
