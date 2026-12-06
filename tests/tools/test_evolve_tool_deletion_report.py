"""The tool evolver records what a description candidate no longer contains,
sentence by sentence, without changing any decision."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from evolution.core.pr_automation import PRResult, _format_pr_body
from tests.tools.test_evolve_tool_cl_aware_gate import (
    FIXTURES,
    _fake_validation_report,
    _healthy_report,
    _patch_stack,
    _run_evolve,
    _weak_signal_report,
)

BASELINE = (
    "Find files by name or glob pattern. Results are sorted by modification time. "
    "Run `rg --files` for a raw listing."
)
EVOLVED = "Find files by name or glob pattern, newest first."
DROPPED = "Results are sorted by modification time."


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    data = json.loads((FIXTURES / "multiple_tools.json").read_text())
    for tool in data["tools"]:
        if tool["name"] == "search_files":
            tool["description"] = BASELINE
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    return path


def _payload(run_dir: Path) -> dict:
    return json.loads((run_dir / "gate_decision.json").read_text())


def _run(manifest: Path, run_dir: Path, *, evolved: str = EVOLVED, evolved_mean: float = 0.96,
         sat=None, cache=None, **extra) -> dict:
    with _patch_stack(
        sat_report=sat or _healthy_report(), fake_cache=cache or MagicMock(),
        holdout_evolved_mean=evolved_mean, evolved_description=evolved,
    ):
        _run_evolve(manifest_path=manifest, output_dir=run_dir, extra_kwargs=extra or None)
    return _payload(run_dir)


class TestMainPath:
    def test_deploy_reports_the_dropped_sentence_and_command(self, manifest, tmp_path):
        payload = _run(manifest, tmp_path / "run")
        assert payload["decision"] == "deploy"
        report = payload["deletion_report"]
        assert DROPPED in report["prose"]["not_found"]
        assert report["code"]["not_found"] == ["rg --files"]
        assert report["prose"]["baseline_total"] == 3

    def test_a_gate_reject_carries_the_report(self, manifest, tmp_path):
        payload = _run(manifest, tmp_path / "run", evolved_mean=0.1)
        assert payload["decision"] == "reject"
        assert DROPPED in payload["deletion_report"]["prose"]["not_found"]

    def test_a_benchmark_failure_carries_the_report(self, manifest, tmp_path):
        failing = SimpleNamespace(returncode=1, stdout="boom\n", stderr="")
        with patch("evolution.core.quality_gate.subprocess.run", return_value=failing):
            payload = _run(manifest, tmp_path / "run", benchmark_cmd="false", benchmark_timeout_seconds=10)
        assert payload["reason"] == "benchmark_failed"
        assert DROPPED in payload["deletion_report"]["prose"]["not_found"]

    def test_a_closed_loop_primary_reject_carries_the_report(self, manifest, tmp_path):
        cache = MagicMock()
        cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True] * 5 + [False] * 2, evolved_pass=[False] * 7,
        )
        payload = _run(manifest, tmp_path / "run", sat=_weak_signal_report(), cache=cache)
        assert payload["decision_signal"] == "closed_loop"
        assert payload["decision"] == "reject"
        assert DROPPED in payload["deletion_report"]["prose"]["not_found"]

    def test_neighbouring_tools_are_untouched(self, manifest, tmp_path):
        before = {t["name"]: t["description"] for t in json.loads(manifest.read_text())["tools"]}
        run_dir = tmp_path / "run"
        _run(manifest, run_dir)
        after = {t["name"]: t["description"] for t in json.loads((run_dir / "evolved_manifest.json").read_text())["tools"]}
        assert {k: v for k, v in after.items() if k != "search_files"} == {
            k: v for k, v in before.items() if k != "search_files"
        }


class TestVerdictNeutral:
    def test_same_decision_with_an_empty_report(self, manifest, tmp_path):
        real = _run(manifest, tmp_path / "real")
        empty = {kind: {"baseline_total": 0, "not_found": []} for kind in ("headings", "prose", "code")}
        with patch("evolution.tools.evolve_tool.build_deletion_report", return_value=empty):
            stub = _run(manifest, tmp_path / "stub")
        for key in ("decision", "reason", "failed_constraints", "growth_pct"):
            assert real.get(key) == stub.get(key), key
        assert sorted(p.name for p in (tmp_path / "real").iterdir()) == sorted(
            p.name for p in (tmp_path / "stub").iterdir()
        )

    def test_a_report_failure_records_null_and_still_decides(self, manifest, tmp_path, caplog):
        with caplog.at_level(logging.WARNING), patch(
            "evolution.tools.evolve_tool.build_deletion_report", side_effect=RuntimeError("parser bug"),
        ):
            payload = _run(manifest, tmp_path / "run")
        assert payload["decision"] == "deploy"
        assert payload["deletion_report"] is None
        assert any("deletion report" in r.message and "parser bug" in r.message for r in caplog.records)


class TestEarlyReturns:
    def test_static_failure_carries_no_report(self, manifest, tmp_path):
        payload = _run(manifest, tmp_path / "run", evolved="word " * 2000)
        assert payload["reason"] == "static_constraint_failure"
        assert "deletion_report" not in payload

    def test_unchanged_candidate_carries_no_report(self, manifest, tmp_path):
        payload = _run(manifest, tmp_path / "run", evolved=BASELINE)
        assert payload["reason"] == "unchanged_candidate"
        assert "deletion_report" not in payload


class TestSurfaces:
    def test_console_line_when_something_is_missing(self, manifest, tmp_path, capsys):
        _run(manifest, tmp_path / "run")
        out = " ".join(capsys.readouterr().out.split())
        assert "Not found in the candidate:" in out

    def test_no_console_line_when_nothing_is_missing(self, manifest, tmp_path, capsys):
        _run(manifest, tmp_path / "run", evolved=BASELINE + " Hidden files are skipped.")
        out = " ".join(capsys.readouterr().out.split())
        assert "Not found in the candidate:" not in out

    def test_the_pr_gets_the_report(self, manifest, tmp_path):
        with patch(
            "evolution.tools.evolve_tool.create_pr", return_value=PRResult(status="skipped", reason="test"),
        ) as create_pr, patch("evolution.tools.evolve_tool.find_git_root", return_value=tmp_path):
            _run(manifest, tmp_path / "run", create_pr_flag=True)
        gate = create_pr.call_args.kwargs["gate_decision"]
        assert DROPPED in gate["deletion_report"]["prose"]["not_found"]

    def test_the_dossier_gets_the_report(self, manifest, tmp_path):
        lineage = {
            "deployed_idx": 1, "best_idx": 1, "n_candidates": 2,
            "seed_text": BASELINE, "live_baseline_text": BASELINE, "selection": {},
            "candidates": [
                {"idx": 0, "parents": None, "val_aggregate": 0.5, "text": BASELINE},
                {"idx": 1, "parents": [0], "val_aggregate": 0.6, "text": EVOLVED},
            ],
        }
        with patch("evolution.tools.evolve_tool.build_lineage", return_value=lineage):
            _run(manifest, tmp_path / "run")
        dossier = (tmp_path / "run" / "dossier.md").read_text()
        assert "## Content not found in the candidate" in dossier
        assert DROPPED in dossier

    def test_footer_wording_is_artifact_neutral(self):
        report = {
            "headings": {"baseline_total": 0, "not_found": []},
            "prose": {"baseline_total": 1, "not_found": ["Dropped sentence."]},
            "code": {"baseline_total": 0, "not_found": []},
        }
        body = _format_pr_body({"decision": "deploy", "deletion_report": report}, {})
        footer = [line for line in body.splitlines() if "does not affect the decision" in line]
        assert footer and "baseline and candidate text" in footer[0]
