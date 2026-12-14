"""CLI integration tests for evolution.validation.closed_loop."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.validation.closed_loop import main
from evolution.validation.report import (
    PhaseResult,
    ValidationReport,
    WinLoss,
)


def _stub_report(tool: str, decision: str) -> ValidationReport:
    empty_phase = PhaseResult(
        pass_rate=0.0, n_passed=0, n_failed=0, n_abstained=0, tasks=[],
    )
    return ValidationReport(
        schema_version="1",
        tool=tool,
        task_suite_path="x",
        task_suite_sha256="abc",
        baseline=empty_phase,
        evolved=empty_phase,
        delta=WinLoss(n_wins=0, n_losses=0, n_ties=0, pass_rate_change=0.0),
        decision=decision,
        decision_reasons=[],
    )


@pytest.fixture
def cli_fixtures(tmp_path):
    hermes_repo = tmp_path / "hermes-agent"
    (hermes_repo / "tools").mkdir(parents=True)
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(json.dumps({
        "task_id": "t1", "user_message": "do", "expected_tools": ["patch"],
    }) + "\n")
    baseline = tmp_path / "baseline.py"
    baseline.write_text("# baseline\n")
    evolved = tmp_path / "evolved.py"
    evolved.write_text("# evolved\n")
    return {
        "hermes_repo": hermes_repo, "tasks_path": tasks_path,
        "baseline": baseline, "evolved": evolved,
    }


class TestCli:
    def test_exits_zero_on_pass(self, cli_fixtures, tmp_path):
        report = _stub_report("patch", "pass")
        with patch(
            "evolution.validation.closed_loop.ClosedLoopValidator"
        ) as mock_validator_cls, patch(
            "evolution.validation.closed_loop.HermesToolDescriptionInstaller"
        ), patch(
            "evolution.validation.closed_loop.HermesAgentRunner"
        ):
            mock_validator_cls.return_value.validate.return_value = report
            result = CliRunner().invoke(main, [
                "--tool", "patch",
                "--hermes-repo", str(cli_fixtures["hermes_repo"]),
                "--tasks", str(cli_fixtures["tasks_path"]),
                "--baseline", str(cli_fixtures["baseline"]),
                "--evolved", str(cli_fixtures["evolved"]),
                "--output-dir", str(tmp_path / "out"),
            ])
        assert result.exit_code == 0, result.output

    def test_exits_one_on_regression(self, cli_fixtures, tmp_path):
        report = _stub_report("patch", "regression")
        with patch(
            "evolution.validation.closed_loop.ClosedLoopValidator"
        ) as mock_validator_cls, patch(
            "evolution.validation.closed_loop.HermesToolDescriptionInstaller"
        ), patch(
            "evolution.validation.closed_loop.HermesAgentRunner"
        ):
            mock_validator_cls.return_value.validate.return_value = report
            result = CliRunner().invoke(main, [
                "--tool", "patch",
                "--hermes-repo", str(cli_fixtures["hermes_repo"]),
                "--tasks", str(cli_fixtures["tasks_path"]),
                "--baseline", str(cli_fixtures["baseline"]),
                "--evolved", str(cli_fixtures["evolved"]),
                "--output-dir", str(tmp_path / "out"),
            ])
        assert result.exit_code == 1, result.output

    def test_exits_one_on_incomplete(self, cli_fixtures, tmp_path):
        report = _stub_report("patch", "incomplete")
        with patch(
            "evolution.validation.closed_loop.ClosedLoopValidator"
        ) as mock_validator_cls, patch(
            "evolution.validation.closed_loop.HermesToolDescriptionInstaller"
        ), patch(
            "evolution.validation.closed_loop.HermesAgentRunner"
        ):
            mock_validator_cls.return_value.validate.return_value = report
            result = CliRunner().invoke(main, [
                "--tool", "patch",
                "--hermes-repo", str(cli_fixtures["hermes_repo"]),
                "--tasks", str(cli_fixtures["tasks_path"]),
                "--baseline", str(cli_fixtures["baseline"]),
                "--evolved", str(cli_fixtures["evolved"]),
                "--output-dir", str(tmp_path / "out"),
            ])
        assert result.exit_code == 1, result.output

    def test_writes_validation_report_json(self, cli_fixtures, tmp_path):
        report = _stub_report("patch", "pass")
        out_dir = tmp_path / "out"
        with patch(
            "evolution.validation.closed_loop.ClosedLoopValidator"
        ) as mock_validator_cls, patch(
            "evolution.validation.closed_loop.HermesToolDescriptionInstaller"
        ), patch(
            "evolution.validation.closed_loop.HermesAgentRunner"
        ):
            mock_validator_cls.return_value.validate.return_value = report
            CliRunner().invoke(main, [
                "--tool", "patch",
                "--hermes-repo", str(cli_fixtures["hermes_repo"]),
                "--tasks", str(cli_fixtures["tasks_path"]),
                "--baseline", str(cli_fixtures["baseline"]),
                "--evolved", str(cli_fixtures["evolved"]),
                "--output-dir", str(out_dir),
            ])
        report_path = out_dir / "validation_report.json"
        assert report_path.exists()
        loaded = json.loads(report_path.read_text())
        assert loaded["tool"] == "patch"
        assert loaded["decision"] == "pass"

    def test_validator_called_with_resolved_paths(self, cli_fixtures, tmp_path):
        """Click's path types resolve to absolute paths — make sure the
        validator sees the file paths the user passed, not whatever
        defaults Click might inject."""
        captured = {}
        report = _stub_report("patch", "pass")

        def _capture_inputs(inputs):
            captured["inputs"] = inputs
            return report

        mock_validator = MagicMock()
        mock_validator.validate.side_effect = _capture_inputs

        with patch(
            "evolution.validation.closed_loop.ClosedLoopValidator",
            return_value=mock_validator,
        ), patch(
            "evolution.validation.closed_loop.HermesToolDescriptionInstaller"
        ), patch(
            "evolution.validation.closed_loop.HermesAgentRunner"
        ):
            CliRunner().invoke(main, [
                "--tool", "patch",
                "--hermes-repo", str(cli_fixtures["hermes_repo"]),
                "--tasks", str(cli_fixtures["tasks_path"]),
                "--baseline", str(cli_fixtures["baseline"]),
                "--evolved", str(cli_fixtures["evolved"]),
                "--output-dir", str(tmp_path / "out"),
            ])

        inputs = captured["inputs"]
        assert inputs.tool_name == "patch"
        assert inputs.baseline_artifact == cli_fixtures["baseline"]
        assert inputs.evolved_artifact == cli_fixtures["evolved"]


def test_closed_loop_cli_refused_profile_exits_two(cli_fixtures, tmp_path):
    root = Path.home() / ".hermes"
    root.mkdir(parents=True, exist_ok=True)
    (root / "active_profile").write_text("Bad Name!")
    (cli_fixtures["hermes_repo"] / "tools" / "file_tools.py").write_text(
        'PATCH_SCHEMA = {"name": "patch", "description": "d", "parameters": {}}\n'
    )
    with patch("evolution.validation.closed_loop.ClosedLoopValidator") as tripwire:
        result = CliRunner().invoke(main, [
            "--tool", "patch",
            "--hermes-repo", str(cli_fixtures["hermes_repo"]),
            "--tasks", str(cli_fixtures["tasks_path"]),
            "--baseline", str(cli_fixtures["baseline"]),
            "--evolved", str(cli_fixtures["evolved"]),
            "--output-dir", str(tmp_path / "out"),
        ], env={"COLUMNS": "200"})
    tripwire.assert_not_called()
    assert result.exit_code == 2, result.output
    assert "[a-z0-9][a-z0-9_-]{0,63}" in result.output
    assert isinstance(result.exception, SystemExit)


class TestCostCeiling:
    def _args(self, f, out, *extra):
        return [
            "--tool", "patch",
            "--hermes-repo", str(f["hermes_repo"]),
            "--tasks", str(f["tasks_path"]),
            "--baseline", str(f["baseline"]),
            "--evolved", str(f["evolved"]),
            "--output-dir", str(out),
            *extra,
        ]

    def _spending_validator(self, mock_validator_cls, costs=(0.30, 0.30)):
        from evolution.core.lm_timing_callback import COST_LEDGER

        def validate(_inputs):
            for usd in costs:
                COST_LEDGER.record_agent_cost(usd)
            exc = COST_LEDGER.abort_exception()
            if exc is not None:
                raise exc
            return _stub_report("patch", "pass")

        mock_validator_cls.return_value.validate.side_effect = validate

    def _invoke(self, f, out, *extra, costs=(0.30, 0.30)):
        with patch(
            "evolution.validation.closed_loop.ClosedLoopValidator"
        ) as cls, patch(
            "evolution.validation.closed_loop.HermesToolDescriptionInstaller"
        ), patch("evolution.validation.closed_loop.HermesAgentRunner"):
            self._spending_validator(cls, costs)
            return CliRunner().invoke(main, self._args(f, out, *extra))

    def test_cost_ceiling_aborts_with_exit_three(self, cli_fixtures, tmp_path):
        out = tmp_path / "out"
        result = self._invoke(cli_fixtures, out, "--max-cost-usd", "0.5")
        assert result.exit_code == 3, result.output
        sidecar = json.loads((out / "validation_aborted.json").read_text())
        assert set(sidecar) == {
            "reason", "cost_ceiling_usd", "cost_at_abort_usd",
            "cost_summary", "tool", "tasks_sha256",
        }
        assert sidecar["cost_at_abort_usd"] == pytest.approx(0.60)
        assert sidecar["cost_ceiling_usd"] == 0.5
        assert sidecar["tool"] == "patch"
        assert len(sidecar["tasks_sha256"]) == 64
        assert not (out / "validation_report.json").exists()

    def test_no_flag_runs_unbounded(self, cli_fixtures, tmp_path):
        result = self._invoke(cli_fixtures, tmp_path / "out")
        assert result.exit_code == 0, result.output

    def test_completed_run_notes_uncaptured_agent_cost(self, cli_fixtures, tmp_path):
        result = self._invoke(cli_fixtures, tmp_path / "out", "--max-cost-usd", "5",
                              costs=(0.30, None))
        assert result.exit_code == 0, result.output
        assert (
            "1 of 2 agent runs had uncaptured cost; the recorded total is a lower bound."
            in " ".join(result.output.split())
        )

    def test_completed_priced_run_prints_no_note(self, cli_fixtures, tmp_path):
        result = self._invoke(cli_fixtures, tmp_path / "out", "--max-cost-usd", "5")
        assert result.exit_code == 0, result.output
        assert "lower bound" not in result.output

    def test_ledger_reset_between_invocations(self, cli_fixtures, tmp_path):
        for name in ("first", "second"):
            out = tmp_path / name
            result = self._invoke(cli_fixtures, out, "--max-cost-usd", "0.5")
            assert result.exit_code == 3, result.output
            sidecar = json.loads((out / "validation_aborted.json").read_text())
            assert sidecar["cost_at_abort_usd"] == pytest.approx(0.60)
