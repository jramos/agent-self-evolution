"""A tool description the optimizer returned unchanged must be rejected
before any holdout, closed-loop, benchmark, PR or write step.

An unchanged description has zero growth, so the growth-quality gate reduces
to a no-regression or non-inferiority test that a zero delta passes. Reuses
the real ``evolve()`` harness from the CL-aware gate suite.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evolution.core.constraints import ConstraintResult
from evolution.core.holdout_eval import HoldoutRows
from evolution.core.search_telemetry import LEDGER_NAME, resolve_ledger_root
from evolution.tools.hermes_source import HermesToolSource
from evolution.tools.tool_proposer import BudgetAwareToolProposer
from evolution.tools.tool_source import MCPManifestSource
from tests.tools.test_evolve_tool_cl_aware_gate import (
    _fake_validation_report,
    _healthy_report,
    _patch_stack,
    _run_evolve,
    _weak_signal_report,
    temp_manifest,  # noqa: F401 — pytest fixture, used by name
)

_BASELINE = "Find things."


def _gate(run_dir: Path) -> dict:
    return json.loads((run_dir / "gate_decision.json").read_text())


def _run_healthy(manifest: Path, run_dir: Path, evolved: str, **extra) -> MagicMock:
    with _patch_stack(
        sat_report=_healthy_report(), fake_cache=MagicMock(),
        evolved_description=evolved, holdout_evolved_mean=0.5,
    ), patch(
        "evolution.tools.evolve_tool._holdout_evaluate_with_metric",
        return_value=HoldoutRows(0.5, [0.5] * 10),
    ) as holdout_eval:
        _run_evolve(manifest_path=manifest, output_dir=run_dir, extra_kwargs=extra or None)
    return holdout_eval


class TestUnchangedToolDescription:
    @pytest.mark.parametrize(
        "evolved", [_BASELINE, _BASELINE + "  ", _BASELINE + "\n"],
        ids=["verbatim", "trailing_spaces", "trailing_newline"],
    )
    def test_healthy_band_rejects_without_scoring(
        self, temp_manifest, tmp_path, evolved,  # noqa: F811
    ):
        run_dir = tmp_path / "run"
        holdout_eval = _run_healthy(temp_manifest, run_dir, evolved)

        payload = _gate(run_dir)
        assert payload["decision"] == "reject"
        assert payload["reason"] == "unchanged_candidate"
        assert payload["decision_signal"] == "synthetic"
        assert payload["schema_version"] == "5"
        assert payload["pr_created"]["status"] == "disabled"
        assert payload["val_aggregate_scores"] == [1.0]
        assert payload["target_tool"] == "search_files"
        assert payload["baseline_chars"] == len(_BASELINE)
        assert payload["evolved_chars"] == len(evolved)
        holdout_eval.assert_not_called()
        assert not (run_dir / "evolved_manifest.json").exists()
        assert not (run_dir / "evolved_FAILED.json").exists()

    def test_no_side_effects_on_reject(self, temp_manifest, tmp_path, capsys):  # noqa: F811
        before = temp_manifest.read_bytes()
        run_dir = tmp_path / "run"
        tripwire = MagicMock(side_effect=AssertionError("must not run for an unchanged candidate"))
        with patch("evolution.tools.evolve_tool.run_benchmark_hook", tripwire), \
             patch("evolution.tools.evolve_tool.create_pr", tripwire), \
             patch.object(MCPManifestSource, "apply_evolved", tripwire):
            _run_healthy(
                temp_manifest, run_dir, _BASELINE,
                apply=True, patch=True, create_pr_flag=True, benchmark_cmd="true",
            )

        assert _gate(run_dir)["reason"] == "unchanged_candidate"
        tripwire.assert_not_called()
        assert temp_manifest.read_bytes() == before
        out = capsys.readouterr()
        assert "+++" not in out.out and "---" not in out.out
        assert "--apply skipped: gate rejected (decision: reject, reason: unchanged_candidate)" in out.err
        assert "--patch skipped: gate rejected (decision: reject, reason: unchanged_candidate)" in out.err

    def test_weak_signal_flaky_gain_does_not_deploy_unchanged(
        self, temp_manifest, tmp_path,  # noqa: F811
    ):
        run_dir = tmp_path / "run"
        fake_cache = MagicMock()
        fake_cache.is_cached.return_value = False
        fake_cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True, True, True, True, True, False, False],
            evolved_pass=[True] * 7,
        )
        with _patch_stack(
            sat_report=_weak_signal_report(), fake_cache=fake_cache,
            evolved_description=_BASELINE,
        ):
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir)

        payload = _gate(run_dir)
        assert (payload["decision"], payload["reason"]) == ("reject", "unchanged_candidate")
        fake_cache.force_run.assert_not_called()

    def test_search_ledger_records_the_reject(self, temp_manifest, tmp_path):  # noqa: F811
        run_dir = tmp_path / "run"
        _run_healthy(temp_manifest, run_dir, _BASELINE)
        ledger = resolve_ledger_root(run_dir) / LEDGER_NAME
        rows = [json.loads(line) for line in ledger.read_text().splitlines()]
        assert rows[-1]["decision"] == "reject"

    def test_unwritable_ledger_unchanged_tool_reject(self, temp_manifest, tmp_path):  # noqa: F811
        (tmp_path / "output").mkdir()
        (tmp_path / "output" / "holdout_looks.jsonl").mkdir()
        run_dir = tmp_path / "output" / "tools" / "search_files" / "r1"
        _run_healthy(temp_manifest, run_dir, _BASELINE)
        payload = _gate(run_dir)
        assert (payload["decision"], payload["reason"]) == ("reject", "unchanged_candidate")
        assert "holdout_looks" not in payload

    def test_static_failure_still_wins_over_unchanged(self, temp_manifest, tmp_path):  # noqa: F811
        run_dir = tmp_path / "run"
        failing = [ConstraintResult(passed=False, constraint_name="size_limit", message="too big")]
        with patch(
            "evolution.tools.evolve_tool.ConstraintValidator.validate_static",
            return_value=failing,
        ):
            _run_healthy(temp_manifest, run_dir, _BASELINE)
        assert _gate(run_dir)["reason"] == "static_constraint_failure"

    def test_hermes_schema_tool_unchanged_leaves_source_untouched(self, tmp_path):
        tools_dir = tmp_path / "tools"
        tools_dir.mkdir()
        source_file = tools_dir / "search.py"
        source_file.write_text(
            'SEARCH_FILES_SCHEMA = {\n'
            '    "name": "search_files",\n'
            '    "description": """Find things.""",\n'
            '    "input_schema": {"type": "object", "properties": {}},\n'
            '}\n'
        )
        before = source_file.read_bytes()
        tripwire = MagicMock(side_effect=AssertionError("must not write an unchanged description"))
        run_dir = tmp_path / "run"
        with patch.object(HermesToolSource, "apply_evolved", tripwire):
            _run_healthy(tools_dir, run_dir, _BASELINE, apply=True)

        assert _gate(run_dir)["reason"] == "unchanged_candidate"
        tripwire.assert_not_called()
        assert source_file.read_bytes() == before

    def test_fallback_optimizer_without_detailed_results(self, temp_manifest, tmp_path):  # noqa: F811
        """The MIPROv2-style path has no val scores: the reject must still be
        recorded, with no ledger row rather than a crash on None."""

        class _NoDetailsGEPA:
            def __init__(self, **kwargs):
                pass

            def compile(self, student, *, trainset, valset):
                module = MagicMock(spec=["description_text"])
                module.description_text = _BASELINE
                return module

        run_dir = tmp_path / "run"
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(),
            evolved_description=_BASELINE,
        ), patch("evolution.tools.evolve_tool.dspy.GEPA", new=_NoDetailsGEPA):
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir)

        payload = _gate(run_dir)
        assert payload["reason"] == "unchanged_candidate"
        assert payload["val_aggregate_scores"] is None
        assert not (resolve_ledger_root(run_dir) / LEDGER_NAME).exists()

    def test_changed_description_still_reaches_the_gate(self, temp_manifest, tmp_path):  # noqa: F811
        run_dir = tmp_path / "run"
        holdout_eval = _run_healthy(temp_manifest, run_dir, "Find  things.")
        payload = _gate(run_dir)
        assert payload["decision"] == "deploy"
        assert payload["reflection_proposals"] == {
            "attempted": 0, "truncated": 0, "unverified": 0,
        }
        holdout_eval.assert_called()


def _preset_proposer(attempted: int, truncated: int, unverified: int) -> type:
    class _Preset(BudgetAwareToolProposer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.proposals_attempted = attempted
            self.proposals_truncated = truncated
            self.proposals_unverified = unverified

    return _Preset


class TestReflectionIncomplete:
    def _run(self, manifest: Path, run_dir: Path, counts: tuple[int, int, int], **extra) -> None:
        with patch(
            "evolution.tools.evolve_tool.BudgetAwareToolProposer",
            new=_preset_proposer(*counts),
        ):
            _run_healthy(manifest, run_dir, _BASELINE, **extra)

    def test_all_incomplete_reports_reflection_incomplete(
        self, temp_manifest, tmp_path, capsys,  # noqa: F811
    ):
        run_dir = tmp_path / "run"
        self._run(temp_manifest, run_dir, (2, 2, 0), apply=True)

        payload = _gate(run_dir)
        assert payload["decision"] == "reject"
        assert payload["reason"] == "reflection_incomplete"
        assert payload["reflection_proposals"] == {"attempted": 2, "truncated": 2, "unverified": 0}
        captured = capsys.readouterr()
        assert (
            "--apply skipped: gate rejected (decision: reject, reason: reflection_incomplete)"
            in captured.err
        )
        out = " ".join(captured.out.split())
        assert "every reflection proposal was truncated or unverified" in out
        assert "lm_integrity.by_role.reflection" in out
        assert "nothing to deploy" in out
        assert "larger output budget" in out

    def test_partial_incomplete_stays_unchanged_candidate(
        self, temp_manifest, tmp_path,  # noqa: F811
    ):
        run_dir = tmp_path / "run"
        self._run(temp_manifest, run_dir, (2, 1, 0))

        payload = _gate(run_dir)
        assert payload["reason"] == "unchanged_candidate"
        assert payload["reflection_proposals"] == {"attempted": 2, "truncated": 1, "unverified": 0}
