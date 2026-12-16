"""A tool run whose holdout arm cannot be fully scored aborts without a verdict.

Drives the real pre-flight and the real holdout delegate; only the row
scorer is replaced, so a chosen description fails one holdout row.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evolution.core import saturation_check
from evolution.core.constraints import ConstraintResult, ConstraintValidator
from evolution.core.lm_timing_callback import CostCeilingExceeded
from evolution.core.pr_automation import PRResult
from evolution.core.search_telemetry import LEDGER_NAME, resolve_ledger_root
from evolution.tools import evolve_tool
from evolution.tools.tool_source import ToolManifest
from tests.core.test_holdout_eval import failing_rows_scorer
from tests.tools.test_evolve_tool_cl_aware_gate import (
    _EVOLVED_DESCRIPTION,
    _healthy_report,
    _make_fake_gepa,
    _patch_stack,
    _run_evolve,
    temp_manifest,  # noqa: F401 — pytest fixture, used by name
)

_real_preflight = saturation_check.saturation_preflight
_real_delegate = evolve_tool._holdout_evaluate_with_metric

_SIDE_EFFECTS = (
    "create_pr",
    "append_search_telemetry",
    "write_power_diagnostics",
    "build_lineage",
    "write_dossier",
    "_emit_patch",
)


def _run(
    manifest_path: Path, run_dir: Path, *, skip: bool, scorer,
    evolved_description: str = _EVOLVED_DESCRIPTION,
) -> tuple[object, MagicMock, dict]:
    gepa = MagicMock(side_effect=_make_fake_gepa(evolved_description))
    side_effects = {name: MagicMock(name=name) for name in _SIDE_EFFECTS}
    # Shaped like the real returns, so a run that wrongly reaches them still
    # ends in a verdict instead of a mock-unpacking crash.
    side_effects["write_power_diagnostics"].return_value = (None, None)
    side_effects["build_lineage"].return_value = None
    side_effects["create_pr"].return_value = PRResult(status="skipped", reason="test")
    side_effects["_emit_patch"].return_value = ""

    with _patch_stack(
        sat_report=_healthy_report(), fake_cache=None, evolved_description=evolved_description,
    ), \
            patch.object(evolve_tool, "saturation_preflight", new=_real_preflight), \
            patch.object(evolve_tool, "_holdout_evaluate_with_metric", new=_real_delegate), \
            patch.object(evolve_tool, "score_holdout_rows", new=scorer), \
            patch.object(saturation_check, "score_holdout_rows", new=scorer), \
            patch.object(evolve_tool.dspy, "GEPA", new=gepa), \
            patch.multiple(evolve_tool, **side_effects):
        result = _run_evolve(
            manifest_path=manifest_path,
            output_dir=run_dir,
            extra_kwargs={
                "skip_saturation_check": skip,
                "apply": True,
                "patch": True,
                "create_pr_flag": True,
            },
        )
    return result, gepa, side_effects


def _is_evolved(text: str) -> bool:
    return text == _EVOLVED_DESCRIPTION


def _failed_description(run_dir: Path) -> str:
    manifest = json.loads((run_dir / "evolved_FAILED.json").read_text())
    (tool,) = [t for t in manifest["tools"] if t["name"] == "search_files"]
    return tool["description"]


@pytest.mark.parametrize(
    "skip, fails, arm, saved, gepa_runs, kinds",
    [
        (False, lambda t: not _is_evolved(t), "baseline", False, False, ["baseline"]),
        # The evolved arm is never scored once the baseline arm failed.
        (True, lambda t: not _is_evolved(t), "baseline", True, True, ["baseline"]),
        (False, _is_evolved, "evolved", True, True, ["baseline", "evolved"]),
    ],
    ids=["preflight", "skipped_preflight", "evolved"],
)
def test_incomplete_arm_aborts_without_a_verdict(
    skip, fails, arm, saved, gepa_runs, kinds,
    temp_manifest: Path, tmp_path: Path,  # noqa: F811
):
    manifest_before = temp_manifest.read_bytes()
    run_dir = tmp_path / "run"
    calls: list[str] = []

    result, gepa, side_effects = _run(
        temp_manifest, run_dir, skip=skip, scorer=failing_rows_scorer(fails, calls),
    )

    assert result == {"decision": "aborted", "reason": "holdout_incomplete"}
    payload = json.loads((run_dir / "gate_decision.json").read_text())
    assert payload["schema_version"] == "5"
    assert (payload["decision"], payload["reason"], payload["decision_signal"]) == (
        "aborted", "holdout_incomplete", "synthetic",
    )
    assert payload["holdout_failure"] == {
        "arm": arm,
        "n_failed": 1,
        "n_total": payload["dataset"]["size_holdout"],
        "failed_indices": [0],
        "exception_types": {"RuntimeError": 1},
    }
    assert payload["run_inputs"]["quality_gate_preset"] == "non-inferiority"
    assert "total_usd" in payload["cost_summary"]
    assert payload["artifact_type"] == "tool_description"
    assert payload["target_tool"] == "search_files"
    assert "neighbor_routing" not in payload
    assert (run_dir / "evolved_FAILED.json").exists() is saved
    if saved:
        assert _failed_description(run_dir) == _EVOLVED_DESCRIPTION
    assert gepa.called is gepa_runs
    assert ["evolved" if _is_evolved(t) else "baseline" for t in calls] == kinds

    for name in (
        "evolved_manifest.json", "baseline_manifest.json", "metrics.json",
        "lineage.json", "dossier.md", "power_diagnostics.json",
    ):
        assert not (run_dir / name).exists(), name
    assert not (resolve_ledger_root(run_dir) / LEDGER_NAME).exists()
    assert temp_manifest.read_bytes() == manifest_before
    for mock in side_effects.values():
        mock.assert_not_called()


def test_abort_records_no_exception_message(
    temp_manifest: Path, tmp_path: Path, capsys,  # noqa: F811
):
    run_dir = tmp_path / "run"
    scorer = failing_rows_scorer(_is_evolved, [], error=lambda: RuntimeError("sk-SECRET-123"))

    _run(temp_manifest, run_dir, skip=False, scorer=scorer)

    # Only exception type names leave the scorer; run.log may carry the
    # message, since per-row errors are logged there for diagnosis.
    gate = (run_dir / "gate_decision.json").read_text()
    out = capsys.readouterr()
    assert '"reason": "holdout_incomplete"' in gate
    assert "sk-SECRET-123" not in gate
    assert "sk-SECRET-123" not in out.out + out.err


def test_cost_ceiling_inside_the_holdout_is_a_cost_abort(
    temp_manifest: Path, tmp_path: Path,  # noqa: F811
):
    run_dir = tmp_path / "run"
    scorer = failing_rows_scorer(_is_evolved, [], error=lambda: CostCeilingExceeded(10.0, 5.0))

    result, _, _ = _run(temp_manifest, run_dir, skip=False, scorer=scorer)

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    assert result == {"decision": "aborted", "reason": "cost_ceiling_exceeded"}
    assert (payload["decision"], payload["reason"]) == ("aborted", "cost_ceiling_exceeded")
    assert "holdout_failure" not in payload
    saved = (run_dir / "evolved_FAILED.json").read_bytes()
    assert saved == _manifest_bytes(temp_manifest, _EVOLVED_DESCRIPTION)
    assert payload["candidate_preserved"] is True
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def _manifest_bytes(manifest_path: Path, description: str) -> bytes:
    expected = json.dumps(evolve_tool._manifest_to_dict(
        ToolManifest.from_json_file(manifest_path).replace_description("search_files", description)
    ), indent=2) + "\n"
    return expected.encode()


def test_ceiling_trip_redacts_a_new_credential(
    temp_manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,  # noqa: F811
):
    run_dir = tmp_path / "run"
    tok = "ghp_" + "A" * 36
    description = f"{_EVOLVED_DESCRIPTION} Token {tok} here."
    scorer = failing_rows_scorer(
        lambda t: t == description, [], error=lambda: CostCeilingExceeded(10.0, 5.0),
    )
    # The static no_new_credentials check would reject this candidate before
    # the holdout, so it is passed here to reach the ceiling handler.
    monkeypatch.setattr(
        ConstraintValidator, "_check_no_new_credentials",
        lambda self, candidate, baseline: ConstraintResult(
            passed=True, constraint_name="no_new_credentials", message="ok",
        ),
    )

    _run(temp_manifest, run_dir, skip=False, scorer=scorer, evolved_description=description)

    saved = (run_dir / "evolved_FAILED.json").read_bytes()
    gate = (run_dir / "gate_decision.json").read_text()
    out = capsys.readouterr()
    assert saved == _manifest_bytes(
        temp_manifest, f"{_EVOLVED_DESCRIPTION} Token [REDACTED:github] here.",
    )
    assert tok.encode() not in saved
    assert tok not in gate
    assert tok not in out.out + out.err
    assert json.loads(gate)["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_unpriced_trip_after_the_search_keeps_the_candidate(
    temp_manifest: Path, tmp_path: Path,  # noqa: F811
):
    run_dir = tmp_path / "run"
    scorer = failing_rows_scorer(
        _is_evolved, [],
        error=lambda: CostCeilingExceeded(0.0, 5.0, reason="unpriced_model", model="m"),
    )

    result, _, _ = _run(temp_manifest, run_dir, skip=False, scorer=scorer)

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    saved = (run_dir / "evolved_FAILED.json").read_bytes()
    assert result == {"decision": "aborted", "reason": "unpriced_model"}
    assert (payload["decision"], payload["reason"]) == ("aborted", "unpriced_model")
    assert saved == _manifest_bytes(temp_manifest, _EVOLVED_DESCRIPTION)
    assert payload["candidate_preserved"] is True
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_stale_failed_file_is_overwritten(
    temp_manifest: Path, tmp_path: Path,  # noqa: F811
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "evolved_FAILED.json").write_text("STALE")
    scorer = failing_rows_scorer(_is_evolved, [], error=lambda: CostCeilingExceeded(10.0, 5.0))

    _run(temp_manifest, run_dir, skip=False, scorer=scorer)

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    saved = (run_dir / "evolved_FAILED.json").read_bytes()
    assert b"STALE" not in saved
    assert saved == _manifest_bytes(temp_manifest, _EVOLVED_DESCRIPTION)
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_failed_write_keeps_the_cost_abort(
    temp_manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
):
    run_dir = tmp_path / "run"
    real_write_artifact = evolve_tool.write_artifact

    def write_artifact(path: Path, text: str) -> str:
        if path.name == "evolved_FAILED.json":
            raise OSError("disk full")
        return real_write_artifact(path, text)

    monkeypatch.setattr(evolve_tool, "write_artifact", write_artifact)
    scorer = failing_rows_scorer(_is_evolved, [], error=lambda: CostCeilingExceeded(10.0, 5.0))

    with caplog.at_level("WARNING", logger=evolve_tool.logger.name):
        result, _, _ = _run(temp_manifest, run_dir, skip=False, scorer=scorer)

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    assert result == {"decision": "aborted", "reason": "cost_ceiling_exceeded"}
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert any(
        r.levelname == "WARNING" and "evolved_FAILED.json" in r.getMessage()
        and "disk full" in r.getMessage()
        for r in caplog.records
    )


def test_failed_candidate_preparation_keeps_the_cost_abort(
    temp_manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
):
    run_dir = tmp_path / "run"

    def manifest_text(manifest: ToolManifest) -> str:
        raise ValueError("cannot serialize")

    monkeypatch.setattr(evolve_tool, "_manifest_text", manifest_text)
    scorer = failing_rows_scorer(_is_evolved, [], error=lambda: CostCeilingExceeded(10.0, 5.0))

    with caplog.at_level("WARNING", logger=evolve_tool.logger.name):
        result, _, _ = _run(temp_manifest, run_dir, skip=False, scorer=scorer)

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    assert result == {"decision": "aborted", "reason": "cost_ceiling_exceeded"}
    assert (payload["decision"], payload["reason"]) == ("aborted", "cost_ceiling_exceeded")
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert not (run_dir / "evolved_FAILED.json").exists()
    assert any(
        r.levelname == "WARNING" and "evolved_FAILED.json" in r.getMessage()
        and "cannot serialize" in r.getMessage()
        for r in caplog.records
    )


def test_unchanged_candidate_trip_writes_nothing(
    temp_manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
):
    run_dir = tmp_path / "run"
    (baseline,) = [
        t.description for t in ToolManifest.from_json_file(temp_manifest).tools
        if t.name == "search_files"
    ]
    monkeypatch.setattr(
        ConstraintValidator, "validate_candidate_static",
        lambda self, *args, **kwargs: (_ for _ in ()).throw(CostCeilingExceeded(10.0, 5.0)),
    )

    result, gepa, _ = _run(
        temp_manifest, run_dir, skip=False, scorer=failing_rows_scorer(lambda t: False, []),
        evolved_description=f"  {baseline}\n",
    )

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    assert gepa.called
    assert result == {"decision": "aborted", "reason": "cost_ceiling_exceeded"}
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert not (run_dir / "evolved_FAILED.json").exists()


def test_failed_variant_write_error_keeps_the_abort(
    temp_manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
):
    run_dir = tmp_path / "run"
    real_write_text = Path.write_text

    def write_text(self, *args, **kwargs):
        if self.name == "evolved_FAILED.json":
            raise OSError("disk full")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)

    result, _, _ = _run(temp_manifest, run_dir, skip=False, scorer=failing_rows_scorer(_is_evolved, []))

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    assert result == {"decision": "aborted", "reason": "holdout_incomplete"}
    assert payload["holdout_failure"]["arm"] == "evolved"
    assert not (run_dir / "evolved_FAILED.json").exists()


def test_preserve_candidate_writes_and_hashes(temp_manifest: Path, tmp_path: Path):  # noqa: F811
    manifest = ToolManifest.from_json_file(temp_manifest)
    baseline = next(t.description for t in manifest.tools if t.name == "search_files")
    out = evolve_tool._preserve_candidate(
        tmp_path, manifest, "search_files", baseline, _EVOLVED_DESCRIPTION,
    )
    saved = (tmp_path / "evolved_FAILED.json").read_bytes()
    assert saved == _manifest_bytes(temp_manifest, _EVOLVED_DESCRIPTION)
    assert out == {"candidate_preserved": True, "candidate_sha256": hashlib.sha256(saved).hexdigest()}


def test_preserve_candidate_unchanged_or_missing_writes_nothing(
    temp_manifest: Path, tmp_path: Path,  # noqa: F811
):
    manifest = ToolManifest.from_json_file(temp_manifest)
    baseline = next(t.description for t in manifest.tools if t.name == "search_files")
    (tmp_path / "evolved_FAILED.json").write_text("STALE")
    assert evolve_tool._preserve_candidate(
        tmp_path, manifest, "search_files", baseline, baseline,
    ) == {"candidate_preserved": False}
    assert evolve_tool._preserve_candidate(
        tmp_path, manifest, "search_files", baseline, None,
    ) == {"candidate_preserved": False}
    assert (tmp_path / "evolved_FAILED.json").read_text() == "STALE"


def test_preserve_candidate_failed_write_logs_and_reports_false(
    temp_manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
):
    def boom(path: Path, text: str) -> str:
        raise OSError("disk full")

    manifest = ToolManifest.from_json_file(temp_manifest)
    baseline = next(t.description for t in manifest.tools if t.name == "search_files")
    monkeypatch.setattr(evolve_tool, "write_artifact", boom)
    with caplog.at_level("WARNING", logger=evolve_tool.logger.name):
        out = evolve_tool._preserve_candidate(
            tmp_path, manifest, "search_files", baseline, _EVOLVED_DESCRIPTION,
        )
    assert out == {"candidate_preserved": False}
    assert any(
        "evolved_FAILED.json" in r.getMessage() and "disk full" in r.getMessage()
        for r in caplog.records
    )
