"""A skill run whose holdout arm cannot be fully scored aborts without a verdict.

Drives the real pre-flight and the real holdout delegate; only the row
scorer is replaced, so a chosen artifact fails one holdout row.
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
from evolution.skills import evolve_skill
from tests.core.test_holdout_eval import failing_scorer
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _BASELINE_BODY,
    _EVOLVED_BODY,
    _SKILL_FRONTMATTER,
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _make_fake_gepa,
    _patch_stack,
    _run_evolve,
    skill_dir,  # noqa: F401 — pytest fixture, used by name
)

_real_preflight = saturation_check.saturation_preflight
_real_delegate = evolve_skill._holdout_evaluate_with_metric

_SIDE_EFFECTS = (
    "create_pr",
    "append_search_telemetry",
    "write_power_diagnostics",
    "build_lineage",
    "write_dossier",
    "_apply_in_place",
)


@pytest.mark.parametrize(
    "arm_id, skip, fails, arm, saved, gepa_runs, kinds",
    [
        ("preflight", False, _BASELINE_BODY, "baseline", False, False, ["baseline"]),
        # The evolved arm is never scored once the baseline arm failed.
        ("skipped_preflight", True, _BASELINE_BODY, "baseline", True, True, ["baseline"]),
        ("evolved", False, _EVOLVED_BODY, "evolved", True, True, ["baseline", "evolved"]),
    ],
    ids=["preflight", "skipped_preflight", "evolved"],
)
def test_incomplete_arm_aborts_without_a_verdict(
    arm_id, skip, fails, arm, saved, gepa_runs, kinds,
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    calls: list[str] = []

    result, gepa, side_effects = _run(
        skill_dir, skip=skip, scorer=failing_scorer(lambda t: t == fails, calls),
    )

    assert result is None
    payload = _latest_gate_decision(tmp_path)
    run_dir = _latest_run_dir(tmp_path)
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
    failed = run_dir / "evolved_FAILED.md"
    assert failed.exists() is saved
    if saved:
        assert failed.read_text() == evolve_skill.reassemble_skill(_SKILL_FRONTMATTER, _EVOLVED_BODY)
    assert gepa.called is gepa_runs
    assert ["evolved" if t == _EVOLVED_BODY else "baseline" for t in calls] == kinds

    for name in (
        "evolved_skill.md", "metrics.json", "lineage.json", "dossier.md",
        "power_diagnostics.json",
    ):
        assert not (run_dir / name).exists(), name
    assert not (tmp_path / "output" / "search_ledger.jsonl").exists()
    for mock in side_effects.values():
        mock.assert_not_called()


def test_abort_records_no_exception_message(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    scorer = failing_scorer(
        lambda t: t == _EVOLVED_BODY, [], error=lambda: RuntimeError("sk-SECRET-123"),
    )

    _run(skill_dir, skip=False, scorer=scorer)

    # Only exception type names leave the scorer; run.log may carry the
    # message, since per-row errors are logged there for diagnosis.
    gate = (_latest_run_dir(tmp_path) / "gate_decision.json").read_text()
    out = capsys.readouterr()
    assert '"reason": "holdout_incomplete"' in gate
    assert "sk-SECRET-123" not in gate
    assert "sk-SECRET-123" not in out.out + out.err


def test_cost_ceiling_inside_the_holdout_is_a_cost_abort(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    scorer = failing_scorer(
        lambda t: t == _EVOLVED_BODY, [], error=lambda: CostCeilingExceeded(10.0, 5.0),
    )

    result, _, _ = _run(skill_dir, skip=False, scorer=scorer)

    payload = _latest_gate_decision(tmp_path)
    assert result is None
    assert (payload["decision"], payload["reason"]) == ("aborted", "cost_ceiling_exceeded")
    assert "holdout_failure" not in payload
    run_dir = _latest_run_dir(tmp_path)
    saved = (run_dir / "evolved_FAILED.md").read_bytes()
    assert saved == evolve_skill.reassemble_skill(_SKILL_FRONTMATTER, _EVOLVED_BODY).encode()
    assert payload["candidate_preserved"] is True
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_ceiling_trip_redacts_a_new_credential(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    tok = "ghp_" + "A" * 36
    body = f"Do X better. Token {tok} here."
    scorer = failing_scorer(lambda t: t == body, [], error=lambda: CostCeilingExceeded(10.0, 5.0))
    # The static no_new_credentials check would reject this candidate before
    # the holdout, so it is passed here to reach the ceiling handler.
    monkeypatch.setattr(
        ConstraintValidator, "_check_no_new_credentials",
        lambda self, candidate, baseline: ConstraintResult(
            passed=True, constraint_name="no_new_credentials", message="ok",
        ),
    )

    _run(skill_dir, skip=False, scorer=scorer, evolved_body=body)

    run_dir = _latest_run_dir(tmp_path)
    saved = (run_dir / "evolved_FAILED.md").read_bytes()
    gate = (run_dir / "gate_decision.json").read_text()
    out = capsys.readouterr()
    assert saved == evolve_skill.reassemble_skill(
        _SKILL_FRONTMATTER, "Do X better. Token [REDACTED:github] here.",
    ).encode()
    assert tok.encode() not in saved
    assert tok not in gate
    assert tok not in out.out + out.err
    assert json.loads(gate)["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_unpriced_trip_after_the_search_keeps_the_candidate(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    scorer = failing_scorer(
        lambda t: t == _EVOLVED_BODY, [],
        error=lambda: CostCeilingExceeded(0.0, 5.0, reason="unpriced_model", model="m"),
    )

    _run(skill_dir, skip=False, scorer=scorer)

    payload = _latest_gate_decision(tmp_path)
    saved = (_latest_run_dir(tmp_path) / "evolved_FAILED.md").read_bytes()
    assert (payload["decision"], payload["reason"]) == ("aborted", "unpriced_model")
    assert saved == evolve_skill.reassemble_skill(_SKILL_FRONTMATTER, _EVOLVED_BODY).encode()
    assert payload["candidate_preserved"] is True
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_stale_failed_file_is_overwritten(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "evolved_FAILED.md").write_text("STALE")
    scorer = failing_scorer(
        lambda t: t == _EVOLVED_BODY, [], error=lambda: CostCeilingExceeded(10.0, 5.0),
    )

    _run(skill_dir, skip=False, scorer=scorer, extra_kwargs={"output_dir": run_dir})

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    saved = (run_dir / "evolved_FAILED.md").read_bytes()
    assert b"STALE" not in saved
    assert saved == evolve_skill.reassemble_skill(_SKILL_FRONTMATTER, _EVOLVED_BODY).encode()
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_failed_write_keeps_the_cost_abort(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.chdir(tmp_path)
    real_write_artifact = evolve_skill.write_artifact

    def write_artifact(path: Path, text: str) -> str:
        if path.name == "evolved_FAILED.md":
            raise OSError("disk full")
        return real_write_artifact(path, text)

    monkeypatch.setattr(evolve_skill, "write_artifact", write_artifact)
    scorer = failing_scorer(
        lambda t: t == _EVOLVED_BODY, [], error=lambda: CostCeilingExceeded(10.0, 5.0),
    )

    with caplog.at_level("WARNING", logger=evolve_skill.logger.name):
        _run(skill_dir, skip=False, scorer=scorer)

    payload = _latest_gate_decision(tmp_path)
    assert (payload["decision"], payload["reason"]) == ("aborted", "cost_ceiling_exceeded")
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert any(
        r.levelname == "WARNING" and "evolved_FAILED.md" in r.getMessage()
        and "disk full" in r.getMessage()
        for r in caplog.records
    )


def test_unencodable_candidate_keeps_the_cost_abort(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.chdir(tmp_path)
    # dspy rejects a lone surrogate in a signature, so the search never returns
    # one; it is introduced in the text the handler is about to write.
    monkeypatch.setattr(
        evolve_skill, "redact_new_credentials", lambda text, baseline: text + "\ud800",
    )
    scorer = failing_scorer(
        lambda t: t == _EVOLVED_BODY, [], error=lambda: CostCeilingExceeded(10.0, 5.0),
    )

    with caplog.at_level("WARNING", logger=evolve_skill.logger.name):
        _run(skill_dir, skip=False, scorer=scorer)

    payload = _latest_gate_decision(tmp_path)
    assert (payload["decision"], payload["reason"]) == ("aborted", "cost_ceiling_exceeded")
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert any(
        r.levelname == "WARNING" and "evolved_FAILED.md" in r.getMessage()
        for r in caplog.records
    )


def _run(
    skills_root: Path, *, skip: bool, scorer, evolved_body: str = _EVOLVED_BODY,
    extra_kwargs: dict | None = None,
) -> tuple[object, MagicMock, dict]:
    gepa = MagicMock(side_effect=_make_fake_gepa(evolved_body))
    side_effects = {name: MagicMock(name=name) for name in _SIDE_EFFECTS}
    # Shaped like the real returns, so a run that wrongly reaches them still
    # ends in a verdict instead of a mock-unpacking crash.
    side_effects["write_power_diagnostics"].return_value = (None, None)
    side_effects["build_lineage"].return_value = None
    side_effects["create_pr"].return_value = PRResult(status="skipped", reason="test")

    with _patch_stack(sat_report=_healthy_report(), fake_cache=None), \
            patch.object(evolve_skill, "saturation_preflight", new=_real_preflight), \
            patch.object(evolve_skill, "_holdout_evaluate_with_metric", new=_real_delegate), \
            patch.object(evolve_skill, "score_holdout", new=scorer), \
            patch.object(saturation_check, "score_holdout", new=scorer), \
            patch.object(evolve_skill.dspy, "GEPA", new=gepa), \
            patch.multiple(evolve_skill, **side_effects):
        result = _run_evolve(
            skill_dir=skills_root,
            extra_kwargs={
                "skip_saturation_check": skip,
                "apply_in_place": True,
                "create_pr_flag": True,
                **(extra_kwargs or {}),
            },
        )
    return result, gepa, side_effects


def test_failed_variant_write_error_keeps_the_abort(
    skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    real_write_text = Path.write_text

    def write_text(self, *args, **kwargs):
        if self.name == "evolved_FAILED.md":
            raise OSError("disk full")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)

    result, _, _ = _run(skill_dir, skip=False, scorer=failing_scorer(lambda t: t == _EVOLVED_BODY, []))

    payload = _latest_gate_decision(tmp_path)
    assert result is None
    assert (payload["reason"], payload["holdout_failure"]["arm"]) == ("holdout_incomplete", "evolved")
    assert not (_latest_run_dir(tmp_path) / "evolved_FAILED.md").exists()


_PRESERVE_SKILL = {
    "frontmatter": _SKILL_FRONTMATTER,
    "body": _BASELINE_BODY,
    "raw": f"---\n{_SKILL_FRONTMATTER}\n---\n\n{_BASELINE_BODY}\n",
}
_PRESERVE_CHANGED = f"---\n{_SKILL_FRONTMATTER}\n---\n\n{_EVOLVED_BODY}\n"
_PRESERVE_UNCHANGED = _PRESERVE_SKILL["raw"]


def test_preserve_candidate_writes_and_hashes(tmp_path: Path):
    out = evolve_skill._preserve_candidate(tmp_path, _PRESERVE_SKILL, _PRESERVE_CHANGED)
    saved = (tmp_path / "evolved_FAILED.md").read_bytes()
    assert out == {"candidate_preserved": True, "candidate_sha256": hashlib.sha256(saved).hexdigest()}


def test_preserve_candidate_unchanged_or_missing_writes_nothing(tmp_path: Path):
    (tmp_path / "evolved_FAILED.md").write_text("STALE")
    assert evolve_skill._preserve_candidate(
        tmp_path, _PRESERVE_SKILL, _PRESERVE_UNCHANGED,
    ) == {"candidate_preserved": False}
    assert evolve_skill._preserve_candidate(
        tmp_path, _PRESERVE_SKILL, None,
    ) == {"candidate_preserved": False}
    assert (tmp_path / "evolved_FAILED.md").read_text() == "STALE"


def test_preserve_candidate_failed_write_logs_and_reports_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
):
    def boom(path: Path, text: str) -> str:
        raise OSError("disk full")

    monkeypatch.setattr(evolve_skill, "write_artifact", boom)
    with caplog.at_level("WARNING", logger=evolve_skill.logger.name):
        out = evolve_skill._preserve_candidate(tmp_path, _PRESERVE_SKILL, _PRESERVE_CHANGED)
    assert out == {"candidate_preserved": False}
    assert any(
        "evolved_FAILED.md" in r.getMessage() and "disk full" in r.getMessage()
        for r in caplog.records
    )
