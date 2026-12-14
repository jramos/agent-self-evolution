"""A skill run whose holdout arm cannot be fully scored aborts without a verdict.

Drives the real pre-flight and the real holdout delegate; only the row
scorer is replaced, so a chosen artifact fails one holdout row.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evolution.core import saturation_check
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
        # RF5: the evolved arm is never scored once the baseline arm failed.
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
    assert not (_latest_run_dir(tmp_path) / "evolved_FAILED.md").exists()


def _run(skills_root: Path, *, skip: bool, scorer) -> tuple[object, MagicMock, dict]:
    gepa = MagicMock(side_effect=_make_fake_gepa(_EVOLVED_BODY))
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
