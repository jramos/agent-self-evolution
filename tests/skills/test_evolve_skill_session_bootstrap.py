"""A grouped (session-mined) holdout is gated on a bootstrap that resamples
sessions; with too few sessions the interval rules fail closed. Reuses the real
``evolve()`` harness with a grouped dataset and chosen per-row holdout scores.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.core.stats import paired_bootstrap
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _patch_stack,
    _run_evolve,
    skill_dir,  # noqa: F401 — pytest fixture, used by name
)

_ROWS_PER_SESSION = 3


def _grouped(n_sessions: int) -> EvalDataset:
    def rows(prefix: str, n: int, group: bool) -> list[EvalExample]:
        return [
            EvalExample(task_input=f"{prefix}{i}", expected_behavior="e",
                        split_group=f"copilot:session:{prefix}{i // _ROWS_PER_SESSION}" if group else None)
            for i in range(n)
        ]
    return EvalDataset(
        train=rows("train", 12, True), val=rows("val", 6, True),
        holdout=rows("hold", n_sessions * _ROWS_PER_SESSION, True),
    )


def _scores(n_sessions: int) -> tuple[list[float], list[float], list[str]]:
    """Half the sessions gain 0.35, half lose 0.25 — a correlated holdout."""
    baseline, evolved, groups = [], [], []
    for s in range(n_sessions):
        delta = 0.35 if s % 2 == 0 else -0.25
        for _ in range(_ROWS_PER_SESSION):
            baseline.append(0.5)
            evolved.append(0.5 + delta)
            groups.append(f"s{s}")
    return baseline, evolved, groups


def test_precondition_row_interval_passes_session_interval_fails():
    b, e, g = _scores(16)
    assert paired_bootstrap(b, e)["lower_bound"] >= -0.05
    assert paired_bootstrap(b, e, groups=g)["lower_bound"] < -0.05


def _run(tmp_path, monkeypatch, n_sessions: int, quality_gate: str) -> dict:
    monkeypatch.chdir(tmp_path)
    b, e, _ = _scores(n_sessions)
    builder = MagicMock()
    builder.generate.return_value = _grouped(n_sessions)
    holdout = patch("evolution.skills.evolve_skill._holdout_evaluate_with_metric",
                    side_effect=[(sum(b) / len(b), b), (sum(e) / len(e), e)])
    with _patch_stack(sat_report=_healthy_report(), fake_cache=None), holdout, \
            patch("evolution.skills.evolve_skill.SyntheticDatasetBuilder", return_value=builder):
        _run_evolve(skill_dir=tmp_path / "skills", extra_kwargs={
            "closed_loop_suite_path": None, "regression_guard": None,
            "skip_saturation_check": True, "quality_gate": quality_gate,
        })
    return _latest_gate_decision(tmp_path)


class TestSkillSessionBootstrap:
    def test_session_interval_rejects_a_correlated_holdout(self, tmp_path, monkeypatch, skill_dir, capsys):  # noqa: F811
        payload = _run(tmp_path, monkeypatch, 16, "non-inferiority")
        assert payload["decision_rule_used"] == "non_inferiority"
        assert payload["bootstrap"]["resampled_by"] == "group"
        assert payload["bootstrap"]["n_groups"] == 16
        assert payload["decision"] == "reject"
        index = payload["dataset"]["holdout_group_index"]
        b, e, _ = _scores(16)
        assert paired_bootstrap(b, e, groups=index) == payload["bootstrap"]
        assert "copilot:session" not in json.dumps(payload)

    def test_too_few_sessions_has_no_interval_and_rejects(self, tmp_path, monkeypatch, skill_dir, capsys):  # noqa: F811
        payload = _run(tmp_path, monkeypatch, 14, "non-inferiority")
        assert payload["bootstrap"]["lower_bound"] is None
        assert payload["bootstrap"]["reason"] == "too_few_groups"
        assert payload["decision"] == "reject"
        out = capsys.readouterr().out
        assert "no interval" in out and "a session interval needs at least 15" in " ".join(out.split())

    def test_mean_only_rule_is_unchanged(self, tmp_path, monkeypatch, skill_dir):  # noqa: F811
        payload = _run(tmp_path, monkeypatch, 14, "off")
        assert payload["decision_rule_used"] == "no_regression_only"
        assert payload["decision"] == "deploy"

    def test_power_diagnostics_are_labelled(self, tmp_path, monkeypatch, skill_dir):  # noqa: F811
        _run(tmp_path, monkeypatch, 16, "non-inferiority")
        power = json.loads((_latest_run_dir(tmp_path) / "power_diagnostics.json").read_text())
        assert power["n_groups"] == 16 and power["rows_treated_as_independent"] is True
