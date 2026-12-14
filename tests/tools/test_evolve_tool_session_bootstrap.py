"""A grouped (session-mined) tool holdout is gated on a bootstrap that
resamples sessions; with too few sessions the interval rules fail closed."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.core.holdout_eval import HoldoutRows
from evolution.core.stats import paired_bootstrap
from tests.tools.test_evolve_tool_cl_aware_gate import (
    FIXTURES,
    _healthy_report,
    _patch_stack,
    _run_evolve,
)

_ROWS_PER_SESSION = 3


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    dst = tmp_path / "manifest.json"
    dst.write_text((FIXTURES / "multiple_tools.json").read_text())
    return dst


def _grouped(n_sessions: int) -> EvalDataset:
    def rows(prefix: str, n: int) -> list[EvalExample]:
        return [
            EvalExample(task_input=f"{prefix}{i}", expected_behavior="search_files",
                        split_group=f"hermes:session:{prefix}{i // _ROWS_PER_SESSION}")
            for i in range(n)
        ]
    return EvalDataset(train=rows("train", 12), val=rows("val", 6),
                       holdout=rows("hold", n_sessions * _ROWS_PER_SESSION))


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


def _run(manifest: Path, run_dir: Path, n_sessions: int, quality_gate: str, dataset=None) -> dict:
    b, e, _ = _scores(n_sessions)
    holdout = patch("evolution.tools.evolve_tool._holdout_evaluate_with_metric",
                    side_effect=[HoldoutRows(sum(b) / len(b), b), HoldoutRows(sum(e) / len(e), e)])
    with _patch_stack(sat_report=_healthy_report(), fake_cache=MagicMock()), holdout, \
            patch("evolution.tools.evolve_tool.split_examples",
                  return_value=dataset or _grouped(n_sessions)):
        _run_evolve(manifest_path=manifest, output_dir=run_dir, extra_kwargs={
            "closed_loop_suite_path": None, "skip_saturation_check": True,
            "quality_gate": quality_gate,
        })
    return json.loads((run_dir / "gate_decision.json").read_text())


class TestToolSessionBootstrap:
    def test_session_interval_rejects_a_correlated_holdout(self, manifest, tmp_path):
        payload = _run(manifest, tmp_path / "run", 16, "non-inferiority")
        assert payload["decision_rule_used"] == "non_inferiority"
        assert payload["bootstrap"]["resampled_by"] == "group"
        assert payload["bootstrap"]["n_groups"] == 16
        assert payload["decision"] == "reject"
        index = payload["dataset"]["holdout_group_index"]
        b, e, _ = _scores(16)
        assert paired_bootstrap(b, e, groups=index) == payload["bootstrap"]
        assert "hermes:session" not in json.dumps(payload)

    def test_too_few_sessions_has_no_interval_and_rejects(self, manifest, tmp_path, capsys):
        payload = _run(manifest, tmp_path / "run", 14, "non-inferiority")
        assert payload["bootstrap"]["lower_bound"] is None
        assert payload["decision"] == "reject"
        out = " ".join(capsys.readouterr().out.split())
        assert "no interval" in out and "a session interval needs at least 15" in out

    def test_mean_only_rule_is_unchanged(self, manifest, tmp_path):
        payload = _run(manifest, tmp_path / "run", 14, "off")
        assert payload["decision_rule_used"] == "no_regression_only"
        assert payload["decision"] == "deploy"

    def test_ungrouped_bootstrap_block_is_the_legacy_dict(self, manifest, tmp_path):
        b, e, _ = _scores(16)
        ungrouped = EvalDataset(
            train=[EvalExample(task_input=f"t{i}", expected_behavior="search_files") for i in range(12)],
            val=[EvalExample(task_input=f"v{i}", expected_behavior="search_files") for i in range(6)],
            holdout=[EvalExample(task_input=f"h{i}", expected_behavior="search_files") for i in range(48)],
        )
        payload = _run(manifest, tmp_path / "run", 16, "non-inferiority", dataset=ungrouped)
        assert json.dumps(payload["bootstrap"], sort_keys=True) == json.dumps(
            paired_bootstrap(b, e), sort_keys=True)
        assert "holdout_group_index" not in payload["dataset"]
        assert payload["decision"] == "deploy"

    def test_power_diagnostics_are_labelled(self, manifest, tmp_path):
        _run(manifest, tmp_path / "run", 16, "non-inferiority")
        power = json.loads((tmp_path / "run" / "power_diagnostics.json").read_text())
        assert power["n_groups"] == 16 and power["rows_treated_as_independent"] is True
