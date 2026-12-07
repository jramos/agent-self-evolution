"""The run-report renderer must cope with a grouped run that had too few
sessions for an interval (null bootstrap bounds)."""

from __future__ import annotations

import json
from pathlib import Path

from generate_report import _extract_run_data, _fmt_bound


def _gate(bootstrap: dict) -> dict:
    return {
        "bootstrap": bootstrap, "dataset": {"size_holdout": 42, "size_train": 12, "size_val": 6,
                                            "size_total": 60},
        "avg_baseline": 0.5, "avg_evolved": 0.55, "growth_pct": 0.0,
        "baseline_chars": 100, "evolved_chars": 100, "decision": "reject",
        "decision_rule_used": "non_inferiority",
    }


def _write(tmp_path: Path, bootstrap: dict) -> Path:
    run = tmp_path / "output" / "demo" / "20261206_000000"
    run.mkdir(parents=True)
    (run / "gate_decision.json").write_text(json.dumps(_gate(bootstrap)))
    return run


def test_no_interval_renders_as_unavailable(tmp_path):
    ctx = _extract_run_data(_write(tmp_path, {
        "mean": 0.05, "lower_bound": None, "upper_bound": None, "n_examples": 42,
        "n_resamples": 2000, "confidence": 0.9, "resampled_by": "group", "n_groups": 14,
        "min_groups": 15, "interval_available": False, "reason": "too_few_groups",
    }))
    assert ctx["bootstrap_lower"] is None and ctx["bootstrap_upper"] is None
    assert "14 independent sessions" in ctx["bootstrap_interpretation"]
    assert _fmt_bound(None) == "N/A"


def test_default_prose_renders_a_run_without_an_interval(tmp_path):
    import yaml
    from generate_report import REPO_ROOT, _fmt

    ctx = _extract_run_data(_write(tmp_path, {
        "mean": 0.05, "lower_bound": None, "upper_bound": None, "n_examples": 42,
        "n_resamples": 2000, "confidence": 0.9, "resampled_by": "group", "n_groups": 14,
        "min_groups": 15, "interval_available": False, "reason": "too_few_groups",
    }))
    prose = yaml.safe_load((REPO_ROOT / "reports" / "phase1_prose.yaml").read_text())
    text = _fmt(prose["executive_summary"]["run_summary"], ctx)
    assert "[N/A, N/A]" in text


def test_row_interval_unchanged(tmp_path):
    ctx = _extract_run_data(_write(tmp_path, {
        "mean": 0.05, "lower_bound": 0.01, "upper_bound": 0.09, "n_examples": 42,
        "n_resamples": 2000, "confidence": 0.9,
    }))
    assert ctx["bootstrap_lower"] == 0.01
    assert ctx["ci_zero_phrase"] == "excluding zero"
    assert _fmt_bound(0.01) == "+0.010"
