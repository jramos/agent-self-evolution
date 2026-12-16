"""JSONL ledger append/resume + summary aggregation."""

from __future__ import annotations

from evolution.orchestrator.history import (
    LEDGER_NAME,
    append_row,
    build_summary,
    load_done,
    render_summary_md,
)


def _row(spec_index, phase, name, status, decision, run_dir=None):
    return {"spec_index": spec_index, "phase": phase, "name": name,
            "status": status, "decision": decision, "run_dir": run_dir}


def test_append_and_load_done_keys_on_index_phase_name(tmp_path):
    ledger = tmp_path / LEDGER_NAME
    append_row(ledger, _row(0, "skills", "a", "passed", "deploy"))
    append_row(ledger, _row(1, "tools", "b", "passed", "reject"))
    done = load_done(ledger)
    assert set(done) == {"0:skills:a", "1:tools:b"}
    assert done["0:skills:a"]["decision"] == "deploy"


def test_load_done_missing_file_is_empty(tmp_path):
    assert load_done(tmp_path / "nope.jsonl") == {}


def test_build_summary_aggregates_and_lists_deployable():
    rows = [
        _row(0, "skills", "a", "passed", "deploy", run_dir="output/x"),
        _row(1, "tools", "b", "passed", "reject"),
        _row(2, "code", "c", "failed", "missing"),
    ]
    summary = build_summary(rows, run_id="RID", stopped_early=False)
    assert summary["by_status"] == {"passed": 2, "failed": 1}
    assert summary["by_decision"] == {"deploy": 1, "reject": 1, "missing": 1}
    assert summary["deployable"] == [{"phase": "skills", "name": "a", "run_dir": "output/x"}]
    assert summary["n_phases"] == 3


def test_deployable_requires_passed_status():
    # An aborted phase whose stale/partial gate says "deploy" must NOT be offered
    # for deploy review.
    rows = [_row(0, "code", "c", "aborted", "deploy", run_dir="output/x")]
    summary = build_summary(rows, run_id="R", stopped_early=False)
    assert summary["deployable"] == []


def test_render_summary_md_mentions_propose_only_and_deployable():
    rows = [_row(0, "tools", "fetch", "passed", "deploy", run_dir="output/x")]
    md = render_summary_md(build_summary(rows, run_id="RID", stopped_early=False))
    assert "Propose-only" in md
    assert "tools/fetch" in md
    assert "RID" in md


def _pr_failed_row(**extra):
    return {**_row(2, "tools", "fetch", "failed", "deploy", run_dir="output/y"),
            "pr_status": "failed", "pr_pushed": "unknown", "pr_branch": "evolve/f", **extra}


def test_build_summary_lists_pr_not_opened():
    rows = [_row(0, "skills", "a", "passed", "deploy", run_dir="output/a"),
            _pr_failed_row(),
            _row(3, "tools", "z", "failed", "missing")]
    summary = build_summary(rows, run_id="R", stopped_early=False)
    assert summary["pr_not_opened"] == [{
        "phase": "tools", "name": "fetch", "run_dir": "output/y",
        "branch": "evolve/f", "pushed": "unknown"}]
    assert build_summary(rows[:1], run_id="R", stopped_early=False)["pr_not_opened"] == []


def test_render_summary_md_pr_not_opened_without_branch():
    row = _pr_failed_row(pr_branch=None, pr_pushed=None)
    md = render_summary_md(build_summary([row], run_id="R", stopped_early=False))
    assert "PR not opened (retry by hand; see the run's gate_decision.json):" in md
    assert "  - tools/fetch: branch \u2014, pushed \u2014 \u2192 output/y" in md
    assert "gh " not in md


def test_render_summary_md_pr_not_opened_without_run_dir():
    row = _pr_failed_row(run_dir=None)
    md = render_summary_md(build_summary([row], run_id="R", stopped_early=False))
    assert "  - tools/fetch: branch evolve/f, pushed unknown \u2192 \u2014" in md.splitlines()
    assert "None" not in md
