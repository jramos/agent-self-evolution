"""CLI guards for the monitor sentinel."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from evolution.monitor.__main__ import main
from evolution.monitor.sentinel import RepairCandidate


def _candidate() -> RepairCandidate:
    return RepairCandidate(
        tool_path="tools/t.py", test_path="tests/test_t.py", fix_sha="a" * 40,
        parent_sha="b" * 40, kind="bug_fix", committed_at="2026-01-01T00:00:00+00:00",
    )


def test_attempt_top_requires_cost_cap(tmp_path: Path):
    # --attempt-top is the only step that spends; the CLI must refuse to run it
    # uncapped. The guard fires before any scan, so an empty dir suffices for --repo.
    res = CliRunner().invoke(main, ["--repo", str(tmp_path), "--attempt-top", "3"])
    assert res.exit_code != 0
    assert "max-cost-usd" in res.output


def test_attempt_with_refused_hermes_profile_exits_two(tmp_path: Path):
    root = Path.home() / ".hermes"
    root.mkdir(parents=True)
    (root / "active_profile").write_text("ghost")
    with patch("evolution.monitor.__main__.scan", return_value=[_candidate()]), \
         patch("evolution.code.worktree.prune_orphan_worktrees", return_value=0), \
         patch("evolution.monitor.attempt.run_organism") as organism:
        res = CliRunner().invoke(main, [
            "--repo", str(tmp_path), "--attempt-top", "1", "--max-cost-usd", "1",
            "--output-dir", str(tmp_path / "out"),
        ], env={"COLUMNS": "200"})
    organism.assert_not_called()
    assert res.exit_code == 2, res.output
    assert "hermes profile create ghost" in res.output
    assert "Hermes home" in res.output
    assert isinstance(res.exception, SystemExit)


def test_attempt_with_failing_provider_exits_two(tmp_path: Path):
    from evolution.core.hermes_provider import HermesProviderError
    from tests.code.conftest import ProposerProbe

    probe = ProposerProbe(
        "openai/gpt-4.1-mini",
        factory_error=HermesProviderError("Nous Portal agent key mint failed"))
    with patch("evolution.monitor.__main__.scan", return_value=[_candidate()]), \
         patch("evolution.code.worktree.prune_orphan_worktrees", return_value=0), \
         patch("evolution.core.hermes_provider.resolve_default_lm", side_effect=probe.resolve), \
         patch("evolution.monitor.attempt.run_organism") as organism:
        res = CliRunner().invoke(main, [
            "--repo", str(tmp_path), "--attempt-top", "1", "--max-cost-usd", "1",
            "--output-dir", str(tmp_path / "out"),
        ])
    organism.assert_not_called()
    assert res.exit_code == 2, res.output
    assert isinstance(res.exception, SystemExit)
    out = " ".join(res.output.split())
    assert "Authentication:" in out and "mint failed" in out
