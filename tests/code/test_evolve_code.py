"""CLI boundaries of ``evolve_code`` (no LM, no worktree)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from evolution.code import worktree
from evolution.code.evolve_code import main


def test_refused_hermes_profile_exits_two_before_repair(tmp_path):
    root = Path.home() / ".hermes"
    root.mkdir(parents=True)
    (root / "active_profile").write_text("ghost")
    env = MagicMock(unsafe=True)  # the env has an assert_authoritative method
    env.run_test.return_value = worktree.TestRun(
        passed=False, output="1 failed", duration_seconds=0.1, exit_code=1
    )
    with patch("evolution.code.evolve_code.WorktreeEnv.create", return_value=env), \
         patch("evolution.code.evolve_code.RepairEngine") as engine:
        res = CliRunner().invoke(main, [
            "--repo", str(tmp_path), "--tool", "tools/t.py",
            "--visible-test", "tests/test_t.py", "--holdout-test", "tests/test_h.py",
            "--output-dir", str(tmp_path / "out"),
        ], env={"COLUMNS": "200"})
    engine.assert_not_called()
    env.destroy.assert_called_once()
    assert res.exit_code == 2, res.output
    assert "hermes profile create ghost" in res.output
    assert "Hermes home" in res.output
    assert isinstance(res.exception, SystemExit)
