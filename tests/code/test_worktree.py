"""Integration test for the isolated worktree+venv harness.

Builds a tiny synthetic *installable* git repo and drives the real
:class:`WorktreeEnv`: git worktree → ``--system-site-packages`` venv →
``pip install -e --no-deps`` → the authoritative-import guard → run a test →
teardown. This validates the mechanism end-to-end. The cross-install *shadowing*
that matters for the real Hermes checkout is validated empirically at runtime by
``assert_authoritative`` (there is no competing install in this synthetic repo),
which is exactly why that guard exists.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from evolution.code import worktree
from evolution.code.worktree import WorktreeEnv, WorktreeError, prune_orphan_worktrees

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git required for worktree harness"
)

_PYPROJECT = """\
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "synthtool"
version = "0.1.0"
requires-python = ">=3.9"

[tool.setuptools]
packages = ["tools"]
"""

_TOOL_OK = "def add(a, b):\n    return a + b\n"
_TEST = "from tools.calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


@pytest.fixture
def synth_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "synthtool"
    (repo / "tools").mkdir(parents=True)
    (repo / "tests" / "tools").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(_PYPROJECT)
    (repo / ".gitignore").write_text("*.egg-info/\n")
    (repo / "tools" / "__init__.py").write_text("")
    (repo / "tools" / "calc.py").write_text(_TOOL_OK)
    (repo / "tests" / "__init__.py").write_text("")
    (repo / "tests" / "tools" / "__init__.py").write_text("")
    (repo / "tests" / "tools" / "test_calc.py").write_text(_TEST)
    for args in (
        ["init", "-q"],
        ["config", "user.email", "t@t.t"],
        ["config", "user.name", "t"],
        ["add", "-A"],
        ["commit", "-q", "-m", "baseline"],
    ):
        subprocess.run(["git", *args], cwd=str(repo), check=True,
                       capture_output=True, text=True)
    return repo


class TestWorktreeEnv:
    def test_full_lifecycle(self, synth_repo: Path):
        env = WorktreeEnv.create(synth_repo, base_ref="HEAD")
        try:
            # Guard: the synthetic 'tools' package resolves from the worktree.
            env.assert_authoritative("tools")
            assert env.python.exists()

            ok = env.run_test("tests/tools/test_calc.py")
            assert ok.passed, ok.output

            # A repair the loop would write: break the tool, observe red.
            env.write_tool("tools/calc.py", "def add(a, b):\n    return a - b\n")
            red = env.run_test("tests/tools/test_calc.py")
            assert not red.passed
            assert "tools/calc.py" in env.changed_files()
            assert "def add" in env.diff()
        finally:
            worktree_path = env.worktree
            env.destroy()
        assert not worktree_path.exists()

    def test_destroy_keeps_other_worktree_registrations(self, synth_repo: Path, tmp_path: Path):
        user_wt = tmp_path / "user-wt"
        subprocess.run(["git", "worktree", "add", "--detach", str(user_wt), "HEAD"],
                       cwd=synth_repo, check=True, capture_output=True)
        shutil.rmtree(user_wt)
        env = WorktreeEnv.create(synth_repo, base_ref="HEAD")
        own = str(env.worktree)
        env.destroy()
        listed = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=synth_repo,
                                check=True, capture_output=True, text=True).stdout
        assert "user-wt" in listed
        assert own not in listed

    def test_run_records_outcomes_outside_the_worktree(self, synth_repo: Path):
        with WorktreeEnv.create(synth_repo, base_ref="HEAD") as env:
            env.assert_authoritative("tools")

            ok = env.run_test("tests/tools/test_calc.py")

            assert ok.outcomes.clean_pass and ok.outcomes.passed == {
                "tests/tools/test_calc.py::test_add"}
            assert (env._root / "pytest_plugin" / "_evolve_code_outcomes.py").exists()
            assert list((env._root / "outcomes").iterdir()) == []
            assert env.changed_files() == []

    def test_guard_trips_on_import_outside_worktree(self, synth_repo: Path):
        # 'os' is stdlib — resolves outside the worktree, so the guard must
        # refuse to trust the environment.
        with WorktreeEnv.create(synth_repo, base_ref="HEAD") as env:
            with pytest.raises(WorktreeError, match="isolation breach"):
                env.assert_authoritative("os")

    def test_create_rejects_bad_ref(self, synth_repo: Path):
        with pytest.raises(WorktreeError):
            WorktreeEnv.create(synth_repo, base_ref="no-such-ref-xyz")


def test_forced_args_follow_caller_args(tmp_path: Path, monkeypatch):
    """pytest keeps the last value of a repeated option, so order is the guarantee."""
    monkeypatch.setattr(worktree, "sandbox_available", lambda: False)
    root = tmp_path / "run"
    (root / "wt").mkdir(parents=True)
    env = WorktreeEnv(tmp_path / "repo", root, root / "wt", root / "venv")
    seen: dict = {}

    def fake_run(args, *, cwd, timeout, env=None):
        seen["argv"] = args
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(worktree, "_run", fake_run)

    env.run_test("t.py", extra_args=["--maxfail=1"])

    argv = seen["argv"]
    assert argv.index("--maxfail=0") > argv.index("--maxfail=1")
    assert argv[-1] == "t.py"


class TestPruneOrphans:
    def test_removes_orphan_evolve_code_worktree(self, synth_repo: Path):
        # Simulate a hard-killed run's leak: an evolve_code_*/wt worktree whose
        # process died before destroy() could run.
        root = Path(tempfile.mkdtemp(prefix="evolve_code_"))
        wt = root / "wt"
        subprocess.run(["git", "-C", str(synth_repo), "worktree", "add", "--detach",
                        str(wt), "HEAD"], check=True, capture_output=True)
        listing = subprocess.run(["git", "-C", str(synth_repo), "worktree", "list"],
                                 capture_output=True, text=True).stdout
        assert str(wt) in listing  # leak present
        try:
            removed = prune_orphan_worktrees(synth_repo)
            assert removed >= 1
            after = subprocess.run(["git", "-C", str(synth_repo), "worktree", "list"],
                                   capture_output=True, text=True).stdout
            assert str(wt) not in after          # registration gone
            assert not root.exists()             # tmpdir removed
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_leaves_non_evolve_code_worktrees_alone(self, synth_repo: Path, tmp_path: Path):
        # A worktree NOT under the evolve_code_ prefix must be untouched.
        other = tmp_path / "user_wt"
        subprocess.run(["git", "-C", str(synth_repo), "worktree", "add", "--detach",
                        str(other), "HEAD"], check=True, capture_output=True)
        try:
            prune_orphan_worktrees(synth_repo)
            listing = subprocess.run(["git", "-C", str(synth_repo), "worktree", "list"],
                                     capture_output=True, text=True).stdout
            assert str(other) in listing  # untouched
        finally:
            subprocess.run(["git", "-C", str(synth_repo), "worktree", "remove", "--force",
                            str(other)], capture_output=True)


class TestDestroyFailures:
    @staticmethod
    def _env(synth_repo: Path) -> WorktreeEnv:
        return WorktreeEnv.create(synth_repo, base_ref="HEAD")

    def test_failed_remove_warns_with_the_scoped_command_and_still_removes_the_tempdir(
        self, synth_repo: Path, monkeypatch, caplog
    ):
        env = self._env(synth_repo)
        root = env._root
        monkeypatch.setattr(
            worktree, "_run",
            lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "fatal: locked"),
        )
        with caplog.at_level(logging.WARNING, logger="evolution.code.worktree"):
            env.destroy()
        [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
        message = record.getMessage()
        assert f"git -C {synth_repo} worktree remove --force {env.worktree}" in message
        assert "fatal: locked" in message
        assert not root.exists()
        subprocess.run(["git", "worktree", "remove", "--force", str(env.worktree)],
                       cwd=synth_repo, capture_output=True)

    def test_timeout_warns_and_still_removes_the_tempdir(self, synth_repo: Path, monkeypatch, caplog):
        env = self._env(synth_repo)
        root = env._root

        def boom(*a, **k):
            raise subprocess.TimeoutExpired(a[0], 60)

        monkeypatch.setattr(worktree, "_run", boom)
        with caplog.at_level(logging.WARNING, logger="evolution.code.worktree"):
            env.destroy()
        [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert "worktree remove --force" in record.getMessage()
        assert "TimeoutExpired" in record.getMessage()
        assert not root.exists()
        subprocess.run(["git", "worktree", "remove", "--force", str(env.worktree)],
                       cwd=synth_repo, capture_output=True)

    def test_clean_destroy_does_not_warn(self, synth_repo: Path, caplog):
        env = self._env(synth_repo)
        with caplog.at_level(logging.WARNING, logger="evolution.code.worktree"):
            env.destroy()
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
