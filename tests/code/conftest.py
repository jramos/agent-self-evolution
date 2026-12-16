"""Shared fixtures/doubles for evolution.code tests.

``StagedRepo`` is a real on-disk ``tools/`` + ``tests/tools/`` layout that runs
real pytest (deterministic, no LLM, no venv — the tools are self-contained) with
the real outcome plugin, and duck-types the slice of :class:`WorktreeEnv` the
repair engine and gate call.
The full venv+worktree harness is exercised separately in ``test_worktree.py``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from evolution.code.outcomes import RunOutcomes, load_outcomes
from evolution.code.worktree import (
    TestRun,
    install_outcome_plugin,
    new_outcome_path,
    outcome_args,
)


def make_outcomes(process_exit, outcome, *, roster=None, collect_errors=(), deselected=(),
                  recorded_exit=None) -> RunOutcomes:
    """A recorded run whose roster defaults to exactly the nodes given an outcome."""
    return RunOutcomes(
        recorded=True,
        process_exit=process_exit,
        recorded_exit=process_exit if recorded_exit is None else recorded_exit,
        roster=tuple(outcome) if roster is None else tuple(roster),
        outcome=dict(outcome),
        collect_errors=tuple(collect_errors),
        deselected=tuple(deselected),
    )


class StagedRepo:
    """A self-contained tool+test layout under ``root``, runnable with pytest."""

    def __init__(self, root: Path):
        self.root = root
        self.worktree = root  # gate/_base_source treat this as the repo root
        # Outside the repo: the gate's file-scope check reads its git status.
        self.run_root = root.parent / f"{root.name}.evolve_run"
        (root / "tools").mkdir(parents=True, exist_ok=True)
        (root / "tests" / "tools").mkdir(parents=True, exist_ok=True)
        for rel in ("tools/__init__.py", "tests/__init__.py", "tests/tools/__init__.py"):
            (root / rel).write_text("")

    def write(self, relpath: str, src: str) -> None:
        (self.root / relpath).write_text(src)

    # -- WorktreeEnv duck-typing -----------------------------------------
    def read_tool(self, relpath: str) -> str:
        return (self.root / relpath).read_text()

    def write_tool(self, relpath: str, src: str) -> None:
        (self.root / relpath).write_text(src)

    def run_test(self, *test_paths: str, timeout: int = 120, extra_args=None,
                 full_output: bool = False) -> TestRun:
        plugin_dir = install_outcome_plugin(self.run_root)
        out_path = new_outcome_path(self.run_root)
        existing = os.environ.get("PYTHONPATH", "")
        # Built per call, not at import, so a test's monkeypatched PYTEST_ADDOPTS
        # reaches the child. No .pyc writes, as in WorktreeEnv.
        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join([existing, str(plugin_dir)] if existing
                                          else [str(plugin_dir)]),
        }
        start = time.monotonic()
        res = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--no-header",
             "-p", "no:cacheprovider", *(extra_args or []), *outcome_args(out_path),
             *test_paths],
            cwd=str(self.root), capture_output=True, text=True, timeout=timeout,
            env=env,
        )
        combined = res.stdout + "\n" + res.stderr
        out = combined if full_output else combined[-6000:]
        return TestRun(passed=res.returncode == 0, output=out,
                       duration_seconds=time.monotonic() - start,
                       exit_code=res.returncode,
                       outcomes=load_outcomes(out_path, res.returncode))

    def failing_tests(self, *node_ids: str) -> set[str]:
        """Borrow the real implementation so the double inherits its refusal.

        Re-implementing it here would let every gate test run against pre-fix
        behavior, making the invariant unenforceable exactly where the gate is
        exercised end to end.
        """
        from evolution.code.worktree import WorktreeEnv
        return WorktreeEnv.failing_tests(self, *node_ids)

    # -- git support (for gate tests that need HEAD + status) -------------
    def _git(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=str(self.root),
                              capture_output=True, text=True, timeout=60)

    def git_init_commit(self) -> None:
        self._git("init", "-q")
        self._git("config", "user.email", "t@t.t")
        self._git("config", "user.name", "t")
        self._git("add", "-A")
        self._git("commit", "-q", "-m", "baseline")

    def changed_files(self) -> list[str]:
        res = self._git("status", "--porcelain", "--untracked-files=all")
        return [line[3:].strip() for line in res.stdout.splitlines() if len(line) > 3]

    def diff(self) -> str:
        return self._git("diff").stdout


def oracle_outcomes(repo: "StagedRepo", tool: str, test: str, fixed_src: str,
                    buggy_src: str) -> RunOutcomes:
    """The upstream fix's own run of ``test``, taken the way the campaign takes it.

    Writes ``fixed_src``, runs ``test``, then puts ``buggy_src`` back so the repo
    is left at the state the repair starts from.
    """
    repo.write_tool(tool, fixed_src)
    try:
        o = repo.run_test(test, extra_args=["--tb=no"]).outcomes
    finally:
        repo.write_tool(tool, buggy_src)
    assert o is not None and o.complete, o
    return o


# Buggy and fixed are equal-length (only the operator differs) so the toy
# fixture stays above the realistic 0.8 retain floor — real tool files are large
# and a one-operator fix never trips it; a 2-line toy would without this care.
BUGGY_CALC = "def add(a, b):\n    return a - b\n"
FIXED_CALC = "def add(a, b):\n    return a + b\n"
VISIBLE_TEST = "from tools.calc import add\n\n\ndef test_add_visible():\n    assert add(2, 3) == 5\n"
HOLDOUT_TEST = "from tools.calc import add\n\n\ndef test_add_holdout():\n    assert add(10, 20) == 30\n"


class ProposerLMStub:
    """Stands in for a factory-built proposer LM; ``copy`` records its kwargs."""

    def __init__(self) -> None:
        self.copies: list[dict] = []

    def copy(self, **kwargs) -> "ProposerLMStub":
        self.copies.append(kwargs)
        return self


class ProposerProbe:
    """A resolution whose factory records every LM it builds, and a resolver
    that records every call and returns it. ``raw_lms`` records stock
    ``dspy.LM`` constructions once ``spy_raw_lm`` is applied."""

    def __init__(self, model: str, *, factory_error: BaseException | None = None) -> None:
        from evolution.core.hermes_provider import ResolvedLM

        self.built: list[ProposerLMStub] = []
        self.resolve_calls: list[dict] = []
        self.raw_lms: list[tuple] = []
        self.factory_error = factory_error
        self.rlm = ResolvedLM(model, {}, "t", lm_factory=self._factory)

    def _factory(self) -> ProposerLMStub:
        if self.factory_error is not None:
            raise self.factory_error
        self.built.append(ProposerLMStub())
        return self.built[-1]

    def resolve(self, *args, **kwargs):
        self.resolve_calls.append(kwargs)
        return self.rlm

    def spy_raw_lm(self, monkeypatch) -> "ProposerProbe":
        import dspy

        monkeypatch.setattr(dspy, "LM",
                            lambda *a, **k: self.raw_lms.append(a) or ProposerLMStub())
        return self
