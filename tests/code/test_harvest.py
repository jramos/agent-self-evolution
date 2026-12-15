"""Tests for the real-bug harvester."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from evolution.code import harvest
from evolution.code.harvest import (
    Candidate,
    HarvestedBug,
    Invalid,
    discover_targets,
    establish_organism,
    harvest_candidates,
    recon,
    tool_for_test,
    validate_candidate,
)
from evolution.code.outcomes import RunOutcomes
from evolution.code.worktree import NonAuthoritativeRunError, WorktreeError
from evolution.code.worktree import TestRun as _Run
from tests.code.conftest import StagedRepo, make_outcomes

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git required for the harvester"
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

_TEST_ONE = "from tools.calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
_TEST_TWO = _TEST_ONE + "\n\ndef test_add_again():\n    assert add(10, 20) == 30\n"


def _commit(repo: Path, msg: str) -> str:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t.t", "-c", "user.name=t",
                    "commit", "-q", "-m", msg], check=True, capture_output=True)
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def bug_repo(tmp_path: Path):
    """A repo with a buggy parent commit and a fix commit touching tool + test."""
    repo = tmp_path / "synthtool"
    (repo / "tools").mkdir(parents=True)
    (repo / "tests" / "tools").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(_PYPROJECT)
    (repo / "tools" / "__init__.py").write_text("")
    (repo / "tests" / "__init__.py").write_text("")
    (repo / "tests" / "tools" / "__init__.py").write_text("")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
    # Parent: buggy tool + the one test.
    (repo / "tools" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (repo / "tests" / "tools" / "test_calc.py").write_text(_TEST_ONE)
    parent = _commit(repo, "buggy baseline")
    # Fix: correct the tool AND touch the test file (adds a case) — bug-fix shape.
    (repo / "tools" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (repo / "tests" / "tools" / "test_calc.py").write_text(_TEST_TWO)
    fix = _commit(repo, "fix add()")
    return repo, parent, fix


class TestDiscovery:
    def test_tool_for_test_maps_convention(self):
        assert tool_for_test("tests/tools/test_calc.py") == "tools/calc.py"
        assert tool_for_test("tests/tools/conftest.py") is None
        assert tool_for_test("tools/calc.py") is None

    def test_discover_targets_finds_pair(self, bug_repo):
        repo, _, _ = bug_repo
        assert ("tools/calc.py", "tests/tools/test_calc.py") in discover_targets(repo)

    def test_harvest_candidates_finds_fix_commit(self, bug_repo):
        repo, parent, fix = bug_repo
        cands = harvest_candidates(repo)
        assert any(c.fix_sha == fix and c.parent_sha == parent
                   and c.tool_path == "tools/calc.py" for c in cands)


class TestValidity:
    def test_validate_candidate_finds_bug_tests(self, bug_repo):
        repo, parent, fix = bug_repo
        bug = validate_candidate(repo, Candidate(
            "tools/calc.py", "tests/tools/test_calc.py", fix, parent))
        assert bug is not None
        # Both tests assert the fixed behavior; the buggy parent fails both.
        assert any("test_add" in t for t in bug.bug_tests)
        assert len(bug.bug_tests) >= 1

    def test_not_buggy_parent_is_not_valid(self, bug_repo, tmp_path):
        # Use fix as both parent and fix: the fix source passes its own tests, so
        # the parent fails nothing and there are no bug tests.
        repo, _, fix = bug_repo
        bug = validate_candidate(repo, Candidate(
            "tools/calc.py", "tests/tools/test_calc.py", fix, fix))
        assert bug == Invalid("not_valid")

    @pytest.fixture
    def stubbed(self, monkeypatch):
        """Replace the worktree, git and organism setup so each reason is reachable."""
        state = {"create": None, "git_rc": 0, "establish": None}

        class _Env:
            def assert_authoritative(self, *a, **k): ...
            def destroy(self): ...

        def create(cls, *a, **k):
            if state["create"] is not None:
                raise state["create"]
            return _Env()

        def git(repo, *args, **k):
            return subprocess.CompletedProcess(args, state["git_rc"], "def add(): ...\n", "")

        def establish(env, tool_path, test_path, parent_src):
            effect = state["establish"]
            if isinstance(effect, BaseException):
                raise effect
            return effect.pop(0) if isinstance(effect, list) else effect

        monkeypatch.setattr(harvest.WorktreeEnv, "create", classmethod(create))
        monkeypatch.setattr(harvest, "_git", git)
        monkeypatch.setattr(harvest, "establish_organism", establish)
        return state

    _C = Candidate("tools/calc.py", "tests/tools/test_calc.py", "f" * 40, "p" * 40)

    def test_inconclusive_run_is_its_own_reason(self, stubbed):
        stubbed["establish"] = NonAuthoritativeRunError("oracle hung")
        assert validate_candidate(Path("/repo"), self._C) == Invalid("run_inconclusive")

    def test_worktree_failure_is_its_own_reason(self, stubbed):
        stubbed["create"] = WorktreeError("venv build failed")
        assert validate_candidate(Path("/repo"), self._C) == Invalid("worktree_failed")

    def test_missing_parent_source(self, stubbed):
        stubbed["git_rc"] = 128
        assert validate_candidate(Path("/repo"), self._C) == Invalid("source_missing")

    def test_recon_returns_only_valid_bugs(self, stubbed):
        oracle = make_outcomes(0, {"t::a": "passed"})
        stubbed["establish"] = [((), oracle), (("t::a",), oracle)]
        second = Candidate("tools/calc.py", "tests/tools/test_calc.py", "e" * 40, "d" * 40)
        seen = []

        found = recon(Path("/repo"), [self._C, second],
                      on_result=lambda c, r: seen.append((c, r)))

        bug = HarvestedBug(tool_path="tools/calc.py", test_path="tests/tools/test_calc.py",
                           fix_sha="e" * 40, parent_sha="d" * 40, bug_tests=("t::a",),
                           fail_excerpt="t::a")
        assert found == [bug]
        assert seen == [(self._C, Invalid("not_valid")), (second, bug)]


T = "tests/tools/test_ready.py"
_READY_TESTS = (
    "import pytest\n\nfrom tools.ready import add, ready\n\n\n"
    "def test_a():\n    assert add(2, 3) == 5\n\n\n"
    "def test_b():\n    if not ready():\n        pytest.skip('not ready')\n"
    "    assert add(1, 1) == 2\n"
)
_READY_FIX = "def ready():\n    return False\n\n\ndef add(a, b):\n    return a + b\n"
_READY_PARENT = "def ready():\n    return True\n\n\ndef add(a, b):\n    return a - b\n"


class _OneRun:
    """An env whose single oracle run is dictated by the test."""

    def __init__(self, outcomes):
        self._o = outcomes

    def run_test(self, *a, **k):
        return _Run(passed=False, output="", duration_seconds=0.1,
                       exit_code=self._o.process_exit, outcomes=self._o)

    def write_tool(self, *a):
        raise AssertionError("an inconclusive oracle must stop before the parent run")


class TestEstablishOrganism:
    def _repo(self, tmp_path, tests):
        repo = StagedRepo(tmp_path / "repo")
        repo.write("tools/ready.py", _READY_FIX)
        repo.write(T, tests)
        return repo

    def test_bug_test_the_oracle_skips_is_excluded(self, tmp_path):
        repo = self._repo(tmp_path, _READY_TESTS)

        bug_tests, oracle = establish_organism(repo, "tools/ready.py", T, _READY_PARENT)

        assert bug_tests == (f"{T}::test_a",)
        assert oracle.outcome[f"{T}::test_b"] == "skipped"

    def test_only_oracle_skipped_bug_tests_give_no_organism(self, tmp_path):
        only_b = _READY_TESTS.split("def test_a")[0] + "def test_b" + \
            _READY_TESTS.split("def test_b")[1]
        repo = self._repo(tmp_path, only_b)

        bug_tests, _ = establish_organism(repo, "tools/ready.py", T, _READY_PARENT)

        assert bug_tests == ()

    def test_incomplete_oracle_is_inconclusive(self):
        with pytest.raises(NonAuthoritativeRunError, match="not complete evidence"):
            establish_organism(_OneRun(RunOutcomes(recorded=False)), "tools/x.py", "t.py",
                               "parent")

    def test_oracle_with_collect_errors_is_inconclusive(self):
        o = make_outcomes(1, {"t::a": "passed"}, collect_errors=("t2.py",))
        with pytest.raises(NonAuthoritativeRunError, match="not complete evidence"):
            establish_organism(_OneRun(o), "tools/x.py", "t.py", "parent")

    def test_oracle_with_a_deselected_test_is_inconclusive(self):
        o = make_outcomes(0, {"t::a": "passed"}, deselected=("t::b",))
        with pytest.raises(NonAuthoritativeRunError, match="not complete evidence"):
            establish_organism(_OneRun(o), "tools/x.py", "t.py", "parent")

    def test_a_parametrize_id_with_a_backslash_is_kept_as_a_bug_test(self, tmp_path):
        tests = ("import pytest\n\nfrom tools.ready import add\n\n\n"
                 "@pytest.mark.parametrize('pat', [r'\\d+'])\n"
                 "def test_pat(pat):\n    assert add(2, 3) == 5\n")
        repo = self._repo(tmp_path, tests)

        bug_tests, _ = establish_organism(repo, "tools/ready.py", T, _READY_PARENT)

        assert bug_tests == (f"{T}::test_pat[\\\\d+]",)
