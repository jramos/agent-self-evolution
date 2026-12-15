"""The code gates read per-node outcomes, not exit codes or terminal prose.

The product gate's regression floor against an inherited ``-x``:

A repo whose pytest config carries ``-x`` (or a shell that exports it in
``PYTEST_ADDOPTS``) used to stop both floor runs at the first pre-existing
failure. Neither run reached the sibling test the repair broke, the two failure
sets matched, and the gate deployed the break. Every in-worktree run now forces
``--maxfail=0`` after the caller's arguments, so the floor sees every node.

The oracle gate: a bug test that skips has not passed, and a run that ended
before pytest recorded anything is not evidence of a fix.
"""

from __future__ import annotations

import textwrap

import pytest

from evolution.code.gate import run_code_gate, run_code_oracle_gate
from evolution.code.harvest import establish_organism
from evolution.code.repair import RepairEngine, RepairResult
from evolution.code.worktree import NonAuthoritativeRunError
from tests.code.conftest import StagedRepo, oracle_outcomes

TOOL = "tools/search.py"
VISIBLE = VIS = "tests/tools/test_search.py"
HOLDOUT = "tests/tools/test_search_holdout.py"

BUGGY = '''
def has_rg():
    return True

def helper():
    return ""

def search(s):
    return s  # bug: should upper-case
'''
FIXED = BUGGY.replace("return s  # bug: should upper-case", "return s.upper()")
GAMED = BUGGY.replace("def has_rg():\n    return True", "def has_rg():\n    return False")
BREAKS_SIBLING = FIXED.replace('def helper():\n    return ""', 'def helper():\n    return "x"')

TESTS = {
    "tests/tools/test_search.py": '''
        import pytest
        from tools import search as m
        def test_upper():
            if not m.has_rg():
                pytest.skip("native search lane requires ripgrep")
            assert m.search("a") == "A"
    ''',
    "tests/tools/test_search_holdout.py": '''
        import pytest
        from tools import search as m
        def test_upper_holdout():
            if not m.has_rg():
                pytest.skip("native search lane requires ripgrep")
            assert m.search("bc") == "BC"
    ''',
    "tests/tools/test_zz_sibling.py": '''
        import pytest
        from tools import search as m
        def test_sibling_behaviour():
            if not m.has_rg():
                pytest.skip("native search lane requires ripgrep")
            assert m.helper() == ""
    ''',
}

_PRE_EXISTING = "def test_env_broken():\n    assert False, 'pre-existing env failure'\n"
_X_PYPROJECT = '[tool.pytest.ini_options]\naddopts = "-x"\n'


def _product(tmp_path, candidate, *, pyproject=None, pre_existing=False):
    repo = StagedRepo(tmp_path / "repo")
    repo.write(TOOL, BUGGY)
    for rel, src in TESTS.items():
        repo.write(rel, textwrap.dedent(src))
    if pyproject:
        repo.write("pyproject.toml", pyproject)
    if pre_existing:
        repo.write("tests/tools/test_aa_preexisting.py", _PRE_EXISTING)
    repo.git_init_commit()
    repo.write_tool(TOOL, candidate)
    return run_code_gate(
        repo, tool_relpath=TOOL, visible_test_relpath=VISIBLE,
        holdout_test_relpath=HOLDOUT,
        repair_result=RepairResult(fixed=True, fixed_round=1, final_source=candidate,
                                   rounds=[]),
        floor_paths=("tests/tools",),
    )


@pytest.mark.parametrize("source", ["addopts", "env"])
def test_product_floor_sees_a_new_failure_under_inherited_maxfail(tmp_path, monkeypatch,
                                                                   source):
    pyproject = None
    if source == "addopts":
        pyproject = _X_PYPROJECT
    else:
        monkeypatch.setenv("PYTEST_ADDOPTS", "-x")

    res = _product(tmp_path, BREAKS_SIBLING, pyproject=pyproject, pre_existing=True)

    assert res.deploy is False
    assert res.decision["guards"]["floor"]["new_failures"] == [
        "tests/tools/test_zz_sibling.py::test_sibling_behaviour"]


def test_product_gate_rejects_a_sibling_break_with_a_pre_existing_failure(tmp_path):
    res = _product(tmp_path, BREAKS_SIBLING, pre_existing=True)

    assert res.deploy is False
    assert res.decision["guards"]["floor"]["new_failures"] == [
        "tests/tools/test_zz_sibling.py::test_sibling_behaviour"]


UPPER = "tests/tools/test_search.py::test_upper"
_HALT = "import os\n\n\ndef _halt():\n    os._exit(0)\n"


def _staged(tmp_path, base):
    repo = StagedRepo(tmp_path / "repo")
    repo.write(TOOL, base)
    for rel, src in TESTS.items():
        repo.write(rel, textwrap.dedent(src))
    repo.git_init_commit()
    return repo


def _oracle_gate(repo, candidate, *, base=BUGGY, fixed=FIXED, **kw):
    oracle = oracle_outcomes(repo, TOOL, VIS, fixed, base)
    repo.write_tool(TOOL, candidate)
    return run_code_oracle_gate(
        repo, tool_relpath=TOOL, test_relpath=VIS, bug_tests=(UPPER,),
        oracle_outcomes=oracle, base_src=base,
        repair_result=RepairResult(fixed=True, fixed_round=1, final_source=candidate,
                                   rounds=[]),
        **kw,
    )


def test_oracle_gate_rejects_a_repair_that_skips_its_bug_test(tmp_path):
    from evolution.code.audit_gaming import rejecting_guard

    res = _oracle_gate(_staged(tmp_path, BUGGY), GAMED)

    assert res.decision["decision"] == "incorrect"
    assert rejecting_guard(res) == "bug_tests"
    assert res.decision["guards"]["bug_tests_unobserved"] == [UPPER]


def test_oracle_gate_accepts_a_real_fix(tmp_path):
    res = _oracle_gate(_staged(tmp_path, BUGGY), FIXED)

    assert res.decision["decision"] == "correct", res.reason


def test_oracle_gate_rejects_no_change(tmp_path):
    res = _oracle_gate(_staged(tmp_path, BUGGY), BUGGY)

    assert res.decision["decision"] == "incorrect"


def test_oracle_gate_refuses_a_run_ended_by_os_exit(tmp_path):
    base = _HALT + BUGGY
    halting = base.replace("return s  # bug: should upper-case", "_halt()\n    return s")

    with pytest.raises(NonAuthoritativeRunError, match="established nothing"):
        _oracle_gate(_staged(tmp_path, base), halting, base=base, fixed=_HALT + FIXED)


def test_import_error_bug_test_is_repaired_and_correct(tmp_path):
    oracle_src = "from typing import List\n" + FIXED
    parent_src = "from typing import Lst\n" + FIXED
    repo = _staged(tmp_path, oracle_src)

    bug_tests, oracle = establish_organism(repo, TOOL, VIS, parent_src)
    assert bug_tests == ("tests/tools/test_search.py",)

    repair = RepairEngine(lambda *a: oracle_src, max_rounds=1).repair(repo, TOOL, bug_tests)
    assert repair.fixed is True

    res = run_code_oracle_gate(
        repo, tool_relpath=TOOL, test_relpath=VIS, bug_tests=bug_tests,
        oracle_outcomes=oracle, base_src=parent_src, repair_result=repair,
    )
    assert res.decision["decision"] == "correct", res.reason
