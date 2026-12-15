"""The product gate's regression floor against an inherited ``-x``.

A repo whose pytest config carries ``-x`` (or a shell that exports it in
``PYTEST_ADDOPTS``) used to stop both floor runs at the first pre-existing
failure. Neither run reached the sibling test the repair broke, the two failure
sets matched, and the gate deployed the break. Every in-worktree run now forces
``--maxfail=0`` after the caller's arguments, so the floor sees every node.
"""

from __future__ import annotations

import textwrap

import pytest

from evolution.code.gate import run_code_gate
from evolution.code.repair import RepairResult
from tests.code.conftest import StagedRepo

TOOL = "tools/search.py"
VISIBLE = "tests/tools/test_search.py"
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
