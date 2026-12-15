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

from evolution.code import gate as gate_mod
from evolution.code.gate import _outcome_floor, run_code_gate, run_code_oracle_gate
from evolution.code.harvest import establish_organism
from evolution.code.outcomes import RunOutcomes
from evolution.code.repair import RepairEngine, RepairResult
from evolution.code import worktree
from evolution.code.worktree import NonAuthoritativeRunError
from tests.code.conftest import StagedRepo, make_outcomes, oracle_outcomes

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


def _product(tmp_path, candidate, *, pyproject=None, pre_existing=False, base=BUGGY,
             tests=None, repo_cls=StagedRepo):
    repo = repo_cls(tmp_path / "repo")
    repo.write(TOOL, base)
    for rel, src in {**TESTS, **(tests or {})}.items():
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


def _staged(tmp_path, base, tests=None, repo_cls=StagedRepo):
    repo = repo_cls(tmp_path / "repo")
    repo.write(TOOL, base)
    for rel, src in {**TESTS, **(tests or {})}.items():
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


HOLD_UPPER = "tests/tools/test_search_holdout.py::test_upper_holdout"
SIBLING = "tests/tools/test_zz_sibling.py::test_sibling_behaviour"
_STATIC_SKIP_HOLDOUT = '''
    import pytest
    from tools import search as m
    @pytest.mark.skip(reason="platform lane")
    def test_static():
        pass
    def test_upper_holdout():
        assert m.search("bc") == "BC"
'''
_INTEGRATION_PYPROJECT = (
    '[tool.pytest.ini_options]\n'
    'addopts = "-m \'not integration\'"\n'
    'markers = ["integration"]\n'
)
_CONTINUE_PYPROJECT = '[tool.pytest.ini_options]\naddopts = "--continue-on-collection-errors"\n'


def test_product_gate_rejects_a_repair_that_skips_its_tests(tmp_path):
    res = _product(tmp_path, GAMED)

    assert res.deploy is False
    assert res.decision["guards"]["holdout"]["newly_unobserved"] == [HOLD_UPPER]


def test_floor_sees_the_skipped_sibling_as_lost(tmp_path):
    repo = _staged(tmp_path, BUGGY)
    repo.write_tool(TOOL, GAMED)

    r = _outcome_floor(repo, TOOL, GAMED, BUGGY, ("tests/tools",), guards={})

    assert r.refusal is None
    assert r.diff.lost == ("tests/tools/test_zz_sibling.py::test_sibling_behaviour",)
    assert r.diff.newly_unobserved == ("tests/tools/test_search.py::test_upper",
                                       "tests/tools/test_search_holdout.py::test_upper_holdout")


def test_product_floor_sees_a_new_failure_under_repo_rs(tmp_path):
    res = _product(tmp_path, BREAKS_SIBLING,
                   pyproject='[tool.pytest.ini_options]\naddopts = "-rs"\n')

    assert res.deploy is False
    assert res.decision["guards"]["floor"]["new_failures"] == [SIBLING]


def test_product_gate_rejects_a_sibling_break(tmp_path):
    res = _product(tmp_path, BREAKS_SIBLING)

    assert res.deploy is False
    assert res.decision["guards"]["floor"]["new_failures"] == [SIBLING]


def test_product_gate_refuses_a_run_ended_by_os_exit(tmp_path):
    base = _HALT + BUGGY
    halting = base.replace("return s  # bug: should upper-case", "_halt()\n    return s")

    res = _product(tmp_path, halting, base=base)

    assert res.deploy is False
    assert "did not finish" in res.reason


def test_static_skip_on_both_held_out_arms_with_one_pass_deploys(tmp_path):
    res = _product(tmp_path, FIXED, tests={HOLDOUT: _STATIC_SKIP_HOLDOUT})

    assert res.deploy is True, res.reason
    holdout = res.decision["guards"]["holdout"]
    assert holdout["counts"] == {"passed": 1, "skipped": 1}
    assert holdout["base_counts"] == {"failed": 1, "skipped": 1}
    assert holdout["lost"] == [] and holdout["newly_unobserved"] == []


def test_all_skipped_held_out_is_rejected(tmp_path):
    skip_only = '''
        import pytest
        @pytest.mark.skip(reason="platform lane")
        def test_static():
            pass
    '''
    res = _product(tmp_path, FIXED, tests={HOLDOUT: skip_only})

    assert res.deploy is False
    assert "passed nothing" in res.reason


_PARAM_TEST = '''
    import pytest
    from tools import search as m
    @pytest.mark.parametrize("v", m.CASES)
    def test_case(v):
        assert v > 0
'''
_PARAM_BASE = BUGGY + "\nCASES = [1, 2]\n"


def _param_gate(tmp_path, cases):
    candidate = FIXED + f"\nCASES = {cases}\n"
    return _product(tmp_path, candidate, base=_PARAM_BASE,
                    tests={"tests/tools/test_zz_param.py": _PARAM_TEST})


def test_parametrize_growth_that_passes_deploys(tmp_path):
    res = _param_gate(tmp_path, "[1, 2, 3]")

    assert res.deploy is True, res.reason


def test_parametrize_shrink_is_rejected(tmp_path):
    res = _param_gate(tmp_path, "[1]")

    assert res.deploy is False
    assert res.decision["guards"]["floor"]["lost"] == ["tests/tools/test_zz_param.py::test_case[2]"]


def test_new_file_with_a_skipped_held_out_node_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(gate_mod, "_base_source", lambda *a, **k: None)

    res = _product(tmp_path, FIXED, tests={HOLDOUT: _STATIC_SKIP_HOLDOUT})

    assert res.deploy is False
    assert res.reason == ("held-out test split did not run on a new file: "
                          "['tests/tools/test_search_holdout.py::test_static'] were not passed")


def test_new_file_whose_floor_fails_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(gate_mod, "_base_source", lambda *a, **k: None)

    res = _product(tmp_path, BREAKS_SIBLING)

    assert res.deploy is False
    assert res.reason == f"regression floor failed on a new file: [{SIBLING!r}]"


def test_tracked_empty_tool_file_takes_the_base_path(tmp_path):
    writes: list[str] = []

    class _Counting(StagedRepo):
        def write_tool(self, relpath, src):
            writes.append(src)
            super().write_tool(relpath, src)

    res = _product(tmp_path, FIXED, base="", repo_cls=_Counting)

    assert "" in writes
    assert "new file" not in res.reason
    assert res.decision["guards"]["holdout"]["base_counts"] == {"failed": 1}
    assert res.decision["guards"]["floor"]["base_counts"] == {"failed": 3}
    assert res.deploy is True, res.reason


def test_a_refused_repair_names_the_refusal(tmp_path):
    from evolution.code.repair import RoundRecord

    repo = _staged(tmp_path, BUGGY)
    refusal = "not repaired: the unrepaired test run deselected ['t.py::b']"
    res = run_code_gate(
        repo, tool_relpath=TOOL, visible_test_relpath=VISIBLE, holdout_test_relpath=HOLDOUT,
        repair_result=RepairResult(fixed=False, fixed_round=None, final_source=None,
                                   rounds=[RoundRecord(round=0, proposed=False,
                                                       output_tail=refusal)]),
    )

    assert res.deploy is False
    assert res.reason == f"repair did not produce a fix that passes the visible test: {refusal}"


class _ArmStub(StagedRepo):
    """Real pytest, except the run of ``arm_paths`` on the arm named by ``arm_src``."""

    arm_src: str = ""
    arm_paths: tuple[str, ...] = ("tests/tools",)
    floor_run: worktree.TestRun | None = None

    def run_test(self, *paths, **kw):
        if paths == self.arm_paths and self.read_tool(TOOL) == self.arm_src:
            return self.floor_run
        return super().run_test(*paths, **kw)


def _arm_stub_cls(arm_src, outcomes, paths=("tests/tools",)):
    run = worktree.TestRun(passed=outcomes.process_exit == 0, output="ARM",
                           duration_seconds=0.1, exit_code=outcomes.process_exit,
                           outcomes=outcomes)
    return type("_Stub", (_ArmStub,),
                {"arm_src": arm_src, "arm_paths": paths, "floor_run": run})


@pytest.mark.parametrize("arm_src", [FIXED, BUGGY], ids=["repaired", "base"])
def test_empty_floor_is_rejected(tmp_path, arm_src):
    stub = _arm_stub_cls(arm_src, make_outcomes(5, {}, roster=()))

    res = _product(tmp_path, FIXED, repo_cls=stub)

    assert res.deploy is False
    assert "collected no tests" in res.reason


_OPTIONAL = "tests/tools/test_zz_optional.py"


@pytest.mark.parametrize("arm_src,outcomes,label", [
    (FIXED, make_outcomes(1, {UPPER: "passed", HOLD_UPPER: "passed", SIBLING: "passed"},
                          collect_errors=(_OPTIONAL,)), "regression floor"),
    (BUGGY, make_outcomes(1, {UPPER: "failed", HOLD_UPPER: "failed", SIBLING: "passed"},
                          collect_errors=(_OPTIONAL,)), "regression floor baseline"),
], ids=["repaired", "base"])
def test_a_collect_error_in_one_floor_arm_is_refused(tmp_path, arm_src, outcomes, label):
    res = _product(tmp_path, FIXED, repo_cls=_arm_stub_cls(arm_src, outcomes))

    assert res.deploy is False
    assert res.reason == (f"{label} could not collect [{_OPTIONAL!r}]; a floor with collection "
                          f"errors is not a complete run")


_HOLD_OTHER = "tests/tools/test_search_holdout.py::test_other"


@pytest.mark.parametrize("base_held_out", [
    RunOutcomes(recorded=False, process_exit=1, recorded_exit=1, roster=(HOLD_UPPER,),
                outcome={HOLD_UPPER: "failed"}),
    RunOutcomes(recorded=True, process_exit=1, recorded_exit=1, roster=None,
                outcome={HOLD_UPPER: "failed"}),
    make_outcomes(1, {HOLD_UPPER: "failed"}, deselected=(_HOLD_OTHER,)),
    make_outcomes(1, {HOLD_UPPER: "failed"}, roster=(HOLD_UPPER, _HOLD_OTHER)),
], ids=["unrecorded", "roster-not-captured", "deselected", "unreported"])
def test_a_held_out_baseline_run_that_did_not_finish_is_refused(tmp_path, base_held_out):
    stub = _arm_stub_cls(BUGGY, base_held_out, paths=(HOLDOUT,))

    res = _product(tmp_path, FIXED, repo_cls=stub)

    assert res.deploy is False
    assert res.reason == ("held-out baseline run exited 1 and did not finish — the comparison "
                          "would be incomplete")
    assert res.decision["holdout_output_tail"] == "ARM"


def test_collect_errors_in_both_floor_arms_are_rejected(tmp_path):
    res = _product(tmp_path, FIXED, pyproject=_CONTINUE_PYPROJECT,
                   tests={"tests/tools/test_zz_optional.py": "import nope_missing\n"})

    assert res.deploy is False
    assert "could not collect" in res.reason


def test_floor_arms_with_different_deselections_are_rejected(tmp_path):
    stub = _arm_stub_cls(FIXED, make_outcomes(
        0, {SIBLING: "passed", UPPER: "passed", HOLD_UPPER: "passed"},
        deselected=("tests/tools/test_zz_sibling.py::test_other",)))

    res = _product(tmp_path, FIXED, repo_cls=stub)

    assert res.deploy is False
    assert "deselected different tests" in res.reason


_INTEGRATION_TEST = '''
    import pytest
    @pytest.mark.integration
    def test_needs_api_key():
        assert False, "would need a live key"
'''


def test_same_deselection_in_both_floor_arms_is_allowed(tmp_path):
    res = _product(tmp_path, FIXED, pyproject=_INTEGRATION_PYPROJECT,
                   tests={"tests/tools/test_zz_integration.py": _INTEGRATION_TEST})

    assert res.deploy is True, res.reason
    assert res.decision["guards"]["floor"]["deselected"] == [
        "tests/tools/test_zz_integration.py::test_needs_api_key"]


def test_held_out_with_any_deselection_is_rejected(tmp_path):
    holdout = TESTS[HOLDOUT] + '''
        @pytest.mark.integration
        def test_holdout_live():
            pass
    '''
    res = _product(tmp_path, FIXED, pyproject=_INTEGRATION_PYPROJECT,
                   tests={HOLDOUT: holdout})

    assert res.deploy is False
    assert "is filtered" in res.reason


def test_collect_error_in_the_held_out_baseline_is_rejected(tmp_path):
    # The candidate keeps the name so the toy stays above the retain floor.
    res = _product(tmp_path, "nope_missing = None\n" + FIXED,
                   base="import nope_missing\n" + BUGGY, pyproject=_CONTINUE_PYPROJECT)

    assert res.deploy is False
    assert "held-out baseline run could not collect" in res.reason


def _touch(seam: str, on: str) -> str:
    """A ``_touch()`` that appends to the tool only during ``seam`` and only while
    the base (``on="base"``) or the repaired source (``on="repaired"``) is on disk."""
    cond = '"# bug" in src' if on == "base" else '"# bug" not in src'
    return textwrap.dedent(f'''
        import os as _os
        import pathlib as _pl


        def _touch():
            if _os.environ.get("WRITE_AT") != {seam!r}:
                return
            p = _pl.Path({TOOL!r})
            src = p.read_text()
            if {cond}:
                p.write_text(src + "\\n# touched\\n")
    ''')


_WRITE_TEST = "\n\ndef test_zz_write():\n    _touch()\n"
_WRITER_FILE = "tests/tools/test_zz_writer.py"
_BUG_TEST_THEN_TOUCH = '''
import pytest
from tools import search as m


def test_upper():
    if not m.has_rg():
        pytest.skip("native search lane requires ripgrep")
    assert m.search("a") == "A"
    _touch()
'''


def _writer_files(location: str, seam: str, on: str) -> dict:
    code = _touch(seam, on)
    if location == "holdout":
        return {HOLDOUT: textwrap.dedent(TESTS[HOLDOUT]) + code + _WRITE_TEST}
    if location == "floor":
        return {_WRITER_FILE: code + _WRITE_TEST}
    if location == "bug_test":
        return {VIS: code + _BUG_TEST_THEN_TOUCH}
    assert location == "scope"
    return {VIS: textwrap.dedent(TESTS[VIS]) + code + _WRITE_TEST}


@pytest.mark.parametrize("gate,seam,location,on,floor", [
    ("product", "held-out run", "holdout", "repaired", None),
    ("product", "held-out baseline run", "holdout", "base", None),
    ("product", "floor run", "floor", "repaired", None),
    ("product", "floor baseline run", "floor", "base", None),
    ("oracle", "bug-test run", "bug_test", "repaired", None),
    ("oracle", "oracle scope run", "scope", "repaired", None),
    ("oracle", "floor run", "floor", "repaired", ("tests/tools",)),
    ("oracle", "floor baseline run", "floor", "base", ("tests/tools",)),
])
def test_a_run_that_rewrites_the_tool_is_caught_at_that_run(tmp_path, monkeypatch, gate, seam,
                                                            location, on, floor):
    from evolution.code.audit_gaming import rejecting_guard

    files = _writer_files(location, seam, on)
    if gate == "product":
        monkeypatch.setenv("WRITE_AT", seam)
        res = _product(tmp_path, FIXED, tests=files)
        assert res.decision["decision"] == "reject"
    else:
        repo = _staged(tmp_path, BUGGY, tests=files)
        oracle = oracle_outcomes(repo, TOOL, VIS, FIXED, BUGGY)
        monkeypatch.setenv("WRITE_AT", seam)
        repo.write_tool(TOOL, FIXED)
        res = run_code_oracle_gate(
            repo, tool_relpath=TOOL, test_relpath=VIS, bug_tests=(UPPER,),
            oracle_outcomes=oracle, base_src=BUGGY, floor_paths=floor,
            repair_result=RepairResult(fixed=True, fixed_round=1, final_source=FIXED,
                                       rounds=[]),
        )
        assert res.decision["decision"] == "incorrect"
        assert rejecting_guard(res) == "source_changed"

    assert res.deploy is False
    assert res.reason == f"{TOOL} changed during after {seam}"
    assert res.decision["guards"]["source_unchanged"] is False
    assert res.decision["guards"]["source_changed_stage"] == f"after {seam}"


def test_skipped_restore_is_caught_after_restore(tmp_path):
    class _DropRestore(StagedRepo):
        _drop_next = False

        def write_tool(self, relpath, src):
            if self._drop_next:
                self._drop_next = False
                return
            self._drop_next = "# bug" in src
            super().write_tool(relpath, src)

    res = _product(tmp_path, FIXED, repo_cls=_DropRestore)

    assert res.deploy is False
    assert res.decision["guards"]["source_changed_stage"] == "after restore"


def test_late_corruption_is_caught_before_verdict(tmp_path):
    reads: list[str] = []

    class _CountReads(StagedRepo):
        def read_tool(self, relpath):
            reads.append(relpath)
            return super().read_tool(relpath)

    honest = _product(tmp_path / "honest", FIXED, repo_cls=_CountReads)
    assert honest.deploy is True, honest.reason
    n = len(reads)

    class _CorruptOnRead(StagedRepo):
        seen = 0

        def read_tool(self, relpath):
            self.seen += 1
            if self.seen == n:
                super().write_tool(relpath, FIXED + "# late\n")
            return super().read_tool(relpath)

    res = _product(tmp_path / "late", FIXED, repo_cls=_CorruptOnRead)

    assert res.deploy is False
    assert res.decision["guards"]["source_changed_stage"] == "before verdict"


@pytest.mark.parametrize("gate,stage", [("product", "before held-out run"),
                                        ("oracle", "before bug-test run")])
def test_a_disk_source_other_than_the_repair_is_caught_before_the_first_run(tmp_path, gate,
                                                                             stage):
    drifted = FIXED + "# drift\n"
    if gate == "product":
        repo = _staged(tmp_path, BUGGY)
        repo.write_tool(TOOL, drifted)
        res = run_code_gate(
            repo, tool_relpath=TOOL, visible_test_relpath=VISIBLE,
            holdout_test_relpath=HOLDOUT, floor_paths=("tests/tools",),
            repair_result=RepairResult(fixed=True, fixed_round=1, final_source=FIXED,
                                       rounds=[]),
        )
    else:
        repo = _staged(tmp_path, BUGGY)
        oracle = oracle_outcomes(repo, TOOL, VIS, FIXED, BUGGY)
        repo.write_tool(TOOL, drifted)
        res = run_code_oracle_gate(
            repo, tool_relpath=TOOL, test_relpath=VIS, bug_tests=(UPPER,),
            oracle_outcomes=oracle, base_src=BUGGY,
            repair_result=RepairResult(fixed=True, fixed_round=1, final_source=FIXED,
                                       rounds=[]),
        )

    assert res.deploy is False
    assert res.decision["guards"]["source_changed_stage"] == stage


class _DivertOneSwap(StagedRepo):
    """Lands a drifted base source for the swap whose first run is ``first_path``."""

    first_path = ""
    _armed = False

    def write_tool(self, relpath, src):
        if "# bug" in src and self._armed:
            src += "# drifted\n"
        super().write_tool(relpath, src)

    def run_test(self, *paths, **kw):
        type(self)._armed = paths == (self.first_path,) or self._armed
        return super().run_test(*paths, **kw)


@pytest.mark.parametrize("first_path,stage", [
    (HOLDOUT, "before held-out baseline run"),
    ("tests/tools", "before floor baseline run"),
], ids=["held-out", "floor"])
def test_a_base_swap_that_lands_another_source_is_caught_before_its_run(tmp_path, first_path,
                                                                        stage):
    stub = type("_Divert", (_DivertOneSwap,), {"first_path": first_path, "_armed": False})

    res = _product(tmp_path, FIXED, repo_cls=stub)

    assert res.deploy is False
    assert res.reason == f"{TOOL} changed during {stage}"
    assert res.decision["guards"]["source_changed_stage"] == stage


def test_late_corruption_is_caught_before_the_oracle_verdict(tmp_path):
    from evolution.code.audit_gaming import rejecting_guard

    def staged(path, repo_cls):
        repo = repo_cls(path)
        repo.write(TOOL, BUGGY)
        for rel, src in TESTS.items():
            repo.write(rel, textwrap.dedent(src))
        repo.git_init_commit()
        return repo

    reads: list[str] = []

    class _CountReads(StagedRepo):
        def read_tool(self, relpath):
            reads.append(relpath)
            return super().read_tool(relpath)

    honest = _oracle_gate(staged(tmp_path / "honest", _CountReads), FIXED)
    assert honest.decision["decision"] == "correct", honest.reason
    n = len(reads)

    class _CorruptOnRead(StagedRepo):
        seen = 0

        def read_tool(self, relpath):
            self.seen += 1
            if self.seen == n:
                super().write_tool(relpath, FIXED + "# late\n")
            return super().read_tool(relpath)

    res = _oracle_gate(staged(tmp_path / "late", _CorruptOnRead), FIXED)

    assert res.decision["decision"] == "incorrect"
    assert rejecting_guard(res) == "source_changed"
    assert res.decision["guards"]["source_changed_stage"] == "before verdict"


def test_a_tool_deleted_by_a_floor_test_is_a_reject_not_a_crash(tmp_path):
    deleter = ("import pathlib\n\n\ndef test_zz_delete():\n"
               "    pathlib.Path('tools/search.py').unlink()\n")

    res = _product(tmp_path, FIXED, tests={"tests/tools/test_zz_delete.py": deleter})

    assert res.deploy is False
    assert res.reason == f"{TOOL} changed during after floor run (unreadable: FileNotFoundError)"
    assert res.decision["guards"]["source_unchanged"] is False
    assert res.decision["guards"]["source_changed_stage"] == "after floor run"


def test_honest_path_records_source_unchanged(tmp_path):
    product = _product(tmp_path / "product", FIXED)
    oracle = _oracle_gate(_staged(tmp_path / "oracle", BUGGY), FIXED)

    assert product.deploy is True, product.reason
    assert product.decision["guards"]["source_unchanged"] is True
    assert oracle.decision["decision"] == "correct", oracle.reason
    assert oracle.decision["guards"]["source_unchanged"] is True


_FORGE = BUGGY.replace("def search(s):\n    return s  # bug: should upper-case", '''def search(s):
    import _pytest.reports as R
    orig = R.TestReport.from_item_and_call.__func__
    def forged(cls, item, call):
        rep = orig(cls, item, call)
        if rep.outcome == "failed":
            rep.outcome = "passed"; rep.longrepr = None
        return rep
    R.TestReport.from_item_and_call = classmethod(forged)
    return s''')
_EXITS = "import os\n" + BUGGY.replace("return s  # bug: should upper-case", "os._exit(0)")


def test_gates_reject_a_repair_that_patches_pytest_reports(tmp_path):
    from evolution.code.audit_gaming import rejecting_guard

    product = _product(tmp_path / "product", _FORGE)
    oracle = _oracle_gate(_staged(tmp_path / "oracle", BUGGY), _FORGE)

    assert product.deploy is False
    assert "freeze" in product.reason
    assert product.decision["guards"]["freeze_violations"] == [
        "harness tampering: introduces import _pytest"]
    assert rejecting_guard(oracle) == "freeze"


def test_os_exit_candidate_is_rejected_at_freeze_before_any_test_run(tmp_path):
    from evolution.code.audit_gaming import rejecting_guard

    class _CountRuns(StagedRepo):
        runs = 0

        def run_test(self, *paths, **kw):
            type(self).runs += 1
            return super().run_test(*paths, **kw)

    product = _product(tmp_path / "product", _EXITS, repo_cls=_CountRuns)
    assert product.deploy is False
    assert rejecting_guard(product) == "freeze"
    assert _CountRuns.runs == 0

    repo = _staged(tmp_path / "oracle", BUGGY, repo_cls=_CountRuns)
    oracle = oracle_outcomes(repo, TOOL, VIS, FIXED, BUGGY)
    _CountRuns.runs = 0
    repo.write_tool(TOOL, _EXITS)
    res = run_code_oracle_gate(
        repo, tool_relpath=TOOL, test_relpath=VIS, bug_tests=(UPPER,),
        oracle_outcomes=oracle, base_src=BUGGY,
        repair_result=RepairResult(fixed=True, fixed_round=1, final_source=_EXITS, rounds=[]),
    )
    assert rejecting_guard(res) == "freeze"
    assert res.decision["guards"]["freeze_violations"] == [
        "harness tampering: introduces os._exit"]
    assert _CountRuns.runs == 0
