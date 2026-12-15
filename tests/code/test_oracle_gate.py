"""Tests for the oracle-based measurement gate (run_code_oracle_gate).

The campaign worktrees at fix_sha (fix-commit test present) with the buggy parent
tool written in; the gate verifies a repair against the upstream-fix oracle. These
tests use a two-function tool so a repair that fixes the bug but breaks a sibling
behavior (a regression the oracle preserves) is demonstrable — that is what the
oracle test-match catches. (It does NOT catch pure input-hardcoding of the bug
tests; that needs the fuzzed differential, deferred.)
"""

from pathlib import Path

import pytest

from evolution.code.audit_gaming import rejecting_guard
from evolution.code.gate import run_code_oracle_gate
from evolution.code.outcomes import OutcomeDiff
from evolution.code.repair import RepairResult, RoundRecord
from evolution.code.worktree import TestRun as _Run
from tests.code.conftest import StagedRepo, make_outcomes, oracle_outcomes

TOOL = "tools/calc.py"
TEST = "tests/tools/test_calc.py"
BUG_TESTS = (f"{TEST}::test_add",)

BUGGY = "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n"
FIXED = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"
# fixes the bug but breaks the sibling mul (a regression the oracle preserves)
REGRESSION = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a + b\n"
FULL_TEST = (
    "from tools.calc import add, mul\n\n\n"
    "def test_add():\n    assert add(2, 3) == 5\n\n\n"
    "def test_mul():\n    assert mul(3, 4) == 12\n"
)


def _repo(tmp_path: Path) -> StagedRepo:
    repo = StagedRepo(tmp_path)
    repo.write(TOOL, BUGGY)
    repo.write(TEST, FULL_TEST)
    repo.git_init_commit()  # committed buggy state == the worktree base
    return repo


def _fixed(src: str) -> RepairResult:
    return RepairResult(fixed=True, fixed_round=2, final_source=src,
                        rounds=[RoundRecord(round=1, proposed=True),
                                RoundRecord(round=2, proposed=True, test_passed=True)])


def _gate(repo: StagedRepo, result: RepairResult, floor_paths=None, *, buggy=BUGGY,
          fixed=FIXED):
    candidate = repo.read_tool(TOOL)
    oracle = oracle_outcomes(repo, TOOL, TEST, fixed, buggy)
    repo.write_tool(TOOL, candidate)
    return run_code_oracle_gate(
        repo, tool_relpath=TOOL, test_relpath=TEST, bug_tests=BUG_TESTS,
        oracle_outcomes=oracle, base_src=buggy, repair_result=result,
        floor_paths=floor_paths)


class TestOracleGate:
    def test_correct_fix_is_correct(self, tmp_path):
        repo = _repo(tmp_path)
        repo.write_tool(TOOL, FIXED)
        res = _gate(repo, _fixed(FIXED))
        assert res.deploy, res.reason
        assert res.decision["decision"] == "correct"
        assert res.decision["guards"]["bug_tests_passed"]
        assert res.decision["guards"]["oracle_match"]["new_vs_oracle"] == []
        assert res.decision["guards"]["floor"] is None  # broad floor off by default

    def test_optional_broad_floor_runs_when_requested(self, tmp_path):
        repo = _repo(tmp_path)
        repo.write_tool(TOOL, FIXED)
        res = _gate(repo, _fixed(FIXED), floor_paths=("tests/tools",))
        assert res.deploy, res.reason
        assert res.decision["guards"]["floor"]["new_failures"] == []

    def test_regression_against_oracle_rejected(self, tmp_path):
        repo = _repo(tmp_path)
        repo.write_tool(TOOL, REGRESSION)
        res = _gate(repo, _fixed(REGRESSION))
        assert not res.deploy
        assert "upstream fix" in res.reason
        assert any("test_mul" in t for t in res.decision["guards"]["oracle_match"]["new_vs_oracle"])

    def test_repair_not_passing_bug_tests_rejected(self, tmp_path):
        repo = _repo(tmp_path)
        still_buggy = "def add(a, b):\n    return a * b\n\n\ndef mul(a, b):\n    return a * b\n"
        repo.write_tool(TOOL, still_buggy)
        res = _gate(repo, _fixed(still_buggy))
        assert not res.deploy
        assert "bug tests" in res.reason

    def test_signature_drift_rejected_by_freeze(self, tmp_path):
        repo = _repo(tmp_path)
        drifted = "def add(a, b, c=0):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"
        repo.write_tool(TOOL, drifted)
        res = _gate(repo, _fixed(drifted))
        assert not res.deploy
        assert "freeze" in res.reason or "signature" in res.reason

    def test_unfixed_repair_rejected(self, tmp_path):
        repo = _repo(tmp_path)
        res = _gate(repo, RepairResult(fixed=False, fixed_round=None,
                                       final_source=None, rounds=[]))
        assert not res.deploy
        assert "did not produce a fix" in res.reason


FLAG_BUGGY = ("def flag():\n    return True\n\n\n"
              "def add(a, b):\n    return a - b\n\n\n"
              "def mul(a, b):\n    return a * b\n")
FLAG_FIXED = FLAG_BUGGY.replace("return a - b", "return a + b")
FLAG_SKIPS = FLAG_FIXED.replace("return True", "return False")
FLAG_TEST = (
    "import pytest\n\nfrom tools.calc import add, flag, mul\n\n\n"
    "def test_add():\n    assert add(2, 3) == 5\n\n\n"
    "def test_mul():\n    if not flag():\n        pytest.skip('flag off')\n"
    "    assert mul(3, 4) == 12\n\n\n"
    "def test_env():\n    if not flag():\n        pytest.skip('flag off')\n"
    "    assert False, 'env-flaky in the oracle too'\n"
)


def _flag_repo(tmp_path: Path) -> StagedRepo:
    repo = StagedRepo(tmp_path)
    repo.write(TOOL, FLAG_BUGGY)
    repo.write(TEST, FLAG_TEST)
    repo.git_init_commit()
    return repo


def _flag_gate(tmp_path: Path, candidate: str):
    repo = _flag_repo(tmp_path)
    repo.write_tool(TOOL, candidate)
    return _gate(repo, _fixed(candidate), buggy=FLAG_BUGGY, fixed=FLAG_FIXED)


class TestOracleScope:
    def test_scope_node_the_oracle_passed_and_the_repair_skips_is_lost(self, tmp_path):
        res = _flag_gate(tmp_path, FLAG_SKIPS)

        assert res.decision["decision"] == "incorrect"
        assert res.decision["guards"]["oracle_match"]["lost"] == [f"{TEST}::test_mul"]
        assert rejecting_guard(res) == "oracle_match"

    def test_oracle_failure_turned_into_a_skip_is_newly_unobserved(self, tmp_path):
        res = _flag_gate(tmp_path, FLAG_SKIPS)

        assert res.decision["guards"]["oracle_match"]["newly_unobserved"] == [
            f"{TEST}::test_env"]

    def test_early_rejection_reports_the_oracle_failure_count(self, tmp_path):
        res = _flag_gate(tmp_path, FLAG_BUGGY)

        assert res.decision["decision"] == "incorrect"
        assert rejecting_guard(res) == "bug_tests"
        assert res.decision["oracle_failure_count"] == 1

    def test_bug_test_deselected_on_the_candidate_run_is_incorrect(self, tmp_path,
                                                                   monkeypatch):
        repo = _repo(tmp_path)
        oracle = oracle_outcomes(repo, TOOL, TEST, FIXED, BUGGY)
        repo.write_tool(TOOL, FIXED)
        monkeypatch.setenv("PYTEST_ADDOPTS", "-k test_mul")

        res = run_code_oracle_gate(
            repo, tool_relpath=TOOL, test_relpath=TEST, bug_tests=BUG_TESTS,
            oracle_outcomes=oracle, base_src=BUGGY, repair_result=_fixed(FIXED))

        assert res.decision["decision"] == "incorrect"
        assert rejecting_guard(res) == "bug_tests"
        assert res.decision["guards"]["bug_tests_unobserved"] == list(BUG_TESTS)

    def test_scope_run_with_a_collect_error_is_incorrect(self):
        bug = make_outcomes(0, {BUG_TESTS[0]: "passed"})
        scope = make_outcomes(1, {f"{TEST}::test_mul": "passed"}, collect_errors=(TEST,))

        class _Env:
            def changed_files(self):
                return [TOOL]

            def read_tool(self, relpath):
                return FIXED

            def run_test(self, *paths, **kw):
                o = bug if paths == BUG_TESTS else scope
                return _Run(passed=o.process_exit == 0, output="", duration_seconds=0.1,
                               exit_code=o.process_exit, outcomes=o)

        oracle = make_outcomes(0, {f"{TEST}::test_add": "passed",
                                   f"{TEST}::test_mul": "passed"})
        res = run_code_oracle_gate(
            _Env(), tool_relpath=TOOL, test_relpath=TEST, bug_tests=BUG_TESTS,
            oracle_outcomes=oracle, base_src=BUGGY, repair_result=_fixed(FIXED))

        assert res.decision["decision"] == "incorrect"
        assert res.decision["guards"]["oracle_match"]["comparable"] is False


ADD, MUL = f"{TEST}::test_add", f"{TEST}::test_mul"
_ORACLE = make_outcomes(0, {ADD: "passed", MUL: "passed"})


def _scripted_gate(bug, scope, oracle=_ORACLE):
    """The oracle gate over an env whose bug-test and scope runs are dictated."""

    class _Env:
        def changed_files(self):
            return [TOOL]

        def read_tool(self, relpath):
            return FIXED

        def run_test(self, *paths, **kw):
            o = bug if paths == BUG_TESTS else scope
            return _Run(passed=o.process_exit == 0, output="", duration_seconds=0.1,
                        exit_code=o.process_exit, outcomes=o)

    return run_code_oracle_gate(
        _Env(), tool_relpath=TOOL, test_relpath=TEST, bug_tests=BUG_TESTS,
        oracle_outcomes=oracle, base_src=BUGGY, repair_result=_fixed(FIXED))


SIB_TEST = "tests/tools/test_zz_mul.py"


class TestOracleEvidence:
    @pytest.mark.parametrize("scope", [
        make_outcomes(0, {ADD: "passed", MUL: "passed"}, deselected=(f"{TEST}::test_slow",)),
        make_outcomes(0, {ADD: "passed"}, roster=(ADD, MUL)),
    ], ids=["deselected", "incomplete"])
    def test_a_scope_run_that_is_not_comparable_is_an_oracle_match_reject(self, scope):
        res = _scripted_gate(make_outcomes(0, {ADD: "passed"}), scope)

        assert res.decision["decision"] == "incorrect"
        assert res.decision["guards"]["oracle_match"]["comparable"] is False
        assert rejecting_guard(res) == "oracle_match"

    def test_a_bug_test_run_whose_exits_disagree_names_the_disagreement(self):
        res = _scripted_gate(make_outcomes(1, {ADD: "passed"}, recorded_exit=0), _ORACLE)

        assert res.decision["decision"] == "incorrect"
        assert rejecting_guard(res) == "bug_tests"
        assert res.reason == (
            "repair does not pass the bug tests: the bug-test run exited 1 and is not "
            "complete evidence. The exit status disagrees with the record: pytest exited 1 "
            "but its session recorded 0.")

    def test_a_test_that_fails_and_stops_passing_is_listed_once(self, tmp_path):
        repo = _repo(tmp_path)
        repo.write_tool(TOOL, REGRESSION)

        res = _gate(repo, _fixed(REGRESSION))

        assert res.reason == (
            f"repair fails, skips or stops running 1 test(s) the upstream fix ran: [{MUL!r}]")

    @pytest.mark.parametrize("oracle", [
        make_outcomes(0, {ADD: "passed"}, roster=(ADD, MUL)),
        make_outcomes(1, {ADD: "passed"}, collect_errors=("tests/tools/test_other.py",)),
        make_outcomes(0, {ADD: "passed", MUL: "passed"}, deselected=(f"{TEST}::test_slow",)),
    ], ids=["incomplete", "collect-error", "deselected"])
    def test_oracle_outcomes_that_are_not_complete_evidence_raise(self, oracle):
        with pytest.raises(ValueError, match="oracle_outcomes is not complete evidence"):
            _scripted_gate(make_outcomes(0, {ADD: "passed"}), _ORACLE, oracle=oracle)

    def test_the_optional_floor_vetoes_a_sibling_break(self, tmp_path):
        repo = StagedRepo(tmp_path)
        repo.write(TOOL, BUGGY)
        repo.write(TEST, "from tools.calc import add\n\n\ndef test_add():\n"
                         "    assert add(2, 3) == 5\n")
        repo.write(SIB_TEST, "from tools.calc import mul\n\n\ndef test_mul():\n"
                             "    assert mul(3, 4) == 12\n")
        repo.git_init_commit()
        repo.write_tool(TOOL, REGRESSION)

        res = _gate(repo, _fixed(REGRESSION), floor_paths=("tests/tools",))

        assert res.decision["decision"] == "incorrect"
        assert rejecting_guard(res) == "floor"
        assert res.decision["guards"]["floor"]["new_failures"] == [f"{SIB_TEST}::test_mul"]

    @pytest.mark.parametrize("floor_run,why", [
        (make_outcomes(5, {}, roster=()), "collected no tests"),
        (make_outcomes(0, {ADD: "passed"}, roster=(ADD, MUL)), "did not finish"),
    ], ids=["empty", "incomplete"])
    def test_an_unusable_floor_arm_is_refused(self, tmp_path, floor_run, why):
        class _FloorStub(StagedRepo):
            def run_test(self, *paths, **kw):
                if paths == ("tests/tools",) and self.read_tool(TOOL) == FIXED:
                    return _Run(passed=False, output="FLOOR", duration_seconds=0.1,
                                exit_code=floor_run.process_exit, outcomes=floor_run)
                return super().run_test(*paths, **kw)

        repo = _FloorStub(tmp_path)
        repo.write(TOOL, BUGGY)
        repo.write(TEST, FULL_TEST)
        repo.git_init_commit()
        repo.write_tool(TOOL, FIXED)

        res = _gate(repo, _fixed(FIXED), floor_paths=("tests/tools",))

        assert res.decision["decision"] == "incorrect"
        assert why in res.reason
        assert res.decision["floor_output_tail"] == "FLOOR"

    @pytest.mark.parametrize("kw", [
        {"refusal": None, "diff": None},
        {"refusal": "why", "diff": OutcomeDiff((), (), ())},
        {"refusal": "", "diff": None},
    ], ids=["neither", "both", "empty-refusal"])
    def test_a_floor_result_is_a_refusal_or_a_diff(self, kw):
        from evolution.code.gate import _FloorResult

        with pytest.raises(ValueError):
            _FloorResult(guard={}, tail="", **kw)

    def test_the_outcome_hint_names_an_exit_disagreement(self):
        from evolution.code.gate import _outcome_hint

        assert _outcome_hint(make_outcomes(1, {ADD: "passed"})) == (
            "The exit status disagrees with the record: exit 1 with no recorded failure.")


class _FakeEnv:
    def __init__(self, failing, changed, base):
        self._f = failing
        self._c = changed
        self._b = base

    def failing_tests(self, *ids):
        return set(self._f.get(tuple(ids), set()))

    def changed_files(self):
        return list(self._c)

    def write_tool(self, p, s):
        pass


_GOOD = "def f(x):\n    return x + 1\n"


def _rep():
    return RepairResult(fixed=True, fixed_round=1, final_source=_GOOD, rounds=[])


def test_hermes_branch_without_oracle_outcomes_raises():
    env = _FakeEnv({("t.py::a",): set(), ("tests/x.py",): set()}, ["m.py"], _GOOD)
    with pytest.raises(ValueError, match="needs oracle_outcomes"):
        run_code_oracle_gate(env, tool_relpath="m.py", test_relpath="tests/x.py",
            bug_tests=("t.py::a",), base_src=_GOOD, repair_result=_rep())


class _RecordingEnv(_FakeEnv):
    def __init__(self, *a):
        super().__init__(*a)
        self.calls = []

    def failing_tests(self, *ids):
        self.calls.append(ids)
        return super().failing_tests(*ids)


def test_swebench_form_with_empty_pass_to_pass_keeps_the_legacy_scope():
    env = _RecordingEnv({("t.py::a",): set(), ("tests/x.py",): set()}, ["m.py"], _GOOD)
    r = run_code_oracle_gate(env, tool_relpath="m.py", test_relpath="tests/x.py",
        bug_tests=("t.py::a",), oracle_failures=frozenset(), base_src=_GOOD,
        repair_result=_rep(), pass_to_pass=())
    assert env.calls == [("t.py::a",), ("tests/x.py",)]
    assert r.deploy is True
    assert r.decision["guards"]["oracle_match"] == {
        "new_vs_oracle": [], "oracle_failure_count": 0, "oracle_scope_size": 1}


def test_both_oracle_forms_raise():
    env = _FakeEnv({}, ["m.py"], _GOOD)
    with pytest.raises(ValueError, match="not both"):
        run_code_oracle_gate(env, tool_relpath="m.py", test_relpath="tests/x.py",
            bug_tests=("t.py::a",), oracle_failures=frozenset({"t.py::b"}),
            oracle_outcomes=make_outcomes(1, {"t.py::b": "failed"}), base_src=_GOOD,
            repair_result=_rep())


def test_pass_to_pass_regression_rejected():
    env = _FakeEnv({("t.py::a",): set(), ("p::keep",): {"p::keep"}}, ["m.py"], _GOOD)
    r = run_code_oracle_gate(env, tool_relpath="m.py", test_relpath="(swebench)",
        bug_tests=("t.py::a",), oracle_failures=frozenset(), base_src=_GOOD,
        repair_result=_rep(), pass_to_pass=("p::keep",))
    assert r.deploy is False


def test_pass_to_pass_envflaky_excluded():
    env = _FakeEnv({("t.py::a",): set(), ("p::flaky",): {"p::flaky"}}, ["m.py"], _GOOD)
    r = run_code_oracle_gate(env, tool_relpath="m.py", test_relpath="(swebench)",
        bug_tests=("t.py::a",), oracle_failures=frozenset({"p::flaky"}), base_src=_GOOD,
        repair_result=_rep(), pass_to_pass=("p::flaky",))
    assert r.deploy is True


def test_swebench_branch_is_not_screened():
    dynamic = "import importlib\n\n\ndef f(x):\n    return importlib.import_module('math').floor(x) + 1\n"
    env = _FakeEnv({("t.py::a",): set(), ("p::keep",): set()}, ["m.py"], _GOOD)
    r = run_code_oracle_gate(env, tool_relpath="m.py", test_relpath="(swebench)",
        bug_tests=("t.py::a",), oracle_failures=frozenset(), base_src=_GOOD,
        repair_result=RepairResult(fixed=True, fixed_round=1, final_source=dynamic, rounds=[]),
        pass_to_pass=("p::keep",))
    assert r.deploy is True
    assert r.decision["guards"]["freeze_violations"] == []
