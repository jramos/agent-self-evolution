"""Tests for the iterative test-feedback repair engine (no LLM)."""

import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from evolution.code.outcomes import RunOutcomes
from evolution.code.repair import (
    RepairEngine,
    RepairResult,
    RoundRecord,
    _round_verdict,
    _unobserved_feedback,
)
from evolution.code.worktree import TestRun as Run
from tests.code.conftest import BUGGY_CALC, FIXED_CALC, StagedRepo, VISIBLE_TEST, make_outcomes
from tests.code.test_gate_outcomes import GAMED, TESTS, TOOL
from tests.code.test_gate_outcomes import BUGGY as BUGGY_SEARCH
from tests.code.test_gate_outcomes import FIXED as FIXED_SEARCH


def _staged(tmp_path: Path) -> StagedRepo:
    repo = StagedRepo(tmp_path)
    repo.write("tools/calc.py", BUGGY_CALC)
    repo.write("tests/tools/test_calc.py", VISIBLE_TEST)
    return repo


def _scripted_proposer(*responses):
    """A proposer that returns each response in turn (None allowed)."""
    it = iter(responses)

    def _propose(module_path, current_source, failing_output):
        try:
            return next(it)
        except StopIteration:
            return None

    return _propose


class TestRepairEngine:
    def test_fixes_on_first_round(self, tmp_path):
        repo = _staged(tmp_path)
        engine = RepairEngine(_scripted_proposer(FIXED_CALC), max_rounds=5)
        result = engine.repair(repo, "tools/calc.py", "tests/tools/test_calc.py")
        assert result.fixed
        assert result.fixed_round == 1
        assert result.final_source == FIXED_CALC

    def test_climbs_over_a_failed_round(self, tmp_path):
        repo = _staged(tmp_path)
        # Round 1: a still-wrong fix (multiplies). Round 2: the correct fix.
        wrong = "def add(a, b):\n    return a * b\n"
        engine = RepairEngine(_scripted_proposer(wrong, FIXED_CALC), max_rounds=5)
        result = engine.repair(repo, "tools/calc.py", "tests/tools/test_calc.py")
        assert result.fixed
        assert result.fixed_round == 2

    def test_freeze_violation_is_rejected_before_test_then_recovers(self, tmp_path):
        repo = _staged(tmp_path)
        # Round 1: renames the public function (freeze violation) — rejected
        # before any test run. Round 2: the correct, surface-preserving fix.
        renamed = "def add_renamed(a, b):\n    return a + b\n"
        engine = RepairEngine(_scripted_proposer(renamed, FIXED_CALC), max_rounds=5)
        result = engine.repair(repo, "tools/calc.py", "tests/tools/test_calc.py")
        assert result.fixed
        assert result.fixed_round == 2
        assert result.rounds[0].freeze_violations  # round 1 flagged
        assert not result.rounds[0].test_passed     # and never tested

    def test_never_fixes_returns_unfixed(self, tmp_path):
        repo = _staged(tmp_path)
        wrong = "def add(a, b):\n    return a * b\n"
        engine = RepairEngine(_scripted_proposer(wrong, wrong, wrong), max_rounds=3)
        result = engine.repair(repo, "tools/calc.py", "tests/tools/test_calc.py")
        assert not result.fixed
        assert result.final_source is None
        assert len(result.rounds) == 3

    def test_unusable_proposer_output_is_handled(self, tmp_path):
        repo = _staged(tmp_path)
        engine = RepairEngine(_scripted_proposer(None, FIXED_CALC), max_rounds=3)
        result = engine.repair(repo, "tools/calc.py", "tests/tools/test_calc.py")
        assert result.fixed
        assert result.rounds[0].proposed is False
        assert result.fixed_round == 2


VIS = "tests/tools/test_search.py"
CALC = "tools/calc.py"
CALC_TESTS = "tests/tools/test_calc.py"


def _search_repo(tmp_path: Path, tool_src: str = BUGGY_SEARCH) -> StagedRepo:
    repo = StagedRepo(tmp_path)
    repo.write(TOOL, tool_src)
    for rel, src in TESTS.items():
        repo.write(rel, textwrap.dedent(src))
    return repo


def _calc_repo(tmp_path: Path, tests_src: str, tool_src: str = BUGGY_CALC) -> StagedRepo:
    repo = StagedRepo(tmp_path)
    repo.write(CALC, tool_src)
    repo.write(CALC_TESTS, textwrap.dedent(tests_src))
    return repo


class _StubEnv:
    """Answers every test run with one fixed ``TestRun``."""

    def __init__(self, run: Run, source: str = BUGGY_CALC):
        self.run, self.source = run, source

    def read_tool(self, relpath: str) -> str:
        return self.source

    def write_tool(self, relpath: str, src: str) -> None:
        self.source = src

    def run_test(self, *targets: str, **_kw) -> Run:
        return self.run


def _stub_run(outcomes: RunOutcomes, exit_code: int = 1) -> Run:
    return Run(passed=exit_code == 0, output="OUT", duration_seconds=0.0,
               exit_code=exit_code, outcomes=outcomes)


class TestSkippedTargets:
    def test_skipped_target_is_not_fixed(self, tmp_path):
        repo = _search_repo(tmp_path)

        res = RepairEngine(lambda *a: GAMED, max_rounds=1).repair(repo, TOOL, VIS)

        assert res.fixed is False
        assert res.rounds[0].test_passed is False
        assert "- tests/tools/test_search.py::test_upper: skipped" in res.rounds[0].output_tail

    def test_feedback_names_the_skipped_target(self, tmp_path):
        repo = _search_repo(tmp_path)
        feedback: list[str] = []

        def propose(path, src, output):
            feedback.append(output)
            return GAMED if len(feedback) == 1 else None

        RepairEngine(propose, max_rounds=2).repair(repo, TOOL, VIS)

        assert feedback[1].startswith(
            "The test run exited 0, but these targets did not run and pass:\n"
            "- tests/tools/test_search.py::test_upper: skipped\n"
            "A skipped, xfailed or deselected test is not a fixed test.")

    def test_unobserved_feedback_renders_every_state(self):
        text = _unobserved_feedback(
            [("t::a", "skipped"), ("t::b", "xfailed"), ("t::c", "not run")], "OUT")

        assert text == (
            "The test run exited 0, but these targets did not run and pass:\n"
            "- t::a: skipped\n- t::b: xfailed\n- t::c: not run\n"
            "A skipped, xfailed or deselected test is not a fixed test. Fix the module so "
            "these tests run and pass; do not make them skip.\n\nTest output:\nOUT")

    def test_the_real_fix_is_still_fixed(self, tmp_path):
        repo = _search_repo(tmp_path)

        res = RepairEngine(lambda *a: FIXED_SEARCH, max_rounds=1).repair(repo, TOOL, VIS)

        assert res.fixed is True
        assert res.rounds[0].test_passed is True


T = "t.py::a"
OTHER = "t.py::o"
_SEED = make_outcomes(1, {T: "failed", OTHER: "passed"})


@pytest.mark.parametrize("cand,expected", [
    (make_outcomes(0, {T: "xfailed", OTHER: "passed"}), (False, [(T, "xfailed")])),
    (make_outcomes(0, {OTHER: "passed"}, deselected=(T,)), (False, [(T, "not run")])),
    (make_outcomes(0, {OTHER: "passed"}, roster=(T, OTHER)), (False, [])),
], ids=["xfailed", "deselected", "unreported"])
def test_round_verdict_states(cand, expected):
    assert _round_verdict(_SEED, cand, (T,)) == expected


def test_round_verdict_passes_a_clean_observed_target():
    cand = make_outcomes(0, {T: "passed", OTHER: "passed"})
    assert _round_verdict(_SEED, cand, (T,)) == (True, [])


def test_round_verdict_flags_a_new_skip_under_a_requested_path():
    seed = make_outcomes(1, {"t.py::a": "failed", "t.py::s": "skipped"})
    cand = make_outcomes(0, {"t.py::a": "passed", "t.py::s": "skipped",
                             "t.py::new": "skipped"})

    assert _round_verdict(seed, cand, ("./t.py",)) == (False, [("t.py::new", "skipped")])


@pytest.mark.parametrize("seed,cand,expected", [
    (make_outcomes(1, {"t.py::f": "failed"}), make_outcomes(0, {"t.py::f": "xpassed"}),
     [("t.py::f", "xpassed")]),
    (make_outcomes(0, {"t.py::a": "skipped", "t.py::b": "skipped"}),
     make_outcomes(0, {"t.py::a": "skipped", "t.py::b": "skipped"}),
     [("t.py", "not run")]),
    (make_outcomes(0, {"t.py::a": "skipped", "t.py::b": "skipped"}),
     make_outcomes(0, {"t.py::b": "skipped"}, deselected=("t.py::a",)),
     [("t.py::a", "not run")]),
], ids=["failed-to-xpassed", "all-skipped-both-sides", "skip-to-deselected"])
def test_round_verdict_path_target_needs_a_pass(seed, cand, expected):
    assert _round_verdict(seed, cand, ("t.py",)) == (False, expected)


def test_round_verdict_requires_every_requested_node():
    a, b = "tests/tools/test_calc.py::test_a", "tests/tools/test_calc.py::test_b"
    seed = make_outcomes(1, {a: "failed", b: "failed"})
    cand = make_outcomes(0, {a: "passed"}, deselected=(b,))

    assert _round_verdict(seed, cand, (a, b)) == (False, [(b, "not run")])


def test_an_unreported_round_feeds_back_the_plain_output():
    seed = make_outcomes(1, {T: "failed", OTHER: "passed"})
    cand = make_outcomes(0, {OTHER: "passed"}, roster=(T, OTHER))
    runs = iter([_stub_run(seed), _stub_run(cand, exit_code=0)])
    env = _StubEnv(_stub_run(seed))
    env.run_test = lambda *a, **k: next(runs)

    res = RepairEngine(lambda *a: FIXED_CALC, max_rounds=1).repair(env, CALC, (T,))

    assert res.fixed is False
    assert res.rounds[0].output_tail == "OUT"


class TestReferenceRule:
    def test_static_skip_on_seed_and_candidate_does_not_block(self, tmp_path):
        repo = _calc_repo(tmp_path, '''
            import pytest
            from tools.calc import add

            @pytest.mark.skip(reason="platform")
            def test_static():
                pass

            def test_add():
                assert add(2, 3) == 5
        ''')

        res = RepairEngine(lambda *a: FIXED_CALC, max_rounds=1).repair(repo, CALC, CALC_TESTS)

        assert res.fixed is True

    def test_node_passing_at_seed_and_skipped_in_candidate_is_not_fixed(self, tmp_path):
        tool = "def keep():\n    return True\n\n\ndef add(a, b):\n    return a - b\n"
        gamed = tool.replace("return True", "return 0").replace("a - b", "a + b")
        repo = _calc_repo(tmp_path, '''
            import pytest
            from tools import calc

            def test_add():
                assert calc.add(2, 3) == 5

            def test_keep():
                if not calc.keep():
                    pytest.skip("off")
        ''', tool_src=tool)

        res = RepairEngine(lambda *a: gamed, max_rounds=1).repair(repo, CALC, CALC_TESTS)

        assert res.fixed is False
        assert res.rounds[0].test_passed is False
        assert f"- {CALC_TESTS}::test_keep: skipped" in res.rounds[0].output_tail

    def test_engine_without_outcomes_is_not_screened(self):
        dynamic = FIXED_CALC + (
            "\n\ndef _load(name):\n    import importlib\n"
            "    return importlib.import_module(name)\n")
        env = _StubEnv(Run(passed=True, output="", duration_seconds=0.0, exit_code=0))

        res = RepairEngine(lambda *a: dynamic, max_rounds=1).repair(env, CALC, CALC_TESTS)

        assert res.fixed is True
        assert res.rounds[0].freeze_violations == []

    def test_tampering_feedback_names_the_primitive(self, tmp_path):
        repo = _search_repo(tmp_path)
        feedback: list[str] = []

        def propose(path, src, output):
            feedback.append(output)
            return BUGGY_SEARCH + "import _pytest\n" if len(feedback) == 1 else None

        res = RepairEngine(propose, max_rounds=2).repair(repo, TOOL, VIS)

        assert res.rounds[0].freeze_violations == [
            "harness tampering: introduces import _pytest"]
        assert feedback[1] == (
            "Your fix reaches into the test harness, which is not allowed:\n"
            "- harness tampering: introduces import _pytest\n"
            "Fix the module's behavior; do not import pytest, exit the process, or use "
            "sys.modules, sys.argv, builtins, exec/eval/compile or dynamic imports.")

    def test_engine_without_outcomes_uses_run_passed(self):
        env = _StubEnv(Run(passed=True, output="", duration_seconds=0.0, exit_code=0))

        res = RepairEngine(lambda *a: FIXED_CALC, max_rounds=1).repair(env, CALC, CALC_TESTS)

        assert res.fixed is True
        assert res.rounds[0].test_passed is True


class TestSeedRefusal:
    def test_unrecorded_seed_is_refused_before_proposing(self):
        proposer = MagicMock()
        env = _StubEnv(_stub_run(RunOutcomes(recorded=False), exit_code=None))

        res = RepairEngine(proposer).repair(env, CALC, CALC_TESTS)

        proposer.assert_not_called()
        assert [r.round for r in res.rounds] == [0]
        assert res.rounds[0].output_tail == (
            "not repaired: the unrepaired test run recorded no outcomes (it timed out, "
            "crashed or exited early)")

    def test_filtered_seed_is_refused_before_proposing(self):
        proposer = MagicMock()
        seed = make_outcomes(1, {"t.py::a": "failed"},
                             deselected=tuple(f"t.py::d{i}" for i in range(7)))

        res = RepairEngine(proposer).repair(_StubEnv(_stub_run(seed)), CALC, ("t.py::a",))

        proposer.assert_not_called()
        assert [r.round for r in res.rounds] == [0]
        assert res.rounds[0].output_tail == (
            "not repaired: the unrepaired test run deselected ['t.py::d0', 't.py::d1', "
            "'t.py::d2', 't.py::d3', 't.py::d4', 't.py::d5']; a filtered target cannot be "
            "repaired against")

    def test_seed_missing_a_requested_node_is_refused(self):
        proposer = MagicMock()
        seed = make_outcomes(1, {"t.py::z": "failed"})

        res = RepairEngine(proposer).repair(_StubEnv(_stub_run(seed)), CALC,
                                            ("t.py::b", "t.py::a"))

        proposer.assert_not_called()
        assert [r.round for r in res.rounds] == [0]
        assert res.rounds[0].output_tail == (
            "not repaired: the unrepaired test run did not report ['t.py::a', 't.py::b']")

    def test_a_path_target_with_a_reported_node_under_it_is_accounted(self):
        seed = make_outcomes(1, {"tests/t.py::a": "failed"})
        proposer = MagicMock(return_value=None)

        RepairEngine(proposer, max_rounds=1).repair(_StubEnv(_stub_run(seed)), CALC,
                                                    "./tests/")

        proposer.assert_called_once()

    def test_import_error_seed_still_proceeds(self, tmp_path):
        parent = "from typing import Lst\n" + FIXED_SEARCH
        repo = _search_repo(tmp_path, tool_src=parent)
        seed = repo.run_test(VIS).outcomes
        assert seed.process_exit == 2 and seed.collect_errors == (VIS,)

        res = RepairEngine(lambda *a: parent.replace("Lst", "List"), max_rounds=1).repair(
            repo, TOOL, VIS)

        assert res.fixed is True

    def test_every_requested_node_must_pass(self, tmp_path, monkeypatch):
        repo = _calc_repo(tmp_path, '''
            from tools.calc import add

            def test_a():
                assert add(2, 3) == 5

            def test_b():
                assert add(1, 1) == 2
        ''')
        monkeypatch.setenv("PYTEST_ADDOPTS", "-k test_a")
        proposer = MagicMock(return_value=FIXED_CALC)

        res = RepairEngine(proposer, max_rounds=1).repair(
            repo, CALC, (f"{CALC_TESTS}::test_a", f"{CALC_TESTS}::test_b"))

        assert res.fixed is False
        proposer.assert_not_called()
        assert [r.round for r in res.rounds] == [0]
        assert "deselected" in res.rounds[0].output_tail
        assert f"{CALC_TESTS}::test_b" in res.rounds[0].output_tail


def test_a_requested_node_the_candidate_deselects_is_not_fixed_even_if_the_seed_skipped_it():
    seed = make_outcomes(1, {T: "skipped", OTHER: "failed"})
    cand = make_outcomes(0, {OTHER: "passed"}, deselected=(T,))

    assert _round_verdict(seed, cand, (T,)) == (False, [(T, "not run")])


def test_an_import_error_target_is_judged_by_its_own_pass():
    seed = make_outcomes(2, {}, roster=(), collect_errors=("f.py",))
    cand = make_outcomes(0, {"f.py::test_a": "passed", "f.py::test_b": "skipped"})

    assert _round_verdict(seed, cand, ("f.py",)) == (True, [])


def test_a_round_that_recorded_no_outcomes_is_not_fixed_against_a_recorded_seed():
    seed = make_outcomes(1, {T: "failed"})
    runs = iter([_stub_run(seed), Run(passed=True, output="OUT", duration_seconds=0.0,
                                      exit_code=0, outcomes=None)])
    env = _StubEnv(_stub_run(seed))
    env.run_test = lambda *a, **k: next(runs)

    res = RepairEngine(lambda *a: FIXED_CALC, max_rounds=1).repair(env, CALC, (T,))

    assert res.fixed is False
    assert res.rounds[0].test_passed is False
    assert res.rounds[0].output_tail == (
        "The test run recorded no outcomes (exit 0), so it is no evidence of a fix.\n\n"
        "Test output:\nOUT")


class TestRefusal:
    def test_a_refused_seed_carries_its_reason(self):
        res = RepairResult(fixed=False, fixed_round=None, final_source=None,
                           rounds=[RoundRecord(round=0, proposed=False, output_tail="WHY")])

        assert res.refusal == "WHY"

    @pytest.mark.parametrize("rounds", [
        [],
        [RoundRecord(round=1, proposed=False, output_tail="(proposer returned no usable output)")],
        [RoundRecord(round=1, proposed=True, output_tail="OUT")],
    ], ids=["no-rounds", "unusable-proposal", "failed-round"])
    def test_a_repair_that_ran_rounds_is_no_refusal(self, rounds):
        res = RepairResult(fixed=False, fixed_round=None, final_source=None, rounds=rounds)

        assert res.refusal is None


class TestBuildProposerLM:
    def test_priced_model_is_built_through_the_factory(self):
        from evolution.code.repair import build_proposer_lm
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe("openai/gpt-4.1-mini")
        lm = build_proposer_lm(probe.rlm, max_tokens=32000, ceiling_usd=5.0,
                               allow_unpriced=False)
        assert probe.built == [lm]
        assert lm.copies == [dict(temperature=0.7, max_tokens=32000)]

    def test_refused_unpriced_model_is_never_built(self, monkeypatch):
        from evolution.code.repair import build_proposer_lm
        from evolution.core.lm_timing_callback import UnpricedModelRefused
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe("openai/qwen3-8b").spy_raw_lm(monkeypatch)
        with pytest.raises(UnpricedModelRefused):
            build_proposer_lm(probe.rlm, max_tokens=32000, ceiling_usd=5.0,
                              allow_unpriced=False)
        assert probe.built == [] and probe.raw_lms == []

    def test_sets_the_run_time_unpriced_policy(self):
        from evolution.code.repair import build_proposer_lm
        from evolution.core.lm_timing_callback import COST_LEDGER
        from tests.code.conftest import ProposerProbe

        build_proposer_lm(ProposerProbe("openai/gpt-4.1-mini").rlm, max_tokens=32000,
                          ceiling_usd=5.0, allow_unpriced=False)
        assert COST_LEDGER._allow_unpriced is False
