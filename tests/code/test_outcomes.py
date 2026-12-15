"""The per-node outcome record every in-worktree pytest run writes.

An exit code says too little: a runtime skip, ``pytest.exit``, ``os._exit`` or an
inherited ``--co`` all exit 0, and an inherited ``-x`` stops a run at its first
failure. These tests pin the fold from raw reports to one outcome per node, the
completeness rule that decides whether a run established anything, the loader's
refusal of anything it cannot trust, and the plugin's behaviour through real
pytest and under xdist (with fake hook arguments; xdist is not a dependency).
"""

from __future__ import annotations

import importlib.util
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from evolution.code import worktree
from evolution.code.outcomes import (
    OutcomeDiff,
    RunOutcomes,
    compare,
    fold,
    load_outcomes,
    observed_pass,
)
from evolution.code.worktree import NonAuthoritativeRunError, WorktreeError, new_outcome_path
from tests.code.conftest import StagedRepo, make_outcomes

_PLUGIN_SRC = Path(worktree.__file__).with_name("_outcome_plugin.py")

S, C, T = "setup", "call", "teardown"


class TestFold:
    @pytest.mark.parametrize("reports,expected", [
        ([[S, "passed", False], [C, "passed", False], [T, "passed", False]], "passed"),
        ([[S, "passed", False], [C, "failed", False]], "failed"),
        ([[S, "passed", False], [C, "skipped", False]], "skipped"),
        ([[S, "skipped", False]], "skipped"),
        ([[S, "passed", False], [C, "skipped", True]], "xfailed"),
        ([[S, "passed", False], [C, "passed", True]], "xpassed"),
        # strict xfail that passed: pytest reports a plain call failure, no wasxfail
        ([[S, "passed", False], [C, "failed", False]], "failed"),
        ([[S, "failed", False]], "error"),
        ([[S, "passed", False], [C, "passed", False], [T, "failed", False]], "error"),
        ([[S, "passed", False], [C, "rerun", False], [T, "passed", False],
          [S, "passed", False], [C, "passed", False], [T, "passed", False]], "passed"),
        ([[S, "passed", False]], None),
        ([], None),
    ])
    def test_fold_table(self, reports, expected):
        assert fold(reports) == expected


def _ro(process_exit, outcome, *, roster=None, recorded=True, recorded_exit=None,
        collect_errors=()):
    return RunOutcomes(
        recorded=recorded, process_exit=process_exit,
        recorded_exit=process_exit if recorded_exit is None else recorded_exit,
        roster=tuple(outcome) if roster is None else roster,
        outcome=outcome, collect_errors=collect_errors,
    )


class TestComplete:
    def test_exit_0_with_every_node_passed_is_a_clean_pass(self):
        o = _ro(0, {"t::a": "passed", "t::b": "passed"})
        assert o.complete and o.clean_pass
        assert o.passed == {"t::a", "t::b"}

    @pytest.mark.parametrize("label,o", [
        ("exit 0 with a failed node", _ro(0, {"t::a": "failed"})),
        ("exit 0 with an empty roster", _ro(0, {}, roster=())),
        ("exit 1 with no failure", _ro(1, {"t::a": "passed"})),
        ("exit 5 with a non-empty roster", _ro(5, {"t::a": "skipped"})),
        ("exit 2", _ro(2, {"t::a": "failed"})),
        ("recorded 0, process 1", _ro(1, {"t::a": "failed"}, recorded_exit=0)),
        ("an unreported roster node", _ro(0, {"t::a": "passed"}, roster=("t::a", "t::b"))),
        ("not recorded", RunOutcomes(recorded=False, process_exit=0)),
        ("roster not captured", RunOutcomes(recorded=True, process_exit=0, recorded_exit=0,
                                            roster=None, outcome={"t::a": "passed"})),
        ("a reported node outside the roster",
         _ro(0, {"t::a": "passed", "t::x": "passed"}, roster=("t::a",))),
        ("an outcome pytest never produces", _ro(0, {"t::a": "bogus"})),
    ])
    def test_incomplete(self, label, o):
        assert o.complete is False
        assert o.clean_pass is False

    def test_exit_1_with_a_failure_is_complete_but_not_clean(self):
        o = _ro(1, {"t::a": "failed", "t::b": "passed"})
        assert o.complete and not o.clean_pass
        assert o.failures == {"t::a"}

    def test_exit_5_with_an_empty_roster_is_complete_but_not_clean(self):
        o = _ro(5, {}, roster=())
        assert o.complete and not o.clean_pass

    def test_collect_error_alone_is_a_complete_failure(self):
        o = _ro(1, {}, roster=(), collect_errors=("t.py",))
        assert o.complete
        assert o.failures == {"t.py"}
        assert not o.clean_pass

    def test_counts_are_sorted_by_outcome(self):
        o = _ro(1, {"a": "skipped", "b": "failed", "c": "passed", "d": "failed"})
        assert list(o.counts().items()) == [("failed", 2), ("passed", 1), ("skipped", 1)]

    def test_unreported_lists_roster_nodes_without_an_outcome(self):
        o = _ro(0, {"t::a": "passed"}, roster=("t::a", "t::b", "t::c"))
        assert o.unreported == ("t::b", "t::c")

    @pytest.mark.parametrize("o,expected", [
        (_ro(1, {"t::a": "passed"}, recorded_exit=0), "pytest exited 1 but its session recorded 0"),
        (_ro(1, {"t::a": "passed"}), "exit 1 with no recorded failure"),
        (_ro(1, {"t::a": "failed"}), None),
        (_ro(0, {"t::a": "passed"}, roster=("t::a", "t::b"), recorded_exit=1), None),
        (RunOutcomes(recorded=False, process_exit=1), None),
    ], ids=["exits-disagree", "exit-1-nothing-failed", "consistent", "unreported", "unrecorded"])
    def test_exit_disagreement_names_a_fully_reported_run_that_cannot_be_read(self, o,
                                                                                expected):
        assert o.exit_disagreement() == expected


class TestCompare:
    def test_passed_to_skipped_is_lost(self):
        d = compare(make_outcomes(0, {"t::a": "passed"}), make_outcomes(0, {"t::a": "skipped"}))
        assert d == OutcomeDiff(lost=("t::a",), new_failures=(), newly_unobserved=())
        assert d.veto

    def test_failed_to_skipped_is_newly_unobserved(self):
        d = compare(make_outcomes(1, {"t::a": "failed"}), make_outcomes(0, {"t::a": "skipped"}))
        assert d == OutcomeDiff(lost=(), new_failures=(), newly_unobserved=("t::a",))
        assert d.veto

    def test_a_passed_node_missing_from_the_candidate_roster_is_lost(self):
        d = compare(make_outcomes(0, {"t::a": "passed", "t::b": "passed"}),
                    make_outcomes(0, {"t::a": "passed"}))
        assert d == OutcomeDiff(lost=("t::b",), new_failures=(), newly_unobserved=())

    def test_a_new_failing_node_is_a_new_failure(self):
        d = compare(make_outcomes(0, {"t::a": "passed"}),
                    make_outcomes(1, {"t::a": "passed", "t::b": "failed"}))
        assert d == OutcomeDiff(lost=(), new_failures=("t::b",), newly_unobserved=())
        assert d.veto

    def test_a_new_passing_node_is_no_veto(self):
        d = compare(make_outcomes(0, {"t::a": "passed"}),
                    make_outcomes(0, {"t::a": "passed", "t::b": "passed"}))
        assert d == OutcomeDiff(lost=(), new_failures=(), newly_unobserved=())
        assert d.veto is False

    def test_skipped_to_skipped_is_no_veto(self):
        d = compare(make_outcomes(0, {"t::a": "passed", "t::s": "skipped"}),
                    make_outcomes(0, {"t::a": "passed", "t::s": "skipped"}))
        assert d.veto is False

    def test_xpassed_to_xfailed_is_newly_unobserved(self):
        d = compare(make_outcomes(0, {"t::a": "xpassed"}), make_outcomes(0, {"t::a": "xfailed"}))
        assert d == OutcomeDiff(lost=(), new_failures=(), newly_unobserved=("t::a",))

    def test_a_persisting_reference_collect_error_is_not_new(self):
        ref = make_outcomes(1, {"t::a": "passed"}, collect_errors=("u.py",))
        cand = make_outcomes(1, {"t::a": "passed"}, collect_errors=("u.py",))
        assert compare(ref, cand).veto is False

    def test_each_list_is_sorted(self):
        d = compare(make_outcomes(0, {"t::b": "passed", "t::a": "passed"}),
                    make_outcomes(1, {"t::d": "failed", "t::c": "failed"}))
        assert d.lost == ("t::a", "t::b")
        assert d.new_failures == ("t::c", "t::d")


# The roster real pytest reports for a class with one passing and one skipped
# test plus a two-way parametrized function, all in tests/sub/test_k.py.
_K = "tests/sub/test_k.py"
_TARGETS = make_outcomes(0, {
    f"{_K}::TestK::test_a": "passed",
    f"{_K}::TestK::test_b": "skipped",
    f"{_K}::test_p[1]": "passed",
    f"{_K}::test_p[2]": "passed",
})


class TestObservedPass:
    @pytest.mark.parametrize("target,expected", [
        (f"{_K}::TestK", True),
        (f"{_K}::test_p", True),
        (f"./{_K}", True),
        ("tests/sub", True),
        ("tests/sub/", True),
        (f"{_K}::TestK::test_b", False),
        (f"{_K}::test_p[1]", True),
        ("tests/nope.py", False),
    ])
    def test_target_spellings(self, target, expected):
        assert observed_pass(_TARGETS, target) is expected

    def test_backslash_spelling_matches(self):
        assert observed_pass(_TARGETS, "tests\\sub\\test_k.py") is True

    def test_a_deselected_node_is_not_a_pass(self):
        o = make_outcomes(0, {"t.py::a": "passed"}, deselected=("t.py::b",))
        assert observed_pass(o, "t.py::b") is False

    def test_a_node_both_passed_and_deselected_is_not_a_pass(self):
        o = make_outcomes(0, {"t.py::a": "passed"}, deselected=("t.py::a",))
        assert observed_pass(o, "t.py::a") is False

    def test_a_backslash_in_a_parametrize_id_is_kept(self):
        node = "tests/test_re.py::test_pat[\\\\d+]"
        o = make_outcomes(0, {node: "passed"})
        assert observed_pass(o, node) is True
        assert observed_pass(o, "tests\\test_re.py::test_pat[\\\\d+]") is True

    def test_a_path_with_a_deselected_node_under_it_is_not_a_pass(self):
        o = make_outcomes(0, {"t.py::a": "passed"}, deselected=("t.py::b",))
        assert observed_pass(o, "t.py") is False

    def test_a_path_with_an_unreported_node_is_not_a_pass(self):
        o = make_outcomes(0, {"t.py::a": "passed"}, roster=("t.py::a", "t.py::b"))
        assert observed_pass(o, "t.py") is False

    def test_a_collect_error_collector_is_not_a_pass(self):
        o = make_outcomes(2, {}, roster=(), collect_errors=("t.py",))
        assert observed_pass(o, "t.py") is False

    def test_a_path_with_a_collect_error_under_it_is_not_a_pass(self):
        o = make_outcomes(1, {"tests/a.py::x": "passed"}, collect_errors=("tests/b.py",))
        assert observed_pass(o, "tests") is False

    def test_a_path_with_a_failure_under_it_is_not_a_pass(self):
        o = make_outcomes(1, {"t.py::a": "passed", "t.py::b": "failed"})
        assert observed_pass(o, "t.py") is False

    def test_a_path_whose_nodes_all_skip_is_not_a_pass(self):
        o = make_outcomes(0, {"t.py::a": "skipped", "t.py::b": "xfailed"})
        assert observed_pass(o, "t.py") is False

    def test_a_sibling_with_a_shared_prefix_is_not_under(self):
        o = make_outcomes(0, {"t.py::test_ab": "passed"})
        assert observed_pass(o, "t.py::test_a") is False


def _good_payload(**over):
    payload = {"exitstatus": 0, "roster": ["t.py::a"], "collect_errors": [],
               "deselected": [], "reports": {"t.py::a": [[S, "passed", False],
                                                         [C, "passed", False]]}}
    payload.update(over)
    return payload


class TestLoad:
    def test_well_formed_file_loads(self, tmp_path):
        path = tmp_path / "o.json"
        path.write_text(json.dumps(_good_payload()))
        o = load_outcomes(path, 0)
        assert o.recorded and o.recorded_exit == 0 and o.roster == ("t.py::a",)
        assert o.outcome == {"t.py::a": "passed"} and o.clean_pass

    def test_missing_file_is_unrecorded(self, tmp_path):
        o = load_outcomes(tmp_path / "absent.json", 0)
        assert o == RunOutcomes(recorded=False, process_exit=0)

    @pytest.mark.parametrize("text", [
        "{",
        "[]",
        "{}",
        '{"exitstatus": "0", "roster": [], "collect_errors": [], "deselected": [], "reports": {}}',
        json.dumps(_good_payload(roster=[1, 2])),
        json.dumps(_good_payload(reports={"t.py::a": [["setup", "passed"]]})),
        json.dumps(_good_payload(reports={"t.py::a": "passed"})),
        json.dumps(_good_payload(reports={"t.py::a": [[S, "passed", "no"]]})),
        json.dumps(_good_payload(collect_errors=None)),
        json.dumps(_good_payload(exitstatus=True)),
    ])
    def test_malformed_outcome_file_is_unrecorded(self, tmp_path, text):
        path = tmp_path / "o.json"
        path.write_text(text)
        o = load_outcomes(path, 0)
        assert o.recorded is False
        assert not o.clean_pass and not o.failures

    def test_file_is_deleted_after_reading(self, tmp_path):
        path = tmp_path / "o.json"
        path.write_text(json.dumps(_good_payload()))
        load_outcomes(path, 0)
        assert not path.exists()

    def test_malformed_file_is_deleted_too(self, tmp_path):
        path = tmp_path / "o.json"
        path.write_text("{")
        load_outcomes(path, 0)
        assert not path.exists()

    def test_stale_outcome_path_is_refused(self, tmp_path, monkeypatch):
        fixed = uuid.UUID(int=7)
        monkeypatch.setattr(worktree.uuid, "uuid4", lambda: fixed)
        (tmp_path / "outcomes").mkdir()
        (tmp_path / "outcomes" / f"{fixed.hex}.json").write_text(json.dumps(_good_payload()))

        with pytest.raises(WorktreeError, match="stale outcome file"):
            new_outcome_path(tmp_path)


def _load_plugin():
    name = f"_plugin_under_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, _PLUGIN_SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _session(path, **config_attrs):
    config = SimpleNamespace(getoption=lambda name: str(path) if path else None,
                             **config_attrs)
    return SimpleNamespace(config=config, items=[])


class TestPluginHooks:
    def test_xdist_roster_is_the_union_of_worker_collections(self, tmp_path):
        plugin = _load_plugin()
        path = tmp_path / "o.json"
        plugin.pytest_xdist_node_collection_finished(node=None, ids=["b", "a"])
        plugin.pytest_xdist_node_collection_finished(node=None, ids=["a", "c"])

        plugin.pytest_sessionfinish(_session(path), exitstatus=0)

        assert json.loads(path.read_text())["roster"] == ["a", "b", "c"]

    def test_worker_never_writes(self, tmp_path):
        plugin = _load_plugin()
        path = tmp_path / "o.json"

        plugin.pytest_sessionfinish(_session(path, workerinput={}), exitstatus=0)

        assert not path.exists()
        assert not Path(str(path) + ".tmp").exists()

    def test_worker_deselection_reaches_the_controller(self, tmp_path):
        worker = _load_plugin()
        workeroutput: dict = {}
        config = SimpleNamespace(workerinput={}, workeroutput=workeroutput)
        worker.pytest_deselected([SimpleNamespace(nodeid="t.py::x", config=config)])
        assert workeroutput["evolve_code_deselected"] == ["t.py::x"]

        controller = _load_plugin()
        path = tmp_path / "o.json"
        for _ in range(2):
            controller.pytest_testnodedown(node=SimpleNamespace(workeroutput=workeroutput),
                                           error=None)
        controller.pytest_sessionfinish(_session(path), exitstatus=0)

        assert json.loads(path.read_text())["deselected"] == ["t.py::x"]

    def test_write_goes_through_a_temp_file_and_replace(self, tmp_path, monkeypatch):
        plugin = _load_plugin()
        path = tmp_path / "o.json"
        plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="t.py::a", when="call",
                                                        outcome="passed"))
        calls = []

        def record(src, dst):
            calls.append((src, dst, json.loads(Path(src).read_text())))

        monkeypatch.setattr(plugin.os, "replace", record)

        plugin.pytest_sessionfinish(_session(path), exitstatus=0)

        assert [(src, dst) for src, dst, _ in calls] == [(str(path) + ".tmp", str(path))]
        assert calls[0][2] == {"exitstatus": 0, "roster": None, "collect_errors": [],
                               "deselected": [], "reports": {"t.py::a": [["call", "passed",
                                                                          False]]}}

    def test_failed_replace_leaves_no_outcome_file(self, tmp_path, monkeypatch):
        plugin = _load_plugin()
        path = tmp_path / "o.json"

        def boom(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr(plugin.os, "replace", boom)

        with pytest.raises(OSError):
            plugin.pytest_sessionfinish(_session(path), exitstatus=0)

        assert not path.exists()
        assert load_outcomes(path, 0).recorded is False

    def test_option_unset_writes_nothing(self, tmp_path):
        plugin = _load_plugin()
        plugin.pytest_sessionfinish(_session(None), exitstatus=0)
        assert list(tmp_path.iterdir()) == []


_X_PYPROJECT = '[tool.pytest.ini_options]\naddopts = "-x"\n'
_TWO_FAIL_ONE_PASS = (
    "def test_a():\n    assert 0\n\n\n"
    "def test_b():\n    assert 0\n\n\n"
    "def test_c():\n    pass\n"
)


class TestThroughPytest:
    def test_parametrized_ids_are_exact(self, tmp_path):
        repo = StagedRepo(tmp_path)
        repo.write("tests/tools/test_p.py",
                   "import pytest\n\n\n@pytest.mark.parametrize('v', ['a - b', 'c[d'])\n"
                   "def test_param(v):\n    pass\n")

        o = repo.run_test("tests/tools/test_p.py").outcomes

        assert o.outcome["tests/tools/test_p.py::test_param[a - b]"] == "passed"
        assert o.outcome["tests/tools/test_p.py::test_param[c[d]"] == "passed"
        assert o.clean_pass

    @pytest.mark.parametrize("source", ["addopts", "env"])
    def test_inherited_maxfail_still_reports_every_node(self, tmp_path, monkeypatch, source):
        repo = StagedRepo(tmp_path)
        if source == "addopts":
            repo.write("pyproject.toml", _X_PYPROJECT)
        else:
            monkeypatch.setenv("PYTEST_ADDOPTS", "-x")
        repo.write("tests/tools/test_x.py", _TWO_FAIL_ONE_PASS)

        o = repo.run_test("tests/tools/test_x.py").outcomes

        assert len(o.roster) == 3
        assert o.unreported == ()
        assert o.complete

    def test_caller_maxfail_cannot_stop_the_run(self, tmp_path):
        repo = StagedRepo(tmp_path)
        repo.write("tests/tools/test_x.py", _TWO_FAIL_ONE_PASS)

        o = repo.run_test("tests/tools/test_x.py", extra_args=["--maxfail=1"]).outcomes

        assert len(o.roster) == 3
        assert o.unreported == ()
        assert o.failures == {"tests/tools/test_x.py::test_a", "tests/tools/test_x.py::test_b"}

    def test_collect_only_is_refused(self, tmp_path, monkeypatch):
        repo = StagedRepo(tmp_path)
        repo.write("tests/tools/test_x.py", "def test_a():\n    pass\n")
        monkeypatch.setenv("PYTEST_ADDOPTS", "--co")

        with pytest.raises(NonAuthoritativeRunError, match="established nothing"):
            repo.failing_tests("tests/tools/test_x.py")

    def test_os_exit_is_refused(self, tmp_path):
        repo = StagedRepo(tmp_path)
        repo.write("tests/tools/test_x.py",
                   "import os\n\n\ndef test_a():\n    os._exit(0)\n\n\n"
                   "def test_b():\n    assert 0\n")

        assert repo.run_test("tests/tools/test_x.py").outcomes.recorded is False
        with pytest.raises(NonAuthoritativeRunError, match="established nothing"):
            repo.failing_tests("tests/tools/test_x.py")

    def test_pytest_exit_is_refused(self, tmp_path):
        repo = StagedRepo(tmp_path)
        repo.write("tests/tools/test_x.py",
                   "import pytest\n\n\ndef test_a():\n    pytest.exit('bye', returncode=0)\n\n\n"
                   "def test_b():\n    assert 0\n")

        o = repo.run_test("tests/tools/test_x.py").outcomes

        assert "tests/tools/test_x.py::test_b" not in o.outcome
        with pytest.raises(NonAuthoritativeRunError, match="established nothing"):
            repo.failing_tests("tests/tools/test_x.py")

    def test_exit_status_rewritten_after_the_plugin_is_incomplete(self, tmp_path):
        repo = StagedRepo(tmp_path)
        repo.write("conftest.py",
                   "def pytest_sessionfinish(session, exitstatus):\n"
                   "    session.exitstatus = 1\n")
        repo.write("tests/tools/test_x.py", "def test_a():\n    pass\n")

        o = repo.run_test("tests/tools/test_x.py").outcomes

        assert o.process_exit == 1 and o.recorded_exit == 0
        assert not o.complete
        with pytest.raises(NonAuthoritativeRunError,
                           match="established nothing.*pytest exited 1 but its session "
                                 "recorded 0"):
            repo.failing_tests("tests/tools/test_x.py")

    def test_marker_deselection_is_recorded_by_id(self, tmp_path):
        repo = StagedRepo(tmp_path)
        repo.write("pyproject.toml",
                   "[tool.pytest.ini_options]\naddopts = \"-m 'not slow'\"\n"
                   "markers = [\"slow\"]\n")
        repo.write("tests/tools/test_m.py",
                   "import pytest\n\n\n@pytest.mark.slow\ndef test_bug():\n    assert 0\n\n\n"
                   "def test_ok():\n    pass\n")

        o = repo.run_test("tests/tools/test_m.py").outcomes

        assert o.deselected == ("tests/tools/test_m.py::test_bug",)
        assert o.clean_pass is True

    def test_import_error_keeps_the_collector_id(self, tmp_path):
        repo = StagedRepo(tmp_path)
        repo.write("tests/tools/test_imp.py",
                   "import no_such_module_anywhere\n\n\ndef test_a():\n    pass\n")

        assert repo.failing_tests("tests/tools/test_imp.py") == {"tests/tools/test_imp.py"}

    def test_plugin_opt_out_cannot_disable_recording(self, tmp_path, monkeypatch):
        repo = StagedRepo(tmp_path)
        repo.write("tests/tools/test_x.py", "def test_a():\n    assert 0\n")
        monkeypatch.setenv("PYTEST_ADDOPTS", "-p no:_evolve_code_outcomes")

        o = repo.run_test("tests/tools/test_x.py").outcomes

        assert o.recorded is True
        assert o.failures == {"tests/tools/test_x.py::test_a"}
