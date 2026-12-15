"""pytest plugin that records every node's outcome for the code-repair gates.

Copied into each run root and loaded with ``-p _evolve_code_outcomes``; nothing
in ``evolution/`` imports it. It runs in the target repo's interpreter, so it
uses only the stdlib and pytest and stays Python 3.10 compatible.

Under pytest-xdist the controller never collects or deselects anything itself:
the roster is the union of the workers' collections, and each worker forwards
its deselected ids through ``workeroutput`` for the controller to merge.
"""

import json
import os

import pytest

_REPORTS = {}
_LOCAL_ROSTER = None
_XDIST_ROSTER = None
_COLLECT_ERRORS = []
_DESELECTED = []


def pytest_addoption(parser):
    parser.addoption("--evolve-code-outcomes", default=None)


def pytest_collectreport(report):
    if report.failed:
        _COLLECT_ERRORS.append(report.nodeid)


def pytest_deselected(items):
    ids = [i.nodeid for i in items]
    _DESELECTED.extend(ids)
    if items and hasattr(items[0].config, "workerinput"):
        items[0].config.workeroutput.setdefault("evolve_code_deselected", []).extend(ids)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    got = getattr(node, "workeroutput", None) or {}
    for nodeid in got.get("evolve_code_deselected", []):
        if nodeid not in _DESELECTED:
            _DESELECTED.append(nodeid)


def pytest_collection_finish(session):
    global _LOCAL_ROSTER
    _LOCAL_ROSTER = [i.nodeid for i in session.items]


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    global _XDIST_ROSTER
    _XDIST_ROSTER = sorted(set(_XDIST_ROSTER or ()) | set(ids))


def pytest_runtest_logreport(report):
    _REPORTS.setdefault(report.nodeid, []).append(
        [report.when, report.outcome, hasattr(report, "wasxfail")]
    )


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    if hasattr(config, "workerinput"):
        return
    path = config.getoption("--evolve-code-outcomes")
    if not path:
        return
    roster = _XDIST_ROSTER if _XDIST_ROSTER is not None else _LOCAL_ROSTER
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(
            {
                "exitstatus": int(exitstatus),
                "roster": roster,
                "collect_errors": _COLLECT_ERRORS,
                "deselected": _DESELECTED,
                "reports": _REPORTS,
            },
            fh,
        )
    # A reader must never see a half-written file it could take for a short run.
    os.replace(tmp, path)
