"""What one pytest run established, node by node.

Every in-worktree pytest run loads a small plugin (``_outcome_plugin.py``) that
writes each node's setup/call/teardown reports, the collected roster, collection
errors and deselected ids to a fresh JSON file. This module folds that file into
one outcome per node and decides whether the run is *complete*: whether its
exit code, its roster and its reports agree closely enough to be read as a
statement about what failed.

An exit code alone cannot answer that. A runtime skip, ``pytest.exit``,
``os._exit`` or an inherited ``--co`` all exit 0, and a conftest can rewrite the
exit status after every test has reported.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OBSERVED: frozenset[str] = frozenset({"passed", "failed", "error", "xpassed"})
OUTCOMES = ("passed", "failed", "error", "skipped", "xfailed", "xpassed")

_FAILING = frozenset({"failed", "error"})
_PYTEST_OK, _PYTEST_TESTS_FAILED, _PYTEST_NO_TESTS = 0, 1, 5


def fold(reports: Sequence[Sequence[Any]]) -> str | None:
    """One outcome from a node's ``[when, outcome, wasxfail]`` reports.

    ``None`` means the node never reached a setup or call verdict, i.e. it is
    unreported. A ``rerun`` report discards everything before it, so only the
    final attempt counts.
    """
    state: list[tuple[str, str, bool]] = []
    for when, outcome, wasxfail in reports:
        if outcome == "rerun":
            state = []
            continue
        state.append((when, outcome, bool(wasxfail)))
    if not any(w in ("setup", "call") for w, _, _ in state):
        return None
    if any(w in ("setup", "teardown") and o == "failed" for w, o, _ in state):
        return "error"
    if any(w == "call" and o == "failed" for w, o, _ in state):
        return "failed"
    for w, o, x in state:
        if w in ("setup", "call") and o == "skipped":
            return "xfailed" if x else "skipped"
    if any(w == "call" and o == "passed" and x for w, o, x in state):
        return "xpassed"
    if any(w == "call" and o == "passed" for w, o, _ in state):
        return "passed"
    return None


@dataclass(frozen=True)
class RunOutcomes:
    """The folded record of one pytest run.

    ``process_exit`` is what the subprocess returned and ``recorded_exit`` what
    pytest handed its ``sessionfinish`` hook; they differ when something rewrote
    the status afterwards. ``roster`` is ``None`` when collection never finished.
    """

    recorded: bool
    process_exit: int | None = None
    recorded_exit: int | None = None
    roster: tuple[str, ...] | None = None
    outcome: Mapping[str, str] = field(default_factory=dict)
    collect_errors: tuple[str, ...] = ()
    deselected: tuple[str, ...] = ()

    @property
    def failures(self) -> frozenset[str]:
        """Failed or erroring nodes, plus every collector that failed to collect."""
        return frozenset(
            {n for n, o in self.outcome.items() if o in _FAILING} | set(self.collect_errors)
        )

    @property
    def passed(self) -> frozenset[str]:
        return frozenset(n for n, o in self.outcome.items() if o == "passed")

    @property
    def unreported(self) -> tuple[str, ...]:
        """Collected nodes that never reached a verdict."""
        return tuple(n for n in (self.roster or ()) if n not in self.outcome)

    @property
    def complete(self) -> bool:
        """Whether the exit code, roster and reports tell one consistent story."""
        if not self.recorded or self.roster is None:
            return False
        if self.unreported:
            return False
        if not set(self.outcome) <= set(self.roster):
            return False
        if any(o not in OUTCOMES for o in self.outcome.values()):
            return False
        if self.process_exit != self.recorded_exit:
            return False
        if self.process_exit == _PYTEST_OK:
            return bool(self.roster) and not self.failures
        if self.process_exit == _PYTEST_TESTS_FAILED:
            return bool(self.failures)
        if self.process_exit == _PYTEST_NO_TESTS:
            return not self.roster
        return False

    @property
    def clean_pass(self) -> bool:
        """Complete, exit 0 and nothing failed to collect.

        A clean pass can still contain skips and deselections; callers that need
        a target to have actually passed must check for that themselves.
        """
        return self.complete and self.process_exit == _PYTEST_OK and not self.collect_errors

    def exit_disagreement(self) -> str | None:
        """Why a recorded, fully reported run's exit status cannot be read, if it cannot."""
        if not self.recorded or self.roster is None or self.unreported:
            return None
        if self.process_exit != self.recorded_exit:
            return (f"pytest exited {self.process_exit} but its session recorded "
                    f"{self.recorded_exit}")
        if self.process_exit == _PYTEST_TESTS_FAILED and not self.failures:
            return "exit 1 with no recorded failure"
        return None

    def counts(self) -> dict[str, int]:
        tally: dict[str, int] = {}
        for o in self.outcome.values():
            tally[o] = tally.get(o, 0) + 1
        return dict(sorted(tally.items()))


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _is_report(value: Any) -> bool:
    return (
        isinstance(value, list) and len(value) == 3
        and isinstance(value[0], str) and isinstance(value[1], str)
        and isinstance(value[2], bool)
    )


def _well_formed(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    exitstatus = data.get("exitstatus")
    if not isinstance(exitstatus, int) or isinstance(exitstatus, bool):
        return False
    roster = data.get("roster")
    if roster is not None and not _is_str_list(roster):
        return False
    if not _is_str_list(data.get("collect_errors")) or not _is_str_list(data.get("deselected")):
        return False
    reports = data.get("reports")
    if not isinstance(reports, dict):
        return False
    return all(
        isinstance(node, str) and isinstance(reps, list) and all(_is_report(r) for r in reps)
        for node, reps in reports.items()
    )


def load_outcomes(path: Path, process_exit: int | None) -> RunOutcomes:
    """Read and delete the plugin's outcome file for one run.

    Anything that is not exactly the shape the plugin writes loads as
    unrecorded: a truncated or hand-edited file must never be read as green.
    """
    unrecorded = RunOutcomes(recorded=False, process_exit=process_exit)
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError):
        return unrecorded
    finally:
        Path(path).unlink(missing_ok=True)
    try:
        data = json.loads(text)
    except ValueError:
        return unrecorded
    if not _well_formed(data):
        return unrecorded
    outcome: dict[str, str] = {}
    for node, reps in data["reports"].items():
        folded = fold(reps)
        if folded is not None:
            outcome[node] = folded
    roster = data["roster"]
    return RunOutcomes(
        recorded=True,
        process_exit=process_exit,
        recorded_exit=data["exitstatus"],
        roster=None if roster is None else tuple(roster),
        outcome=outcome,
        collect_errors=tuple(data["collect_errors"]),
        deselected=tuple(data["deselected"]),
    )


@dataclass(frozen=True)
class OutcomeDiff:
    """What a candidate run stopped doing relative to a reference run.

    ``lost``: nodes the reference passed that the candidate did not pass.
    ``new_failures``: failures (including collect errors) the reference did not have.
    ``newly_unobserved``: nodes the reference ran to a verdict that the candidate
    skipped, xfailed, deselected or dropped, excluding those already ``lost``.
    """

    lost: tuple[str, ...]
    new_failures: tuple[str, ...]
    newly_unobserved: tuple[str, ...]

    @property
    def veto(self) -> bool:
        return bool(self.lost or self.new_failures or self.newly_unobserved)


def compare(ref: RunOutcomes, cand: RunOutcomes) -> OutcomeDiff:
    """Diff ``cand`` against ``ref``; a roster that grows is fine, one that shrinks is not."""
    roster = ref.roster or ()
    lost = sorted(n for n in roster
                  if ref.outcome.get(n) == "passed" and cand.outcome.get(n) != "passed")
    lost_set = set(lost)
    newly_unobserved = sorted(
        n for n in roster
        if ref.outcome.get(n) in OBSERVED and cand.outcome.get(n) not in OBSERVED
        and n not in lost_set
    )
    return OutcomeDiff(
        lost=tuple(lost),
        new_failures=tuple(sorted(cand.failures - ref.failures)),
        newly_unobserved=tuple(newly_unobserved),
    )


def normalize_target(t: str) -> str:
    """Spell a requested target the way pytest spells node ids.

    Only the path before the first ``::`` is respelled: a parametrize id after it
    can hold a backslash of its own.
    """
    path, sep, rest = t.partition("::")
    return path.replace("\\", "/").removeprefix("./").rstrip("/") + sep + rest


def is_under(target: str, node: str) -> bool:
    """Whether ``node`` was collected from the (normalized) collector ``target``."""
    return node.startswith((target + "::", target + "[", target + "/"))


def observed_pass(o: RunOutcomes, target: str) -> bool:
    """Whether ``target`` ran and passed in ``o``.

    A node id must itself be ``passed``. A collector (a file, directory, class or
    parametrize base) passes when everything under it reached a verdict, none of
    it failed, nothing under it was deselected or failed to collect, and at least
    one node under it passed. A skipped node is never a pass, but a skipped
    sibling does not stop its collector from passing.
    """
    t = normalize_target(target)
    if t in o.collect_errors or t in o.deselected:
        return False
    roster = o.roster or ()
    if t in roster:
        return o.outcome.get(t) == "passed"
    if any(is_under(t, n) for n in (*o.deselected, *o.collect_errors)):
        return False
    states = [o.outcome.get(n) for n in roster if is_under(t, n)]
    if not states or any(s is None or s in _FAILING for s in states):
        return False
    return "passed" in states
