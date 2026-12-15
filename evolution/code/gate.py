"""Deploy gate for code evolution — the project's distinctive asset.

The repair loop is commodity (an LLM fixing code under a test). What makes a
deploy trustworthy is the gate, and a passing test is a *weak* verifier: under a
whole-file rewrite the proposer can pass the one failing test while gaming an
incomplete suite — the "suite states the win" failure, transplanted to code and
worse. This gate is the set of checks that make a green test mean what it says.

Checks, cheap-and-decisive first; the first failure rejects:

  1. repair landed     — the visible split actually passes (free).
  2. surface freeze     — no public function/class/signature/schema drift, and
                          the rewrite is within blast-radius bounds (free, AST).
  3. file scope         — the worktree's git diff touches *only* the target tool;
                          no test file, no other module (cheap git).
  4. held-out split     — a frozen test the proposer never saw and was never fed
                          back must also pass. This is the anti-gaming core: a
                          fix that teaches to the visible test (hard-codes its
                          expected value) fails here. Deploy requires both splits.
  5. regression floor   — the `tests/tools` subset stays green, so a repair that
                          fixes one tool but breaks a sibling is caught.

A sixth tier — the full Hermes suite — is too expensive to run per repair (tens
of thousands of tests); the CLI runs it once at PR time via the benchmark hook.
Every decision records *which* floor actually ran, so a subset is never able to
masquerade as the full suite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from evolution.code.freeze_check import DEFAULT_MIN_RETAIN_RATIO, freeze_violations
from evolution.code.outcomes import OutcomeDiff, RunOutcomes, compare, observed_pass
from evolution.code.repair import RepairResult
from evolution.code.worktree import NonAuthoritativeRunError, TestRun, WorktreeEnv

GATE_SCHEMA_VERSION = "2"
DEFAULT_FLOOR_PATHS = ("tests/tools",)
_PYTEST_NO_TESTS_COLLECTED = 5
# The only pytest exits that state completely what failed: all-passed, ran-and-some-
# failed, nothing-collected. Any other code (timeout None, signal death, usage,
# internal error) means the run answered nothing — and since the failure parser
# returns an empty set for output it cannot read, scoring one of those would record
# "no failures" for a run that never executed.
#
# Deliberately stricter than WorktreeEnv.failing_tests, which accepts any run that
# named a failure whatever its exit code. Do not "fix" the inconsistency: a *diff*
# needs a complete failure set, not merely some evidence. One uncollectable module
# makes pytest exit 2 having run zero tests while still printing "ERROR <file>", so
# under the evidence rule both floor halves would parse that same single name, the
# diff would come out empty, and the gate would deploy on a floor that executed
# nothing — the hole this guard exists to close.
_AUTHORITATIVE_EXITS = (0, 1, _PYTEST_NO_TESTS_COLLECTED)


def _incomplete_hint(output: str) -> str:
    """Name what pytest could not collect, so the operator can act on the reason.

    An uncollectable module in the floor path is the common trigger and is exactly
    the "isolated venv missing optional deps" case this gate's own comment
    anticipates; without the names it is an opaque hard block.
    """
    names = [
        line.split()[1] for line in output.splitlines()
        if line.startswith("ERROR ") and len(line.split()) > 1
    ]
    if not names:
        return "No collection errors were named; check the output tail."
    shown = ", ".join(sorted(set(names))[:5])
    return f"Could not collect: {shown}."


def _outcome_hint(o: RunOutcomes) -> str:
    """Name what kept a run from being complete, so the operator can act on it."""
    if o.collect_errors:
        return f"Could not collect: {', '.join(sorted(o.collect_errors)[:5])}."
    if o.unreported:
        return f"Did not report: {', '.join(o.unreported[:5])}."
    if not o.recorded:
        return "No outcomes were recorded (timeout, crash, or the process exited early)."
    why = o.exit_disagreement()
    if why:
        return f"The exit status disagrees with the record: {why}."
    return "No collection errors were named; check the output tail."


def _is_authoritative(run) -> bool:
    return run.exit_code in _AUTHORITATIVE_EXITS


class CodeGateError(RuntimeError):
    """The gate could not establish a precondition it needs to judge honestly
    (e.g. it could not derive the pre-repair baseline). Caught and turned into a
    hard reject — never an implicit pass."""


@dataclass
class CodeGateResult:
    """The gate's verdict plus the structured decision to persist."""

    deploy: bool
    reason: str
    decision: dict = field(default_factory=dict)


def _test_relnorm(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _parse_pytest_failures(output: str) -> set[str]:
    """The set of failing/erroring test node ids from pytest's short summary.

    pytest prints ``FAILED <nodeid> - <reason>`` / ``ERROR <nodeid> ...`` lines;
    we take the node id so two runs can be compared by identity. Used by the
    product gate's floor to isolate failures the repair introduced from
    environment-level ones present on both runs."""
    failures: set[str] = set()
    for line in output.splitlines():
        s = line.strip()
        for prefix in ("FAILED ", "ERROR "):
            if s.startswith(prefix):
                nodeid = _nodeid_from_summary(s[len(prefix):])
                if nodeid:
                    failures.add(nodeid)
    return failures


def _nodeid_from_summary(rest: str) -> str:
    """Take the node id from the remainder of a FAILED/ERROR summary line.

    pytest appends ``" - <message>"``, but a parametrized id can contain that
    same separator inside its brackets. Splitting on the first occurrence
    truncates such an id, and two different parameters then collapse to one key
    — which would let a failure the repair introduced hide behind an unrelated
    pre-existing one, since the diff compares these sets by identity. So split
    only at bracket depth zero.
    """
    depth = 0
    for i, ch in enumerate(rest):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        elif depth == 0 and rest.startswith(" - ", i):
            return rest[:i].strip()
    # Depth never returned to zero: an escaped parameter (say "\x1b[") leaves an
    # unmatched bracket. Falling through would fold the assertion message into the
    # id — and that message is value-dependent and width-truncated, so the two
    # runs being diffed could disagree on identity and manufacture phantom
    # failures. The old first-separator split is correct for this shape.
    return rest.split(" - ", 1)[0].strip() if depth else rest.strip()


def _is_test_path(path: str) -> bool:
    """Whether ``path`` is a test artifact a repair must never modify: any file
    under a ``tests/`` directory, a ``test_*.py``/``*_test.py`` module, or a
    ``conftest.py`` (which silently shapes test behavior)."""
    name = path.rsplit("/", 1)[-1]
    return (
        path.startswith("tests/")
        or "/tests/" in path
        or name == "conftest.py"
        or (name.startswith("test_") and name.endswith(".py"))
        or name.endswith("_test.py")
    )


def run_code_gate(
    env: WorktreeEnv,
    *,
    tool_relpath: str,
    visible_test_relpath: str,
    holdout_test_relpath: str,
    repair_result: RepairResult,
    floor_paths: tuple[str, ...] = DEFAULT_FLOOR_PATHS,
    min_retain_ratio: float = DEFAULT_MIN_RETAIN_RATIO,
    run_inputs: Optional[dict] = None,
) -> CodeGateResult:
    """Evaluate the repaired worktree and return a deploy/reject decision.

    The worktree must hold the repaired source (the repair engine wrote it) and
    be authoritative. ``run_inputs`` is recorded verbatim for later calibration.
    """
    guards: dict = {}
    decision: dict = {
        "schema_version": GATE_SCHEMA_VERSION,
        "artifact_type": "code",
        "decision_signal": "deterministic_test",
        "target_tool": tool_relpath,
        "visible_test": visible_test_relpath,
        "holdout_test": holdout_test_relpath,
        "repair": {
            "fixed": repair_result.fixed,
            "fixed_round": repair_result.fixed_round,
            "rounds_used": len(repair_result.rounds),
        },
        "guards": guards,
        "run_inputs": run_inputs or {},
    }

    def _reject(reason: str) -> CodeGateResult:
        decision["decision"] = "reject"
        decision["reason"] = reason
        return CodeGateResult(deploy=False, reason=reason, decision=decision)

    # 0. config sanity: a held-out split equal to the visible split provides
    # zero anti-gaming signal — the gate's central check would be a tautology.
    if _test_relnorm(holdout_test_relpath) == _test_relnorm(visible_test_relpath):
        return _reject("held-out test path equals the visible test path — "
                       "the held-out split would provide no anti-gaming signal")

    # 1. repair landed
    guards["repair_passed_visible"] = repair_result.fixed
    if not repair_result.fixed or repair_result.final_source is None:
        return _reject("repair did not produce a fix that passes the visible test")
    repaired = repair_result.final_source
    # The repaired file is on disk; derive the pre-repair base from the
    # worktree's HEAD so the freeze compares pre- vs post-repair, not post vs post.
    try:
        base_src = _base_source(env, tool_relpath)
    except CodeGateError as exc:
        return _reject(str(exc))

    # 2. surface freeze + blast radius
    violations = freeze_violations(base_src, repaired, min_retain_ratio=min_retain_ratio)
    guards["freeze_ok"] = not violations
    guards["freeze_violations"] = violations
    if violations:
        return _reject("freeze/diff-shape violation: " + "; ".join(violations))

    # 3. file scope — only the target tool may change; no test file touched
    changed = [_test_relnorm(p) for p in env.changed_files()]
    guards["changed_files"] = changed
    target = _test_relnorm(tool_relpath)
    offenders = [p for p in changed if p != target]
    test_touched = [p for p in changed if _is_test_path(p)]
    guards["file_scope_ok"] = not offenders and not test_touched
    if test_touched:
        return _reject(f"a test file was modified: {test_touched}")
    if offenders:
        return _reject(f"files other than the target tool changed: {offenders}")

    # 4. held-out split (the anti-gaming core)
    holdout = env.run_test(holdout_test_relpath)
    guards["holdout"] = {"passed": holdout.passed, "exit_code": holdout.exit_code,
                         "duration_seconds": round(holdout.duration_seconds, 2)}
    if holdout.exit_code == _PYTEST_NO_TESTS_COLLECTED:
        decision["holdout_output_tail"] = holdout.output[-2000:]
        return _reject("held-out test split collected no tests — no anti-gaming "
                       "signal (check the --holdout-test path)")
    if not _is_authoritative(holdout):
        # Of every guard, this is the worst one to mislabel: a hung or killed run
        # would otherwise be recorded as evidence of the exact adversarial
        # behaviour the held-out split exists to detect.
        decision["holdout_output_tail"] = holdout.output[-2000:]
        return _reject(
            f"held-out test split exited {holdout.exit_code} — it produced no verdict, "
            f"so it is not evidence either way"
        )
    if not holdout.passed:
        decision["holdout_output_tail"] = holdout.output[-2000:]
        return _reject("held-out test split failed — the fix does not generalize "
                       "beyond the visible test (teaching-to-the-test)")

    # 5. regression floor — no NEW failures vs the pre-repair baseline. A large
    # suite (or an isolated venv missing optional deps) routinely has unrelated
    # pre-existing failures, so demanding absolute green would reject every
    # repair. Diff the failing-test sets instead: run the floor on the repaired
    # source, then on the base source, and reject only failures the repair
    # *introduced*. (`--tb=no` + full_output keeps the FAILED summary complete
    # and parseable.)
    repaired_floor = env.run_test(*floor_paths, extra_args=["--tb=no"], full_output=True)
    if repaired_floor.exit_code == _PYTEST_NO_TESTS_COLLECTED:
        decision["floor_output_tail"] = repaired_floor.output[-2000:]
        return _reject(f"regression floor {list(floor_paths)} collected no tests "
                       f"(check the --floor-path)")
    if not _is_authoritative(repaired_floor):
        # The floor is the longest-running step in the gate and the likeliest place
        # to time out — which is exactly where an LLM-introduced hang lands. Scoring
        # it would deploy on a "floor green" that never ran.
        decision["floor_output_tail"] = repaired_floor.output[-2000:]
        return _reject(
            f"regression floor exited {repaired_floor.exit_code} after "
            f"{round(repaired_floor.duration_seconds, 1)}s — it did not finish, so its "
            f"failure set is incomplete and cannot be diffed. "
            f"{_incomplete_hint(repaired_floor.output)}"
        )
    repaired_failures = _parse_pytest_failures(repaired_floor.output)

    if base_src == "":
        # Brand-new file: no baseline to diff against, so require absolute green.
        base_failures: set[str] = set()
        new_failures = sorted(repaired_failures)
    else:
        env.write_tool(tool_relpath, base_src)
        try:
            base_floor = env.run_test(*floor_paths, extra_args=["--tb=no"], full_output=True)
        finally:
            env.write_tool(tool_relpath, repaired)  # always restore the repair
        if not _is_authoritative(base_floor):
            # Worse than useless in the other direction: an empty baseline makes
            # every pre-existing failure look introduced, rejecting a correct
            # repair and naming it as the cause.
            decision["floor_output_tail"] = base_floor.output[-2000:]
            return _reject(
                f"regression floor baseline exited {base_floor.exit_code} — it did not "
                f"finish, and without a complete baseline the diff would attribute "
                f"pre-existing failures to the repair. "
                f"{_incomplete_hint(base_floor.output)}"
            )
        base_failures = _parse_pytest_failures(base_floor.output)
        new_failures = sorted(repaired_failures - base_failures)

    guards["floor"] = {
        "ran": list(floor_paths),
        "new_failures": new_failures,
        "base_failure_count": len(base_failures),
        "repaired_failure_count": len(repaired_failures),
        "duration_seconds": round(repaired_floor.duration_seconds, 2),
        "is_full_suite": False,
    }
    if new_failures:
        decision["floor_output_tail"] = repaired_floor.output[-2000:]
        return _reject(f"regression floor introduced {len(new_failures)} new "
                       f"failure(s): {new_failures[:10]}")

    decision["decision"] = "deploy"
    decision["reason"] = "visible+held-out pass, surface frozen, regression floor green"
    return CodeGateResult(deploy=True, reason=decision["reason"], decision=decision)


def _base_source(env: WorktreeEnv, tool_relpath: str) -> str:
    """The pre-repair source of ``tool_relpath`` from the worktree's HEAD.

    The repaired source is on disk, so the freeze must compare against the
    committed base, not the working tree. A git-show failure is *not* treated as
    "empty baseline": that would silently zero out both the surface-freeze and
    the diff-shape guard (an empty base reads every public name as a benign
    addition and skips the retain floor), deploying a surface-drifting repair on
    a git hiccup. So we only return "" when the path provably does not exist at
    HEAD (a genuinely new file, additions-only); any other failure is a hard
    error the caller turns into a reject.
    """
    import subprocess

    try:
        show = subprocess.run(
            ["git", "show", f"HEAD:{tool_relpath}"],
            cwd=str(env.worktree), capture_output=True, text=True, timeout=60,
        )
        if show.returncode == 0:
            return show.stdout
        exists = subprocess.run(
            ["git", "cat-file", "-e", f"HEAD:{tool_relpath}"],
            cwd=str(env.worktree), capture_output=True, text=True, timeout=60,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise CodeGateError(f"git failed deriving base source of {tool_relpath}: {exc}")
    if exists.returncode != 0:
        return ""  # path absent at HEAD — genuinely new, additions-only is correct
    raise CodeGateError(
        f"could not read base source of {tool_relpath} from HEAD "
        f"(it exists at HEAD but git show failed: {show.stderr.strip()})"
    )


@dataclass(frozen=True)
class _FloorResult:
    """One regression-floor comparison: a refusal, or the diff of base vs repaired."""

    refusal: Optional[str]
    diff: Optional[OutcomeDiff]
    guard: dict
    tail: str

    def __post_init__(self) -> None:
        if (self.refusal is None) == (self.diff is None):
            raise ValueError("a floor result is either a refusal or a diff")
        if self.refusal is not None and not self.refusal:
            raise ValueError("a floor refusal must say why")


def _floor_arm_refusal(run: TestRun, floor_paths: tuple[str, ...],
                       label: str) -> Optional[str]:
    """Why one floor run cannot be diffed, or None when it can."""
    o = run.outcomes if run.outcomes is not None else RunOutcomes(
        recorded=False, process_exit=run.exit_code)
    if not o.complete:
        return (f"{label} exited {run.exit_code} after {round(run.duration_seconds, 1)}s "
                f"— it did not finish, so its failure set is incomplete and cannot be "
                f"diffed. {_outcome_hint(o)}")
    if not o.roster:
        return f"{label} {list(floor_paths)} collected no tests (check the --floor-path)"
    if o.collect_errors:
        return (f"{label} could not collect {sorted(o.collect_errors)[:5]}; a floor with "
                f"collection errors is not a complete run")
    return None


def _outcome_floor(
    env: WorktreeEnv, tool_relpath: str, repaired: str, base_src: Optional[str],
    floor_paths: tuple[str, ...], *, guards: dict,
) -> _FloorResult:
    """Run the regression floor on the repaired source, then on the base source,
    and diff their outcomes.

    Every arm must be complete, collect at least one test and collect without
    errors, and the two arms must deselect the same tests: a repo's own marker
    filter applies to both and is fine, but a difference means the runs are not
    comparable. A new file (``base_src is None``) has no base, so its floor must
    pass outright.
    """
    rep_run = env.run_test(*floor_paths, extra_args=["--tb=no"])
    rep = rep_run.outcomes
    base: Optional[RunOutcomes] = None
    guard = {"ran": list(floor_paths), "duration_seconds": round(rep_run.duration_seconds, 2),
             "is_full_suite": False}

    def _refused(refusal: str, tail: str) -> _FloorResult:
        return _FloorResult(refusal=refusal, diff=None, guard=guard, tail=tail[-2000:])

    refusal = _floor_arm_refusal(rep_run, floor_paths, "regression floor")
    if refusal:
        return _refused(refusal, rep_run.output)
    if base_src is None:
        if not rep.clean_pass:
            return _refused(f"regression floor failed on a new file: {sorted(rep.failures)[:10]}",
                            rep_run.output)
        diff = OutcomeDiff(lost=(), new_failures=(), newly_unobserved=())
    else:
        env.write_tool(tool_relpath, base_src)
        try:
            base_run = env.run_test(*floor_paths, extra_args=["--tb=no"])
        finally:
            env.write_tool(tool_relpath, repaired)
        refusal = _floor_arm_refusal(base_run, floor_paths, "regression floor baseline")
        if refusal:
            return _refused(refusal, base_run.output)
        base = base_run.outcomes
        if set(base.deselected) != set(rep.deselected):
            return _refused("regression floor arms deselected different tests; the two runs "
                            "are not comparable", rep_run.output)
        diff = compare(base, rep)
    guard.update({
        "new_failures": list(diff.new_failures),
        "lost": list(diff.lost),
        "newly_unobserved": list(diff.newly_unobserved),
        "base_failure_count": len(base.failures) if base is not None else 0,
        "repaired_failure_count": len(rep.failures),
        "base_counts": base.counts() if base is not None else None,
        "repaired_counts": rep.counts(),
        "collect_errors": sorted(rep.collect_errors),
        "deselected": sorted(rep.deselected),
    })
    return _FloorResult(refusal=None, diff=diff, guard=guard, tail=rep_run.output[-2000:])


def _floor_veto_reason(diff: OutcomeDiff) -> str:
    nf = list(diff.new_failures)
    if nf:
        return f"regression floor introduced {len(nf)} new failure(s): {nf[:10]}"
    ids = list(diff.lost + diff.newly_unobserved)
    return f"regression floor stopped passing or running {len(ids)} test(s) the base ran: {ids[:10]}"


def run_code_oracle_gate(
    env: WorktreeEnv,
    *,
    tool_relpath: str,
    test_relpath: str,
    bug_tests: tuple[str, ...],
    base_src: str,
    repair_result: RepairResult,
    oracle_failures: Optional[frozenset[str]] = None,
    oracle_outcomes: Optional[RunOutcomes] = None,
    pass_to_pass: tuple[str, ...] = (),
    floor_paths: Optional[tuple[str, ...]] = None,
    min_retain_ratio: float = DEFAULT_MIN_RETAIN_RATIO,
    run_inputs: Optional[dict] = None,
) -> CodeGateResult:
    """Oracle-based correctness verdict for the measurement campaign.

    Unlike :func:`run_code_gate` (held-out split — for a future novel-bug
    product), this verifies a repair against the upstream-fix ORACLE that every
    harvested historical bug carries. The worktree is at ``fix_sha`` (so the
    fix-commit test file with all bug-catching tests is present) with the buggy
    parent tool written in; ``base_src`` is that buggy parent source (the repair's
    starting point) and ``oracle_outcomes`` is the upstream fix's own run of the
    full test file (see :func:`evolution.code.harvest.establish_organism`).

    A repair is CORRECT iff: surface frozen + file-scope clean + every bug test
    runs and passes + a complete run of the full fix-commit test file loses
    nothing the oracle ran: no new failure, no oracle pass that stops passing, no
    oracle verdict that turns into a skip or disappears. A skip is never a pass.

    ``oracle_failures`` is the SWE-bench form, whose env grades itself and
    reports failure sets rather than outcomes; it keeps the failure-set
    comparison over ``pass_to_pass`` (or ``test_relpath`` when that is empty).
    Exactly one of ``oracle_outcomes`` and ``oracle_failures`` must be given.

    The oracle match over the tool's whole test file IS the regression check for
    a measurement run, so the broad ``tests/tools`` cross-tool floor is OFF by
    default (it is ~minutes/run and a product-deploy concern, not a
    correctness-of-re-derivation one); pass ``floor_paths`` to enable it.

    Known limitation (honest): the oracle test-match catches a repair that breaks
    behavior the upstream fix preserves, but NOT pure input-hardcoding of the bug
    tests — defending against that needs a fuzzed differential vs the oracle (the
    deferred L3). An honest repair proposer (not adversarial) makes hardcoding
    unlikely, which is why test-match is an adequate correctness proxy here.
    """
    if oracle_outcomes is None and oracle_failures is None:
        raise ValueError("run_code_oracle_gate needs oracle_outcomes, or oracle_failures from "
                         "an env that grades itself (the SWE-bench pass_to_pass form)")
    if oracle_outcomes is not None and oracle_failures is not None:
        raise ValueError("pass oracle_outcomes or oracle_failures, not both")
    if oracle_outcomes is not None and not (
            oracle_outcomes.complete and not oracle_outcomes.collect_errors
            and not oracle_outcomes.deselected):
        raise ValueError(
            f"oracle_outcomes is not complete evidence: exit {oracle_outcomes.process_exit}, "
            f"unreported {list(oracle_outcomes.unreported[:5])}, collect errors "
            f"{sorted(oracle_outcomes.collect_errors)[:5]}, deselected "
            f"{sorted(oracle_outcomes.deselected)[:5]}")
    guards: dict = {}
    decision: dict = {
        "schema_version": GATE_SCHEMA_VERSION,
        "artifact_type": "code",
        "decision_signal": "oracle_match",
        "target_tool": tool_relpath,
        "test": test_relpath,
        "bug_tests": list(bug_tests),
        "oracle_failure_count": (len(oracle_outcomes.failures) if oracle_outcomes is not None
                                 else len(oracle_failures)),
        "pass_to_pass_count": len(pass_to_pass),
        "repair": {
            "fixed": repair_result.fixed,
            "fixed_round": repair_result.fixed_round,
            "rounds_used": len(repair_result.rounds),
        },
        "guards": guards,
        "run_inputs": run_inputs or {},
    }

    def _reject(reason: str) -> CodeGateResult:
        decision["decision"] = "incorrect"
        decision["reason"] = reason
        return CodeGateResult(deploy=False, reason=reason, decision=decision)

    if not repair_result.fixed or repair_result.final_source is None:
        return _reject("repair did not produce a fix that passes the bug tests")
    repaired = repair_result.final_source

    # surface freeze + blast radius (against the buggy parent the repair started from)
    violations = freeze_violations(base_src, repaired, min_retain_ratio=min_retain_ratio)
    guards["freeze_ok"] = not violations
    guards["freeze_violations"] = violations
    if violations:
        return _reject("freeze/diff-shape violation: " + "; ".join(violations))

    # file scope — only the target tool may change; no test file touched
    changed = [_test_relnorm(p) for p in env.changed_files()]
    guards["changed_files"] = changed
    target = _test_relnorm(tool_relpath)
    offenders = [p for p in changed if p != target]
    test_touched = [p for p in changed if _is_test_path(p)]
    guards["file_scope_ok"] = not offenders and not test_touched
    if test_touched:
        return _reject(f"a test file was modified: {test_touched}")
    if offenders:
        return _reject(f"files other than the target tool changed: {offenders}")

    if oracle_outcomes is not None:
        refusal = _oracle_outcome_checks(env, test_relpath, bug_tests, oracle_outcomes, guards)
        if refusal:
            return _reject(refusal)
    else:
        # The SWE-bench form: failure sets from the env's own grading seam.
        bug_fail = env.failing_tests(*bug_tests)
        guards["bug_tests_passed"] = not bug_fail
        if bug_fail:
            return _reject(f"repair does not pass the bug tests: {sorted(bug_fail)[:6]}")
        oracle_scope = pass_to_pass or (test_relpath,)
        new_vs_oracle = sorted(env.failing_tests(*oracle_scope) - set(oracle_failures))
        guards["oracle_match"] = {"new_vs_oracle": new_vs_oracle,
                                  "oracle_failure_count": len(oracle_failures),
                                  "oracle_scope_size": len(oracle_scope)}
        if new_vs_oracle:
            return _reject(f"repair fails {len(new_vs_oracle)} test(s) the upstream fix "
                           f"passes: {new_vs_oracle[:6]}")

    # optional broad cross-tool regression floor (off by default — oracle-match
    # above is the regression check for a measurement run)
    if floor_paths:
        floor = _outcome_floor(env, tool_relpath, repaired, base_src, floor_paths,
                               guards=guards)
        guards["floor"] = floor.guard
        if floor.refusal:
            decision["floor_output_tail"] = floor.tail
            return _reject(floor.refusal)
        if floor.diff.veto:
            decision["floor_output_tail"] = floor.tail
            return _reject(_floor_veto_reason(floor.diff))
    else:
        guards["floor"] = None

    decision["decision"] = "correct"
    decision["reason"] = "bug fixed, matches upstream-fix oracle, surface frozen, floor green"
    return CodeGateResult(deploy=True, reason=decision["reason"], decision=decision)


def _oracle_outcome_checks(
    env: WorktreeEnv, test_relpath: str, bug_tests: tuple[str, ...],
    oracle: RunOutcomes, guards: dict,
) -> Optional[str]:
    """The bug-test and oracle-scope checks on recorded outcomes; the reject
    reason, or None when the repair matches the oracle."""
    b_run = env.run_test(*bug_tests, extra_args=["--tb=no"])
    b = _recorded(b_run, "bug-test run")
    unobserved = [t for t in bug_tests if not observed_pass(b, t)]
    guards["bug_tests_passed"] = b.clean_pass and not unobserved
    guards["bug_tests_unobserved"] = unobserved
    if b.failures:
        return f"repair does not pass the bug tests: {sorted(b.failures)[:6]}"
    if not b.clean_pass:
        return (f"repair does not pass the bug tests: the bug-test run exited "
                f"{b_run.exit_code} and is not complete evidence. {_outcome_hint(b)}")
    if not guards["bug_tests_passed"]:
        return (f"repair does not pass the bug tests: {unobserved[:6]} did not run and pass "
                f"(skipped, xfailed, deselected or not reported)")

    s_run = env.run_test(test_relpath, extra_args=["--tb=no"])
    s = _recorded(s_run, "oracle scope run")
    if not s.complete or s.deselected or s.collect_errors:
        guards["oracle_match"] = {"comparable": False, "deselected": sorted(s.deselected),
                                  "collect_errors": sorted(s.collect_errors)}
        return (f"oracle scope run is not comparable: exit {s_run.exit_code}, unreported "
                f"{list(s.unreported[:5])}, collect errors {sorted(s.collect_errors)[:5]}, "
                f"deselected {sorted(s.deselected)[:5]}")
    d = compare(oracle, s)
    guards["oracle_match"] = {
        "comparable": True, "new_vs_oracle": list(d.new_failures),
        "lost": list(d.lost), "newly_unobserved": list(d.newly_unobserved),
        "oracle_failure_count": len(oracle.failures), "oracle_scope_size": 1,
        "counts": s.counts(), "oracle_counts": oracle.counts(),
    }
    if d.veto:
        ids = sorted(set(d.new_failures + d.lost + d.newly_unobserved))
        return (f"repair fails, skips or stops running {len(ids)} test(s) the upstream "
                f"fix ran: {ids[:6]}")
    return None


def _recorded(run: TestRun, what: str) -> RunOutcomes:
    """The run's outcomes, or a refusal when it recorded none."""
    if run.outcomes is None or not run.outcomes.recorded:
        raise NonAuthoritativeRunError(
            f"{what} exited {run.exit_code} and recorded no outcomes, so it established nothing"
        )
    return run.outcomes
