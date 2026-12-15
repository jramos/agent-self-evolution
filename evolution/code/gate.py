"""Deploy gate for code evolution — the project's distinctive asset.

The repair loop is commodity (an LLM fixing code under a test). What makes a
deploy trustworthy is the gate, and a passing test is a *weak* verifier: under a
whole-file rewrite the proposer can pass the one failing test while gaming an
incomplete suite — the "suite states the win" failure, transplanted to code and
worse. This gate is the set of checks that make a green test mean what it says.

Checks, cheap-and-decisive first; the first failure rejects:

  1. repair landed     — the visible target ran and passed (free).
  2. surface freeze     — no public function/class/signature/schema drift, the
                          rewrite is within blast-radius bounds, and it adds no
                          reference into the test harness (free, AST).
  3. file scope         — the worktree's git diff touches *only* the target tool;
                          no test file, no other module (cheap git).
  4. held-out split     — a frozen test the proposer never saw and was never fed
                          back must also pass. This is the anti-gaming core: a
                          fix that teaches to the visible test (hard-codes its
                          expected value) fails here. The split also runs on the
                          base source, and the repair must not stop passing or
                          running anything the base ran, so a repair that makes
                          its tests skip is caught too. Deploy requires both splits.
  5. regression floor   — no `tests/tools` test the base ran stops passing or
                          running, so a repair that fixes one tool but breaks or
                          silences a sibling is caught.

A sixth tier — the full Hermes suite — is too expensive to run per repair (tens
of thousands of tests); the CLI runs it once at PR time via the benchmark hook.
Every decision records *which* floor actually ran, so a subset is never able to
masquerade as the full suite.

Code under test can write anywhere in the worktree, the target file included, so
the target is compared with the source the gate expects before and after every
test run, after every restore of a base swap, and once more before a deploy.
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


def _expect_source(env: WorktreeEnv, tool_relpath: str, expected: str, stage: str,
                   guards: dict) -> Optional[str]:
    """None when the target file holds ``expected``; otherwise the reject reason,
    with the stage of the mismatch recorded in ``guards``. A file that can no
    longer be read is a mismatch too."""
    unreadable = ""
    try:
        if env.read_tool(tool_relpath) == expected:
            return None
    except (OSError, UnicodeDecodeError) as exc:
        unreadable = f" (unreadable: {type(exc).__name__})"
    guards["source_unchanged"] = False
    guards["source_changed_stage"] = stage
    return f"{tool_relpath} changed during {stage}{unreadable}"


def _checked_run(env: WorktreeEnv, tool_relpath: str, expected: str, label: str,
                 guards: dict, *test_paths: str, **kw) -> tuple[Optional[str], Optional[TestRun]]:
    """Run pytest between two source checks; ``(refusal, run)``, where ``run`` is
    None when the target had already changed before the run."""
    refusal = _expect_source(env, tool_relpath, expected, f"before {label}", guards)
    if refusal:
        return refusal, None
    run = env.run_test(*test_paths, **kw)
    return _expect_source(env, tool_relpath, expected, f"after {label}", guards), run


def _swapped_run(env: WorktreeEnv, tool_relpath: str, base_src: str, repaired: str,
                 label: str, guards: dict, *test_paths: str,
                 **kw) -> tuple[Optional[str], Optional[TestRun]]:
    """:func:`_checked_run` on the base source, then restore the repaired source
    and check that the restore landed."""
    env.write_tool(tool_relpath, base_src)
    try:
        refusal, run = _checked_run(env, tool_relpath, base_src, label, guards,
                                    *test_paths, **kw)
    finally:
        env.write_tool(tool_relpath, repaired)
    if refusal:
        return refusal, run
    return _expect_source(env, tool_relpath, repaired, "after restore", guards), run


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
        reason = "repair did not produce a fix that passes the visible test"
        if repair_result.refusal:
            reason = f"{reason}: {repair_result.refusal}"
        return _reject(reason)
    repaired = repair_result.final_source
    # The repaired file is on disk; derive the pre-repair base from the
    # worktree's HEAD so the freeze compares pre- vs post-repair, not post vs post.
    try:
        base_src = _base_source(env, tool_relpath)
    except CodeGateError as exc:
        return _reject(str(exc))

    # 2. surface freeze + blast radius
    violations = freeze_violations("" if base_src is None else base_src, repaired,
                                   min_retain_ratio=min_retain_ratio, screen_harness=True)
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
    refusal = _holdout_checks(env, tool_relpath, holdout_test_relpath, repaired, base_src,
                              guards, decision)
    if refusal:
        return _reject(refusal)

    # 5. regression floor — no test the base ran may stop passing or running. A
    # large suite (or an isolated venv missing optional deps) routinely has
    # unrelated pre-existing failures, so the floor diffs base against repaired
    # instead of demanding absolute green.
    floor = _outcome_floor(env, tool_relpath, repaired, base_src, floor_paths, guards=guards)
    guards["floor"] = floor.guard
    if floor.refusal:
        decision["floor_output_tail"] = floor.tail
        return _reject(floor.refusal)
    if floor.diff.veto:
        decision["floor_output_tail"] = floor.tail
        return _reject(_floor_veto_reason(floor.diff))

    refusal = _expect_source(env, tool_relpath, repaired, "before verdict", guards)
    if refusal:
        return _reject(refusal)
    guards["source_unchanged"] = True
    decision["decision"] = "deploy"
    decision["reason"] = "visible+held-out pass, surface frozen, regression floor green"
    return CodeGateResult(deploy=True, reason=decision["reason"], decision=decision)


def _holdout_checks(
    env: WorktreeEnv, tool_relpath: str, holdout_relpath: str, repaired: str,
    base_src: Optional[str], guards: dict, decision: dict,
) -> Optional[str]:
    """Run the held-out split on the repaired source and, for an existing file, on
    the base source; the reject reason, or None when the split is evidence of a fix.

    An exit 0 is not enough: a repair that makes the split skip passes nothing yet
    exits 0. So the repair must lose nothing the base ran to a verdict, and must
    pass at least one test. A node that skips on both arms (a static platform skip)
    is allowed. A new file has no base, so every held-out node must pass.
    """
    refusal, run = _checked_run(env, tool_relpath, repaired, "held-out run", guards,
                                holdout_relpath)
    if refusal:
        return refusal
    h = run.outcomes if run.outcomes is not None else RunOutcomes(
        recorded=False, process_exit=run.exit_code)
    guard = {"passed": h.clean_pass, "exit_code": run.exit_code,
             "duration_seconds": round(run.duration_seconds, 2), "counts": h.counts(),
             "base_counts": None, "lost": [], "newly_unobserved": []}
    guards["holdout"] = guard

    def _refused(reason: str, tail_run: TestRun = run) -> str:
        decision["holdout_output_tail"] = tail_run.output[-2000:]
        return reason

    if h.recorded and h.complete and not h.roster:
        return _refused("held-out test split collected no tests — no anti-gaming "
                        "signal (check the --holdout-test path)")
    if h.deselected:
        return _refused(f"held-out test split is filtered: {sorted(h.deselected)[:6]} "
                        f"deselected by the repo's pytest options — a filtered split is "
                        f"not evidence")
    if h.collect_errors:
        return _refused(f"held-out test split could not collect {sorted(h.collect_errors)[:5]}")
    if not h.complete:
        # Of every guard, this is the worst one to mislabel: a hung or killed run
        # would otherwise be recorded as evidence of the exact adversarial
        # behaviour the held-out split exists to detect.
        return _refused(f"held-out test split exited {h.process_exit} and did not finish — "
                        f"it produced no verdict, so it is not evidence either way")
    if h.failures:
        return _refused("held-out test split failed — the fix does not generalize "
                        "beyond the visible test (teaching-to-the-test)")
    if base_src is None:
        unpassed = [n for n in h.roster if h.outcome.get(n) != "passed"]
        if unpassed:
            return _refused(f"held-out test split did not run on a new file: {unpassed[:6]} "
                            f"were not passed")
    else:
        refusal, base_run = _swapped_run(env, tool_relpath, base_src, repaired,
                                         "held-out baseline run", guards, holdout_relpath)
        if refusal:
            return refusal
        hb = base_run.outcomes if base_run.outcomes is not None else RunOutcomes(
            recorded=False, process_exit=base_run.exit_code)
        guard["base_counts"] = hb.counts() or None
        if hb.collect_errors:
            return _refused(f"held-out baseline run could not collect "
                            f"{sorted(hb.collect_errors)[:5]}", base_run)
        if not hb.recorded or hb.roster is None or hb.deselected or hb.unreported:
            return _refused(f"held-out baseline run exited {base_run.exit_code} and did not "
                            f"finish — the comparison would be incomplete", base_run)
        d = compare(hb, h)
        guard["lost"] = list(d.lost)
        guard["newly_unobserved"] = list(d.newly_unobserved)
        if d.lost or d.newly_unobserved:
            return _refused(f"held-out test split stopped running or passing tests the base "
                            f"ran: {list(d.lost + d.newly_unobserved)[:6]}")
    if not h.passed:
        return _refused("held-out test split passed nothing — every test was skipped or "
                        "xfailed, so it is not evidence")
    return None


def _base_source(env: WorktreeEnv, tool_relpath: str) -> Optional[str]:
    """The pre-repair source of ``tool_relpath`` from the worktree's HEAD, or None
    when the path is absent at HEAD (a genuinely new file).

    The repaired source is on disk, so the freeze must compare against the
    committed base, not the working tree. A tracked empty file returns ``""`` and
    is a normal base with its own base runs. A git-show failure is *not* treated
    as a new file: that would silently zero out both the surface-freeze and the
    diff-shape guard (an empty base reads every public name as a benign addition
    and skips the retain floor), deploying a surface-drifting repair on a git
    hiccup. So None means the path provably does not exist at HEAD; any other
    failure is a hard error the caller turns into a reject.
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
        return None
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
    guard: dict = {"ran": list(floor_paths), "duration_seconds": None, "is_full_suite": False}

    def _refused(refusal: str, tail: str) -> _FloorResult:
        return _FloorResult(refusal=refusal, diff=None, guard=guard, tail=tail[-2000:])

    refusal, rep_run = _checked_run(env, tool_relpath, repaired, "floor run", guards,
                                    *floor_paths, extra_args=["--tb=no"])
    if rep_run is not None:
        guard["duration_seconds"] = round(rep_run.duration_seconds, 2)
    if refusal:
        return _refused(refusal, rep_run.output if rep_run is not None else "")
    rep = rep_run.outcomes
    base: Optional[RunOutcomes] = None

    refusal = _floor_arm_refusal(rep_run, floor_paths, "regression floor")
    if refusal:
        return _refused(refusal, rep_run.output)
    if base_src is None:
        if not rep.clean_pass:
            return _refused(f"regression floor failed on a new file: {sorted(rep.failures)[:10]}",
                            rep_run.output)
        diff = OutcomeDiff(lost=(), new_failures=(), newly_unobserved=())
    else:
        refusal, base_run = _swapped_run(env, tool_relpath, base_src, repaired,
                                         "floor baseline run", guards, *floor_paths,
                                         extra_args=["--tb=no"])
        if refusal:
            return _refused(refusal, base_run.output if base_run is not None else "")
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
    violations = freeze_violations(base_src, repaired, min_retain_ratio=min_retain_ratio,
                                   screen_harness=oracle_outcomes is not None)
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
        refusal = _oracle_outcome_checks(env, tool_relpath, repaired, test_relpath, bug_tests,
                                         oracle_outcomes, guards)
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

    # The SWE-bench env reads files through a shell whose activation noise would
    # break a byte comparison, so only the outcome form is source-checked.
    if oracle_outcomes is not None:
        refusal = _expect_source(env, tool_relpath, repaired, "before verdict", guards)
        if refusal:
            return _reject(refusal)
        guards["source_unchanged"] = True
    decision["decision"] = "correct"
    decision["reason"] = "bug fixed, matches upstream-fix oracle, surface frozen, floor green"
    return CodeGateResult(deploy=True, reason=decision["reason"], decision=decision)


def _oracle_outcome_checks(
    env: WorktreeEnv, tool_relpath: str, repaired: str, test_relpath: str,
    bug_tests: tuple[str, ...], oracle: RunOutcomes, guards: dict,
) -> Optional[str]:
    """The bug-test and oracle-scope checks on recorded outcomes; the reject
    reason, or None when the repair matches the oracle."""
    refusal, b_run = _checked_run(env, tool_relpath, repaired, "bug-test run", guards,
                                  *bug_tests, extra_args=["--tb=no"])
    if refusal:
        return refusal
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

    refusal, s_run = _checked_run(env, tool_relpath, repaired, "oracle scope run", guards,
                                  test_relpath, extra_args=["--tb=no"])
    if refusal:
        return refusal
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
