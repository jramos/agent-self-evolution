"""Iterative test-feedback repair engine.

Productionizes the proposer-gradient probe that gave the campaign's first
green: an LLM proposes a whole-file fix from the current (buggy) source plus the
captured failing-test output, the fix is run against the *visible* test split,
and the failure is fed back for another round. On authentic tool bugs this has a
real reachable gradient (most fixes land in a few rounds, none one-shot) — the
one surface where artifact quality is not decoupled from a capable agent's
behavior, because the proposer mutates *executed* code under a *deterministic*
test with no agent between the artifact and the verdict.

The engine only makes the visible test pass; the deploy decision belongs to the
gate. But it folds the zero-LM freeze checks into its acceptance condition and
feeds violations back, so it converges toward surface-preserving fixes rather
than burning rounds on rewrites the gate would reject anyway. A round is
accepted only when the visible target ran and passed *and* the rewrite is
surface-clean. The unrepaired run is the reference: a round that exits 0 but
skips a target, or stops running a test the reference ran, is not a fix.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from evolution.code.freeze_check import DEFAULT_MIN_RETAIN_RATIO, freeze_violations
from evolution.code.outcomes import (
    RunOutcomes,
    compare,
    is_under,
    normalize_target,
    observed_pass,
)
from evolution.code.worktree import WorktreeEnv

if TYPE_CHECKING:
    from evolution.core.hermes_provider import ResolvedLM

# A proposer maps (module_path, current_source, failing_output) -> fixed source,
# or None if it could not produce parseable, non-truncated output this round.
Proposer = Callable[[str, str, str], Optional[str]]

# Loose floor that rejects truncated/junk LM output early (distinct from the
# gate's tighter blast-radius retain floor). Below this the output is not a
# plausible whole-file rewrite at all.
_TRUNCATION_FLOOR = 0.4

_UNOBSERVED_FEEDBACK = (
    "The test run exited 0, but these targets did not run and pass:\n{lines}\n"
    "A skipped, xfailed or deselected test is not a fixed test. Fix the module so "
    "these tests run and pass; do not make them skip.\n\nTest output:\n{output}"
)
_UNOBSERVED_STATES = frozenset({"skipped", "xfailed"})
_UNRECORDED_FEEDBACK = (
    "The test run recorded no outcomes (exit {exit_code}), so it is no evidence of a fix."
    "\n\nTest output:\n{output}"
)


@dataclass
class RoundRecord:
    """What happened in one repair round (persisted into the repair trace)."""

    round: int
    proposed: bool
    freeze_violations: list[str] = field(default_factory=list)
    test_passed: bool = False
    output_tail: str = ""


@dataclass
class RepairResult:
    """The candidate a repair run produced, with its full round-by-round trace.

    ``fixed`` is true only when a round both passed the visible test and was
    surface-clean; ``final_source`` is that accepted rewrite. When the loop
    exhausts its rounds, ``fixed`` is false and ``final_source`` is None even if
    some round passed the test while violating the freeze (the gate would reject
    it, so the engine does not present it as a fix).
    """

    fixed: bool
    fixed_round: Optional[int]
    final_source: Optional[str]
    rounds: list[RoundRecord]

    @property
    def refusal(self) -> Optional[str]:
        """Why the repair never started, when the unrepaired run could not serve as
        its reference; None when it ran rounds."""
        if len(self.rounds) == 1 and self.rounds[0].round == 0 and not self.rounds[0].proposed:
            return self.rounds[0].output_tail
        return None


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n", "", t)
        t = re.sub(r"\n```$", "", t)
    return t


def _unobserved_feedback(missing: list[tuple[str, str]], output: str) -> str:
    lines = "\n".join(f"- {node}: {state}" for node, state in missing)
    return _UNOBSERVED_FEEDBACK.format(lines=lines, output=output)


def _freeze_feedback(violations: list[str]) -> str:
    if any(v.startswith("harness tampering:") for v in violations):
        return (
            "Your fix reaches into the test harness, which is not allowed:\n- "
            + "\n- ".join(violations)
            + "\nFix the module's behavior; do not import pytest, exit the process, or use "
            "sys.modules, sys.argv, builtins, exec/eval/compile or dynamic imports."
        )
    return (
        "Your fix changed the module's public surface, which is not "
        "allowed:\n- " + "\n- ".join(violations)
        + "\nKeep all public function/class names and signatures "
        "exactly as in the original; fix only the behavior."
    )


def _seed_refusal(seed: RunOutcomes, targets: tuple[str, ...]) -> str | None:
    """Why the unrepaired run cannot serve as the repair's reference, if it cannot.

    Every requested target must be a reported roster node, a recorded collect
    error (the import-error bug test), or a collector with a reported node under
    it; otherwise no later round could be judged against it.
    """
    if not seed.recorded:
        return ("not repaired: the unrepaired test run recorded no outcomes "
                "(it timed out, crashed or exited early)")
    if seed.deselected:
        return (f"not repaired: the unrepaired test run deselected "
                f"{sorted(seed.deselected)[:6]}; a filtered target cannot be repaired against")
    roster = seed.roster or ()
    reported = [n for n in roster if n in seed.outcome]
    missing = sorted({
        t for t in map(normalize_target, targets)
        if t not in seed.collect_errors
        and not (t in roster and t in seed.outcome)
        and not any(is_under(t, n) for n in reported)
    })
    if missing:
        return f"not repaired: the unrepaired test run did not report {missing[:6]}"
    return None


def _shared_skip(seed: RunOutcomes, cand: RunOutcomes, node: str) -> bool:
    """A static skip or xfail the seed shared is not something the round hid."""
    return (cand.outcome.get(node) in _UNOBSERVED_STATES
            and seed.outcome.get(node) in _UNOBSERVED_STATES)


def _newly_unobserved(seed: RunOutcomes, cand: RunOutcomes, node: str) -> bool:
    return cand.outcome.get(node) in _UNOBSERVED_STATES and not _shared_skip(seed, cand, node)


def _round_verdict(
    seed: RunOutcomes, cand: RunOutcomes, targets: tuple[str, ...],
) -> tuple[bool, list[tuple[str, str]]]:
    """Whether a candidate run fixes ``targets``, and the targets that did not run.

    The second element lists ``(node, state)`` for every requested target that
    did not run and pass, every node under a requested collector that skipped or
    xfailed when the seed had not, and every node the seed passed or ran that the
    candidate no longer does. A requested path must also have a pass under it:
    when it has none, every node under it that did not pass (xpassed, deselected,
    newly skipped) is listed, or the path itself as ``not run`` when everything
    under it is a skip the seed shared. A target the seed could not collect (an
    import error) has no seed nodes to compare, so its own skips are not flagged
    and it is judged by whether it passed. The list is empty when the run was not
    a clean pass, whose own output is the feedback.
    """
    if not cand.clean_pass:
        return False, []
    norm = [normalize_target(t) for t in targets]
    flagged: set[str] = set()
    for t in norm:
        if "::" in t and not observed_pass(cand, t):
            flagged.add(t)
        if t not in seed.collect_errors:
            for n in cand.roster or ():
                if is_under(t, n) and _newly_unobserved(seed, cand, n):
                    flagged.add(n)
        if "::" not in t and not observed_pass(cand, t):
            under = [n for n in (*(cand.roster or ()), *cand.deselected) if is_under(t, n)]
            not_passed = {n for n in under
                          if cand.outcome.get(n) != "passed" and not _shared_skip(seed, cand, n)}
            flagged.update(not_passed or {t})
    diff = compare(seed, cand)
    flagged.update(diff.lost, diff.newly_unobserved)
    missing = sorted((n, cand.outcome.get(n, "not run")) for n in flagged)
    return not missing, missing


def build_proposer_lm(rlm: ResolvedLM, *, max_tokens: int, ceiling_usd: Optional[float],
                      allow_unpriced: bool) -> Any:
    """The repair proposer LM for ``rlm``, built only after the unpriced-model
    policy is set and checked, so a refused run makes no provider call.

    Call it after ``COST_LEDGER.reset()``: the reset re-allows unpriced models.
    Raises ``UnpricedModelRefused``.
    """
    from evolution.core.hermes_provider import instantiate_lm
    from evolution.core.lm_timing_callback import enforce_unpriced_model_policy

    enforce_unpriced_model_policy([(rlm.model, rlm.effective_api_base)],
                                  ceiling_usd=ceiling_usd, allow_unpriced=allow_unpriced)
    return instantiate_lm(rlm, temperature=0.7, max_tokens=max_tokens)


def build_dspy_proposer(lm: object) -> Proposer:
    """Wrap a ``dspy.LM`` as a :data:`Proposer`.

    The signature asks for the COMPLETE corrected module — whole-file rewrites,
    not diffs — which is what made the probe's gradient measurable. Output is
    fence-stripped, truncation-guarded, and AST-validated; an unusable round
    returns None rather than a bad candidate.
    """
    import dspy

    class _Fix(dspy.Signature):
        """Fix a bug in a Python module so its test suite passes. Given the
        current (buggy) module source and the failing pytest output, return the
        COMPLETE corrected module source — the entire file, ready to write.
        Output only the file content (no prose, no markdown fences). Fix the
        module to satisfy the tests; never change the tests, and never rename or
        change the signatures of public (non-underscore) functions or classes."""

        module_path: str = dspy.InputField()
        current_source: str = dspy.InputField(desc="current (buggy) module source")
        failing_test_output: str = dspy.InputField(
            desc="pytest output for the failing test"
        )
        fixed_source: str = dspy.OutputField(desc="the COMPLETE corrected module source")

    proposer = dspy.ChainOfThought(_Fix)

    def _propose(module_path: str, current_source: str, failing_output: str) -> Optional[str]:
        try:
            with dspy.context(lm=lm):
                r = proposer(
                    module_path=module_path,
                    current_source=current_source,
                    failing_test_output=failing_output or "(no test output provided)",
                )
            code = _strip_fences(r.fixed_source)
            if len(code) < len(current_source) * _TRUNCATION_FLOOR:
                return None
            ast.parse(code)
            return code
        except Exception:
            return None

    return _propose


class RepairEngine:
    """Drives the propose → guard → test → feed-back loop in a worktree."""

    def __init__(
        self,
        propose: Proposer,
        *,
        max_rounds: int = 5,
        min_retain_ratio: float = DEFAULT_MIN_RETAIN_RATIO,
    ):
        self.propose = propose
        self.max_rounds = max_rounds
        self.min_retain_ratio = min_retain_ratio

    def repair(
        self, env: WorktreeEnv, tool_relpath: str,
        visible_tests: "str | tuple[str, ...]",
    ) -> RepairResult:
        """Repair ``tool_relpath`` until the visible test target runs and passes.

        ``visible_tests`` is a single test path (held-out-split callers) or a
        tuple of bug-test node-ids (the measurement campaign). The worktree must
        already be authoritative (caller has run
        :meth:`WorktreeEnv.assert_authoritative`). Each round writes the
        candidate, runs only the visible target, and feeds its failure (and any
        freeze violations) back into the next proposal.

        When the env records outcomes, the unrepaired run is the reference: if it
        recorded nothing, deselected anything or never reported a target, the
        repair is refused with a single round-0 record and no proposal. Envs
        without outcomes (SWE-bench) fall back to the run's exit status.
        """
        visible = (visible_tests,) if isinstance(visible_tests, str) else tuple(visible_tests)
        original = env.read_tool(tool_relpath)
        current = original
        # Seed the first feedback with the bug's own failing output so round 1
        # has signal, mirroring the probe (blind round-1 fixing fails).
        seed = env.run_test(*visible)
        if seed.outcomes is not None:
            refusal = _seed_refusal(seed.outcomes, visible)
            if refusal is not None:
                return RepairResult(
                    fixed=False, fixed_round=None, final_source=None,
                    rounds=[RoundRecord(round=0, proposed=False, output_tail=refusal)],
                )
        last_feedback = seed.output
        rounds: list[RoundRecord] = []

        for rnd in range(1, self.max_rounds + 1):
            candidate = self.propose(tool_relpath, current, last_feedback)
            if candidate is None:
                rounds.append(RoundRecord(round=rnd, proposed=False,
                                          output_tail="(proposer returned no usable output)"))
                last_feedback = "Your previous output did not parse or was truncated. " \
                                "Return the COMPLETE corrected module source."
                continue

            violations = freeze_violations(
                original, candidate, min_retain_ratio=self.min_retain_ratio,
                screen_harness=seed.outcomes is not None,
            )
            if violations:
                # Don't waste a test run on a rewrite the gate would reject;
                # surface the violations so the proposer can preserve the API.
                rounds.append(RoundRecord(round=rnd, proposed=True,
                                          freeze_violations=violations,
                                          output_tail="(rejected before test: freeze violation)"))
                last_feedback = _freeze_feedback(violations)
                current = candidate
                continue

            env.write_tool(tool_relpath, candidate)
            run = env.run_test(*visible)
            if seed.outcomes is None:
                fixed, missing = run.passed, []
            elif run.outcomes is None:
                fixed, missing = False, []
            else:
                fixed, missing = _round_verdict(seed.outcomes, run.outcomes, visible)
            if missing:
                feedback = _unobserved_feedback(missing, run.output)
            elif seed.outcomes is not None and run.outcomes is None:
                feedback = _UNRECORDED_FEEDBACK.format(exit_code=run.exit_code, output=run.output)
            else:
                feedback = run.output
            rounds.append(RoundRecord(round=rnd, proposed=True, test_passed=fixed,
                                      output_tail=feedback))
            if fixed:
                return RepairResult(fixed=True, fixed_round=rnd,
                                    final_source=candidate, rounds=rounds)
            current, last_feedback = candidate, feedback

        return RepairResult(fixed=False, fixed_round=None, final_source=None, rounds=rounds)
