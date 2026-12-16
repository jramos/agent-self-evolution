"""Artifact-agnostic quality-gate helpers extracted from ``evolve_skill``.

These helpers — preset table, proposer-mode resolution, and gate-decision
persistence — were never skill-specific. Hosting them in ``evolution.core``
lets the upcoming tool description pipeline reuse the deploy-gate scaffolding
without depending on the skill pipeline.
"""

import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, Optional

from rich.console import Console

from evolution.core.constraints import ConstraintResult
from evolution.core.holdout_eval import HoldoutArm, HoldoutIncomplete
from evolution.core.lm_integrity import validate_integrity_block, validate_judge_scores_block
from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    CostCeilingExceeded,
    uncaptured_cost_note,
)
from evolution.core.stats import at_least
from evolution.skills.budget_aware_proposer import ProposerMode

logger = logging.getLogger(__name__)

_console = Console()

_BENCHMARK_OUTPUT_TAIL_BYTES = 4096


def write_artifact(path: Path, text: str) -> str:
    """Write ``text`` to ``path`` as utf-8 and return the sha256 of the bytes written.

    Bytes are written as-is, with no newline translation, so ``sha256sum``
    of the file equals the returned hash on every platform.
    """
    data = text.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


# CL-primary deploy-gate formula constants. Mirrors the synthetic
# growth_quality_gate's free-threshold-then-slope shape (constraints.py
# _check_growth_with_quality_gate) but adapted to integer CL task gains.
#
# free_threshold matches EvolutionConfig.growth_free_threshold so both
# gates agree on the "free growth" boundary. slope=1.0 means "one extra
# task required per +100% growth above the free threshold."
CL_PRIMARY_GROWTH_FREE_THRESHOLD = 0.20
CL_PRIMARY_GROWTH_SLOPE = 1.0
CL_PRIMARY_SYNTH_TOLERANCE = 0.05


def synthetic_within_tolerance(
    baseline_mean: float,
    evolved_mean: float,
    tolerance: float = CL_PRIMARY_SYNTH_TOLERANCE,
) -> bool:
    """Whether the synthetic judge mean fell by no more than ``tolerance``,
    under the score-tie policy of ``evolution.core.stats``."""
    return at_least(evolved_mean - baseline_mean, -tolerance)


def _cl_required_gain(
    growth_pct: float, *, noise_floor_passes: Fraction | float = 0.0
) -> int:
    """Minimum CL pass-count gain to deploy, in tasks.

    The growth term scales with description growth so a +1 task win can't deploy
    +400% wallpaper. The noise term (opt-in, from a ``<suite>.noise.json`` A/A
    floor) requires the gain to STRICTLY EXCEED the expected spurious flip count
    (``sum(per_task_flip)``) — ``floor(noise_floor_passes) + 1`` is the smallest
    integer greater than the floor. ``noise_floor_passes=0`` (the default) makes
    the noise term ``1``, leaving the formula byte-identical to the legacy gate.
    """
    growth_required = math.ceil(
        max(0.0, CL_PRIMARY_GROWTH_SLOPE * (growth_pct - CL_PRIMARY_GROWTH_FREE_THRESHOLD))
    )
    noise_required = math.floor(noise_floor_passes) + 1
    return max(1, growth_required, noise_required)


# The per-task pass rate that maximizes cl_null_false_pass, and the rate above
# which a CL-primary verdict warns that the rule is a weak filter at this size.
CL_NULL_WORST_CASE_P = 0.5
CL_NULL_FALSE_PASS_WARN_RATE = 0.10


def cl_null_false_pass(
    n_tasks: int, required_gain: int, p: float = CL_NULL_WORST_CASE_P
) -> float:
    """Chance the reps=1 pass-count rule passes a candidate no better than baseline.

    Each of ``n_tasks`` gate tasks is one independent baseline draw and one
    evolved draw with the same per-task pass rate ``p``, so a task is a win with
    probability ``p(1-p)``, a loss with the same probability, and a tie
    otherwise. The result is the exact trinomial tail P(wins - losses >=
    ``required_gain``); ``p = 0.5`` maximizes it.
    """
    if n_tasks < 1:
        raise ValueError(f"n_tasks must be >= 1 (got {n_tasks})")
    if required_gain < 1:
        raise ValueError(f"required_gain must be >= 1 (got {required_gain})")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1] (got {p})")
    n, g = n_tasks, required_gain
    q = p * (1 - p)
    return sum(
        math.comb(n, wins) * math.comb(n - wins, losses)
        * q ** (wins + losses) * (1 - 2 * q) ** (n - wins - losses)
        for wins in range(n + 1)
        for losses in range(n - wins + 1)
        if wins - losses >= g
    )


def _check_cl_primary_gate(
    *,
    baseline_cl_passes: int,
    evolved_cl_passes: int,
    baseline_synth_mean: float,
    evolved_synth_mean: float,
    growth_pct: float,
    synth_tolerance: float = CL_PRIMARY_SYNTH_TOLERANCE,
    noise_floor_passes: Fraction | float = 0.0,
) -> ConstraintResult:
    """Deploy-gate decision rule used when the saturation pre-flight
    classifies the run as ``weak_signal`` (synthetic judge saturated,
    closed-loop signal has a gradient).

    ACCEPT iff (gain >= required_gain) AND (synthetic not catastrophically
    collapsed). ``required_gain`` scales with description growth so a +1 task
    win can't deploy +400% wallpaper, and — when ``noise_floor_passes`` is
    supplied from an A/A floor — must exceed the expected spurious flips so a
    within-noise pass-count gain can't deploy.

    Parameters are scalars (not SaturationReport) so this helper is
    independent of the preflight subsystem and trivially unit-testable.
    Returns the standard ``ConstraintResult`` so the deploy gate's
    existing aggregation code works without changes.
    """
    cl_gain = evolved_cl_passes - baseline_cl_passes
    required_gain = _cl_required_gain(growth_pct, noise_floor_passes=noise_floor_passes)
    synth_delta = evolved_synth_mean - baseline_synth_mean
    synth_passed = synthetic_within_tolerance(
        baseline_synth_mean, evolved_synth_mean, tolerance=synth_tolerance,
    )

    if cl_gain < required_gain:
        return ConstraintResult(
            passed=False,
            constraint_name="cl_primary_gate",
            message=(
                f"CL gained {cl_gain:+d} tasks but required {required_gain} "
                f"for {growth_pct:+.2%} growth"
            ),
        )
    if not synth_passed:
        return ConstraintResult(
            passed=False,
            constraint_name="cl_primary_gate",
            message=(
                f"CL gained {cl_gain:+d} tasks but synthetic regressed "
                f"{synth_delta:+.3f} > tolerance {synth_tolerance:.3f}"
            ),
        )
    return ConstraintResult(
        passed=True,
        constraint_name="cl_primary_gate",
        message=(
            f"CL gained +{cl_gain} tasks (required {required_gain}); "
            f"synth Δ {synth_delta:+.3f} within ±{synth_tolerance:.3f}"
        ),
    )


FloorFallbackChoice = Literal["evolved", "floor", "reject"]


def text_unchanged(baseline: str, evolved: str) -> bool:
    """Whether a candidate differs from the baseline only by leading or
    trailing whitespace.

    The deployed bytes may still differ — a description or prompt constant
    with a trailing newline is a distinct string — but an edit that touches
    nothing else carries no signal, so such a candidate is never deployed as
    a change.
    """
    return evolved.strip() == baseline.strip()


def print_skipped_output_notices(
    reason: str, *, apply_in_place: bool, emit_patch: bool = False,
    decision: str = "reject",
) -> None:
    """Tell ``--apply`` / ``--patch`` callers on stderr why nothing was written,
    so a script reading the patch from stdout isn't left with silent emptiness.

    ``decision="reject"`` reports a gate reject ("gate rejected"); any other
    decision, such as ``"aborted"``, reports a run that stopped with no gate
    verdict ("no gate verdict").
    """
    label = "gate rejected" if decision == "reject" else "no gate verdict"
    if apply_in_place:
        print(
            f"--apply skipped: {label} (decision: {decision}, reason: {reason})",
            file=sys.stderr,
        )
    if emit_patch:
        print(
            f"--patch skipped: {label} (decision: {decision}, reason: {reason})",
            file=sys.stderr,
        )


def resolve_floor_fallback(
    *,
    evolved_improved: bool,
    floor_clears: bool,
    evolved_deployable: bool,
) -> FloorFallbackChoice:
    """Pick what to deploy: the GEPA candidate, the compiled floor, or nothing.

    Precedence: a strictly-improving evolved candidate always wins; otherwise a
    winning floor is deployed (the "suite states the win" fallback, which fires
    even when GEPA produced a no-op evolved that merely didn't regress);
    otherwise a still-deployable evolved candidate ships; otherwise reject.

    - ``evolved_improved`` — evolved strictly improved over baseline.
    - ``floor_clears`` — the compiled floor cleared the gate vs baseline (False
      when the floor was uncompilable/empty/not requested → degrades to the
      no-floor path).
    - ``evolved_deployable`` — evolved is shippable absent strict improvement
      (e.g. a no-regression pass). On gates where deployability *requires*
      improvement (the skill CL-primary gate) callers pass the same value as
      ``evolved_improved``; on the prompt no-regression gate they differ, so the
      floor preempts a non-improving evolved only where the deploy gate itself
      would have shipped one. Passed explicitly (no default) so the per-gate
      relationship is visible at each call site.
    """
    if evolved_improved:
        return "evolved"
    if floor_clears:
        return "floor"
    if evolved_deployable:
        return "evolved"
    return "reject"


CL_BASELINE_PAIRINGS: tuple[str, ...] = ("gate_paired", "preflight_unpaired")


def append_cl_decision_fields(
    decision_payload: dict,
    *,
    baseline_cl_per_example: list[float],
    evolved_cl_per_example: list[float],
    avg_baseline: float,
    avg_evolved: float,
    growth_pct: float,
    cl_eval_cost_usd: float,
    preflight_holdout_score: Optional[float],
    preflight_cl_score: Optional[float],
    closed_loop_agent_model: str,
    noise_floor_passes: Fraction | float = 0.0,
    evolved_cl_draw_provenance: str = "unknown",
    baseline_cl_pairing: str = "preflight_unpaired",
    preflight_baseline_cl_per_example: Optional[list[float]] = None,
    n_gate_tasks: Optional[int] = None,
    synth_neutralized: bool = False,
) -> None:
    """Append the closed-loop deploy-gate decision fields to ``decision_payload``.

    ``noise_floor_passes`` (default 0.0 → legacy behavior) inflates the required
    gain by the suite's A/A floor when noise-aware gating is on; recorded so the
    decision record shows why the bar moved.

    ``evolved_cl_draw_provenance`` / ``baseline_cl_pairing`` record HOW the two
    arms of the verdict were drawn, so the archive is self-disclosing about a
    known bias: an evolved arm that is ``cache_hit_of_search_draw`` is the draw
    that *selected* the winner (winner's curse), and a baseline arm that is
    ``preflight_unpaired`` is a separate draw, not paired with the evolved one.
    A ``gate_paired`` baseline comes from the same validation report as the
    evolved arm.

    ``preflight_baseline_cl_per_example``, when given, records the pre-flight's
    baseline vector beside a paired one, for contrast only.

    ``n_gate_tasks``, when given, records ``cl_gate_null_false_pass``: the
    worst-case chance (``cl_null_false_pass``) that the required gain passes a
    candidate no better than baseline on that many single-rep gate tasks.

    ``synth_neutralized`` records that the gate compared the baseline mean with
    itself (``--closed-loop-gate-primary``), so the sanity check's ``passed``
    matches the gate while ``evolved_mean`` keeps the measured value.
    """
    if baseline_cl_pairing not in CL_BASELINE_PAIRINGS:
        raise ValueError(
            f"baseline_cl_pairing must be one of {CL_BASELINE_PAIRINGS} "
            f"(got {baseline_cl_pairing!r})"
        )
    if n_gate_tasks is not None and not (
        n_gate_tasks == len(baseline_cl_per_example) == len(evolved_cl_per_example)
    ):
        raise ValueError(
            f"n_gate_tasks ({n_gate_tasks}) must match the baseline "
            f"({len(baseline_cl_per_example)}) and evolved "
            f"({len(evolved_cl_per_example)}) closed-loop vectors"
        )
    decision_payload["baseline_closed_loop_per_example"] = baseline_cl_per_example
    decision_payload["evolved_closed_loop_per_example"] = evolved_cl_per_example
    decision_payload["evolved_closed_loop_errored_tasks"] = []
    decision_payload["cl_tasks_gained"] = (
        int(sum(evolved_cl_per_example)) - int(sum(baseline_cl_per_example))
    )
    decision_payload["cl_required_gain"] = _cl_required_gain(
        growth_pct, noise_floor_passes=noise_floor_passes
    )
    decision_payload["cl_noise_floor_passes"] = float(noise_floor_passes)
    decision_payload["noise_aware_gate"] = noise_floor_passes > 0
    decision_payload["synthetic_sanity_check"] = {
        "tolerance": CL_PRIMARY_SYNTH_TOLERANCE,
        "baseline_mean": avg_baseline,
        "evolved_mean": avg_evolved,
        "neutralized": synth_neutralized,
        "passed": synthetic_within_tolerance(
            avg_baseline, avg_baseline if synth_neutralized else avg_evolved,
        ),
    }
    decision_payload["evolved_cl_eval_cost_usd"] = cl_eval_cost_usd
    decision_payload["band_trigger_score"] = {
        "holdout": preflight_holdout_score,
        "closed_loop": preflight_cl_score,
    }
    decision_payload["validator_agent_model"] = closed_loop_agent_model
    decision_payload["evolved_cl_draw_provenance"] = evolved_cl_draw_provenance
    decision_payload["baseline_cl_pairing"] = baseline_cl_pairing
    if preflight_baseline_cl_per_example is not None:
        decision_payload["preflight_baseline_closed_loop_per_example"] = (
            preflight_baseline_cl_per_example
        )
    if n_gate_tasks is not None:
        required_gain = decision_payload["cl_required_gain"]
        decision_payload["cl_gate_null_false_pass"] = {
            "n_gate_tasks": n_gate_tasks,
            "reps": 1,
            "required_gain": required_gain,
            "worst_case_p": CL_NULL_WORST_CASE_P,
            "rate": cl_null_false_pass(n_gate_tasks, required_gain),
        }


# `default` is calibrated against the obsidian deploy (+24.2% growth,
# ~+0.07 expected improvement). `off` disables the slope/ceiling checks
# but still enforces bootstrap.mean ≥ 0 — see deprecation warning when
# users select it. `non-inferiority` is the recommended preset for
# compression-focused runs: it ships variants statistically not-worse-
# than-baseline by more than ``inferiority_tolerance``.
#
# Type widens to ``Any`` because ``gate_mode`` is a string and
# ``inferiority_tolerance`` is a float — no longer a uniform float dict.
QUALITY_GATE_PRESETS: dict[str, dict[str, Any]] = {
    "strict": {
        "growth_free_threshold": 0.10,
        "growth_quality_slope": 0.50,
        "max_absolute_chars": 3000,
    },
    "default": {
        "growth_free_threshold": 0.20,
        "growth_quality_slope": 0.30,
        "max_absolute_chars": 5000,
    },
    "lenient": {
        "growth_free_threshold": 0.30,
        "growth_quality_slope": 0.20,
        "max_absolute_chars": 8000,
    },
    "off": {
        "growth_free_threshold": 100.0,
        "growth_quality_slope": 0.0,
        "max_absolute_chars": 100_000,
    },
    "non-inferiority": {
        "growth_free_threshold": 100.0,
        "growth_quality_slope": 0.0,
        "max_absolute_chars": 100_000,
        "gate_mode": "non_inferiority",
        # See reports/calibration_findings.md for the tolerance sweep.
        "inferiority_tolerance": 0.05,
    },
}


def write_gate_decision(output_dir: Path, decision: dict[str, Any]) -> Path:
    """Persist the deploy-gate's structured decision for future calibration.

    Each run writes one of these regardless of outcome (deploy or reject).
    Recalibrating the curve is then `jq -s '...' output/*/*/gate_decision.json`
    rather than parsing free-form failure notes.

    A supplied ``judge_scores`` or ``lm_integrity`` block is validated, else
    built from the cost ledger; either way the two blocks are written last,
    ``judge_scores`` then ``lm_integrity``. ``decision`` is not modified.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "gate_decision.json"
    payload = dict(decision)
    if "judge_scores" in payload:
        judge_scores = payload.pop("judge_scores")
        validate_judge_scores_block(judge_scores)
    else:
        judge_scores = COST_LEDGER.judge_score_summary()
    if "lm_integrity" in payload:
        integrity = payload.pop("lm_integrity")
        validate_integrity_block(integrity)
    else:
        integrity = COST_LEDGER.integrity_summary()
    payload["judge_scores"] = judge_scores
    payload["lm_integrity"] = integrity
    path.write_text(json.dumps(payload, indent=2))
    return path


def write_cost_ceiling_abort(
    exc: CostCeilingExceeded,
    *,
    output_dir: Path,
    run_inputs: dict[str, Any],
    extra_fields: dict[str, Any] | None = None,
    schema_version: str = "4",
) -> Path:
    """Write a ``decision="aborted"`` gate_decision for a cost-ceiling trip.

    ``extra_fields`` lets callers add path-specific keys (e.g.,
    ``artifact_type``, ``target_tool``). ``schema_version`` defaults to
    ``"4"`` so skill-side callers (which haven't bumped past v4 yet) keep
    working unchanged; tool-side callers pass ``"5"`` to stay consistent
    with the rest of the gate_decision write sites in that ``output_dir``.
    """
    cost_summary = COST_LEDGER.summary()
    unpriced = exc.reason == "unpriced_model"
    if unpriced:
        _console.print(
            f"\n[bold red]✗ Aborting: model '{exc.model}' has no litellm price and "
            f"the ${exc.ceiling_usd:.4f} cost ceiling cannot meter it[/bold red]"
        )
    else:
        _console.print(
            f"\n[bold red]✗ Aborting: cost ${exc.total_usd:.4f} exceeded "
            f"ceiling ${exc.ceiling_usd:.4f}[/bold red]"
        )
    note = uncaptured_cost_note(cost_summary)
    if note is not None:
        _console.print(f"[yellow]{note}[/yellow]")
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "decision": "aborted",
        "reason": exc.reason,
        "cost_ceiling_usd": exc.ceiling_usd,
        "cost_at_abort_usd": exc.total_usd,
    }
    if unpriced:
        payload["unpriced_model"] = exc.model
    payload["cost_summary"] = cost_summary
    payload["run_inputs"] = run_inputs
    if extra_fields:
        payload.update(extra_fields)
    return write_gate_decision(output_dir, payload)


def write_provider_abort(
    exc: BaseException,
    *,
    stage: str,
    output_dir: Path,
    run_inputs: dict[str, Any] | None,
    extra_fields: dict[str, Any] | None = None,
    schema_version: str = "5",
    cost_key: str = "cost_summary",
) -> Path:
    """Write a ``decision="aborted"`` gate_decision for a provider or Hermes home error.

    The record and this writer's own console line carry the exception class
    name only: provider error bodies can echo key fragments.
    """
    error_type = type(exc).__name__
    _console.print(
        f"\n[bold red]✗ Aborting: provider error ({error_type})[/bold red]"
    )
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "decision": "aborted",
        "reason": "provider_abort",
        "error_type": error_type,
        "stage": stage,
        cost_key: COST_LEDGER.summary(),
        "run_inputs": run_inputs,
    }
    if extra_fields:
        payload.update(extra_fields)
    return write_gate_decision(output_dir, payload)


def try_write_provider_abort(
    exc: BaseException,
    *,
    stage: str,
    output_dir: Path,
    run_inputs: dict[str, Any] | None,
    extra_fields: dict[str, Any] | None = None,
    schema_version: str = "5",
    cost_key: str = "cost_summary",
) -> Path | None:
    """``write_provider_abort`` that logs and returns None when the write fails."""
    try:
        return write_provider_abort(
            exc,
            stage=stage,
            output_dir=output_dir,
            run_inputs=run_inputs,
            extra_fields=extra_fields,
            schema_version=schema_version,
            cost_key=cost_key,
        )
    except Exception as err:
        logger.warning(
            "Could not write gate_decision.json: %s: %s", type(err).__name__, err
        )
        return None


def write_holdout_incomplete_abort(
    exc: HoldoutIncomplete,
    *,
    arm: HoldoutArm,
    output_dir: Path,
    run_inputs: dict[str, Any],
    extra_fields: dict[str, Any] | None = None,
) -> Path:
    """Write a ``decision="aborted"`` gate_decision for a holdout arm with unscored rows.

    A mean over a partly-scored arm is not comparable to the other arm, so
    the run stops without a verdict. ``holdout_failure`` records exception
    type names only, never messages.
    """
    logger.error("Run aborted: holdout_incomplete (%s arm): %s", arm, exc)
    _console.print(f"\n[bold red]✗ Aborting without a verdict ({arm} arm): {exc}[/bold red]")
    _console.print("[dim]  Per-row errors are in run.log; fix the cause and re-run.[/dim]")
    record = {k: v for k, v in exc.as_record().items() if k != "arm"}
    return write_gate_decision(output_dir, {
        "schema_version": "5",
        "decision": "aborted",
        "reason": "holdout_incomplete",
        "decision_signal": "synthetic",
        "holdout_failure": {"arm": arm, **record},
        "run_inputs": run_inputs,
        "cost_summary": COST_LEDGER.summary(),
        **(extra_fields or {}),
    })


def write_cl_baseline_incomplete_abort(
    sat_report: Any,
    *,
    output_dir: Path,
    run_inputs: dict[str, Any],
    extra_fields: dict[str, Any] | None = None,
) -> Path:
    """Write a ``decision="aborted"`` gate_decision when baseline closed-loop tasks abstained.

    The pre-flight band is computed without the abstained reps' verdicts (a
    fully abstained task counts as a failure, a partly abstained one is scored
    on its remaining reps), so it cannot be trusted and the run stops before
    spending any search budget.
    """
    ids = list(sat_report.closed_loop_abstained)
    logger.error(
        "Run aborted: cl_eval_incomplete (preflight): %d baseline closed-loop task(s) abstained: %s",
        len(ids), ", ".join(ids),
    )
    _console.print(
        f"\n[bold red]✗ Aborting without a verdict: {len(ids)} baseline closed-loop "
        f"task(s) abstained in the pre-flight ({', '.join(ids)})[/bold red]"
    )
    return write_gate_decision(output_dir, {
        "schema_version": "5",
        "decision": "aborted",
        "reason": "cl_eval_incomplete",
        "decision_signal": "closed_loop",
        "stage": "preflight",
        "baseline_closed_loop_errored_tasks": ids,
        "saturation_band": sat_report.band,
        "band_trigger_score": {
            "holdout": sat_report.holdout_score,
            "closed_loop": sat_report.closed_loop_score,
        },
        "run_inputs": run_inputs,
        "cost_summary": COST_LEDGER.summary(),
        **(extra_fields or {}),
    })


def run_benchmark_hook(
    cmd: str,
    *,
    timeout_seconds: int,
    evolved_path: Path,
    baseline_path: Path,
    output_dir: Path,
    target_name: str,
    artifact_type: str,
) -> dict[str, Any]:
    """Run the user's ``--benchmark-cmd`` and report the outcome.

    The command is a shell string the user wrote and runs on their own
    machine, so it is not split. It runs under ``bash -o pipefail`` when bash
    is available so a pipeline fails when any stage fails; without bash it
    runs under ``/bin/sh``, where a pipeline returns only its last stage's
    status. The shell used is recorded in the returned block.
    """
    env = {
        **os.environ,
        "EVOLVED_PATH": str(evolved_path),
        "BASELINE_PATH": str(baseline_path),
        "RUN_DIR": str(output_dir),
        "TARGET_NAME": target_name,
        "ARTIFACT_TYPE": artifact_type,
    }

    _console.print(f"\n[bold]Running benchmark hook[/bold] (timeout {timeout_seconds}s)")
    _console.print(f"  [dim]$ {cmd}[/dim]")

    bash = shutil.which("bash")
    if bash:
        argv: str | list[str] = [bash, "-o", "pipefail", "-c", cmd]
        shell_name = "bash -o pipefail"
    else:
        argv = cmd
        shell_name = "/bin/sh"
        _console.print(
            "[yellow]bash not found; the benchmark hook runs under /bin/sh, "
            "where a pipeline returns only its last stage's status[/yellow]"
        )

    start = time.time()
    try:
        result = subprocess.run(
            argv,
            shell=not bash,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=str(Path.cwd()),
            env=env,
        )
        duration = time.time() - start
        passed = result.returncode == 0
        block = {
            "command": cmd,
            "exit_code": result.returncode,
            "duration_seconds": round(duration, 3),
            "stdout_tail": (result.stdout or "")[-_BENCHMARK_OUTPUT_TAIL_BYTES:],
            "stderr_tail": (result.stderr or "")[-_BENCHMARK_OUTPUT_TAIL_BYTES:],
            "passed": passed,
            "reason": "ok" if passed else "exit_nonzero",
            "shell": shell_name,
        }
    except subprocess.TimeoutExpired as exc:
        duration = time.time() - start
        block = {
            "command": cmd,
            "exit_code": None,
            "duration_seconds": round(duration, 3),
            "stdout_tail": (exc.stdout or "")[-_BENCHMARK_OUTPUT_TAIL_BYTES:] if exc.stdout else "",
            "stderr_tail": (exc.stderr or "")[-_BENCHMARK_OUTPUT_TAIL_BYTES:] if exc.stderr else "",
            "passed": False,
            "reason": "timeout",
            "shell": shell_name,
        }
    except OSError as exc:
        # A missing command is the shell's exit 127, but the shell itself can fail
        # to start (bash gone or not executable, permission denied). Treat any
        # spawn-side failure as a benchmark fail.
        duration = time.time() - start
        block = {
            "command": cmd,
            "exit_code": None,
            "duration_seconds": round(duration, 3),
            "stdout_tail": "",
            "stderr_tail": str(exc),
            "passed": False,
            "reason": "command_error",
            "shell": shell_name,
        }

    if block["passed"]:
        _console.print(
            f"  [green]✓ benchmark passed[/green] "
            f"(exit 0, {block['duration_seconds']:.1f}s)"
        )
    else:
        _console.print(
            f"  [red]✗ benchmark failed: {block['reason']}[/red] "
            f"(exit_code={block['exit_code']}, duration={block['duration_seconds']:.1f}s)"
        )
    return block


def resolve_proposer_mode(fitness_profile: str) -> ProposerMode:
    """Map the user's fitness profile to a proposer mode.

    Each profile selects its own template: `growth` swings the proposer toward
    additions, `compression` toward cuts, and `balanced` toward direction-agnostic
    revisions. Unknown values fall back to compression-mode defensively.
    """
    if fitness_profile == "growth":
        return "growth"
    if fitness_profile == "balanced":
        return "balanced"
    return "compression"  # compression profile, plus defensive fallback for unknown
