"""A/A noise-floor probe for the closed-loop deploy gate.

The deploy gate (``compute_win_loss`` + ``decide``) scores *any* upward
per-task pass_rate movement as a strict win, without a tolerance unless this
probe's sidecar is applied. On a tiny suite at a few reps, agent stochasticity
alone can therefore manufacture "wins" and "regressions" between two runs of
the *same* artifact.
This probe measures that floor: it runs the suite with baseline and evolved
pointed at one identical artifact (a no-op splice), ``runs`` times, and reports

  - ``spurious_strict_win_rate``  — fraction of A/A runs that recorded ≥1 win,
  - ``spurious_regression_rate``  — fraction the gate would have called a regression,
  - ``mean_per_task_flip``        — mean over tasks of the minority-verdict
                                    fraction (0 = perfectly stable, 0.5 = a coin
                                    flip), pooled over runs and both A/A phases.

These are the calibration constants every downstream deploy threshold silently
assumes. Pass-rate "false-positive rate" is meaningless here (ties pass by
design), so we measure strict-wins / regressions / flips, not pass-rate FP.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol

from evolution.core.strict_json import DuplicateKeyError, loads_unique
from evolution.validation.hermes_runner import _strip_litellm_provider_prefix
from evolution.validation.report import ValidationReport
from evolution.validation.task import TaskSuite
from evolution.validation.validator import ValidationInputs

NOISE_SIDECAR_SUFFIX = ".noise.json"


@dataclass(frozen=True)
class NoiseReport:
    spurious_strict_win_rate: float
    spurious_regression_rate: float
    mean_per_task_flip: float
    per_task_flip: dict[str, float]
    runs: int
    reps: int
    suite_sha256: str
    agent_model: Optional[str] = None
    aborted: bool = False
    # Verdict accounting so a degenerate probe (agents erroring → abstaining)
    # is visible rather than reading as a clean 0% floor: an all-abstain run
    # produces 0 wins / 0 regressions / empty flips, identical to a perfectly
    # stable suite. scored_fraction near 0 means the probe measured nothing.
    n_scored: int = 0
    n_abstained: int = 0

    @property
    def scored_fraction(self) -> float:
        total = self.n_scored + self.n_abstained
        return (self.n_scored / total) if total else 0.0

    @property
    def is_degenerate(self) -> bool:
        """True when too few verdicts scored to trust the floor."""
        return self.scored_fraction < 0.5

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["scored_fraction"] = self.scored_fraction
        d["is_degenerate"] = self.is_degenerate
        return d


class _SupportsValidate(Protocol):
    reps: int

    def validate(self, inputs: ValidationInputs) -> ValidationReport: ...


def aggregate_noise(
    reports: list[ValidationReport],
    *,
    reps: int,
    suite_sha256: str,
    agent_model: Optional[str] = None,
    aborted: bool = False,
) -> NoiseReport:
    """Reduce a list of A/A ValidationReports to a NoiseReport.

    Pure — no agent or I/O. ``mean_per_task_flip`` pools each task's per-phase
    ``passed`` verdicts across every run and both phases (baseline and evolved
    are independent A/A samples of the same artifact); abstentions are excluded.
    """
    runs = len(reports)
    n_strict_win = sum(1 for r in reports if r.delta.n_wins > 0)
    n_regression = sum(1 for r in reports if r.decision == "regression")

    verdicts: dict[str, list[bool]] = {}
    n_scored = n_abstained = 0
    for r in reports:
        for t in list(r.baseline.tasks) + list(r.evolved.tasks):
            if t.abstained:
                n_abstained += 1
                continue
            n_scored += 1
            verdicts.setdefault(t.task_id, []).append(bool(t.passed))

    per_task_flip: dict[str, float] = {}
    for tid, vs in verdicts.items():
        p = sum(vs) / len(vs)
        per_task_flip[tid] = min(p, 1.0 - p)
    mean_flip = statistics.mean(per_task_flip.values()) if per_task_flip else 0.0

    return NoiseReport(
        spurious_strict_win_rate=(n_strict_win / runs) if runs else 0.0,
        spurious_regression_rate=(n_regression / runs) if runs else 0.0,
        mean_per_task_flip=mean_flip,
        per_task_flip=per_task_flip,
        runs=runs,
        reps=reps,
        suite_sha256=suite_sha256,
        agent_model=agent_model,
        aborted=aborted,
        n_scored=n_scored,
        n_abstained=n_abstained,
    )


def calibrate_noise(
    validator: _SupportsValidate,
    suite: TaskSuite,
    artifact: Path,
    *,
    runs: int,
    agent_model: Optional[str] = None,
    tool_name: str = "noise_calibration",
) -> NoiseReport:
    """Run the A/A probe ``runs`` times and aggregate.

    ``artifact`` is installed into BOTH the baseline and evolved slots — a legal
    no-op splice, so any win/loss/flip the gate records is pure noise.
    """
    if runs < 1:
        raise ValueError("runs must be >= 1")
    reports: list[ValidationReport] = []
    for _ in range(runs):
        reports.append(
            validator.validate(
                ValidationInputs(
                    tool_name=tool_name,
                    suite=suite,
                    baseline_artifact=artifact,
                    evolved_artifact=artifact,
                )
            )
        )
    return aggregate_noise(
        reports,
        reps=validator.reps,
        suite_sha256=suite.sha256,
        agent_model=agent_model,
    )


def noise_sidecar_path(suite_path: Path) -> Path:
    """``<suite>.noise.json`` next to the suite file."""
    suite_path = Path(suite_path)
    return suite_path.with_name(suite_path.name + NOISE_SIDECAR_SUFFIX)


def write_noise_sidecar(report: NoiseReport, suite_path: Path) -> Path:
    path = noise_sidecar_path(suite_path)
    path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def load_noise_sidecar(suite_path: Path) -> Optional[dict[str, Any]]:
    """Read ``<suite>.noise.json`` if present, else None.

    Raises ``ValueError`` naming the file when a JSON object in it repeats a
    key.
    """
    path = noise_sidecar_path(suite_path)
    if not path.exists():
        return None
    try:
        return loads_unique(path.read_text(encoding="utf-8"))
    except DuplicateKeyError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def noise_sidecar_unusable_reason(
    sidecar: Any,
    *,
    suite_sha256: str,
    reps: int,
    agent_model: Optional[str],
) -> Optional[str]:
    """Why ``sidecar`` cannot serve as the A/A floor for this gate, or None.

    A floor transfers only to the suite bytes, per-task reps and agent model it
    measured; anything else runs the legacy zero-tolerance gate. A model
    difference that is only a LiteLLM provider prefix is the same model. A
    malformed shape, a sidecar with no verdict accounting, or a flip that is
    not a verdict fraction for the recorded ``runs`` makes the whole sidecar
    unusable. Never raises.
    """
    if not isinstance(sidecar, dict):
        return "sidecar is not a JSON object"
    if "per_task_flip" in sidecar and not isinstance(sidecar["per_task_flip"], dict):
        return "per_task_flip is not an object"
    recorded_model = sidecar.get("agent_model")
    if recorded_model is not None and not isinstance(recorded_model, str):
        return "agent_model is not a string"
    is_degenerate = sidecar.get("is_degenerate")
    if not isinstance(is_degenerate, bool):
        return "no verdict accounting recorded (sidecar predates abstention tracking)"
    if is_degenerate:
        return "degenerate: the A/A probe mostly abstained"
    recorded_sha = sidecar.get("suite_sha256")
    if not isinstance(recorded_sha, str) or not recorded_sha:
        return "no suite_sha256 recorded"
    if recorded_sha != suite_sha256:
        return f"measured on suite {recorded_sha[:12]}, gate runs suite {suite_sha256[:12]}"
    recorded_reps = sidecar.get("reps")
    if not _is_int(recorded_reps):
        return "reps is not an integer"
    if recorded_reps != reps:
        return f"measured at reps={recorded_reps}, gate runs reps={reps}"
    recorded_runs = sidecar.get("runs")
    if not _is_int(recorded_runs) or recorded_runs < 1:
        return "runs is not a positive integer"
    if (
        recorded_model
        and agent_model
        and _strip_litellm_provider_prefix(recorded_model)
        != _strip_litellm_provider_prefix(agent_model)
    ):
        return f"measured on agent model {recorded_model!r}, gate runs {agent_model!r}"
    try:
        _exact_flips(sidecar, sidecar.get("per_task_flip") or {})
    except ValueError as exc:
        return str(exc)
    return None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _exact_flips(sidecar: dict[str, Any], task_ids: Iterable[str]) -> dict[str, Fraction]:
    """The sidecar's flips for ``task_ids``, recovered as exact verdict fractions.

    Raises ``ValueError`` for a flip that is not a verdict fraction for the
    sidecar's ``runs``.
    """
    runs = sidecar["runs"]
    wanted = set(task_ids)
    out: dict[str, Fraction] = {}
    for tid, x in (sidecar.get("per_task_flip") or {}).items():
        if tid not in wanted:
            continue
        q = _verdict_fraction(x, runs)
        if q is None:
            raise ValueError(
                f"per_task_flip[{tid!r}]={x!r} is not a verdict fraction for runs={runs}"
            )
        out[tid] = q
    return out


def _verdict_fraction(x: Any, runs: int) -> Optional[Fraction]:
    # A flip is min(k, V-k)/V over V <= 2*runs verdicts; distinct such fractions differ by at
    # least 1/(4*runs**2), so the nearest one with denominator <= 2*runs is the measured value.
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    try:
        q = Fraction(x).limit_denominator(2 * runs)
    except (ValueError, OverflowError):
        return None
    if not (0 <= q <= Fraction(1, 2)) or abs(Fraction(x) - q) > Fraction(1, 2**40):
        return None
    return q


def unmeasured_task_ids(sidecar: dict[str, Any], task_ids: Iterable[str]) -> list[str]:
    """The gated task ids the sidecar has no flip for, sorted."""
    measured = sidecar.get("per_task_flip") or {}
    return sorted(set(task_ids) - set(measured))


def noise_tolerances(
    sidecar: dict[str, Any], *, task_ids: Iterable[str], multiplier: float = 1.0
) -> tuple[dict[str, Fraction], Fraction]:
    """Derive (per_task_tolerance, aggregate_tolerance) for the gated ``task_ids``.

    Per-task tolerances are the measured A/A flip rates of the gated tasks the
    sidecar measured; the aggregate tolerance is their mean over every gated
    task, an unmeasured one counting 0. A sidecar task the gate does not run
    never contributes. Both are exact fractions, scaled by ``multiplier``
    entered as its decimal value. A degenerate sidecar (a probe that mostly
    abstained — see ``NoiseReport.is_degenerate``) measured nothing usable, so
    it yields zero tolerances: a non-floor must never silently soften the
    deploy gate. The sidecar must have passed ``noise_sidecar_unusable_reason``
    (otherwise ``KeyError`` or ``ValueError``).
    """
    gated = list(dict.fromkeys(task_ids))
    if sidecar.get("is_degenerate") or not gated:
        return {}, Fraction(0)
    flips = _exact_flips(sidecar, gated)
    m = Fraction(repr(multiplier))
    per_task = {tid: q * m for tid, q in flips.items()}
    aggregate = sum(flips.values(), Fraction(0)) * m / len(gated)
    return per_task, aggregate


def noise_floor_pass_count(
    sidecar: dict[str, Any], *, task_ids: Iterable[str], multiplier: float = 1.0
) -> Fraction:
    """Expected spurious pass-COUNT gain from the A/A floor = sum of per-task flips.

    For the pass-count CL-primary gate (evolve_tool/evolve_skill): a deploy gain
    smaller than this many tasks is plausibly noise. Only the gated
    ``task_ids`` count. The sum is exact, so an integer floor stays an integer;
    ``multiplier`` enters as its decimal value. Degenerate sidecar → 0. The
    sidecar must have passed ``noise_sidecar_unusable_reason`` (otherwise
    ``KeyError`` or ``ValueError``).
    """
    if sidecar.get("is_degenerate"):
        return Fraction(0)
    flips = _exact_flips(sidecar, task_ids)
    return sum(flips.values(), Fraction(0)) * Fraction(repr(multiplier))


def _summary_text(report: NoiseReport) -> str:
    lines = [
        f"A/A noise floor over {report.runs} run(s), reps={report.reps}"
        + (f", model={report.agent_model}" if report.agent_model else ""),
        f"  spurious strict-win rate: {report.spurious_strict_win_rate:.1%}",
        f"  spurious regression rate: {report.spurious_regression_rate:.1%}",
        f"  mean per-task flip:       {report.mean_per_task_flip:.1%}",
        f"  verdicts scored:          {report.n_scored}/"
        f"{report.n_scored + report.n_abstained} ({report.scored_fraction:.0%})",
    ]
    if report.is_degenerate:
        lines.append(
            "  ⚠ DEGENERATE: most verdicts abstained (agents likely errored) — "
            "the rates above are NOT a meaningful noise floor."
        )
    if report.aborted:
        lines.append("  (ABORTED on cost ceiling — rates are over completed runs only)")
    flips = sorted(report.per_task_flip.items(), key=lambda kv: kv[1], reverse=True)
    if flips:
        lines.append("  per-task flip:")
        for tid, f in flips:
            lines.append(f"    {tid}: {f:.1%}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    from evolution.core.lm_timing_callback import COST_LEDGER, CostCeilingExceeded
    from evolution.prompts.backend import build_backend
    from evolution.validation.validator import ClosedLoopValidator

    parser = argparse.ArgumentParser(
        description="A/A noise-floor probe for the closed-loop deploy gate."
    )
    parser.add_argument("--target", choices=["hermes", "claude"], required=True)
    parser.add_argument("--section", required=True, help="Prompt-section name.")
    parser.add_argument("--tasks", type=Path, required=True, help="Suite JSONL path.")
    parser.add_argument("--hermes-repo", type=Path, default=None)
    parser.add_argument("--claude-md", type=Path, default=None)
    parser.add_argument(
        "--baseline-override-file", type=Path, default=None,
        help="Seed text for the artifact (required for a brand-new CLAUDE.md region).",
    )
    parser.add_argument("--agent-model", default=None)
    parser.add_argument("--reps", type=int, default=1, help="Inner per-task reps.")
    parser.add_argument("--runs", type=int, default=10, help="Outer A/A repetitions (k).")
    parser.add_argument("--task-timeout-seconds", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output") / "noise_calibration",
        help="Scratch dir for the backend workdir + temp artifact.",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    backend = build_backend(
        args.target,
        section_name=args.section,
        hermes_repo=args.hermes_repo,
        claude_md=args.claude_md,
        output_dir=args.output_dir,
        agent_model=args.agent_model,
        task_timeout_seconds=args.task_timeout_seconds,
        baseline_override_file=args.baseline_override_file,
    )

    suite = TaskSuite.from_jsonl(args.tasks)
    artifact = args.output_dir / "aa_artifact.txt"
    artifact.write_text(backend.baseline_text, encoding="utf-8")

    validator = ClosedLoopValidator(backend.installer, backend.runner, reps=args.reps)

    if args.max_cost_usd is not None:
        COST_LEDGER.set_ceiling(args.max_cost_usd)

    # On a cost-ceiling trip mid-probe, report the floor over whatever runs
    # completed rather than discarding the spend — a partial floor is still a
    # signal, and the report records aborted=True so it isn't read as final.
    reports: list[ValidationReport] = []
    aborted = False
    try:
        for _ in range(args.runs):
            reports.append(
                validator.validate(
                    ValidationInputs(
                        tool_name="noise_calibration",
                        suite=suite,
                        baseline_artifact=artifact,
                        evolved_artifact=artifact,
                    )
                )
            )
    except CostCeilingExceeded as exc:
        aborted = True
        print(f"Cost ceiling hit after {len(reports)} run(s): {exc}")

    if not reports:
        print("No runs completed — nothing to report.")
        return 1

    report = aggregate_noise(
        reports,
        reps=args.reps,
        suite_sha256=suite.sha256,
        agent_model=args.agent_model,
        aborted=aborted,
    )
    print(_summary_text(report))
    print(f"Cost: {json.dumps(COST_LEDGER.summary())}")
    if report.is_degenerate:
        # Don't persist a degenerate floor — the pre-flight panel would render
        # it as a clean 0% noise floor. Surface the failure instead.
        print(
            "\nRefusing to write the sidecar: this probe did not measure a "
            "usable floor (see DEGENERATE above)."
        )
        return 2
    sidecar = write_noise_sidecar(report, args.tasks)
    print(f"\nWrote {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
