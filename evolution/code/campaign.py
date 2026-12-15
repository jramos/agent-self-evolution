"""``evolve_code_campaign`` — the code-evolution measurement campaign.

Harvests real historical tool bugs, repairs each in an isolated worktree, and
verifies the repair against the upstream-fix oracle (no held-out split — the
oracle is the ground truth). Runs staged (N=8→20→50) with an organism-level
futility stop, so spend escalates only while the GREEN holds. Reports
cluster-honest organism-level estimands. This validates the loop at scale; the
novel-bug-repair product (held-out split, live feed) is deferred.

Run: ``python -m evolution.code.campaign --repo <hermes> --max-organisms 8``
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.markup import escape

from evolution.code.campaign_report import OrganismResult, build_report, wilson_lower
from evolution.code.gate import GATE_SCHEMA_VERSION, run_code_oracle_gate
from evolution.code.harvest import (
    Candidate,
    establish_organism,
    harvest_candidates,
    stratify,
)
from evolution.code.repair import RepairEngine, build_dspy_proposer
from evolution.core.sandbox import require_sandbox_or_fail, sandbox_available
from evolution.code.worktree import (
    ContainmentError,
    NonAuthoritativeRunError,
    WorktreeEnv,
    WorktreeError,
    prune_orphan_worktrees,
)
from evolution.core.hermes_home import HermesHomeError
from evolution.core.hermes_provider import HermesProviderError, reasoning_safe_lm_kwargs, resolve_default_lm

console = Console()

# The proposer emits the COMPLETE corrected file, so the output budget must hold
# the whole rewrite plus chain-of-thought reasoning. At 8000 a large tool's
# rewrite truncates → unparseable → a false "couldn't repair". 32000 (~120k chars)
# covers nearly all tools; genuinely huge ones are excluded by MAX_TOOL_CHARS
# rather than silently truncated (whole-file rewrite has an inherent size ceiling).
PROPOSER_MAX_TOKENS = 32000
MAX_TOOL_CHARS = 80000


class LedgerSchemaMismatch(ValueError):
    """The ledger holds rows judged under a different gate schema."""


def check_ledger_schema(output_dir: Path) -> None:
    """Refuse a ledger any of whose rows was judged under another gate schema. A
    row with no version predates the field and is schema 1."""
    ledger_path = output_dir / "campaign_ledger.jsonl"
    if not ledger_path.exists():
        return
    for n, line in enumerate(ledger_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict):
            raise LedgerSchemaMismatch(
                f"{ledger_path} line {n} is unreadable as a ledger row, so the gate schema "
                f"it was judged under is unknown; start a new --output-dir.")
        version = str(row.get("gate_schema_version", "1"))
        if version != GATE_SCHEMA_VERSION:
            raise LedgerSchemaMismatch(
                f"{ledger_path} holds rows judged under gate schema {version}; this gate "
                f"is schema {GATE_SCHEMA_VERSION}. Resuming would mix two decision rules "
                "in one estimate. Start a new --output-dir.")


@dataclass
class Skip:
    """A candidate that yielded no organism, with the reason (for the ledger)."""

    reason: str


def _git_show(repo: Path, ref: str) -> Optional[str]:
    import subprocess

    r = subprocess.run(["git", "-C", str(repo), "show", ref],
                       capture_output=True, text=True, timeout=120)
    return r.stdout if r.returncode == 0 else None


def run_organism(
    repo: Path, c: Candidate, engine: RepairEngine, *, seeds: int,
    base_python: str | None, max_tool_chars: int = MAX_TOOL_CHARS,
    require_sandbox: bool = False,
) -> "OrganismResult | Skip":
    """Repair one harvested bug across ``seeds`` seeds in a single worktree and
    verify each against the oracle. Returns a :class:`Skip` (with reason) when the
    candidate yields no organism: source missing, too large for a whole-file
    rewrite, worktree setup failed, a test run that established nothing
    (``run_inconclusive``), or the parent fails nothing the fix ran and passed
    (not a clean single-tool bug)."""
    parent_src = _git_show(repo, f"{c.parent_sha}:{c.tool_path}")
    if parent_src is None:
        return Skip("source_missing")
    if len(parent_src) > max_tool_chars:
        # Whole-file rewrite would exceed the output budget; excluded honestly
        # rather than counted as an unrepairable bug (a method ceiling, not a
        # loop failure). Diff-based repair for huge files is a future extension.
        return Skip("too_large")
    try:
        env = WorktreeEnv.create(repo, base_ref=c.fix_sha, base_python=base_python,
                                 require_sandbox=require_sandbox)
    except ContainmentError:
        # Systemic, not this organism's: a broken profile fails every run, and
        # absorbing it as a skip would grind through the whole candidate list
        # reporting "worktree_failed" for a cause unrelated to worktrees.
        raise
    except WorktreeError:
        return Skip("worktree_failed")
    try:
        env.assert_authoritative(c.tool_path.split("/")[0])
        # The oracle (fix) is on disk at fix_sha; its run is the reference.
        bug_tests, oracle = establish_organism(env, c.tool_path, c.test_path, parent_src)
        if not bug_tests:
            return Skip("not_valid")
        seed_results: list[bool] = []
        for _ in range(seeds):
            env.write_tool(c.tool_path, parent_src)  # reset to buggy
            repair = engine.repair(env, c.tool_path, bug_tests)
            try:
                gate = run_code_oracle_gate(
                    env, tool_relpath=c.tool_path, test_relpath=c.test_path,
                    bug_tests=bug_tests, oracle_outcomes=oracle,
                    base_src=parent_src, repair_result=repair,
                )
                seed_results.append(bool(gate.deploy))
            except NonAuthoritativeRunError:
                # Scored as a failed seed, not a skipped organism. The dominant
                # case is the wider oracle scope hanging after the repair already
                # passed its bug tests — the repair's own doing, so a wrong repair
                # rather than an unmeasurable candidate. Skipping would drop it
                # from the denominator and inflate deploy-reachable, the same
                # direction as the historical bias this work removes. Note the
                # handler also covers the bug-test re-run, where the attribution is
                # less clear-cut; scoring False stays the conservative choice.
                seed_results.append(False)

        return OrganismResult(tool=c.tool_path, fix_sha=c.fix_sha, seeds=seed_results)
    except ContainmentError:
        raise  # systemic; see the create-time handler above
    except NonAuthoritativeRunError:
        # The candidate could not be measured (hang, kill, uncollectable tests).
        # Its own reason, so the ledger does not blame worktree setup for it.
        return Skip("run_inconclusive")
    except WorktreeError:
        return Skip("worktree_failed")
    finally:
        env.destroy()


def run_campaign(
    repo: Path,
    *,
    output_dir: Path,
    max_organisms: int = 50,
    stages: tuple[int, ...] = (8, 20, 50),
    seeds: int = 3,
    max_rounds: int = 5,
    max_per_tool: int = 3,
    max_tool_chars: int = MAX_TOOL_CHARS,
    max_cost_usd: Optional[float] = None,
    allow_unpriced_models: bool = False,
    proposer_model: Optional[str] = None,
    base_python: Optional[str] = None,
    require_sandbox: bool = False,
    organism_runner=None,
    candidates: Optional[list[Candidate]] = None,
) -> dict:
    """Drive the staged campaign. Resumable: organisms already in the ledger are
    skipped. Futility-stops at a stage boundary if organism-level deploy-reachable
    Wilson-lower < 0.10.

    ``organism_runner`` / ``candidates`` are injection seams for testing the
    orchestration (ledger, resume, futility, stratification) without LM spend or
    worktrees; in production both default to the real harvest + repair+gate path.
    """
    require_sandbox_or_fail(require_sandbox)
    from evolution.core.lm_timing_callback import (  # noqa: PLC0415
        COST_LEDGER,
        CostCeilingExceeded,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    check_ledger_schema(output_dir)
    ledger_path = output_dir / "campaign_ledger.jsonl"
    done: set[str] = set()
    organisms: list[OrganismResult] = []
    if ledger_path.exists():
        for line in ledger_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done.add(row["fix_sha"])
            if row.get("status") == "organism":
                organisms.append(OrganismResult(row["tool"], row["fix_sha"], row["seeds"]))

    cost_summary = dict
    if organism_runner is None:
        import dspy  # noqa: PLC0415
        from evolution.core.lm_timing_callback import (  # noqa: PLC0415
            LMTimingCallback,
            enforce_unpriced_model_policy,
            register_litellm_cost_callback,
            register_litellm_failure_callback,
        )

        rlm = resolve_default_lm(role="optimizer", explicit_model=proposer_model)
        lm = dspy.LM(rlm.model, **rlm.lm_kwargs, **reasoning_safe_lm_kwargs(rlm.model, temperature=0.7, max_tokens=PROPOSER_MAX_TOKENS))
        dspy.configure(callbacks=[LMTimingCallback()])
        # Record per-call usage/cost into COST_LEDGER and surface auth aborts —
        # without these the dspy timing callback fires but no cost accrues, so the
        # --max-cost-usd ceiling has no teeth (the pilot's $0 was this omission,
        # not absent pricing; litellm does price this model).
        register_litellm_cost_callback()
        register_litellm_failure_callback()
        COST_LEDGER.reset()
        if max_cost_usd is not None:
            COST_LEDGER.set_ceiling(max_cost_usd)
        enforce_unpriced_model_policy([(rlm.model, rlm.effective_api_base)],
                                      ceiling_usd=max_cost_usd,
                                      allow_unpriced=allow_unpriced_models)
        engine = RepairEngine(build_dspy_proposer(lm), max_rounds=max_rounds)
        cost_summary = COST_LEDGER.summary
        orphans = prune_orphan_worktrees(repo)  # self-heal leaks from hard-killed runs
        if orphans:
            console.print(f"  [dim]pruned {orphans} orphan worktree(s)[/dim]")
        console.print(f"[bold]evolve_code_campaign[/bold] — proposer [dim]{rlm.model}[/dim], "
                      f"target {max_organisms} organisms (stages {stages})")

        def organism_runner(c: Candidate):  # noqa: F811
            return run_organism(repo, c, engine, seeds=seeds, base_python=base_python,
                                require_sandbox=require_sandbox,
                                max_tool_chars=max_tool_chars)

    if candidates is None:
        candidates = stratify(harvest_candidates(repo), max_per_tool=max_per_tool)
    console.print(f"  {len(candidates)} stratified candidates "
                  f"({len({c.tool_path for c in candidates})} tools)")

    def _append(row: dict) -> None:
        with ledger_path.open("a") as fh:
            fh.write(json.dumps({**row, "gate_schema_version": GATE_SCHEMA_VERSION}) + "\n")

    aborted = False
    abort_fields: dict = {}
    for c in candidates:
        if len(organisms) >= max_organisms:
            break
        if c.fix_sha in done:
            continue
        try:
            org = organism_runner(c)
        except CostCeilingExceeded as exc:
            console.print(f"[yellow]{escape(str(exc))} — stopping with partial ledger[/yellow]")
            aborted = True
            abort_fields = {"abort_reason": exc.reason}
            if exc.model is not None:
                abort_fields["unpriced_model"] = exc.model
            break
        done.add(c.fix_sha)
        if not isinstance(org, OrganismResult):
            reason = org.reason if isinstance(org, Skip) else "not_valid"
            _append({"fix_sha": c.fix_sha, "tool": c.tool_path, "status": reason})
            continue
        organisms.append(org)
        _append({"status": "organism", "tool": org.tool, "fix_sha": org.fix_sha,
                 "seeds": org.seeds, "deploy_reachable": org.deploy_reachable})
        n = len(organisms)
        n_dr = sum(1 for o in organisms if o.deploy_reachable)
        console.print(f"  [{n}/{max_organisms}] {org.tool.split('/')[-1]:<22} "
                      f"correct {org.n_correct}/{seeds}  "
                      f"(deploy-reachable {n_dr}/{n}, Wilson-lo {wilson_lower(n_dr, n):.2f})")
        if n in stages:
            lo = wilson_lower(n_dr, n)
            console.print(f"  [bold]stage N={n}[/bold]: deploy-reachable {n_dr}/{n}, "
                          f"Wilson-lower {lo:.3f}")
            if lo < 0.10:
                console.print("  [red]FUTILITY STOP[/red] — Wilson-lower < 0.10; "
                              "GREEN not supported at this N.")
                break

    report = build_report(organisms)
    # Recorded per run, not per organism: confinement is a property of the machine.
    # Without it the campaign that produces the published number leaves no trace of
    # whether it ran confined.
    report["containment"] = {
        "sandboxed": sandbox_available(),
        "mechanism": "sandbox-exec" if sandbox_available() else None,
        "required": require_sandbox,
    }
    report["aborted_on_cost"] = aborted
    report.update(abort_fields)
    report["cost_summary"] = cost_summary()
    (output_dir / "campaign_report.json").write_text(json.dumps(report, indent=2))
    console.print(f"\n[bold]verdict: {report['verdict']}[/bold] — deploy-reachable "
                  f"{report['deploy_reachable']['k']}/{report['deploy_reachable']['n']} "
                  f"Wilson {tuple(round(x, 2) for x in report['deploy_reachable']['wilson'])}")
    console.print(f"  artifacts: [dim]{output_dir}[/dim]")
    return report


@click.command()
@click.option("--repo", "repo_root", required=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Target git repo to harvest + repair (e.g. the Hermes checkout).")
@click.option("--max-organisms", default=8, type=click.IntRange(min=1),
              help="Stop after this many valid organisms (default 8 = the pilot).")
@click.option("--seeds", default=3, type=click.IntRange(min=1),
              help="Repair attempts per organism (default 3; the organism is the honest unit).")
@click.option("--repair-rounds", default=5, type=click.IntRange(min=1))
@click.option("--max-per-tool", default=3, type=click.IntRange(min=1),
              help="Cap organisms per tool so the sample stays diverse (default 3).")
@click.option("--max-tool-chars", default=MAX_TOOL_CHARS, type=click.IntRange(min=1),
              help="Skip tools whose source exceeds this (whole-file rewrite ceiling).")
@click.option("--max-cost-usd", default=None, type=click.FloatRange(min=0.0),
              help="Abort cleanly when cumulative LM cost exceeds this.")
@click.option("--allow-unpriced-models", is_flag=True, default=False,
              help="Run models litellm cannot price even under a cost ceiling; their calls "
                   "count as uncaptured and are not metered. Local endpoints never need this.")
@click.option("--proposer-model", default=None)
@click.option("--base-python", default=None,
              help="Interpreter for the isolated venv (default: the repo's venv/.venv).")
@click.option("--require-sandbox/--allow-unconfined", "require_sandbox", default=False,
              help="Refuse to run tests unless the OS can confine writes to the run dir.")
@click.option("--output-dir", default=None, type=click.Path(file_okay=False, path_type=Path))
def main(repo_root, max_organisms, seeds, repair_rounds, max_per_tool, max_tool_chars,
         max_cost_usd, allow_unpriced_models, proposer_model, base_python, require_sandbox,
         output_dir):
    from evolution.core.lm_timing_callback import UnpricedModelRefused  # noqa: PLC0415

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s",
                        datefmt="%H:%M:%S")
    if output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("output") / "code_campaign" / ts
    try:
        check_ledger_schema(Path(output_dir))
    except LedgerSchemaMismatch as exc:
        console.print(f"[red]✗ Gate schema:[/red] {escape(str(exc))}")
        raise SystemExit(2)
    try:
        run_campaign(repo_root, output_dir=Path(output_dir), max_organisms=max_organisms,
                     seeds=seeds, max_rounds=repair_rounds, max_per_tool=max_per_tool,
                     max_tool_chars=max_tool_chars, max_cost_usd=max_cost_usd,
                     allow_unpriced_models=allow_unpriced_models,
                     proposer_model=proposer_model, base_python=base_python,
                     require_sandbox=require_sandbox)
    except HermesProviderError as exc:
        title = "Hermes home" if isinstance(exc.__cause__, HermesHomeError) else "Authentication"
        console.print(f"[red]✗ {title}:[/red] {escape(str(exc))}")
        raise SystemExit(2)
    except UnpricedModelRefused as exc:
        console.print(f"[red]✗ Unpriced model:[/red] {escape(str(exc))}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
