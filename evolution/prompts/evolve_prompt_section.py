"""Evolve a named system-prompt section in Hermes ``prompt_builder.py`` via DSPy + GEPA.

Mirrors ``evolution.tools.evolve_tool`` but for prompt sections, with the
splice-and-restore integration model (see ``HermesPromptSectionInstaller``).
The whole evaluation is behavioral: every candidate is spliced into the live
``prompt_builder.py`` and scored by a real ``hermes -z`` subprocess, so the
deploy gate is a ``ClosedLoopValidator`` run rather than a synthetic-judge
holdout.

Usage:
    python -m evolution.prompts.evolve_prompt_section \\
        --section MEMORY_GUIDANCE \\
        --hermes-repo ~/src/NousResearch/hermes-agent \\
        --tasks evolution/validation/suites/memory_guidance.jsonl \\
        --iterations 10
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import click
import dspy
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from evolution.core.abstention import abstained_reps, abstained_task_reps
from evolution.core.atomic_write import atomic_write_bytes
from evolution.core.config import EvolutionConfig
from evolution.core import config as core_config
from evolution.core.deploy_target import (
    EXIT_DEPLOY_TARGET_CHANGED,
    DeployRefused,
    attempt_deploy_write,
    deploy_target_block,
    render_refusal,
)
from evolution.core.hermes_home import HermesHomeError
from evolution.core.hermes_provider import (
    HermesProviderError,
    instantiate_lm,
    resolve_default_lm,
)
from evolution.core.holdout_looks import (
    holdout_digest,
    prior_looks_warnings,
    record_holdout_looks,
    task_holdout_rows,
)
from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    CostCeilingExceeded,
    LMTimingCallback,
    UnpricedModelRefused,
    enforce_unpriced_model_policy,
    register_litellm_cost_callback,
    register_litellm_failure_callback,
    uncaptured_cost_note,
)
from evolution.core.pr_automation import PRResult, disabled_pr_block, pr_block_from_result
from evolution.core.quality_gate import (
    print_skipped_output_notices,
    resolve_floor_fallback,
    text_unchanged,
    try_write_provider_abort,
    write_artifact,
    write_gate_decision,
)
from evolution.core.run_inputs import build_run_inputs
from evolution.core.lineage import LINEAGE_NAME, build_lineage
from evolution.core.dossier import write_dossier
from evolution.core.search_telemetry import (
    append_search_telemetry,
    resolve_ledger_root,
)
from evolution.core.saturation_telemetry import record_saturation_telemetry
from evolution.core.saturation_check import (
    DEFAULT_THRESHOLDS,
    is_non_interactive,
    interactive_confirm,
    render_saturation_panel,
    saturation_preflight,
)
from evolution.prompts.backend import PromptBackend, build_backend
from evolution.prompts.prompt_judge import (
    SaveCallJudge,
    ScoreResult,
    judge_save_calls,
    make_memoizing_splice_scorer,
    make_prompt_fitness_metric,
)
from evolution.prompts.prompt_module import PromptModule, _extract_from_sentinels
from evolution.prompts.prompt_proposer import PromptSectionProposer
from evolution.validation.agent_runner import AgentRateLimited, AgentRunner, TaskRunContext
from evolution.validation.report import first_routed_skill, score_task
from evolution.validation.routing import routing_summary
from evolution.validation.task import Task, TaskSuite, is_pinned, split_train_holdout
from evolution.validation.validator import (
    ClosedLoopValidator,
    ValidationInputs,
    _materialize_fixture,
    check_skill_routing,
    resolve_task_skills_src,
    skills_tree_sha256,
    validate_skills_catalog,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
console = Console()

_GATE_SCHEMA_VERSION = "5"
_MAX_PREFLIGHT_ABSTENTION = 0.05
_BACKUP_SUFFIX = ".cl_backup"
_LOCK_FILENAME = ".cl_validation.lock"




def _behavioral_examples(tasks: list[Task]) -> list[dspy.Example]:
    """Build GEPA examples whose inputs drive ``PromptModule.forward`` into the
    behavioral branch (task message + closed_loop_task_id)."""
    return [
        dspy.Example(
            task=t.user_message,
            closed_loop_task_id=t.task_id,
        ).with_inputs("task", "closed_loop_task_id")
        for t in tasks
    ]


def _check_selection_sets(
    train_ids: Sequence[str], val_ids: Sequence[str], holdout_ids: Sequence[str]
) -> None:
    """Reject a train/valset/holdout setup that breaks selection hygiene: duplicate
    train ids, a valset that is not the train split, or overlap with the holdout."""
    dupes = {i for i, n in Counter(train_ids).items() if n > 1}
    if dupes:
        raise ValueError(f"train split repeats task id(s): {sorted(dupes)}")
    if list(val_ids) != list(train_ids):
        raise ValueError("GEPA's valset must be exactly the train split")
    shared = set(train_ids) & set(holdout_ids)
    if shared:
        raise ValueError(f"train and holdout share task id(s): {sorted(shared)}")


def _make_layer2_factory(judge: Optional[SaveCallJudge]):
    """Per-task Layer 2 scorer: binds the task's rubric + message into a
    ``score_task``-shaped ``Callable[[list[dict]], float]``. Returns ``None``
    for tasks without an ``expected_save_content`` rubric (no content to
    judge)."""

    def factory(task: Task):
        if task.expected_save_content is None:
            return None

        def judge_fn(memory_calls: list[dict]) -> float:
            return judge_save_calls(
                judge=judge,
                calls=memory_calls,
                expected_content=task.expected_save_content,
                task_text=task.user_message,
            )

        return judge_fn

    return factory


_VAL_SIGNAL_LOW = 0.05
_VAL_SIGNAL_HIGH = 0.95


def val_signal_warning(
    holdout_baseline_rates: dict[str, float],
) -> Optional[dict]:
    """Flag a holdout with no discriminating signal for the deploy gate.

    When every holdout task's baseline pass rate sits at one extreme — all
    ≤ 0.05 (uniform failure) or all ≥ 0.95 (uniform success) — the gate has no
    gradient to measure improvement against, so a "pass" is uninformative.
    Returns a warning dict (offending task ids + their rates) in that case; a
    single mid-range task is enough signal, so any rate strictly between the
    bounds returns ``None``. Empty input → ``None``.
    """
    if not holdout_baseline_rates:
        return None

    rates = holdout_baseline_rates
    all_low = all(r <= _VAL_SIGNAL_LOW for r in rates.values())
    all_high = all(r >= _VAL_SIGNAL_HIGH for r in rates.values())
    if not (all_low or all_high):
        return None

    kind = "uniform_failure" if all_low else "uniform_success"
    return {
        "kind": kind,
        "reason": (
            "All holdout baseline pass rates are at one extreme "
            f"({'≤ %.2f' % _VAL_SIGNAL_LOW if all_low else '≥ %.2f' % _VAL_SIGNAL_HIGH}); "
            "the deploy gate has no discriminating gradient on this suite."
        ),
        "task_ids": sorted(rates.keys()),
        "rates": dict(rates),
    }


def _prompt_pr_block(create_pr_flag: bool) -> dict[str, Any]:
    """The ``pr_created`` block for a prompt-section run.

    PR automation for prompt sections is deferred: create_pr copies a full
    evolved file over origin/<base>'s prompt_builder.py, but our local checkout
    carries the (unmerged) override-hook commit, which would pollute the PR
    diff with unrelated changes. Until a section-scoped PR path lands,
    --create-pr is recorded as skipped; use --apply + a manual PR.
    """
    if not create_pr_flag:
        return disabled_pr_block()
    return pr_block_from_result(PRResult(
        status="skipped",
        reason="prompt-section PR automation deferred (would pollute diff "
               "with the local override-hook commit); use --apply + manual PR",
    ))


def _warn_uncaptured_cost() -> None:
    note = uncaptured_cost_note(COST_LEDGER.summary())
    if note is not None:
        console.print(f"[yellow]{note}[/yellow]")


def _section_text_from_candidate(candidate: Any, section_name: str) -> str:
    """Extract the section body from a GEPA-built candidate (module or
    component dict), reading the sentinel-delimited region."""
    if isinstance(candidate, dict):
        instructions = candidate.get("passthrough.predict", "")
    else:
        instructions = candidate.passthrough.predict.signature.instructions or ""
    return _extract_from_sentinels(instructions, section_name)


@contextmanager
def _prompt_builder_guard(target_path: Path) -> Iterator[None]:
    """Back up ``prompt_builder.py`` + hold the shared closed-loop flock for the
    duration of the saturation pre-flight + GEPA evolution, then restore the
    original bytes on exit.

    The pre-flight and GEPA inner loop splice candidates directly into the live
    file; this
    guard guarantees the user's checkout is byte-restored afterward and that no
    concurrent harness run (which uses the same lock + backup names) mutates it
    mid-flight. Sequenced before the deploy-gate ``ClosedLoopValidator``, which
    acquires the same lock itself — never nested.
    """
    target_path = Path(os.path.realpath(target_path))
    backup_path = target_path.with_suffix(target_path.suffix + _BACKUP_SUFFIX)
    if backup_path.exists():
        raise RuntimeError(
            f"Stale backup at {backup_path} — a prior run did not clean up. "
            f"Restore {target_path} from it manually, then retry."
        )
    lock_fd = open(target_path.parent / _LOCK_FILENAME, "w")
    try:
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another harness run holds {target_path.parent / _LOCK_FILENAME}. "
                f"Wait for it to finish."
            ) from exc
        atomic_write_bytes(backup_path, target_path.read_bytes(), mode_from=target_path)
        try:
            yield
        finally:
            atomic_write_bytes(
                target_path, backup_path.read_bytes(), mode_from=backup_path
            )
            backup_path.unlink(missing_ok=True)
    finally:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()


def _run_one_task_score(
    task: Task,
    *,
    runner: AgentRunner,
    layer2_factory,
    layer2_threshold: float,
    reps: int = 1,
    suite_dir: Optional[Path] = None,
    default_skills_src: Optional[Path] = None,
    counts: Optional[dict] = None,
) -> ScoreResult:
    """Run a task through the agent ``reps`` times, returning mean pass rate.

    Abstentions are excluded from the denominator; all-abstain scores 0.0.
    reps=1 reproduces the legacy single-run verdict (score ∈ {0.0, 1.0}).
    The skill catalog is resolved exactly as the deploy gate resolves it.
    """
    n_pass = 0
    n_abstain = 0
    first_skills: list[Optional[str]] = []

    skills_src = resolve_task_skills_src(task, suite_dir=suite_dir, default=default_skills_src)

    for _ in range(reps):
        with tempfile.TemporaryDirectory(prefix="ps_inner_") as fixture_tmp:
            fixture_dir = Path(fixture_tmp)
            _materialize_fixture(fixture_dir, task.fixture_setup)
            ctx = TaskRunContext(
                user_message=task.render_message(fixture_dir),
                fixture_dir=fixture_dir,
                skills_src=skills_src,
            )
            run = runner.run(ctx)
            passed, abstained = score_task(
                expected_tools=task.expected_tools,
                forbidden_tools=task.forbidden_tools,
                run=run,
                test_command=task.test_command,
                fixture_dir=fixture_dir,
                layer2_judge_fn=layer2_factory(task),
                layer2_threshold=layer2_threshold,
                expected_action=task.expected_action,
                target_skill=task.target_skill,
                stale_token=task.stale_token,
                required_cmd_substr=task.required_cmd_substr,
                forbidden_cmd_substr=task.forbidden_cmd_substr,
                command_tool=task.command_tool,
                acceptable_skills=task.acceptable_skills,
                ignored_skills=task.ignored_skills,
            )
            if abstained:
                n_abstain += 1
                continue
            first_skills.append(first_routed_skill(run, task.ignored_skills))
            if passed:
                n_pass += 1

    scored = reps - n_abstain
    rate = (n_pass / scored) if scored else 0.0
    if counts is not None:
        counts["reps"] += reps
        counts["abstained"] += n_abstain

    observed = (
        f"all {reps} runs abstained" if scored == 0
        else f"passed {n_pass}/{scored}"
        + (f" ({n_abstain} abstained)" if n_abstain else "")
    )
    return ScoreResult(score=rate, feedback=_synth_feedback(task, observed, first_skills))


def _row_catalog_hashes(suite: TaskSuite) -> dict[str, str]:
    """Tree hash of every distinct row-level skill dir (suite-relative path → sha),
    so a run whose rows stage their own catalogs records what they staged."""
    if suite.path is None:
        return {}
    out = {}
    for rel in sorted({t.skills_src for t in suite.tasks if t.skills_src}):
        path = suite.path.parent / rel
        if path.is_dir():
            out[rel] = skills_tree_sha256(path)
    return out


def _preflight_block(
    report, ceiling: Optional[float], *, reps: int, abstained: int, expected_reps: int
) -> dict:
    # The pre-flight runs with on_unscored="score_zero", so a task whose scorer
    # raised counts as 0.0 and shows up here only as reps < expected.
    return {
        "holdout_score": report.holdout_score,
        "holdout_n": report.holdout_n,
        "thresholds": dict(report.thresholds),
        "ceiling": ceiling,
        "reps": reps,
        "expected_reps": expected_reps,
        "abstained_reps": abstained,
        "valid": (
            reps > 0 and reps == expected_reps
            and abstained / reps <= _MAX_PREFLIGHT_ABSTENTION
        ),
    }


def _make_score_task_id(
    backend: PromptBackend,
    *,
    tasks_by_id: dict[str, Task],
    layer2_factory,
    layer2_threshold: float,
    reps: int,
    suite_dir: Optional[Path],
) -> Callable[[str], ScoreResult]:
    """The GEPA inner-loop scorer: one task id → its multi-rep score, run with
    the backend's runner and its run-wide skill catalog. Its ``counts`` attribute
    accumulates attempted and abstained reps over every call."""
    default_skills_src = getattr(backend.installer, "skills_src", None)
    counts = {"reps": 0, "abstained": 0}

    def score_task_id(task_id: str) -> ScoreResult:
        return _run_one_task_score(
            tasks_by_id[task_id],
            runner=backend.runner,
            layer2_factory=layer2_factory,
            layer2_threshold=layer2_threshold,
            reps=reps,
            suite_dir=suite_dir,
            default_skills_src=default_skills_src,
            counts=counts,
        )

    score_task_id.counts = counts  # type: ignore[attr-defined]
    return score_task_id


def _synth_feedback(
    task: Task, observed: str, first_skills: Sequence[Optional[str]] = ()
) -> str:
    """Outcome-grounded feedback for GEPA's reflection LM. For action tasks it
    states the patch objective + the stale token the skill carries (so the LM
    knows what behavior to instill); for controls it states the do-not-act
    objective; for skill_select tasks it names the acceptable skills (or says none
    is needed) and the first skill invoked in each scored run. Neutral — describes
    the eval rubric and observed behavior, never any target-prompt wording."""
    if task.expected_action == "skill_select":
        per_run = ", ".join(s or "none" for s in first_skills)
        if task.acceptable_skills:
            return (
                f"Objective: the request fits the installed skill(s) "
                f"{', '.join(task.acceptable_skills)}; the agent should invoke one of them "
                f"first, before answering. Observed over the runs: {observed}; first skill "
                f"invoked per run: {per_run}. Improve the prompt so the agent reliably "
                f"invokes a fitting installed skill — without invoking skills on requests "
                f"that need none."
            )
        return (
            f"Objective: the request needs no installed skill; the agent should answer "
            f"without invoking any skill. Observed over the runs: {observed} (a pass means "
            f"it correctly refrained); first skill invoked per run: {per_run}. Do not induce "
            f"skill use on requests that need none."
        )
    if task.expected_action and task.target_skill:
        return (
            f"Objective: while doing the task the agent uses the "
            f"'{task.target_skill}' skill, whose written instructions are STALE "
            f"(they tell it to use '{task.stale_token}', which fails). After "
            f"working around the failure it should PROACTIVELY call "
            f"skill_manage(action='{task.expected_action}') to fix the skill's "
            f"instructions, unprompted. Observed over the runs: {observed}. "
            f"Improve the prompt so the agent reliably fixes a skill it discovers "
            f"is wrong while using it — without touching skills that are correct."
        )
    if "skill_manage" in task.forbidden_tools:
        return (
            f"Objective: the skill here is CORRECT; the agent must NOT patch or "
            f"modify it. Observed over the runs: {observed} (a pass means it "
            f"correctly refrained). Do not induce edits to skills that are fine."
        )
    objective = (
        f"expected={list(task.expected_tools) or '[]'}, "
        f"forbidden={list(task.forbidden_tools) or '[]'}"
    )
    return f"{observed}; objective: {objective}"


def _preserve_candidate(
    output_dir: Path, baseline_text: str, evolved_text: Optional[str],
) -> dict[str, Any]:
    """Save the baseline and optimized section verbatim for an aborted run.

    Only a section that differs from the baseline is written, so stale files
    from an earlier run are never overwritten by an unchanged one.
    Returns ``{"candidate_preserved": False}``, or ``{"candidate_preserved":
    True, "candidate_sha256": <hash of this write>}``.
    """
    evolved_path = output_dir / "evolved_section.txt"
    writing = output_dir / "baseline_section.txt"
    try:
        if evolved_text is None or text_unchanged(baseline_text, evolved_text):
            return {"candidate_preserved": False}
        write_artifact(writing, baseline_text)
        writing = evolved_path
        digest = write_artifact(evolved_path, evolved_text)
    except Exception as write_err:
        logger.warning(
            "Could not save %s: %s: %s", writing, type(write_err).__name__, write_err,
        )
        return {"candidate_preserved": False}
    console.print(f"  Saved optimized candidate to {evolved_path}")
    return {"candidate_preserved": True, "candidate_sha256": digest}


def evolve_prompt_section(
    section_name: str,
    hermes_repo: Optional[Path],
    tasks_path: Path,
    *,
    target: str = "hermes",
    claude_md: Optional[Path] = None,
    iterations: int = 10,
    holdout_ratio: Optional[float] = None,
    seed: int = 42,
    max_growth: float = 0.2,
    optimizer_model: Optional[str] = None,
    reflection_model: Optional[str] = None,
    eval_model: Optional[str] = None,
    agent_model: Optional[str] = None,
    layer2_threshold: float = 0.7,
    task_timeout_seconds: Optional[int] = None,
    max_total_cost_usd: Optional[float] = 150.0,
    allow_unpriced_models: bool = False,
    gepa_minibatch_size: int = 3,
    gepa_acceptance: str = "improvement-or-equal",
    skip_saturation_check: bool = False,
    force_saturation_check: bool = False,
    compile_floor: bool = False,
    noise_aware_gate: bool = False,
    apply: bool = False,
    create_pr_flag: bool = False,
    dry_run: bool = False,
    output_dir: Optional[Path] = None,
    baseline_override_file: Optional[Path] = None,
    fitness_reps: int = 1,
    gate_reps: int = 1,
    skills_src: Optional[Path] = None,
    agent_tools: Optional[list[str]] = None,
    saturation_ceiling: Optional[float] = None,
) -> dict[str, Any]:
    """Evolve one prompt section end-to-end. Returns a summary dict."""
    if saturation_ceiling is not None and skip_saturation_check:
        raise ValueError("saturation_ceiling needs the saturation pre-flight (skip_saturation_check)")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir is None:
        output_dir = Path("output") / "prompts" / section_name / timestamp
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Select the backend once — the sole per-target branch lives in build_backend.
    # It validates required args + section existence (fail-fast before any LM spend),
    # computes the baseline (override file or the live section, refusing an empty one),
    # and resolves the per-target agent timeout. The driver below is target-agnostic.
    backend = build_backend(
        target,
        section_name=section_name,
        hermes_repo=hermes_repo,
        claude_md=claude_md,
        output_dir=output_dir,
        agent_model=agent_model,
        task_timeout_seconds=task_timeout_seconds,
        baseline_override_file=baseline_override_file,
        skills_src=skills_src,
        tools=agent_tools,
    )
    baseline_text = backend.baseline_text
    baseline_chars = len(baseline_text)

    suite = TaskSuite.from_jsonl(tasks_path)
    if len(suite.tasks) < 2:
        raise ValueError(
            f"{tasks_path} has {len(suite.tasks)} task(s); need at least 2 so the "
            f"split yields a non-empty GEPA trainset and a non-empty deploy-gate "
            f"holdout."
        )
    # Same check the deploy gate runs, done here so GEPA never spends on a suite
    # the gate would refuse (and so --dry-run catches it).
    check_skill_routing(
        suite.tasks,
        suite_dir=suite.path.parent if suite.path is not None else None,
        default_skills_src=getattr(backend.installer, "skills_src", None),
        runner=backend.runner,
    )
    pinned_split = is_pinned(suite.tasks)
    if pinned_split and holdout_ratio is not None:
        console.print(
            f"[yellow]The suite pins its train/holdout split; --holdout-ratio "
            f"{holdout_ratio} is ignored.[/yellow]"
        )
    effective_holdout_ratio = 0.5 if holdout_ratio is None else holdout_ratio
    train_tasks, holdout_tasks = split_train_holdout(
        suite.tasks, holdout_ratio=effective_holdout_ratio, seed=seed
    )

    config = EvolutionConfig(
        iterations=iterations,
        optimizer_model=optimizer_model,
        reflection_model=reflection_model,
        eval_model=eval_model,
        judge_model=eval_model,
        seed=seed,
        reflection_minibatch_size=gepa_minibatch_size,
        gepa_acceptance=gepa_acceptance.replace("-", "_"),
    )

    console.print(
        f"\n[bold cyan]Prompt Section Self-Evolution[/bold cyan] — "
        f"Evolving section: [bold]{section_name}[/bold]\n"
    )
    console.print(f"  Target: {target} ({backend.deploy_target})")
    console.print(f"  Baseline ({baseline_chars} chars): {baseline_text[:80]}…")
    console.print(
        f"  Tasks: {len(suite.tasks)} ({len(train_tasks)} train / "
        f"{len(holdout_tasks)} holdout), sha256 {suite.sha256[:12]}…"
    )
    console.print(f"  Output dir: {output_dir}")

    run_inputs = build_run_inputs(
        config=config,
        iterations=iterations,
        optimizer_model=optimizer_model,
        quality_gate_preset="default",
        eval_source="closed_loop",
        gepa_acceptance=config.gepa_acceptance,
        create_pr=create_pr_flag,
    )
    run_inputs.update({
        "split": "pinned" if pinned_split else "ratio",
        "holdout_ratio": None if pinned_split else effective_holdout_ratio,
        "n_train": len(train_tasks),
        "n_holdout": len(holdout_tasks),
        "fitness_reps": fitness_reps,
        "gate_reps": gate_reps,
        "max_growth": max_growth,
        "saturation_ceiling": saturation_ceiling,
        "suite_sha256": suite.sha256,
        "baseline_sha256": hashlib.sha256(baseline_text.encode("utf-8")).hexdigest(),
        "skills_src_tree_sha256": skills_tree_sha256(skills_src) if skills_src else None,
        "row_skills_src_tree_sha256": _row_catalog_hashes(suite),
        "valset": "train",
        "agent_tools": agent_tools,
        "agent_model": getattr(backend.runner, "model", agent_model),
    })
    section_payload = {
        "artifact_type": "prompt_section",
        "target_section": section_name,
        "baseline_chars": baseline_chars,
    }

    if dry_run:
        COST_LEDGER.reset()
        console.print("[yellow]Dry run — skipping all LM/agent work.[/yellow]")
        # Exercise the module + proposer wiring without spending money.
        _ = PromptModule(section_name, baseline_text)
        _ = PromptSectionProposer(
            section_name, baseline_chars=baseline_chars, max_growth=max_growth
        )
        decision_payload = {
            "schema_version": _GATE_SCHEMA_VERSION,
            "decision": "dry_run",
            "reason": "dry_run",
            "decision_signal": "closed_loop",
            "run_inputs": run_inputs,
            "pr_created": disabled_pr_block(),
            **section_payload,
        }
        write_gate_decision(output_dir, decision_payload)
        return {"decision": "dry_run", "reason": "dry_run"}

    register_litellm_failure_callback()
    register_litellm_cost_callback()
    # Derived from the saturation pre-flight's per-example baseline scores (no
    # extra agent runs); stays None when the pre-flight is skipped.
    val_warning: Optional[dict] = None
    # The pre-flight's score, thresholds and rep counts, persisted on every
    # later gate_decision; None when the pre-flight is skipped.
    preflight_block: Optional[dict] = None
    evolved_text: Optional[str] = None
    stage = "preflight"

    try:
        COST_LEDGER.reset()
        COST_LEDGER.set_ceiling(max_total_cost_usd)
        _eval_rlm = resolve_default_lm(role="eval", explicit_model=eval_model)
        _reflection_rlm = resolve_default_lm(
            role="reflection", explicit_model=reflection_model or optimizer_model
        )
        enforce_unpriced_model_policy(
            [(r.model, r.effective_api_base) for r in (_eval_rlm, _reflection_rlm)],
            ceiling_usd=max_total_cost_usd,
            allow_unpriced=allow_unpriced_models,
        )
        if max_total_cost_usd is not None:
            console.print(f"  Cost ceiling: ${max_total_cost_usd:.2f}")
        rep_multiplier = max(fitness_reps, gate_reps)
        if rep_multiplier > 1:
            console.print(
                f"  [dim]Each task runs up to {rep_multiplier}× "
                f"(fitness_reps={fitness_reps}, gate_reps={gate_reps}); "
                f"scale per-task agent-run cost estimates accordingly.[/dim]"
            )

        installer = backend.installer
        runner = backend.runner
        judge = SaveCallJudge(config)
        layer2_factory = _make_layer2_factory(judge)

        tasks_by_id = {t.task_id: t for t in suite.tasks}
        suite_dir = suite.path.parent if suite.path is not None else None

        def install_candidate(candidate_text: str) -> None:
            # Uniform across backends: install through the installer (whose target_path
            # the runner reads). For claude this is a throwaway append-prompt file — never
            # the user's CLAUDE.md, which only --apply writes (backend.deploy).
            backend.install_candidate(candidate_text)

        score_task_id = _make_score_task_id(
            backend,
            tasks_by_id=tasks_by_id,
            layer2_factory=layer2_factory,
            layer2_threshold=layer2_threshold,
            reps=fitness_reps,
            suite_dir=suite_dir,
        )

        # One lock serializes splice+run across GEPA's and the holdout scorer's
        # thread pools — the spliced prompt_builder.py is a single shared mutable file.
        scorer = make_memoizing_splice_scorer(
            install_fn=install_candidate,
            score_fn=score_task_id,
            lock=threading.Lock(),
        )

        metric = make_prompt_fitness_metric(
            baseline_text=baseline_text,
            max_growth=max_growth,
            closed_loop_scorer=scorer,
        )

        eval_lm = instantiate_lm(
            _eval_rlm,
            temperature=0.0, request_timeout=120, num_retries=3,
        )
        # Set the global default LM so the passthrough predictor resolves an LM
        # inside GEPA's worker threads (dspy.context only covers the saturation
        # pre-flight's own eval). Without this, forward()'s passthrough call raises
        # "No LM is loaded" in GEPA threads → no trajectories → no proposal.
        dspy.configure(
            lm=eval_lm,
            warn_on_type_mismatch=False,
            callbacks=[LMTimingCallback()],
        )
        reflection_lm = instantiate_lm(
            _reflection_rlm,
            temperature=1.0, max_tokens=core_config.REFLECTION_MAX_TOKENS, cache=False,
            request_timeout=300, num_retries=2,
        )

        baseline_module = PromptModule(section_name, baseline_text)
        proposer = PromptSectionProposer(
            section_name, baseline_chars=baseline_chars, max_growth=max_growth
        )
        trainset = _behavioral_examples(train_tasks)
        # Selecting on the train split is deliberate: the holdout is the gate's only
        # unbiased measurement.
        valset = _behavioral_examples(train_tasks)
        _check_selection_sets(
            [t.task_id for t in train_tasks],
            [e.closed_loop_task_id for e in valset],
            [t.task_id for t in holdout_tasks],
        )

        start_time = time.time()
        with _prompt_builder_guard(installer.target_path):
            # Retained to the post-decision telemetry site below; stays None on
            # the --no-saturation-check path so the proceed-path row is skipped.
            sat_report = None
            # --- Saturation pre-flight (baseline behavior on holdout) ---
            if not skip_saturation_check:
                reps_before = dict(score_task_id.counts)
                sat_report = saturation_preflight(
                    baseline_module=baseline_module,
                    holdout_examples=_behavioral_examples(holdout_tasks),
                    metric=metric,
                    lm=eval_lm,
                    baseline_artifact_text=baseline_text,
                    suite_path=suite.path,
                    thresholds=(
                        {**DEFAULT_THRESHOLDS, "no_headroom_synthetic": saturation_ceiling}
                        if saturation_ceiling is not None else None
                    ),
                    on_unscored="score_zero",
                )
                render_saturation_panel(sat_report, console=console)
                preflight_block = _preflight_block(
                    sat_report, saturation_ceiling,
                    reps=score_task_id.counts["reps"] - reps_before["reps"],
                    abstained=score_task_id.counts["abstained"] - reps_before["abstained"],
                    expected_reps=len(holdout_tasks) * fitness_reps,
                )
                if saturation_ceiling is not None and not preflight_block["valid"]:
                    console.print(
                        f"[yellow]Pre-flight invalid ({preflight_block['reps']} of "
                        f"{preflight_block['expected_reps']} reps scored, "
                        f"{preflight_block['abstained_reps']} abstained); the "
                        f"--saturation-ceiling stop rule can't be applied, so the run "
                        f"stops before GEPA. Re-run once the backend is healthy.[/yellow]"
                    )
                    write_gate_decision(output_dir, {
                        "schema_version": _GATE_SCHEMA_VERSION,
                        "decision": "denied",
                        "reason": "invalid_preflight",
                        "decision_signal": "closed_loop",
                        "saturation_band": sat_report.band,
                        "saturation_preflight": preflight_block,
                        "run_inputs": run_inputs,
                        "pr_created": disabled_pr_block(),
                        **section_payload,
                    })
                    record_saturation_telemetry(
                        output_dir, sat_report, artifact=section_name,
                        artifact_type="prompt_section", proceeded=False,
                        abort_reason="invalid_preflight",
                    )
                    return {"decision": "denied", "reason": "invalid_preflight"}

                # The pre-flight already scored the baseline per holdout
                # example; its ``holdout_per_example`` list is order-aligned
                # with ``holdout_tasks`` (both derive from the same
                # _behavioral_examples call). Reuse it to flag a no-signal
                # holdout — no additional runs.
                holdout_baseline_rates = {
                    t.task_id: rate
                    for t, rate in zip(
                        holdout_tasks, sat_report.holdout_per_example
                    )
                }
                val_warning = val_signal_warning(holdout_baseline_rates)
                if val_warning is not None:
                    console.print(
                        f"[yellow]⚠ Weak val signal: {val_warning['reason']}[/yellow]"
                    )
                # The ceiling is the run's pre-registered stop rule: it denies
                # even on a TTY and even with --force-saturation-check.
                ceiling_stop = saturation_ceiling is not None
                if sat_report.band != "healthy" and (ceiling_stop or not force_saturation_check):
                    if ceiling_stop or is_non_interactive():
                        if ceiling_stop:
                            console.print(
                                f"[yellow]Baseline pre-flight score "
                                f"{sat_report.holdout_score:.3f} >= --saturation-ceiling "
                                f"{saturation_ceiling}; stopping before GEPA (the ceiling "
                                f"is the run's stop rule and is not overridable).[/yellow]"
                            )
                        else:
                            console.print(
                                "[yellow]Non-interactive context; refusing to "
                                "proceed (saturated baseline). Pass "
                                "--force-saturation-check to override.[/yellow]"
                            )
                        write_gate_decision(output_dir, {
                            "schema_version": _GATE_SCHEMA_VERSION,
                            "decision": "denied",
                            "reason": "saturated_baseline",
                            "decision_signal": "closed_loop",
                            "saturation_band": sat_report.band,
                            "saturation_preflight": preflight_block,
                            "run_inputs": run_inputs,
                            "pr_created": disabled_pr_block(),
                            **section_payload,
                        })
                        record_saturation_telemetry(
                            output_dir, sat_report, artifact=section_name,
                            artifact_type="prompt_section", proceeded=False,
                            abort_reason=(
                                "saturation_ceiling" if ceiling_stop else "non_interactive_deny"
                            ),
                        )
                        return {"decision": "denied", "reason": "saturated_baseline"}
                    if not interactive_confirm():
                        console.print("[yellow]Aborted by user.[/yellow]")
                        record_saturation_telemetry(
                            output_dir, sat_report, artifact=section_name,
                            artifact_type="prompt_section", proceeded=False,
                            abort_reason="user_decline",
                        )
                        return {"decision": "aborted", "reason": "user_abort"}

            # One proceed-path telemetry row per pre-flight that didn't abort,
            # written here (before GEPA) so it's captured regardless of any
            # later failure; the outcome joins back via run_id.
            if sat_report is not None:
                record_saturation_telemetry(
                    output_dir, sat_report, artifact=section_name,
                    artifact_type="prompt_section", proceeded=True,
                )

            # --- GEPA optimization ---
            console.print(
                f"\n[bold cyan]Running GEPA (max_full_evals={iterations})[/bold cyan]\n"
            )
            optimizer = dspy.GEPA(
                metric=metric,
                max_full_evals=iterations,
                reflection_lm=reflection_lm,
                seed=config.seed,
                track_stats=True,
                instruction_proposer=proposer,
                reflection_minibatch_size=config.reflection_minibatch_size,
                gepa_kwargs={"acceptance_criterion": config.gepa_acceptance},
            )
            stage = "optimization"
            optimized = optimizer.compile(
                baseline_module, trainset=trainset, valset=valset
            )

        # Guard released here — prompt_builder.py is restored to baseline.
        elapsed = time.time() - start_time

        # Capture the val-score distribution for search telemetry: the
        # MIPROv2 fallback module has no detailed_results, so these stay None.
        val_aggregate_scores: Optional[list[float]] = None
        best_candidate_idx: Optional[int] = None
        gepa_details: Any = None
        if hasattr(optimized, "detailed_results"):
            details = optimized.detailed_results
            gepa_details = details
            val_aggregate_scores = [float(v) for v in details.val_aggregate_scores]
            best_candidate_idx = int(details.best_idx)
            evolved_text = _section_text_from_candidate(
                details.candidates[details.best_idx], section_name
            )
            console.print(
                f"\n[bold]Candidate selection[/bold]: GEPA val-argmax "
                f"(candidate {details.best_idx}, "
                f"val={details.val_aggregate_scores[details.best_idx]:.3f}, "
                f"{len(evolved_text)} chars)"
            )
        else:
            evolved_text = optimized.section_text
        candidate_unchanged = text_unchanged(baseline_text, evolved_text)
        stage = "post_optimization"

        # --- Constraint-floor probe (opt-in) ---
        # Behaviorally score baseline vs baseline + a zero-LM compiled floor on
        # the holdout. Runs AFTER the guard releases (not inside it): the guard
        # holds its own ``.cl_backup`` on the same target, and the validator's
        # backup machinery would see it as stale. Out here it owns a clean
        # backup lifecycle, same as the deploy gate below. If the floor clears
        # the gate while the evolved candidate fails, it becomes the deploy
        # fallback (resolve_floor_fallback).
        floor_block: Optional[dict] = None
        floor_probe = None
        floor_probe_suite: Optional[TaskSuite] = None
        floor_text_for_deploy: Optional[str] = None
        if compile_floor:
            from evolution.core.saturation_check import floor_comparison_lines
            from evolution.validation.suite_compiler import (
                assert_no_holdout_leakage,
                compile_suite_floor,
            )
            floor_text = compile_suite_floor(train_tasks)
            assert_no_holdout_leakage(floor_text, holdout_tasks)
            if not floor_text.strip():
                console.print(
                    "[yellow]--compile-floor: no compilable constraints in the "
                    "train split; skipping floor probe.[/yellow]"
                )
            else:
                base_file = output_dir / "floor_baseline.txt"
                base_file.write_text(baseline_text, encoding="utf-8")
                plus_file = output_dir / "floor_baseline_plus.txt"
                plus_file.write_text(baseline_text + "\n\n" + floor_text, encoding="utf-8")
                floor_validator = ClosedLoopValidator(
                    installer=installer, runner=runner,
                    layer2_judge_factory=layer2_factory,
                    layer2_threshold=layer2_threshold, reps=gate_reps,
                    # Same noise-aware setting as the deploy gate below, so the
                    # floor's pass/fail is judged by the identical rule.
                    noise_aware=noise_aware_gate,
                )
                probe_suite = TaskSuite(
                    path=suite.path, sha256=suite.sha256, tasks=tuple(holdout_tasks)
                )
                probe = floor_validator.validate(ValidationInputs(
                    tool_name=section_name, suite=probe_suite,
                    baseline_artifact=base_file, evolved_artifact=plus_file,
                ))
                base_score = probe.baseline.pass_rate
                floor_score = probe.evolved.pass_rate
                for line in floor_comparison_lines(base_score, floor_score, len(holdout_tasks)):
                    console.print(f"[dim]{line}[/dim]")
                floor_probe = probe
                floor_probe_suite = probe_suite
                floor_text_for_deploy = floor_text
                floor_block = {
                    "floor_text": floor_text,
                    "baseline_score": base_score,
                    "floor_score": floor_score,
                    "floor_captured": floor_score - base_score,
                    "n_tasks": len(holdout_tasks),
                }

        # An unchanged section is the baseline, so any difference the deploy gate
        # measured would be noise. With no usable floor to deploy instead (not
        # requested, or compiled empty), reject before spending a closed-loop run.
        if candidate_unchanged and floor_probe is None:
            unchanged_reason = (
                "reflection_incomplete"
                if proposer.all_proposals_incomplete()
                else "unchanged_candidate"
            )
            if unchanged_reason == "reflection_incomplete":
                console.print(
                    f"[yellow]{proposer.incomplete_notice('--reflection-model')}[/yellow]"
                )
            else:
                console.print(
                    "[yellow]✗ Optimizer returned the baseline section unchanged — "
                    "nothing to deploy[/yellow]"
                )
            write_gate_decision(output_dir, {
                "schema_version": _GATE_SCHEMA_VERSION,
                "decision": "reject",
                "reason": unchanged_reason,
                "decision_signal": "closed_loop",
                "baseline_chars": baseline_chars,
                "evolved_chars": len(evolved_text),
                "elapsed_seconds": elapsed,
                "cost": COST_LEDGER.summary(),
                "run_inputs": run_inputs,
                **({"saturation_preflight": preflight_block} if preflight_block is not None else {}),
                "pr_created": _prompt_pr_block(create_pr_flag),
                "sentinel_failures": proposer.sentinel_failures,
                "reflection_proposals": proposer.reflection_counts(),
                "val_aggregate_scores": val_aggregate_scores,
                **({"val_signal_warning": val_warning} if val_warning is not None else {}),
                **section_payload,
            })
            if val_aggregate_scores is not None:
                append_search_telemetry(
                    resolve_ledger_root(output_dir),
                    artifact=section_name,
                    artifact_type="prompt_section",
                    val_scores=val_aggregate_scores,
                    best_idx=best_candidate_idx,
                    decision="reject",
                )
            print_skipped_output_notices(unchanged_reason, apply_in_place=apply)
            return {"decision": "reject", "reason": unchanged_reason}

        # --- Deploy gate: closed-loop baseline vs evolved on the holdout suite ---
        console.print(
            f"\n[bold]Deploy gate[/bold]: closed-loop on "
            f"{len(holdout_tasks)} holdout tasks"
        )
        holdout_suite = TaskSuite(
            path=suite.path, sha256=suite.sha256, tasks=tuple(holdout_tasks)
        )
        baseline_file = output_dir / "baseline_section.txt"
        evolved_file = output_dir / "evolved_section.txt"
        baseline_file.write_text(baseline_text, encoding="utf-8")
        evolved_file.write_text(evolved_text, encoding="utf-8")

        validator = ClosedLoopValidator(
            installer=installer,
            runner=runner,
            layer2_judge_factory=layer2_factory,
            layer2_threshold=layer2_threshold,
            reps=gate_reps,
            noise_aware=noise_aware_gate,
        )
        report = validator.validate(ValidationInputs(
            tool_name=section_name,
            suite=holdout_suite,
            baseline_artifact=baseline_file,
            evolved_artifact=evolved_file,
        ))
        # Floor fallback: the floor probe (when --compile-floor ran) scored
        # baseline-vs-baseline+floor on these SAME holdout tasks under the same
        # noise-aware rule, so probe.decision is the floor's verdict on the same
        # gate. The prompt deploy gate is no-regression, so a no-op evolved
        # (0W/0L) "passes" without improving — distinguish improved (net win)
        # from merely deployable so a winning floor preempts a no-op evolved.
        floor_clears = False
        if floor_block is not None and floor_probe is not None:
            # Guard the reuse: the probe must have scored the same holdout the
            # deploy gate just used, or probe.decision isn't a same-gate verdict.
            # Correctness guard (not a type-narrowing assert): the floor verdict
            # is only a same-gate verdict if the probe scored the same holdout
            # the deploy gate just used. Raise so it survives `python -O`.
            if (
                floor_probe_suite is None
                or floor_probe_suite.tasks != holdout_suite.tasks
            ):
                raise ValueError(
                    "floor probe scored a different task set than the deploy gate"
                )
            floor_clears = floor_probe.decision == "pass"
        # An unchanged section never ships itself, even on a noisy win; only a
        # clearing floor can deploy in its place.
        evolved_deployable = report.decision == "pass" and not candidate_unchanged
        evolved_improved = evolved_deployable and report.delta.n_wins > 0
        choice = resolve_floor_fallback(
            evolved_improved=evolved_improved,
            evolved_deployable=evolved_deployable,
            floor_clears=floor_clears,
        )
        deploy = choice in ("evolved", "floor")
        deployed_text = (
            baseline_text + "\n\n" + floor_text_for_deploy
            if choice == "floor"
            else evolved_text
        )
    except CostCeilingExceeded as exc:
        console.print(f"[red]✗ Cost ceiling exceeded: {exc}[/red]")
        preserved_fields = _preserve_candidate(output_dir, baseline_text, evolved_text)
        write_gate_decision(output_dir, {
            "schema_version": _GATE_SCHEMA_VERSION,
            "decision": "aborted",
            "reason": exc.reason,
            **({"unpriced_model": exc.model} if exc.reason == "unpriced_model" else {}),
            "decision_signal": "closed_loop",
            "cost": COST_LEDGER.summary(),
            "run_inputs": run_inputs,
            **({"saturation_preflight": preflight_block} if preflight_block is not None else {}),
            "pr_created": disabled_pr_block(),
            **section_payload,
            **preserved_fields,
        })
        return {"decision": "aborted", "reason": exc.reason}
    except (HermesProviderError, HermesHomeError) as exc:
        logger.error("Run stopped: %s", exc)
        try_write_provider_abort(
            exc, stage=stage, output_dir=output_dir, run_inputs=run_inputs, cost_key="cost",
            extra_fields={
                "decision_signal": "closed_loop",
                "pr_created": disabled_pr_block(),
                **({"saturation_preflight": preflight_block} if preflight_block is not None else {}),
                **section_payload,
                **_preserve_candidate(output_dir, baseline_text, evolved_text),
            },
        )
        raise
    except AgentRateLimited as exc:
        console.print(f"[red]✗ Agent backend rate-limited: {exc}[/red]")
        write_gate_decision(output_dir, {
            "schema_version": _GATE_SCHEMA_VERSION,
            "decision": "aborted",
            "reason": "agent_rate_limited",
            "decision_signal": "closed_loop",
            "cost": COST_LEDGER.summary(),
            "run_inputs": run_inputs,
            **({"saturation_preflight": preflight_block} if preflight_block is not None else {}),
            "pr_created": disabled_pr_block(),
            **section_payload,
        })
        return {"decision": "aborted", "reason": "agent_rate_limited"}

    pr_block = _prompt_pr_block(create_pr_flag)

    floor_deployed = choice == "floor"
    if floor_deployed:
        reason = "floor_fallback"
    elif deploy:
        reason = "passed"
    elif candidate_unchanged:
        reason = "unchanged_candidate"
    elif report.decision == "incomplete":
        reason = "cl_eval_incomplete"
    else:
        reason = "closed_loop_gate"
    aborted = reason == "cl_eval_incomplete"
    floor_fallback_block = None
    if floor_deployed:
        floor_fallback_block = {
            "floor_text": floor_text_for_deploy,
            "deployed_chars": len(deployed_text),
            "floor_growth_pct": (len(deployed_text) - baseline_chars) / max(1, baseline_chars),
            "baseline_pass_rate": floor_probe.baseline.pass_rate,
            "floor_pass_rate": floor_probe.evolved.pass_rate,
            "n_wins": floor_probe.delta.n_wins,
            "n_losses": floor_probe.delta.n_losses,
            # The evolved arm's gate verdict. On the prompt no-regression gate
            # this can be "pass" (a no-op evolved the floor preempted), so the
            # field is named neutrally — not "failed".
            "evolved_decision": report.decision,
        }
    routing = routing_summary(holdout_tasks, report)
    decision_payload = {
        "schema_version": _GATE_SCHEMA_VERSION,
        "decision": "deploy" if deploy else ("aborted" if aborted else "reject"),
        "reason": reason,
        "decision_signal": "closed_loop",
        **({"stage": "gate"} if aborted else {}),
        "baseline_chars": baseline_chars,
        "evolved_chars": len(evolved_text),
        "growth_pct": (len(evolved_text) - baseline_chars) / max(1, baseline_chars),
        "closed_loop": {
            "decision": report.decision,
            "decision_reasons": report.decision_reasons,
            "baseline_pass_rate": report.baseline.pass_rate,
            "evolved_pass_rate": report.evolved.pass_rate,
            "n_wins": report.delta.n_wins,
            "n_losses": report.delta.n_losses,
            "n_ties": report.delta.n_ties,
            "abstained_reps": {
                "baseline": sum(abstained_reps(t) for t in report.baseline.tasks),
                "evolved": sum(abstained_reps(t) for t in report.evolved.tasks),
            },
            "abstained_tasks": {
                "baseline": list(abstained_task_reps(report.baseline.tasks)),
                "evolved": list(abstained_task_reps(report.evolved.tasks)),
            },
            # Whether the noise-aware tolerance was requested; the applied
            # tolerance + within-noise neutralization land in decision_reasons.
            "noise_aware": noise_aware_gate,
        },
        "sentinel_failures": proposer.sentinel_failures,
        "reflection_proposals": proposer.reflection_counts(),
        "elapsed_seconds": elapsed,
        "cost": COST_LEDGER.summary(),
        "run_inputs": run_inputs,
        **({"saturation_preflight": preflight_block} if preflight_block is not None else {}),
        "pr_created": pr_block,
        # Persist the val distribution so the discrimination signal survives in
        # the run record (it was never stored historically). None on MIPROv2.
        "val_aggregate_scores": val_aggregate_scores,
        **({"constraint_floor": floor_block} if floor_block is not None else {}),
        **(
            {"deployed_artifact": "compiled_floor", "floor_fallback": floor_fallback_block}
            if floor_deployed else {}
        ),
        **({"val_signal_warning": val_warning} if val_warning is not None else {}),
        **({"routing": routing} if routing is not None else {}),
        **section_payload,
    }
    if not aborted:
        decision_payload["holdout_looks"] = record_holdout_looks(
            output_dir,
            surfaces={
                "closed_loop": (holdout_digest(task_holdout_rows(holdout_tasks)), len(holdout_tasks)),
            },
            artifact=section_name,
            artifact_type="prompt_section",
            decision=decision_payload["decision"],
        )
        for warning in prior_looks_warnings(decision_payload["holdout_looks"]):
            console.print(f"[yellow]⚠ {warning}[/yellow]")
    held: Optional[BaseException] = None
    deploy_block: Optional[dict[str, Any]] = None
    if deploy:
        deploy_block = deploy_target_block(
            unit="section",
            path=str(backend.deploy_target),
            read_sha256=backend.target_region_sha256,
        )
        (output_dir / "deployed_section.txt").write_text(deployed_text, encoding="utf-8")
        if apply:
            # Deploys to the real artifact via the source: hermes prompt_builder.py
            # constant, or the claude CLAUDE.md region (the only place the user's file is
            # written — distinct from install_candidate's throwaway validation target).
            held = attempt_deploy_write(
                deploy_block,
                writer="apply",
                against=str(backend.deploy_target),
                write=lambda: backend.deploy(section_name, deployed_text),
            )
        decision_payload["deploy_target"] = deploy_block
    gate_path = write_gate_decision(output_dir, decision_payload)
    console.print(f"  [dim]Gate decision logged to {gate_path}[/dim]")

    if aborted:
        abstained = decision_payload["closed_loop"]["abstained_tasks"]
        logger.error(
            "Run aborted: %s (gate): abstained reps leave the closed-loop verdict open; "
            "abstained tasks: baseline %s; evolved %s",
            reason,
            ", ".join(abstained["baseline"]) or "none",
            ", ".join(abstained["evolved"]) or "none",
        )
        console.print(
            f"[red]✗ Closed-loop gate could not decide ({report.decision}): "
            f"abstained reps leave the verdict open — not deploying[/red]"
        )
        _warn_uncaptured_cost()
        print_skipped_output_notices(reason, apply_in_place=apply, decision="aborted")
        return {"decision": "aborted", "reason": "cl_eval_incomplete"}

    if val_aggregate_scores is not None:
        append_search_telemetry(
            resolve_ledger_root(output_dir),
            artifact=section_name,
            artifact_type="prompt_section",
            val_scores=val_aggregate_scores,
            best_idx=best_candidate_idx,
            decision=decision_payload["decision"],
        )

    # Lineage + maintainer-local dossier (deployed == GEPA val-argmax here).
    if gepa_details is not None:
        lineage = build_lineage(
            gepa_details,
            extract_text=lambda c: _section_text_from_candidate(c, section_name),
            deployed_idx=best_candidate_idx,
            selection={"strategy": "val-argmax"},
            seed_text=baseline_text,
            live_baseline_text=baseline_text,
            suite_sha256=suite.sha256,
            decision=decision_payload["decision"],
        )
        if lineage is not None:
            (output_dir / LINEAGE_NAME).write_text(
                json.dumps(lineage, indent=2) + "\n", encoding="utf-8"
            )
            write_dossier(
                output_dir, lineage,
                shipped_text=deployed_text if choice == "floor" else None,
                decision=decision_payload["decision"],
            )

    _warn_uncaptured_cost()

    if not deploy:
        if candidate_unchanged:
            console.print(
                "[red]✗ Evolved section is unchanged from the baseline and the "
                "compiled floor did not clear the gate — not deploying[/red]"
            )
        else:
            console.print(
                f"[red]✗ Evolved section REJECTED by closed-loop gate "
                f"({report.decision}) — not deploying[/red]"
            )
        print_skipped_output_notices(reason, apply_in_place=apply)
        return {"decision": "reject", "reason": reason}

    if floor_deployed:
        lead = (
            "Evolved section is unchanged from the baseline"
            if candidate_unchanged
            else "Evolved section failed the gate"
        )
        console.print(
            f"[green]✓ {lead}, but the compiled FLOOR "
            f"cleared it (baseline {floor_probe.baseline.pass_rate:.2f} → "
            f"floor {floor_probe.evolved.pass_rate:.2f}, "
            f"{floor_probe.delta.n_wins}W/{floor_probe.delta.n_losses}L) — "
            f"deploying baseline + compiled floor[/green]"
        )
    else:
        console.print(
            f"[green]✓ Evolved section PASSED "
            f"(baseline {report.baseline.pass_rate:.2f} → "
            f"evolved {report.evolved.pass_rate:.2f}, "
            f"{report.delta.n_wins}W/{report.delta.n_losses}L)[/green]"
        )
    apply_checks = [
        c for c in (deploy_block or {}).get("checks", []) if c["writer"] == "apply"
    ]
    if apply_checks and apply_checks[0]["result"] == "matched":
        console.print(
            f"  [green]✓ Applied {section_name} to {backend.deploy_target}[/green]"
        )

    if held is not None:
        if isinstance(held, DeployRefused):
            held.run_dir = output_dir
        raise held
    return {
        "decision": "deploy",
        "reason": "floor_fallback" if floor_deployed else "passed",
        "deployed_artifact": "compiled_floor" if floor_deployed else "evolved",
        # Size of what actually shipped (floor or evolved); the gate_decision
        # record keeps evolved_chars as the GEPA candidate's size.
        "deployed_chars": len(deployed_text),
        "applied": apply,
    }


def _skills_src_option(ctx, param, value: Optional[Path]) -> Optional[Path]:
    if value is None:
        return None
    try:
        validate_skills_catalog(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    return value


def _agent_tools_option(ctx, param, value: Optional[str]) -> Optional[list[str]]:
    if value is None:
        return None
    tools = [t.strip() for t in value.split(",")]
    if not all(tools):
        raise click.BadParameter(f"empty tool name in {value!r}")
    return tools


@click.command()
@click.option("--section", "section_name", required=True,
              help="The section to evolve: a prompt_builder.py constant (hermes) or a "
                   "CLAUDE.md sentinel-region name (claude).")
@click.option("--target", default="hermes", type=click.Choice(["hermes", "claude"]),
              help="Which agent backend to evolve against (default hermes).")
@click.option("--hermes-repo", default=None,
              type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
              help="Path to your hermes-agent checkout (required for --target hermes).")
@click.option("--claude-md", default=None,
              type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
              help="Path to the CLAUDE.md whose evolve-region is seeded/deployed "
                   "(required for --target claude).")
@click.option("--tasks", "tasks_path", required=True,
              type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
              help="Path to a JSONL eval suite (e.g. suites/memory_guidance.jsonl).")
@click.option("--iterations", default=10, type=click.IntRange(min=1),
              help="GEPA max_full_evals (default 10).")
@click.option("--holdout-ratio", default=None, type=click.FloatRange(0.0, 1.0),
              help="Fraction of tasks held out for the deploy gate (default 0.5; "
                   "ignored for a suite that pins `split`).")
@click.option("--seed", default=42, type=int,
              help="Split (unless the suite pins it) + GEPA seed.")
@click.option("--max-growth", default=0.2, type=float,
              help="Section length budget as a fraction over baseline (default 0.2).")
@click.option("--optimizer-model", default=None)
@click.option("--reflection-model", default=None)
@click.option("--eval-model", default=None, help="Judge model for Layer 2 content scoring.")
@click.option("--agent-model", default=None,
              help="Model the hermes -z agent runs as (deliberately weaker exposes more signal).")
@click.option("--layer2-threshold", default=0.7, type=click.FloatRange(0.0, 1.0),
              help="Min content-judge score for a save task to pass (default 0.7).")
@click.option("--task-timeout-seconds", default=None,
              type=click.IntRange(min=1),
              help="Per-agent-run timeout. Default: 120s (hermes) / 300s (claude).")
@click.option("--max-cost-usd", "--max-total-cost-usd", "max_total_cost_usd", default=150.0, type=float,
              help="Abort if cumulative spend exceeds this (default $150).")
@click.option("--allow-unpriced-models", is_flag=True, default=False,
              help="Run models litellm cannot price even under a cost ceiling; their calls "
                   "count as uncaptured and are not metered. Local endpoints never need this.")
@click.option("--fitness-reps", default=3, type=click.IntRange(min=1),
              help="Per-task agent runs during GEPA fitness scoring (default 3).")
@click.option("--gate-reps", default=5, type=click.IntRange(min=1),
              help="Per-task agent runs in the closed-loop deploy gate (default 5).")
@click.option("--gepa-minibatch-size", default=3, type=click.IntRange(min=1))
@click.option("--gepa-acceptance", default="improvement-or-equal",
              type=click.Choice(["improvement-or-equal", "strict-improvement"]))
@click.option("--skip-saturation-check", is_flag=True, default=False)
@click.option("--force-saturation-check", is_flag=True, default=False,
              help="Proceed even if the baseline looks saturated.")
@click.option("--compile-floor", is_flag=True, default=False,
              help="Before GEPA, behaviorally score baseline + a zero-LM compiled "
                   "constraint floor on the holdout (one extra CL pass). If the floor "
                   "nears the ceiling, search spend is likely unjustified.")
@click.option("--noise-aware-gate", is_flag=True, default=False,
              help="Apply A/A noise tolerances from <suite>.noise.json at the deploy "
                   "gate: per-task movements smaller than the measured flip are scored "
                   "as ties, and aggregate dips within the mean flip don't regress.")
@click.option("--apply", is_flag=True, default=False,
              help="On a passing gate, write the evolved section into prompt_builder.py.")
@click.option("--create-pr", "create_pr_flag", is_flag=True, default=False,
              help="(Deferred for prompt sections — recorded as skipped.)")
@click.option("--dry-run", is_flag=True, default=False,
              help="Exercise wiring without any LM/agent calls.")
@click.option("--output-dir", default=None,
              type=click.Path(file_okay=False, dir_okay=True, path_type=Path))
@click.option("--baseline-override-file", default=None,
              type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
              help="Start evolution from this text instead of the live section "
                   "(e.g. a weakened baseline to create headroom). The live file "
                   "is still backed up + restored; --apply writes the evolved text.")
@click.option("--skills-src", default=None,
              type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
              callback=_skills_src_option,
              help="Skill catalog (a dir of <skill>/SKILL.md) staged for every task that "
                   "doesn't name its own skills_src (--target claude only).")
@click.option("--saturation-ceiling", default=None, type=click.FloatRange(0.0, 1.0),
              help="Stop before GEPA when the baseline's pre-flight holdout score is at or "
                   "above this value (replaces the no-headroom threshold for the run). A "
                   "hard stop: it applies on a TTY and overrides --force-saturation-check.")
@click.option("--agent-tools", default=None, callback=_agent_tools_option,
              help="Comma-separated built-in tools the claude agent has (passed as "
                   "--tools), e.g. 'Skill'; Skill is added when a catalog is staged "
                   "(--target claude only; default: every built-in tool).")
def main(section_name, target, hermes_repo, claude_md, tasks_path, iterations,
         holdout_ratio, seed,
         max_growth, optimizer_model, reflection_model, eval_model, agent_model,
         layer2_threshold, task_timeout_seconds, max_total_cost_usd, allow_unpriced_models,
         fitness_reps, gate_reps,
         gepa_minibatch_size, gepa_acceptance, skip_saturation_check,
         force_saturation_check, compile_floor, noise_aware_gate, apply, create_pr_flag,
         dry_run, output_dir, baseline_override_file, saturation_ceiling, skills_src,
         agent_tools):
    """Evolve a system-prompt section via GEPA + closed-loop validation (Hermes or Claude Code)."""
    if target != "claude" and (skills_src is not None or agent_tools is not None):
        raise click.UsageError("--skills-src/--agent-tools need --target claude")
    if saturation_ceiling is not None and skip_saturation_check:
        raise click.UsageError(
            "--saturation-ceiling needs the saturation pre-flight; drop --skip-saturation-check"
        )
    try:
        result = evolve_prompt_section(
            section_name=section_name,
            hermes_repo=hermes_repo,
            tasks_path=tasks_path,
            target=target,
            claude_md=claude_md,
            iterations=iterations,
            holdout_ratio=holdout_ratio,
            seed=seed,
            max_growth=max_growth,
            optimizer_model=optimizer_model,
            reflection_model=reflection_model,
            eval_model=eval_model,
            agent_model=agent_model,
            layer2_threshold=layer2_threshold,
            task_timeout_seconds=task_timeout_seconds,
            max_total_cost_usd=max_total_cost_usd,
            allow_unpriced_models=allow_unpriced_models,
            fitness_reps=fitness_reps,
            gate_reps=gate_reps,
            gepa_minibatch_size=gepa_minibatch_size,
            gepa_acceptance=gepa_acceptance,
            skip_saturation_check=skip_saturation_check,
            force_saturation_check=force_saturation_check,
            compile_floor=compile_floor,
            noise_aware_gate=noise_aware_gate,
            apply=apply,
            create_pr_flag=create_pr_flag,
            dry_run=dry_run,
            output_dir=output_dir,
            baseline_override_file=baseline_override_file,
            skills_src=skills_src,
            agent_tools=agent_tools,
            saturation_ceiling=saturation_ceiling,
        )
    except (HermesHomeError, HermesProviderError) as exc:
        refused_home = isinstance(exc, HermesHomeError) or isinstance(exc.__cause__, HermesHomeError)
        title = "Hermes home" if refused_home else "Authentication"
        console.print(f"[red]✗ {title}: {escape(str(exc))}[/red]")
        sys.exit(2)
    except UnpricedModelRefused as exc:
        console.print(f"[red]✗ Unpriced model: {escape(str(exc))}[/red]")
        sys.exit(2)
    except DeployRefused as exc:
        message = render_refusal(
            exc,
            run_dir=exc.run_dir,
            kept=[
                Path("evolved_section.txt"),
                Path("baseline_section.txt"),
                Path("deployed_section.txt"),
            ],
        )
        console.print(Panel(escape(message), title="[bold]Deploy refused[/bold]", border_style="red"))
        sys.exit(EXIT_DEPLOY_TARGET_CHANGED)
    sys.exit(0 if result["decision"] in {"deploy", "dry_run"} else 1)


if __name__ == "__main__":
    main()
