"""Evolve a single tool description in an MCP manifest using DSPy + GEPA.

Usage:
    python -m evolution.tools.evolve_tool --tool search_files --manifest manifest.json
    python -m evolution.tools.evolve_tool --tool search_files --manifest manifest.json --apply
"""

from __future__ import annotations

import contextlib
import difflib
import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import click
import dspy
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

if TYPE_CHECKING:
    from evolution.validation.task import TaskSuite

from evolution.core.config import EvolutionConfig
from evolution.core import config as core_config
from evolution.core.auth_check import preflight as _preflight_lm_credentials
from evolution.core.abstention import abstained_task_reps
from evolution.core.saturation_check import (
    saturation_preflight,
    render_saturation_panel,
    interactive_confirm,
    is_non_interactive,
)
from evolution.core.cost_advisor import (
    find_cheaper_alternative as _find_cheaper_alternative,
    render_suggestion_panel as _render_cost_suggestion_panel,
)
from evolution.core.deploy_target import (
    EXIT_DEPLOY_TARGET_CHANGED,
    DeployRefused,
    DeployTargetLocked,
    attempt_deploy_write,
    deploy_target_block,
    record_check,
    record_pr_check,
    render_refusal,
)
from evolution.core.hermes_home import HermesHomeError
from evolution.core.hermes_provider import (
    HermesProviderError,
    instantiate_lm,
    resolve_default_lm,
    resolved_lms_dump,
)
from evolution.core.credentials import redact_new_credentials
from evolution.core.external_importers import HermesSessionImporter
from evolution.core.split_snapshot import SplitDriftError, accepted_drift_notice
from evolution.core.constraints import (
    ConstraintResult,
    ConstraintValidator,
    effective_absolute_char_ceiling,
    resolve_decision_rule,
)
from evolution.core.dataset_builder import (
    GROUPED_HOLDOUT_HINT,
    EvalDataset,
    SyntheticDatasetBuilder,
    cross_split_duplicate_prompts,
    cross_split_warning,
    holdout_group_index,
    holdout_group_warning,
    mined_split_of,
    split_examples,
    split_group_counts,
)
from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    CostCeilingExceeded,
    LMTimingCallback,
    UnpricedModelRefused,
    enforce_unpriced_model_policy,
    register_litellm_cost_callback,
    register_litellm_failure_callback,
)
from evolution.core.pr_automation import (
    EXIT_PR_FAILED,
    PRFailed,
    create_pr,
    disabled_pr_block,
    PRResult,
    find_git_root,
    pr_block_from_result,
    pr_failure,
    render_pr_failure,
)
from evolution.core.quality_gate import (
    QUALITY_GATE_PRESETS,
    _check_cl_primary_gate,
    append_cl_decision_fields,
    print_skipped_output_notices,
    resolve_proposer_mode,
    run_benchmark_hook,
    text_unchanged,
    try_write_provider_abort,
    write_artifact,
    write_cl_baseline_incomplete_abort,
    write_cost_ceiling_abort,
    write_gate_decision,
    write_holdout_incomplete_abort,
)
from evolution.core.run_inputs import build_run_inputs
from evolution.core.lineage import LINEAGE_NAME, build_lineage
from evolution.core.closed_loop_feedback import make_tool_manifest_writer
from evolution.core.deletion_report import build_deletion_report, console_summary
from evolution.core.regression_guard import run_regression_guard
from evolution.core.dossier import write_dossier
from evolution.core.search_telemetry import (
    append_search_telemetry,
    resolve_ledger_root,
)
from evolution.core.saturation_telemetry import record_saturation_telemetry
from evolution.core.power_report import (
    format_power_line,
    write_power_diagnostics,
)
from evolution.core.holdout_eval import HoldoutArm, HoldoutIncomplete, HoldoutRows, score_holdout_rows
from evolution.core.holdout_looks import (
    holdout_digest,
    prior_looks_warnings,
    record_holdout_looks,
    synthetic_holdout_rows,
    task_holdout_rows,
)
from evolution.core.stats import paired_bootstrap
from evolution.tools.hermes_source import HermesToolSource
from evolution.tools.neighbor_routing import (
    NeighborRowsMisaligned,
    chosen_tool_reader,
    format_neighbor_line,
    neighbor_routing_report,
    row_hash,
    unavailable_block,
)
from evolution.tools.session_mining import (
    HermesToolImporter,
    build_tool_dataset_from_sessions,
)
from evolution.tools.tool_judge import ToolJudge, make_tool_fitness_metric
from evolution.tools.tool_module import (
    ToolModule,
    _extract_description_from_sentinels,
)
from evolution.tools.tool_proposer import BudgetAwareToolProposer
from evolution.tools.tool_source import (
    ApplyStatus,
    SentinelParseError,
    ToolManifest,
    ToolSource,
    discover_tool_sources,
    selector_surface_sha256,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S",
)

logger = logging.getLogger(__name__)
console = Console()


def _description_from_predictor(predictor: Any, target_tool_name: str) -> str:
    """Read the sentinel-delimited region of a predictor's instructions.

    Used both by the knee-point parsimony measurement and by the metric's
    [BUDGET] reflection feedback so both axes track description length
    (not full rendered-manifest length).
    """
    instructions = predictor.signature.instructions or ""
    try:
        return _extract_description_from_sentinels(instructions, target_tool_name)
    except SentinelParseError as e:
        logging.getLogger(__name__).warning(
            "could not extract description from predictor instructions "
            "for target %r: %s; reporting empty for budget/parsimony purposes",
            target_tool_name, e,
        )
        return ""


def _candidate_description(candidate: Any, target_tool_name: str) -> str:
    """Pull the description text from a GEPA-built candidate module."""
    return _description_from_predictor(candidate.selector.predict, target_tool_name)


def _build_examples(eval_examples: list, *, for_module: bool) -> list[dspy.Example]:
    """Convert EvalExamples to dspy.Examples.

    `task_input`, `expected_behavior` and `source` are always populated so the
    metric and the neighbor-routing reader can read them. `for_module=True`
    flips the input field to `task` so the ToolModule.forward signature
    receives the right kwarg.
    """
    input_field = "task" if for_module else "task_input"
    out = []
    for ex in eval_examples:
        out.append(
            dspy.Example(
                task=ex.task_input,
                task_input=ex.task_input,
                expected_behavior=ex.expected_behavior,
                source=ex.source,
            ).with_inputs(input_field)
        )
    return out


def _dataset_payload(
    dataset: EvalDataset,
    *,
    dropped_tools: tuple[tuple[str, str], ...] = (),
    sessiondb_drops: Optional[dict[str, int]] = None,
) -> dict[str, Any]:
    sources: dict[str, int] = {}
    categories: dict[str, int] = {}
    for ex in dataset.all_examples:
        sources[ex.source] = sources.get(ex.source, 0) + 1
        categories[ex.category] = categories.get(ex.category, 0) + 1
    payload: dict[str, Any] = {
        "size_total": len(dataset.all_examples),
        "size_train": len(dataset.train),
        "size_val": len(dataset.val),
        "size_holdout": len(dataset.holdout),
        "sources": sources,
        "categories": categories,
        # Surface adapter-dropped tools (e.g., function-built schemas the
        # Hermes adapter couldn't parse statically). Empty list on the MCP
        # path. Serialized as a list of 2-lists for JSON compatibility.
        "dropped_tools": [list(pair) for pair in dropped_tools],
        "cross_split_duplicate_prompts": cross_split_duplicate_prompts(dataset),
    }
    if sessiondb_drops is not None:
        # Surface session-mining drop reasons (importer + judge stages) so an
        # auditor can see why N candidates became M examples. Pulled out as a
        # top-level field so calibration scripts don't have to know the
        # internal key set.
        payload["sessiondb_drops"] = dict(sessiondb_drops)
        payload["dropped_non_manifest_count"] = int(sessiondb_drops.get("non_manifest", 0))
    groups = split_group_counts(dataset)
    if groups is not None:
        payload["split_groups"] = groups
        payload["holdout_group_index"] = holdout_group_index(dataset)
    if dataset.rebuild_drift is not None:
        payload["rebuild_drift"] = dict(dataset.rebuild_drift)
    return payload


def _compute_win_loss(
    baseline_per_example: list[float],
    evolved_per_example: list[float],
) -> dict[str, Any]:
    deltas = [e - b for b, e in zip(baseline_per_example, evolved_per_example)]
    return {
        "n_wins": sum(1 for d in deltas if d > 0),
        "n_losses": sum(1 for d in deltas if d < 0),
        "n_ties": sum(1 for d in deltas if d == 0),
        "worst_regression": min(deltas) if deltas else 0.0,
        "worst_improvement": max(deltas) if deltas else 0.0,
    }


def _deferred_knee_point_payload(
    *, best_idx: int, val_score: float, body_chars: int,
) -> dict[str, Any]:
    """Payload for the val-best path that defers to GEPA's best_idx.

    Mirrors evolve_skill's deferred payload. `band_roster` stays a list so
    downstream calibration scripts that access it via
    ``.get("band_roster", [])`` keep working.
    """
    return {
        "applied": False,
        "fallback": "gepa_default",
        "picked_idx": best_idx,
        "gepa_default_idx": best_idx,
        "picked_val_score": val_score,
        "picked_body_chars": body_chars,
        "gepa_default_body_chars": body_chars,
        "band_roster": [],
    }


def _holdout_evaluate_with_metric(
    module: dspy.Module,
    holdout_examples: list,
    metric,
    lm,
    *,
    manifest: ToolManifest,
    label: Optional[str] = None,
) -> HoldoutRows:
    """Score `module` on the holdout, recording each row's chosen tool beside its score."""
    return score_holdout_rows(
        module, holdout_examples, metric, lm,
        on_unscored="raise", detail=chosen_tool_reader(manifest), label=label,
    )


def _neighbor_routing_block(
    dataset: EvalDataset,
    baseline_choices: Optional[list[Any]],
    evolved_choices: Optional[list[Any]],
    *,
    manifest: ToolManifest,
    target: str,
) -> dict[str, Any]:
    """The report-only neighbor_routing block, or an unavailable block saying why there is none."""
    if baseline_choices is None or evolved_choices is None:
        logger.warning("Neighbor routing unavailable: no per-row tool choices recorded.")
        return unavailable_block("choices_unavailable", target=target)
    try:
        holdout = dataset.holdout
        return neighbor_routing_report(
            [ex.expected_behavior for ex in holdout],
            [row_hash(ex.task_input, ex.expected_behavior, ex.source) for ex in holdout],
            baseline_choices,
            evolved_choices,
            manifest=manifest,
            target=target,
            label_source=",".join(sorted({ex.source for ex in holdout})),
        )
    except NeighborRowsMisaligned as exc:
        logger.error("Neighbor routing rows misaligned: %s", exc)
        return unavailable_block("misaligned_rows", target=target)
    except Exception:
        logger.exception("Neighbor routing report failed; recording it unavailable.")
        return unavailable_block("report_error", target=target)


def _emit_patch(baseline_text: str, evolved_text: str, path: Path) -> str:
    """Return a unified diff of (baseline -> evolved) labelled with `path`."""
    label = str(path)
    diff_lines = difflib.unified_diff(
        baseline_text.splitlines(keepends=True),
        evolved_text.splitlines(keepends=True),
        fromfile=f"a/{label}",
        tofile=f"b/{label}",
    )
    return "".join(diff_lines)


def _resolve_source(manifest_path: Path) -> ToolSource:
    """Pick the first ToolSource adapter that claims support for ``manifest_path``.

    Discovery returns adapters per directory; we hand each its own dir
    (the file's parent when path is a file, the path itself when it's a
    directory) so each adapter has a stable root.
    """
    root = manifest_path.parent if manifest_path.is_file() else manifest_path
    sources = discover_tool_sources([root])
    for source in sources:
        if source.supports(manifest_path):
            return source
    raise ValueError(
        f"no ToolSource supports {manifest_path}; "
        f"expected a .json file (MCP manifest) or a directory of .py files (Hermes tools)"
    )


def _locked_hermes_apply(
    source: HermesToolSource,
    manifest: ToolManifest,
    manifest_path: Path,
    tool_name: str,
    new_description: str,
    *,
    expected_sha256: str,
) -> ApplyStatus:
    """Apply under the closed-loop validator's lock on the target's directory.

    Another run's validator splices candidates into the same live file and
    byte-restores it afterwards, which would silently revert this write.
    """
    from evolution.validation.validator import ConcurrentRunError, exclusive_target_lock

    lock_dir = manifest.find_tool(tool_name).source_location[0].resolve().parent
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(exclusive_target_lock(lock_dir))
        except ConcurrentRunError as exc:
            raise DeployTargetLocked(
                writer="apply",
                target=str(manifest_path),
                unit="selector_surface",
                detail=str(exc),
            ) from exc
        return source.apply_evolved(
            manifest_path, tool_name, new_description, expected_sha256=expected_sha256
        )


def _build_closed_loop_validator_tool(
    *,
    tool_name: str,
    hermes_repo: Path,
    agent_model: Optional[str],
    agent_timeout_seconds: Optional[int],
    reps: int = 1,
):
    """A ``ClosedLoopValidator`` that splices descriptions into the live Hermes
    tool file and runs ``hermes -z``. The feedback cache uses one rep; the
    regression guard uses ``--regression-guard-reps``."""
    from evolution.validation.artifact_installer import (
        HermesToolDescriptionInstaller,
    )
    from evolution.validation.hermes_runner import HermesAgentRunner
    from evolution.validation.validator import ClosedLoopValidator

    installer = HermesToolDescriptionInstaller(
        hermes_repo=hermes_repo, tool_name=tool_name
    )
    runner_kwargs: dict = {"model": agent_model}
    if agent_timeout_seconds is not None:
        runner_kwargs["timeout_seconds"] = agent_timeout_seconds
    runner = HermesAgentRunner(**runner_kwargs)
    return ClosedLoopValidator(installer=installer, runner=runner, reps=reps)


def _maybe_build_closed_loop_cache(
    *,
    tool_name: str,
    baseline_description: str,
    suite_path: Optional[Path],
    hermes_repo: Optional[Path],
    saturation_threshold: float,
    min_iters: int,
    window_size: int,
    gate_mode: str = "sampled",
    agent_model: Optional[str] = None,
    agent_timeout_seconds: Optional[int] = None,
    suite: Optional[TaskSuite] = None,
):
    """Build a ClosedLoopFeedbackCache when the user opted in, else None.

    Local imports keep the validation stack out of the cold path — this
    module's tests + CLI smoke don't need the hermes_runner / validator
    imports unless the flag was set. ``suite`` is the run's already-loaded
    suite; without it the suite is read from ``suite_path``.
    """
    if suite_path is None:
        return None
    if hermes_repo is None:
        # main() guards this; assert in case evolve() is called from code
        # bypassing the CLI.
        raise ValueError(
            "closed_loop_suite_path set without closed_loop_hermes_repo"
        )
    from evolution.core.closed_loop_feedback import ClosedLoopFeedbackCache
    from evolution.validation.task import TaskSuite

    validator = _build_closed_loop_validator_tool(
        tool_name=tool_name,
        hermes_repo=hermes_repo,
        agent_model=agent_model,
        agent_timeout_seconds=agent_timeout_seconds,
    )
    if suite is None:
        suite = TaskSuite.from_jsonl(suite_path)
    return ClosedLoopFeedbackCache(
        validator=validator,
        suite=suite,
        artifact_name=tool_name,
        baseline_artifact_text=baseline_description,
        saturation_threshold=saturation_threshold,
        min_iters=min_iters,
        window_size=window_size,
        gate_mode=gate_mode,
    )


def _load_behavioral_examples_from_suite(
    suite_path: Path, *, suite: Optional[TaskSuite] = None
) -> list:
    """Build behavioral dspy.Examples from the run's loaded ``suite``, or from
    ``suite_path`` when none is given. Local-import path so the validation
    stack isn't pulled in unless the user opted in."""
    from evolution.core.behavioral_example import build_behavioral_examples
    from evolution.validation.task import TaskSuite

    return build_behavioral_examples(suite if suite is not None else TaskSuite.from_jsonl(suite_path))


def _manifest_to_dict(manifest: ToolManifest) -> dict[str, Any]:
    """Serialize a ToolManifest back to MCP-list_tools shape (plus metadata)."""
    out: dict[str, Any] = {
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.input_schema,
            }
            for t in manifest.tools
        ],
    }
    if manifest.confusable_neighbors:
        out["_evolution_metadata"] = {
            "confusable_neighbors": dict(manifest.confusable_neighbors),
        }
    return out


def _manifest_text(manifest: ToolManifest) -> str:
    return json.dumps(_manifest_to_dict(manifest), indent=2) + "\n"


def _preserve_candidate(
    output_dir: Path,
    manifest: ToolManifest,
    tool_name: str,
    baseline_description: str,
    evolved_description: Optional[str],
) -> dict[str, Any]:
    """Save the optimized description, with new credentials redacted, for an aborted run.

    Only a description that differs from the baseline is written, so a stale
    ``evolved_FAILED.json`` is never overwritten by an unchanged run.
    Returns ``{"candidate_preserved": False}``, or ``{"candidate_preserved":
    True, "candidate_sha256": <hash of this write>}``.
    """
    failed_path = output_dir / "evolved_FAILED.json"
    try:
        if evolved_description is None or text_unchanged(
            baseline_description, evolved_description,
        ):
            return {"candidate_preserved": False}
        failed_manifest = manifest.replace_description(
            tool_name,
            redact_new_credentials(evolved_description, baseline_description),
        )
        digest = write_artifact(failed_path, _manifest_text(failed_manifest))
    except Exception as write_err:
        logger.warning(
            "Could not save %s: %s: %s",
            failed_path, type(write_err).__name__, write_err,
        )
        return {"candidate_preserved": False}
    console.print(f"  Saved optimized candidate to {failed_path}")
    return {"candidate_preserved": True, "candidate_sha256": digest}


def evolve(
    tool_name: str,
    manifest_path: Path,
    *,
    iterations: int = 5,
    fitness_profile: str = "balanced",
    quality_gate: str = "default",
    max_absolute_chars: Optional[int] = None,
    apply: bool = False,
    patch: bool = False,
    seed: int = 42,
    accept_split_drift: bool = False,
    eval_source: str = "synthetic",
    eval_dataset_size: int = 150,
    holdout_ratio: float = 0.5,
    enable_confusable_bucket: bool = False,
    dry_run: bool = False,
    output_dir: Optional[Path] = None,
    optimizer_model: Optional[str] = None,
    reflection_model: Optional[str] = None,
    eval_model: Optional[str] = None,
    max_total_cost_usd: Optional[float] = None,
    allow_unpriced_models: bool = False,
    benchmark_cmd: Optional[str] = None,
    benchmark_timeout_seconds: int = 600,
    closed_loop_suite_path: Optional[Path] = None,
    noise_aware_gate: bool = False,
    closed_loop_hermes_repo: Optional[Path] = None,
    closed_loop_saturation_threshold: float = 0.95,
    closed_loop_min_iters: int = 3,
    closed_loop_window_size: int = 8,
    closed_loop_mode: str = "feedback",
    closed_loop_in_valset: bool = False,
    closed_loop_agent_model: Optional[str] = None,
    closed_loop_task_timeout_seconds: Optional[int] = None,
    regression_guard: Optional[bool] = None,
    regression_guard_reps: int = 3,
    skip_preflight: bool = False,
    skip_cost_suggest: bool = False,
    skip_saturation_check: bool = False,
    force_saturation_check: bool = False,
    gepa_minibatch_size: int = 3,
    gepa_acceptance: str = "improvement-or-equal",
    create_pr_flag: bool = False,
    pr_base_branch: str = "main",
    pr_branch_prefix: str = "evolve/",
    pr_draft: bool = False,
    pr_allow_dirty: bool = False,
) -> dict[str, Any]:
    """Evolve one tool description inside a manifest.

    Returns a dict summary of the run (mirrors metrics.json).

    With ``create_pr_flag``, a failed PR raises ``PRFailed`` after every
    artifact and ``gate_decision.json`` are written; a refused deploy target
    raises ``DeployRefused``.
    """
    if pr_allow_dirty:
        warnings.warn(
            "evolve(pr_allow_dirty=...) is deprecated and has no effect",
            DeprecationWarning,
            stacklevel=2,
        )
    if regression_guard and closed_loop_suite_path is None:
        raise ValueError(
            "regression_guard requires closed_loop_suite_path: the guard re-runs "
            "that suite on the baseline and the candidate"
        )
    if regression_guard_reps < 1:
        raise ValueError(f"regression_guard_reps must be >= 1, got {regression_guard_reps}")
    if regression_guard is None:
        regression_guard = closed_loop_suite_path is not None
    # Absolute: downstream sources join relative paths against their root,
    # which here is ``manifest_path.parent`` and would double-prefix.
    manifest_path = Path(manifest_path).resolve()
    source = _resolve_source(manifest_path)
    manifest = source.find_manifest(manifest_path)
    if manifest is None:
        raise ValueError(
            f"ToolSource {source.name!r} accepted {manifest_path} via supports() "
            f"but find_manifest returned None"
        )
    target = manifest.find_tool(tool_name)
    baseline_description = target.description

    preset = QUALITY_GATE_PRESETS[quality_gate]
    if quality_gate == "off":
        logging.getLogger(__name__).warning(
            '--quality-gate off still enforces a regression check (mean ≥ 0). '
            'For "deploy if not significantly worse than baseline" semantics, '
            'use --quality-gate non-inferiority --inferiority-tolerance 0.02.'
        )
    resolved_abs = max_absolute_chars if max_absolute_chars is not None else preset["max_absolute_chars"]
    resolved_gate_mode = preset.get("gate_mode", "no_regression")
    resolved_tolerance = preset.get("inferiority_tolerance", 0.0)

    config = EvolutionConfig(
        iterations=iterations,
        optimizer_model=optimizer_model,
        reflection_model=reflection_model,
        eval_model=eval_model,
        judge_model=eval_model,
        seed=seed,
        growth_free_threshold=preset["growth_free_threshold"],
        growth_quality_slope=preset["growth_quality_slope"],
        max_absolute_chars=int(resolved_abs),
        gate_mode=resolved_gate_mode,
        inferiority_tolerance=float(resolved_tolerance),
        fitness_profile=fitness_profile,
        eval_dataset_size=eval_dataset_size,
        holdout_ratio=holdout_ratio,
        enable_confusable_bucket=enable_confusable_bucket,
        reflection_minibatch_size=gepa_minibatch_size,
        gepa_acceptance=gepa_acceptance.replace("-", "_"),
    )

    console.print(
        f"\n[bold cyan]Tool Description Self-Evolution[/bold cyan] — "
        f"Evolving tool: [bold]{tool_name}[/bold]\n"
    )
    console.print(f"  Manifest: {manifest_path}")
    console.print(f"  Tools in manifest: {len(manifest.tools)}")
    console.print(f"  Baseline description ({len(baseline_description)} chars): {baseline_description[:80]}…")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir is None:
        output_dir = Path("output") / "tools" / tool_name / timestamp
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_log_path = output_dir / "run.log"
    file_handler = logging.FileHandler(run_log_path)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y/%m/%d %H:%M:%S",
    ))
    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)
    evolved_description: Optional[str] = None
    run_inputs: Optional[dict] = None
    stage = "preflight"

    def _abort_run_inputs() -> dict[str, Any]:
        # The abort can fire before the deploy path has built run_inputs.
        return run_inputs or build_run_inputs(
            config=config,
            iterations=iterations,
            optimizer_model=optimizer_model,
            quality_gate_preset=quality_gate,
            eval_source=eval_source,
            gepa_acceptance=config.gepa_acceptance,
            create_pr=create_pr_flag,
            fitness_profile=fitness_profile,
            enable_confusable_bucket=config.enable_confusable_bucket,
            regression_guard=regression_guard if closed_loop_suite_path is not None else None,
            regression_guard_reps=regression_guard_reps if regression_guard else None,
        )

    try:
        try:
            register_litellm_failure_callback()
            register_litellm_cost_callback()
            COST_LEDGER.reset()
            COST_LEDGER.set_ceiling(max_total_cost_usd)
            console.print(f"  Run log: {run_log_path}")
            if max_total_cost_usd is not None:
                console.print(f"  Cost ceiling: ${max_total_cost_usd:.4f}")

            # Validate credentials before any LM work — dataset gen alone
            # can spend $0.50+ before we'd otherwise discover a stale token.
            # Resolve up front so the cost advisor below can reuse the same
            # ResolvedLM without re-walking config + auth.json.
            if not dry_run:
                _preflight_optimizer = resolve_default_lm(role="optimizer", explicit_model=optimizer_model)
                _preflight_eval = resolve_default_lm(role="eval", explicit_model=eval_model)
                _preflight_reflection = resolve_default_lm(
                    role="reflection", explicit_model=reflection_model or optimizer_model
                )
                enforce_unpriced_model_policy(
                    [(r.model, r.effective_api_base)
                     for r in (_preflight_optimizer, _preflight_eval, _preflight_reflection)],
                    ceiling_usd=max_total_cost_usd,
                    allow_unpriced=allow_unpriced_models,
                )
                if not skip_preflight:
                    _preflight_lm_credentials([_preflight_optimizer, _preflight_eval])
                # Cost advisor: only fire when the user inherited the eval
                # model from Hermes (eval_model is None) AND the resolver
                # returned a stock LM. Custom factory paths (Codex) route
                # to a closed ChatGPT-subscription endpoint where suggesting
                # "use openai/gpt-5-nano" implies a different auth setup
                # the user didn't opt in to.
                if (
                    not skip_cost_suggest
                    and eval_model is None
                    and _preflight_eval.lm_factory is None
                ):
                    _alt = _find_cheaper_alternative(_preflight_eval.model)
                    if _alt is not None:
                        console.print(_render_cost_suggestion_panel("eval", _alt))

            sessiondb_drops: Optional[dict[str, int]] = None
            if eval_source == "synthetic":
                console.print("\n[bold]Building tool-selection eval dataset[/bold] (synthetic, three buckets)")
                if dry_run:
                    # Synthetic dataset gen is itself an LM call; --dry-run skips it.
                    # The "would generate N" line mirrors the skill-path dry-run shape.
                    console.print(
                        f"\n[bold green]DRY RUN — would generate {config.eval_dataset_size} "
                        f"synthetic examples; skipping LM dataset gen + GEPA.[/bold green]"
                    )
                    return {"decision": "dry-run", "eval_source": "synthetic"}
                builder = SyntheticDatasetBuilder(config)
                raw_examples = builder.generate_tool_selection(
                    manifest=manifest,
                    target_tool=tool_name,
                    num_cases=config.eval_dataset_size,
                )
                dataset = split_examples(
                    raw_examples,
                    seed=config.seed,
                    train_ratio=config.train_ratio,
                    val_ratio=config.val_ratio,
                    holdout_ratio=config.holdout_ratio,
                )
            elif eval_source == "sessiondb":
                console.print(
                    "\n[bold]Building tool-selection eval dataset[/bold] (sessiondb, Hermes only)"
                )
                console.print(
                    "  [dim]Claude Code and Copilot logs don't carry tool-call data — only Hermes "
                    "session history (state.db) is mined.[/dim]"
                )
                if dry_run:
                    # Importer is free (no LM calls); judge is the LM-spending stage.
                    # Run only the importer so the operator sees real candidate counts
                    # and the per-invoked-tool distribution before paying for the judge.
                    candidates, importer_drops = HermesToolImporter.extract_candidates(
                        manifest=manifest,
                        limit=config.eval_dataset_size * 2,
                        split_of=mined_split_of(config.seed),
                    )
                    tool_counts: dict[str, int] = {}
                    for cand in candidates:
                        name = cand["invoked_tool"]
                        tool_counts[name] = tool_counts.get(name, 0) + 1
                    console.print(
                        f"\n[bold green]DRY RUN — importer surfaced {len(candidates)} candidates; "
                        f"skipping judge + GEPA.[/bold green]"
                    )
                    console.print(f"  Importer drops: {importer_drops}")
                    if tool_counts:
                        console.print(f"  Invoked-tool distribution: {tool_counts}")
                    return {
                        "decision": "dry-run",
                        "eval_source": "sessiondb",
                        "candidate_count": len(candidates),
                        "importer_drops": importer_drops,
                        "invoked_tool_distribution": tool_counts,
                    }
                try:
                    dataset, sessiondb_drops = build_tool_dataset_from_sessions(
                        manifest=manifest,
                        target_tool=tool_name,
                        output_path=Path("datasets") / "tools" / tool_name,
                        model=eval_model,
                        max_examples=config.eval_dataset_size,
                        seed=config.seed,
                        accept_split_drift=accept_split_drift,
                    )
                except SplitDriftError as exc:
                    logger.error("Mined split drift stopped the run: %s", exc)
                    console.print(f"[red]✗ {escape(str(exc))}[/red]")
                    sys.exit(1)
                if dataset.rebuild_drift is not None and dataset.rebuild_drift["accepted"]:
                    notice = accepted_drift_notice(dataset.rebuild_drift)
                    logger.warning("%s", notice)
                    console.print(f"[yellow]{notice}[/yellow]")
                non_manifest = sessiondb_drops.get("non_manifest", 0)
                if non_manifest:
                    console.print(
                        f"  [yellow]Dropped {non_manifest} session invocations of tools "
                        f"not in this manifest.[/yellow]"
                    )
                if not dataset.all_examples:
                    breakdown = ", ".join(f"{k}={v}" for k, v in sessiondb_drops.items() if v)
                    if breakdown:
                        cause = f"Drop breakdown: {breakdown}."
                    else:
                        cause = (
                            "No Hermes sessions were mined from "
                            f"{escape(str(HermesSessionImporter.state_db()))}."
                        )
                    console.print(
                        f"[red]✗ Session mining produced 0 usable examples. {cause} "
                        "Try --eval-source synthetic.[/red]"
                    )
                    sys.exit(1)
            else:
                raise ValueError(f"unknown eval_source: {eval_source!r}")

            console.print(
                f"  Generated {len(dataset.all_examples)} examples — "
                f"{len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout"
            )
            group_warning = holdout_group_warning(dataset, config.min_holdout_groups)
            if group_warning is not None:
                console.print(f"[yellow]⚠ {group_warning}[/yellow]")
            split_warning = cross_split_warning(dataset)
            if split_warning is not None:
                console.print(f"[yellow]⚠ {split_warning}[/yellow]")

            if len(dataset.holdout) < config.min_holdout_size:
                hint = GROUPED_HOLDOUT_HINT if split_group_counts(dataset) is not None else ""
                console.print(
                    f"[red]✗ Holdout has only {len(dataset.holdout)} examples; need ≥{config.min_holdout_size} "
                    f"to gate on improvement signal. Increase eval_dataset_size or holdout_ratio.{hint}[/red]"
                )
                sys.exit(1)

            # GEPA.compile swaps an empty valset for the trainset, which would
            # select candidates on the rows they were trained on.
            if not dataset.val and split_group_counts(dataset) is not None:
                console.print(
                    "[red]✗ Validation split is empty: mined rows are split by conversation "
                    "and none landed in val. Mine more sessions.[/red]"
                )
                sys.exit(1)

            # Guard: GEPA's reflective batch sampler asserts
            # len(trainset) >= reflection_minibatch_size mid-optimization
            # (gepa/strategies/batch_sampler.py). Catch the misconfiguration
            # at startup with an actionable message instead.
            if config.reflection_minibatch_size > len(dataset.train):
                console.print(
                    f"[red]✗ --gepa-minibatch-size={config.reflection_minibatch_size} "
                    f"exceeds trainset size {len(dataset.train)}. Pick a value ≤ "
                    f"{len(dataset.train)} or increase --eval-dataset-size.[/red]"
                )
                sys.exit(1)

            console.print("\n[bold]Validating baseline description[/bold]")
            validator = ConstraintValidator(config)
            baseline_constraints = validator.validate_static(baseline_description, "tool_description")
            for c in baseline_constraints:
                icon = "✓" if c.passed else "✗"
                color = "green" if c.passed else "red"
                console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
            if not all(c.passed for c in baseline_constraints):
                console.print("[yellow]⚠ Baseline description has constraint violations — proceeding anyway[/yellow]")

            _eval_lm = resolve_default_lm(role="eval", explicit_model=eval_model)
            lm = instantiate_lm(_eval_lm, request_timeout=60, num_retries=5)
            dspy.configure(
                lm=lm,
                warn_on_type_mismatch=False,
                callbacks=[LMTimingCallback()],
            )

            judge = ToolJudge(config)
            # In modes that route behavioral examples through the metric for
            # selection-affecting scoring, the saturation gate would defeat
            # the purpose — every novel candidate must score every time.
            cache_gate_mode = (
                "always" if closed_loop_mode in ("trainset", "both") else "sampled"
            )
            closed_loop_suite = None
            if closed_loop_suite_path is not None:
                from evolution.validation.task import TaskSuite

                closed_loop_suite = TaskSuite.from_jsonl(closed_loop_suite_path)
            closed_loop_cache = _maybe_build_closed_loop_cache(
                tool_name=tool_name,
                baseline_description=baseline_description,
                suite_path=closed_loop_suite_path,
                suite=closed_loop_suite,
                hermes_repo=closed_loop_hermes_repo,
                saturation_threshold=closed_loop_saturation_threshold,
                min_iters=closed_loop_min_iters,
                window_size=closed_loop_window_size,
                gate_mode=cache_gate_mode,
                agent_model=closed_loop_agent_model,
                agent_timeout_seconds=closed_loop_task_timeout_seconds,
            )
            metric = make_tool_fitness_metric(
                judge=judge,
                baseline_description=baseline_description,
                manifest=manifest,
                target_tool_name=tool_name,
                max_growth=config.growth_free_threshold,
                text_extractor=lambda predictor: _description_from_predictor(predictor, tool_name),
                closed_loop_cache=closed_loop_cache,
            )

            baseline_module = ToolModule(
                target_tool_name=tool_name,
                manifest=manifest,
                target_description=baseline_description,
            )

            proposer_mode = resolve_proposer_mode(config.fitness_profile)
            proposer = BudgetAwareToolProposer(
                target_tool_name=tool_name,
                manifest=manifest,
                target_description=baseline_description,
                baseline_chars=len(baseline_description),
                max_growth=config.bap_max_growth,
            )

            trainset = _build_examples(dataset.train, for_module=True)
            valset = _build_examples(dataset.val, for_module=True)

            # Behavioral-example injection: each closed-loop task becomes an
            # additional dspy.Example whose score contributes to GEPA's
            # sum(minibatch_scores) acceptance — behavioral wins can break
            # judge ties on saturated baselines.
            if closed_loop_mode in ("trainset", "both"):
                if closed_loop_suite_path is None:
                    raise ValueError(
                        f"--closed-loop-mode={closed_loop_mode} requires "
                        "--closed-loop-during-evolution to be set"
                    )
                behavioral_examples = _load_behavioral_examples_from_suite(
                    closed_loop_suite_path, suite=closed_loop_suite
                )
                trainset = trainset + behavioral_examples
                if closed_loop_in_valset:
                    valset = valset + behavioral_examples

            def _build_run_inputs() -> dict[str, Any]:
                return build_run_inputs(
                    config=config,
                    iterations=iterations,
                    optimizer_model=optimizer_model,
                    quality_gate_preset=quality_gate,
                    eval_source=eval_source,
                    gepa_acceptance=config.gepa_acceptance,
                    create_pr=create_pr_flag,
                    fitness_profile=fitness_profile,
                    enable_confusable_bucket=config.enable_confusable_bucket,
                    regression_guard=regression_guard if closed_loop_suite_path is not None else None,
                    regression_guard_reps=regression_guard_reps if regression_guard else None,
                )

            cached_baseline_holdout_per_example: Optional[list[float]] = None
            cached_baseline_holdout_choices: Optional[list[Any]] = None
            preflight_band: Optional[str] = None
            cached_baseline_cl_per_example: Optional[list[float]] = None
            preflight_holdout_score: Optional[float] = None
            preflight_cl_score: Optional[float] = None
            # None on the --no-saturation-check path, so the proceed-path
            # telemetry row below is skipped.
            sat_report = None
            if not skip_saturation_check:
                holdout_examples_for_preflight = _build_examples(
                    dataset.holdout, for_module=True
                )
                try:
                    sat_report = saturation_preflight(
                        baseline_module=baseline_module,
                        holdout_examples=holdout_examples_for_preflight,
                        metric=metric,
                        lm=lm,
                        closed_loop_cache=closed_loop_cache,
                        baseline_artifact_text=baseline_description,
                        suite_path=closed_loop_suite_path,
                        holdout_detail=chosen_tool_reader(manifest),
                    )
                except HoldoutIncomplete as exc:
                    write_holdout_incomplete_abort(
                        exc,
                        arm="baseline",
                        output_dir=output_dir,
                        run_inputs=_build_run_inputs(),
                        extra_fields={
                            "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                            "artifact_type": "tool_description",
                            "target_tool": tool_name,
                        },
                    )
                    return {"decision": "aborted", "reason": "holdout_incomplete"}
                # The band was computed without the abstained reps' verdicts (a fully abstained
                # task counts as a failure, a partly abstained one is scored on its remaining
                # reps), so it may read too high or too low and is not acted on.
                if sat_report.closed_loop_abstained:
                    write_cl_baseline_incomplete_abort(
                        sat_report,
                        output_dir=output_dir,
                        run_inputs=_build_run_inputs(),
                        extra_fields={
                            "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                            "artifact_type": "tool_description",
                            "target_tool": tool_name,
                        },
                    )
                    record_saturation_telemetry(
                        output_dir, sat_report, artifact=tool_name,
                        artifact_type="tool", proceeded=False,
                        abort_reason="cl_eval_incomplete",
                    )
                    print_skipped_output_notices(
                        "cl_eval_incomplete", apply_in_place=apply, emit_patch=patch,
                        decision="aborted",
                    )
                    return {"decision": "aborted", "reason": "cl_eval_incomplete"}
                if sat_report.band != "healthy":
                    render_saturation_panel(sat_report, console=console)
                    if not force_saturation_check:
                        if is_non_interactive():
                            console.print(
                                "[yellow]Non-interactive context; refusing to "
                                "proceed. Pass --force-saturation-check to "
                                "override.[/yellow]"
                            )
                            # Record the abort the gate archive never captured,
                            # then exit. Code 3 distinguishes "refused to run for
                            # lack of a TTY to confirm against" from clean
                            # success (0) or hard user errors (1). Lets a
                            # wrapping CI / cron / scheduled runner detect
                            # silent denial.
                            record_saturation_telemetry(
                                output_dir, sat_report, artifact=tool_name,
                                artifact_type="tool", proceeded=False,
                                abort_reason="non_interactive_deny",
                            )
                            sys.exit(3)
                        if not interactive_confirm():
                            console.print("[yellow]Aborted by user.[/yellow]")
                            record_saturation_telemetry(
                                output_dir, sat_report, artifact=tool_name,
                                artifact_type="tool", proceeded=False,
                                abort_reason="user_decline",
                            )
                            sys.exit(0)
                else:
                    render_saturation_panel(sat_report, console=console)
                cached_baseline_holdout_per_example = sat_report.holdout_per_example
                cached_baseline_holdout_choices = sat_report.holdout_details
                # Preserve preflight outputs for the deploy gate's CL-primary
                # path. None when --no-saturation-check was passed (sat_report
                # itself doesn't exist in that case; handled by initialization
                # to None above the preflight call).
                preflight_band = sat_report.band
                cached_baseline_cl_per_example = sat_report.closed_loop_per_example
                preflight_holdout_score = sat_report.holdout_score
                preflight_cl_score = sat_report.closed_loop_score
            # One proceed-path telemetry row per pre-flight that didn't abort,
            # written here (before GEPA) so it's captured regardless of any
            # later failure; the outcome joins back via run_id.
            if sat_report is not None:
                record_saturation_telemetry(
                    output_dir, sat_report, artifact=tool_name,
                    artifact_type="tool", proceeded=True,
                )

            console.print(f"\n[bold cyan]Running GEPA optimization (max_full_evals={iterations})[/bold cyan]\n")
            start_time = time.time()

            _reflection_lm = resolve_default_lm(
                role="reflection",
                explicit_model=reflection_model or optimizer_model,
            )
            reflection_lm = instantiate_lm(
                _reflection_lm,
                temperature=1.0,
                max_tokens=core_config.REFLECTION_MAX_TOKENS,
                cache=False,
                request_timeout=300,
                num_retries=2,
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
            optimized_module = optimizer.compile(
                baseline_module, trainset=trainset, valset=valset,
            )

            elapsed = time.time() - start_time
            console.print(f"\n  GEPA optimization completed in {elapsed:.1f}s")

            # Defer to GEPA's val-argmax (details.best_idx). Regenerated
            # calibration showed the epsilon-band selector picked GEPA's
            # default 10/10 across five epsilon modes; see
            # reports/calibration_findings.md Finding 3.
            knee_payload: dict[str, Any] = {
                "applied": False, "reason": "no_detailed_results",
            }
            # Captured for search telemetry; None on the MIPROv2 fallback path.
            val_aggregate_scores: Optional[list[float]] = None
            best_candidate_idx: Optional[int] = None
            gepa_details: Any = None
            if hasattr(optimized_module, "detailed_results"):
                details = optimized_module.detailed_results
                gepa_details = details
                val_aggregate_scores = [float(v) for v in details.val_aggregate_scores]
                best_candidate_idx = int(details.best_idx)
                evolved_description = _candidate_description(
                    details.candidates[details.best_idx], tool_name,
                )
                optimized_module = ToolModule(
                    target_tool_name=tool_name,
                    manifest=manifest,
                    target_description=evolved_description,
                )
                knee_payload = _deferred_knee_point_payload(
                    best_idx=details.best_idx,
                    val_score=float(details.val_aggregate_scores[details.best_idx]),
                    body_chars=len(evolved_description),
                )
                console.print(
                    f"\n[bold]Candidate selection[/bold]: GEPA val-argmax "
                    f"(candidate {details.best_idx}, val="
                    f"{details.val_aggregate_scores[details.best_idx]:.3f}, "
                    f"{len(evolved_description)} chars)"
                )
            else:
                evolved_description = optimized_module.description_text
            stage = "post_optimization"

            console.print("\n[bold]Validating evolved description (static checks)[/bold]")
            static_constraints = validator.validate_candidate_static(
                evolved_description, "tool_description", baseline=baseline_description,
            )
            static_pass = True
            for c in static_constraints:
                icon = "✓" if c.passed else "✗"
                color = "green" if c.passed else "red"
                console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
                if not c.passed:
                    static_pass = False

            run_inputs = _build_run_inputs()
            tool_payload_fields = {
                "artifact_type": "tool_description",
                "target_tool": tool_name,
                "manifest_neighbor_count": len(manifest.tools) - 1,
                "sentinel_failures": proposer.sentinel_failures,
                "reflection_proposals": proposer.reflection_counts(),
            }

            if not static_pass:
                console.print("[red]✗ Evolved description FAILED static constraints — not deploying[/red]")
                failed_path = output_dir / "evolved_FAILED.json"
                evolved_manifest = manifest.replace_description(
                    tool_name, redact_new_credentials(evolved_description, baseline_description),
                )
                failed_path.write_text(json.dumps(_manifest_to_dict(evolved_manifest), indent=2) + "\n")
                write_gate_decision(output_dir, {
                    "schema_version": "5",
                    "decision": "reject",
                    "reason": "static_constraint_failure",
                    "decision_signal": "synthetic",
                    "failed_constraints": [c.constraint_name for c in static_constraints if not c.passed],
                    "messages": [c.message for c in static_constraints if not c.passed],
                    "knee_point": knee_payload,
                    "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                    "run_inputs": run_inputs,
                    **tool_payload_fields,
                })
                console.print(f"  Saved failed variant to {failed_path}")
                return {"decision": "reject", "reason": "static_constraint_failure"}

            if text_unchanged(baseline_description, evolved_description):
                unchanged_reason = (
                    "reflection_incomplete"
                    if proposer.all_proposals_incomplete()
                    else "unchanged_candidate"
                )
                if unchanged_reason == "reflection_incomplete":
                    console.print(f"[yellow]{proposer.incomplete_notice()}[/yellow]")
                else:
                    console.print(
                        "[yellow]✗ Optimizer returned the baseline description unchanged — "
                        "nothing to deploy[/yellow]"
                    )
                write_gate_decision(output_dir, {
                    "schema_version": "5",
                    "decision": "reject",
                    "reason": unchanged_reason,
                    "decision_signal": "synthetic",
                    "baseline_chars": len(baseline_description),
                    "evolved_chars": len(evolved_description),
                    "val_aggregate_scores": val_aggregate_scores,
                    "knee_point": knee_payload,
                    "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                    "run_inputs": run_inputs,
                    "pr_created": disabled_pr_block(),
                    **tool_payload_fields,
                })
                if val_aggregate_scores is not None:
                    append_search_telemetry(
                        resolve_ledger_root(output_dir),
                        artifact=tool_name,
                        artifact_type="tool",
                        val_scores=val_aggregate_scores,
                        best_idx=best_candidate_idx,
                        decision="reject",
                    )
                print_skipped_output_notices(
                    unchanged_reason, apply_in_place=apply, emit_patch=patch,
                )
                return {"decision": "reject", "reason": unchanged_reason}

            console.print(
                f"\n[bold]Evaluating on holdout set ({len(dataset.holdout)} examples)[/bold]"
            )
            baseline_chars = len(baseline_description)
            evolved_chars = len(evolved_description)
            growth_pct = (evolved_chars - baseline_chars) / max(1, baseline_chars)

            holdout_examples = _build_examples(dataset.holdout, for_module=True)
            try:
                holdout_arm: HoldoutArm = "baseline"
                if cached_baseline_holdout_per_example is not None:
                    baseline_per_example = cached_baseline_holdout_per_example
                    avg_baseline = sum(baseline_per_example) / len(baseline_per_example)
                    baseline_choices = cached_baseline_holdout_choices
                else:
                    baseline_rows = _holdout_evaluate_with_metric(
                        baseline_module, holdout_examples, metric, lm,
                        manifest=manifest, label=holdout_arm,
                    )
                    avg_baseline, baseline_per_example = baseline_rows.mean, baseline_rows.per_example
                    baseline_choices = baseline_rows.details
                holdout_arm = "evolved"
                evolved_rows = _holdout_evaluate_with_metric(
                    optimized_module, holdout_examples, metric, lm,
                    manifest=manifest, label=holdout_arm,
                )
                avg_evolved, evolved_per_example = evolved_rows.mean, evolved_rows.per_example
                evolved_choices = evolved_rows.details
            except HoldoutIncomplete as exc:
                write_holdout_incomplete_abort(
                    exc,
                    arm=holdout_arm,
                    output_dir=output_dir,
                    run_inputs=_build_run_inputs(),
                    extra_fields={
                        "baseline_chars": baseline_chars,
                        "evolved_chars": evolved_chars,
                        "growth_pct": growth_pct,
                        "knee_point": knee_payload,
                        "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                        **tool_payload_fields,
                    },
                )
                failed_path = output_dir / "evolved_FAILED.json"
                evolved_manifest = manifest.replace_description(tool_name, evolved_description)
                try:
                    failed_path.write_text(json.dumps(_manifest_to_dict(evolved_manifest), indent=2) + "\n")
                except OSError as write_err:
                    logging.getLogger(__name__).warning("Could not save %s: %s", failed_path, write_err)
                else:
                    console.print(f"  Saved failed variant to {failed_path}")
                return {"decision": "aborted", "reason": "holdout_incomplete"}
            improvement = avg_evolved - avg_baseline

            # Decide which deploy-gate path applies. CL-primary fires when
            # the preflight saw weak_signal AND CL data is present. All
            # other cases (no preflight, healthy/no_headroom/uniform_failure
            # bands, missing CL data) use the synthetic-only path.
            use_cl_primary = (
                preflight_band == "weak_signal"
                and cached_baseline_cl_per_example is not None
                and len(cached_baseline_cl_per_example) > 0
                and closed_loop_cache is not None
            )

            # Noise floor (opt-in) for the CL-primary gain bar: the expected
            # spurious pass-count gain from the suite's A/A floor. 0.0 → the gate
            # is byte-identical to the legacy +1-task rule.
            cl_noise_floor_passes = 0.0
            cl_noise_missing_task_ids: list[str] = []
            cl_noise_ignored_reason: Optional[str] = None
            if (
                noise_aware_gate
                and closed_loop_suite is not None
                and closed_loop_cache is not None
            ):
                from evolution.validation.noise_calibration import (
                    load_noise_sidecar,
                    noise_floor_pass_count,
                    noise_sidecar_unusable_reason,
                    unmeasured_task_ids,
                )
                _sidecar = load_noise_sidecar(closed_loop_suite_path)
                if _sidecar is None:
                    cl_noise_ignored_reason = (
                        f"no {Path(closed_loop_suite_path).name}.noise.json sidecar"
                    )
                else:
                    cl_noise_ignored_reason = noise_sidecar_unusable_reason(
                        _sidecar,
                        suite_sha256=closed_loop_suite.sha256,
                        reps=closed_loop_cache.reps,
                        agent_model=closed_loop_cache.agent_model,
                    )
                if cl_noise_ignored_reason is None:
                    _gate_ids = [t.task_id for t in closed_loop_suite.tasks]
                    cl_noise_floor_passes = noise_floor_pass_count(_sidecar, task_ids=_gate_ids)
                    cl_noise_missing_task_ids = unmeasured_task_ids(_sidecar, _gate_ids)

            evolved_cl_report = None
            evolved_cl_per_example: Optional[list[float]] = None
            evolved_cl_errored_task_ids: list[str] = []
            evolved_cl_was_cached: bool = False
            cl_eval_cost_before: float = 0.0
            cl_eval_cost_usd: Optional[float] = None
            cl_constraint: Optional[ConstraintResult] = None

            if use_cl_primary:
                console.print(
                    "\n[bold]Evaluating evolved description on closed-loop suite[/bold] "
                    "(weak_signal band → CL-primary gate)"
                )
                cl_eval_cost_before = COST_LEDGER.summary()["total_cost_usd"]
                # Probe BEFORE force_run: a cache hit means the verdict reuses
                # the search-phase draw that selected this winner (winner's curse).
                evolved_cl_was_cached = closed_loop_cache.is_cached(evolved_description)
                try:
                    evolved_cl_report = closed_loop_cache.force_run(evolved_description)
                except Exception as exc:  # ValidatorError or downstream
                    cl_eval_cost_usd = COST_LEDGER.summary()["total_cost_usd"] - cl_eval_cost_before
                    console.print(
                        f"[red]✗ Evolved closed-loop eval failed: {exc}[/red] — writing aborted decision"
                    )
                    failed_path = output_dir / "evolved_FAILED.json"
                    evolved_manifest = manifest.replace_description(tool_name, evolved_description)
                    failed_path.write_text(json.dumps(_manifest_to_dict(evolved_manifest), indent=2) + "\n")
                    console.print(f"  Saved failed variant to {failed_path}")
                    write_gate_decision(output_dir, {
                        "schema_version": "5",
                        "decision": "aborted",
                        "reason": "cl_eval_failed",
                        "decision_signal": "closed_loop",
                        "cl_eval_exception": str(exc),
                        "evolved_cl_eval_cost_usd": cl_eval_cost_usd,
                        "band_trigger_score": {
                            "holdout": preflight_holdout_score,
                            "closed_loop": preflight_cl_score,
                        },
                        "validator_agent_model": closed_loop_agent_model,
                        "baseline_chars": baseline_chars,
                        "evolved_chars": evolved_chars,
                        "growth_pct": growth_pct,
                        "knee_point": knee_payload,
                        "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                        "run_inputs": run_inputs,
                        **tool_payload_fields,
                    })
                    return {"decision": "aborted", "reason": "cl_eval_failed"}
                cl_eval_cost_usd = COST_LEDGER.summary()["total_cost_usd"] - cl_eval_cost_before

                # Any abstained rep leaves a task incomplete, even when its
                # scored reps passed: a runner flake is not a quality verdict,
                # and the missing rep could have gone either way. Hard-fail
                # with a written diagnostic instead of scoring it.
                evolved_cl_errored_task_ids = list(
                    abstained_task_reps(evolved_cl_report.evolved.tasks)
                )
                evolved_cl_per_example = [
                    1.0 if t.passed else 0.0 for t in evolved_cl_report.evolved.tasks
                ]
                if evolved_cl_errored_task_ids:
                    console.print(
                        f"[red]✗ {len(evolved_cl_errored_task_ids)} evolved CL task(s) errored "
                        f"({', '.join(evolved_cl_errored_task_ids)}) — writing aborted decision[/red]"
                    )
                    failed_path = output_dir / "evolved_FAILED.json"
                    evolved_manifest = manifest.replace_description(tool_name, evolved_description)
                    failed_path.write_text(json.dumps(_manifest_to_dict(evolved_manifest), indent=2) + "\n")
                    console.print(f"  Saved failed variant to {failed_path}")
                    write_gate_decision(output_dir, {
                        "schema_version": "5",
                        "decision": "aborted",
                        "reason": "cl_eval_incomplete",
                        "decision_signal": "closed_loop",
                        "stage": "gate",
                        "evolved_closed_loop_errored_tasks": evolved_cl_errored_task_ids,
                        "baseline_closed_loop_errored_tasks": [],
                        "evolved_closed_loop_per_example": evolved_cl_per_example,
                        "baseline_closed_loop_per_example": cached_baseline_cl_per_example,
                        "evolved_cl_eval_cost_usd": cl_eval_cost_usd,
                        "band_trigger_score": {
                            "holdout": preflight_holdout_score,
                            "closed_loop": preflight_cl_score,
                        },
                        "validator_agent_model": closed_loop_agent_model,
                        "baseline_chars": baseline_chars,
                        "evolved_chars": evolved_chars,
                        "growth_pct": growth_pct,
                        "knee_point": knee_payload,
                        "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                        "run_inputs": run_inputs,
                        **tool_payload_fields,
                    })
                    print_skipped_output_notices(
                        "cl_eval_incomplete", apply_in_place=apply, emit_patch=patch,
                        decision="aborted",
                    )
                    return {"decision": "aborted", "reason": "cl_eval_incomplete"}

                baseline_cl_passes = int(sum(cached_baseline_cl_per_example))
                evolved_cl_passes = int(sum(evolved_cl_per_example))
                cl_constraint = _check_cl_primary_gate(
                    baseline_cl_passes=baseline_cl_passes,
                    evolved_cl_passes=evolved_cl_passes,
                    baseline_synth_mean=avg_baseline,
                    evolved_synth_mean=avg_evolved,
                    growth_pct=growth_pct,
                    noise_floor_passes=cl_noise_floor_passes,
                )
                icon = "✓" if cl_constraint.passed else "✗"
                color = "green" if cl_constraint.passed else "red"
                console.print(
                    f"  [{color}]{icon} cl_primary_gate[/{color}]: {cl_constraint.message}"
                )

            console.print("\n[bold]Validating growth against holdout improvement[/bold]")
            bootstrap = paired_bootstrap(
                baseline_per_example,
                evolved_per_example,
                confidence=config.bootstrap_confidence,
                n_resamples=config.bootstrap_n_resamples,
                seed=config.seed,
                groups=(
                    [ex.split_group for ex in dataset.holdout]
                    if split_group_counts(dataset) is not None else None
                ),
                min_groups=config.min_holdout_groups,
            )
            # Reported beside the decision, never fed into it: what this sample
            # size could not have detected is context for reading the verdict.
            power_path, power_payload = write_power_diagnostics(
                output_dir, baseline_per_example, evolved_per_example,
                confidence=config.bootstrap_confidence,
                # The resolved rule, not an assumption: the default
                # no_regression_only rule passes on the mean alone and never
                # consults the interval, so reporting its alpha would describe a
                # rule that did not run.
                decision_rule=(
                    "cl_constraint" if use_cl_primary
                    else resolve_decision_rule(config, growth_pct)
                ),
                n_groups=bootstrap.get("n_groups"),
                interval_available=bootstrap.get("interval_available", True),
            )
            if power_payload is not None:
                console.print(format_power_line(power_payload))
            if use_cl_primary:
                # CL-primary path: skip the synthetic growth_quality_gate
                # (it would always reject when synth is saturated and growth > 0).
                # But still enforce the absolute_char_ceiling — that's an
                # orthogonal wallpaper-protection backstop that must hold
                # regardless of which signal we're gating on.
                # cl_constraint was bound in the earlier `if use_cl_primary:` block;
                # the assert narrows Optional[ConstraintResult] so growth_constraints
                # types as list[ConstraintResult], not list[Optional[ConstraintResult]].
                assert cl_constraint is not None
                ceiling_constraint = validator._check_absolute_chars(
                    evolved_description, baseline_chars,
                )
                growth_constraints = [cl_constraint, ceiling_constraint]
            else:
                # Synthetic-only path (unchanged): growth_quality_gate runs both
                # the growth curve and the absolute-char ceiling internally.
                growth_constraints = validator.validate_growth_with_quality(
                    evolved_description, baseline_description, bootstrap,
                )
            growth_pass = True
            for c in growth_constraints:
                icon = "✓" if c.passed else "✗"
                color = "green" if c.passed else "red"
                console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
                if not c.passed:
                    growth_pass = False
            neighbor_block = _neighbor_routing_block(
                dataset, baseline_choices, evolved_choices, manifest=manifest, target=tool_name,
            )
            neighbor_style = "yellow" if neighbor_block.get("lost") else "dim"
            console.print(f"  [{neighbor_style}]{escape(format_neighbor_line(neighbor_block))}[/{neighbor_style}]")

            # Runs in every band, CL-primary included: that gate checks a net
            # pass-count gain, which can hide one lost task behind another win.
            regression_guard_block: Optional[dict[str, Any]] = None
            regression_guard_veto = False
            if regression_guard:
                regression_guard_block = {"ran": False, "reps": regression_guard_reps}
                if growth_pass:
                    guard_cost_before = COST_LEDGER.summary()["total_cost_usd"]
                    try:
                        guard_validator = _build_closed_loop_validator_tool(
                            tool_name=tool_name,
                            hermes_repo=closed_loop_hermes_repo,
                            agent_model=closed_loop_agent_model,
                            agent_timeout_seconds=closed_loop_task_timeout_seconds,
                            reps=regression_guard_reps,
                        )
                        regression_guard_block = run_regression_guard(
                            validator=guard_validator,
                            suite=closed_loop_suite,
                            artifact_name=tool_name,
                            baseline_text=baseline_description,
                            candidate_text=evolved_description,
                            reps=regression_guard_reps,
                            artifact_writer=make_tool_manifest_writer(tool_name),
                            artifact_suffix=".json",
                        )
                    except Exception as exc:
                        # Never deploy without a verdict; record why there is none.
                        console.print(
                            f"[red]✗ regression_guard failed: {exc}[/red] — writing aborted decision"
                        )
                        failed_path = output_dir / "evolved_FAILED.json"
                        evolved_manifest = manifest.replace_description(tool_name, evolved_description)
                        failed_path.write_text(json.dumps(_manifest_to_dict(evolved_manifest), indent=2) + "\n")
                        console.print(f"  Saved failed variant to {failed_path}")
                        write_gate_decision(output_dir, {
                            "schema_version": "5",
                            "decision": "aborted",
                            "reason": "regression_guard_failed",
                            "decision_signal": "closed_loop" if use_cl_primary else "synthetic",
                            "regression_guard_exception": f"{type(exc).__name__}: {exc}",
                            "regression_guard": {
                                "ran": False,
                                "reps": regression_guard_reps,
                                "artifact": "evolved",
                                "cost_usd": COST_LEDGER.summary()["total_cost_usd"]
                                - guard_cost_before,
                            },
                            "baseline_chars": baseline_chars,
                            "evolved_chars": evolved_chars,
                            "growth_pct": growth_pct,
                            "knee_point": knee_payload,
                            "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                            "run_inputs": run_inputs,
                            **tool_payload_fields,
                        })
                        return {"decision": "aborted", "reason": "regression_guard_failed"}
                    regression_guard_block["artifact"] = "evolved"
                    regression_guard_block["cost_usd"] = (
                        COST_LEDGER.summary()["total_cost_usd"] - guard_cost_before
                    )
                    vetoing = regression_guard_block["vetoing"]
                    guards = regression_guard_block["guards"]
                    undecided = regression_guard_block["undecided"]
                    inconclusive = regression_guard_block["inconclusive"]
                    if vetoing:
                        regression_guard_veto = True
                        growth_pass = False
                        console.print(
                            f"  [red]✗ regression_guard[/red]: the candidate failed every "
                            f"rep of {len(vetoing)} task(s) the baseline passes every rep: "
                            f"{', '.join(vetoing)}"
                        )
                    elif undecided:
                        logger.error(
                            "Run aborted: regression_guard_incomplete: abstained reps leave "
                            "a veto open on %d task(s): %s",
                            len(undecided), ", ".join(undecided),
                        )
                        console.print(
                            f"[red]✗ regression_guard: abstained reps leave a veto open on "
                            f"{len(undecided)} task(s): {', '.join(undecided)}[/red] — "
                            f"writing aborted decision"
                        )
                        failed_path = output_dir / "evolved_FAILED.json"
                        evolved_manifest = manifest.replace_description(
                            tool_name, redact_new_credentials(evolved_description, baseline_description),
                        )
                        failed_path.write_text(json.dumps(_manifest_to_dict(evolved_manifest), indent=2) + "\n")
                        console.print(f"  Saved failed variant to {failed_path}")
                        write_gate_decision(output_dir, {
                            "schema_version": "5",
                            "decision": "aborted",
                            "reason": "regression_guard_incomplete",
                            "decision_signal": "closed_loop" if use_cl_primary else "synthetic",
                            "regression_guard": regression_guard_block,
                            "baseline_chars": baseline_chars,
                            "evolved_chars": evolved_chars,
                            "growth_pct": growth_pct,
                            "knee_point": knee_payload,
                            "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                            "run_inputs": run_inputs,
                            **tool_payload_fields,
                        })
                        print_skipped_output_notices(
                            "regression_guard_incomplete", apply_in_place=apply, emit_patch=patch,
                            decision="aborted",
                        )
                        return {"decision": "aborted", "reason": "regression_guard_incomplete"}
                    elif not guards:
                        console.print(
                            f"  [yellow]⚠ regression_guard: no task passed every baseline rep "
                            f"({len(inconclusive)} inconclusive) — the guard did not test this "
                            f"candidate[/yellow]"
                        )
                    else:
                        note = f"; {len(inconclusive)} inconclusive" if inconclusive else ""
                        console.print(
                            f"  [green]✓ regression_guard[/green]: {len(guards)} guard task(s) "
                            f"held ({regression_guard_reps} reps){note}"
                        )

            # Write manifests before the hook so it can reference them via
            # $EVOLVED_PATH / $BASELINE_PATH.
            benchmark_block: Optional[dict[str, Any]] = None
            if growth_pass and benchmark_cmd is not None:
                evolved_manifest_for_hook = manifest.replace_description(tool_name, evolved_description)
                evolved_manifest_path = output_dir / "evolved_manifest.json"
                baseline_manifest_path = output_dir / "baseline_manifest.json"
                write_artifact(evolved_manifest_path, _manifest_text(evolved_manifest_for_hook))
                write_artifact(baseline_manifest_path, _manifest_text(manifest))
                benchmark_block = run_benchmark_hook(
                    benchmark_cmd,
                    timeout_seconds=benchmark_timeout_seconds,
                    evolved_path=evolved_manifest_path,
                    baseline_path=baseline_manifest_path,
                    output_dir=output_dir,
                    target_name=tool_name,
                    artifact_type="tool_description",
                )
                if not benchmark_block["passed"]:
                    growth_pass = False
                    evolved_manifest_path.unlink(missing_ok=True)
                    baseline_manifest_path.unlink(missing_ok=True)

            # baseline_chars / evolved_chars / growth_pct are bound earlier
            # (before the use_cl_primary branch) so the CL-primary path can
            # use them in its abort payloads. Don't recompute here.
            required_improvement = max(
                0.0,
                config.growth_quality_slope * (growth_pct - config.growth_free_threshold),
            )
            decision_rule_used = resolve_decision_rule(config, growth_pct)
            # Tool descriptions are mostly one paragraph, so compare sentence by
            # sentence; paragraph units would hide a dropped sentence.
            try:
                deletion_report = build_deletion_report(
                    baseline_description, evolved_description, prose_units="sentence",
                )
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "Could not build the deletion report (%s: %s); recording null.",
                    type(exc).__name__, exc,
                )
                deletion_report = None
            if growth_pass:
                decision_reason = "passed"
            elif regression_guard_veto:
                decision_reason = "regression_guard"
            elif benchmark_block is not None and not benchmark_block["passed"]:
                decision_reason = "benchmark_failed"
            else:
                decision_reason = "growth_quality_gate"
            decision_payload = {
                "schema_version": "5",
                "decision": "deploy" if growth_pass else "reject",
                "reason": decision_reason,
                "decision_signal": "closed_loop" if use_cl_primary else "synthetic",
                "decision_rule_used": decision_rule_used,
                "gate_mode": config.gate_mode,
                "inferiority_tolerance": config.inferiority_tolerance,
                "growth_pct": growth_pct,
                "required_improvement": required_improvement,
                "baseline_chars": baseline_chars,
                "evolved_chars": evolved_chars,
                "absolute_char_ceiling": config.max_absolute_chars,
                "effective_absolute_char_ceiling": effective_absolute_char_ceiling(
                    config.max_absolute_chars, baseline_chars,
                ),
                "growth_free_threshold": config.growth_free_threshold,
                "fitness_profile": config.fitness_profile,
                "proposer_mode": proposer_mode,
                "growth_quality_slope": config.growth_quality_slope,
                "baseline_per_example": baseline_per_example,
                "evolved_per_example": evolved_per_example,
                "avg_baseline": avg_baseline,
                "avg_evolved": avg_evolved,
                "bootstrap": bootstrap,
                "win_loss": _compute_win_loss(baseline_per_example, evolved_per_example),
                "neighbor_routing": neighbor_block,
                "failed_constraints": [c.constraint_name for c in growth_constraints if not c.passed],
                "messages": [c.message for c in growth_constraints if not c.passed],
                "knee_point": knee_payload,
                "dataset": _dataset_payload(dataset, dropped_tools=manifest.dropped_tools, sessiondb_drops=sessiondb_drops),
                "run_inputs": run_inputs,
                # Persist the val distribution so the discrimination signal
                # survives in the run record (never stored historically).
                "val_aggregate_scores": val_aggregate_scores,
                **tool_payload_fields,
                "deletion_report": deletion_report,
                **({"regression_guard": regression_guard_block}
                   if regression_guard_block is not None else {}),
            }
            if benchmark_block is not None:
                decision_payload["benchmark"] = benchmark_block
            if use_cl_primary:
                append_cl_decision_fields(
                    decision_payload,
                    baseline_cl_per_example=cached_baseline_cl_per_example,
                    evolved_cl_per_example=evolved_cl_per_example,
                    avg_baseline=avg_baseline,
                    avg_evolved=avg_evolved,
                    growth_pct=growth_pct,
                    cl_eval_cost_usd=cl_eval_cost_usd,
                    preflight_holdout_score=preflight_holdout_score,
                    preflight_cl_score=preflight_cl_score,
                    closed_loop_agent_model=closed_loop_agent_model,
                    noise_floor_passes=cl_noise_floor_passes,
                    evolved_cl_draw_provenance=(
                        "cache_hit_of_search_draw"
                        if evolved_cl_was_cached
                        else "fresh_gate_draw"
                    ),
                )
                if cl_noise_ignored_reason is not None:
                    decision_payload["noise_floor_ignored_reason"] = cl_noise_ignored_reason
                    console.print(
                        f"  [yellow]⚠ noise sidecar ignored ({cl_noise_ignored_reason}); "
                        "the CL-primary gate uses the +1 rule[/yellow]"
                    )
                if cl_noise_missing_task_ids:
                    decision_payload["noise_floor_missing_task_ids"] = cl_noise_missing_task_ids
                    console.print(
                        f"  [yellow]⚠ {len(cl_noise_missing_task_ids)} gate task(s) missing "
                        f"from the noise sidecar ({', '.join(cl_noise_missing_task_ids)}); "
                        "the noise bar counts only the tasks it measured[/yellow]"
                    )

            if not use_cl_primary and preflight_band is None:
                # User passed --no-saturation-check; record why CL-primary
                # didn't fire even though CL may be configured. Lets downstream
                # consumers distinguish 'preflight saw no weak_signal' from
                # 'preflight didn't run.'
                decision_payload["reason_synthetic"] = "preflight_skipped"

            # Compute evolved_manifest + persist baseline/evolved manifest
            # artifacts once on the deploy path. The PR hook, the patch
            # emitter, and the apply call all reference these.
            if growth_pass:
                evolved_manifest = manifest.replace_description(tool_name, evolved_description)
                evolved_manifest_path = output_dir / "evolved_manifest.json"
                evolved_sha256 = write_artifact(evolved_manifest_path, _manifest_text(evolved_manifest))
                baseline_sha256 = write_artifact(
                    output_dir / "baseline_manifest.json", _manifest_text(manifest)
                )

            holdout_surfaces: dict[str, tuple[str, int]] = {}
            if dataset.holdout:
                holdout_surfaces["synthetic"] = (
                    holdout_digest(synthetic_holdout_rows(dataset.holdout)),
                    len(dataset.holdout),
                )
            if use_cl_primary and closed_loop_suite is not None and closed_loop_suite.tasks:
                holdout_surfaces["closed_loop"] = (
                    holdout_digest(task_holdout_rows(closed_loop_suite.tasks)),
                    len(closed_loop_suite.tasks),
                )
            decision_payload["holdout_looks"] = record_holdout_looks(
                output_dir,
                surfaces=holdout_surfaces,
                artifact=tool_name,
                artifact_type="tool",
                decision=decision_payload["decision"],
            )
            for warning in prior_looks_warnings(decision_payload["holdout_looks"]):
                console.print(f"[yellow]⚠ {warning}[/yellow]")

            # PR automation and the --apply write both run BEFORE the single
            # gate_decision.json write, so their outcomes (pr_created,
            # deploy_target) land in it — calibration scripts grepping them
            # don't have to special-case a re-write or missing key.
            held: Optional[BaseException] = None
            pr_failed: Optional[PRFailed] = None
            pr_error: Optional[Exception] = None
            deploy_block: Optional[dict[str, Any]] = None
            if growth_pass:
                read_sha = selector_surface_sha256(manifest)
                deploy_block = deploy_target_block(
                    unit="selector_surface", path=str(manifest_path), read_sha256=read_sha
                )
            pr_created_block: dict[str, Any] = disabled_pr_block()
            if growth_pass and create_pr_flag:
                if isinstance(source, HermesToolSource):
                    pr_result = PRResult(
                        status="skipped",
                        reason=(
                            "pr_unsupported_source: Python *_SCHEMA sources span several "
                            "files; use --apply and open the PR by hand"
                        ),
                    )
                    record_check(
                        deploy_block,
                        writer="create_pr",
                        against=str(manifest_path),
                        found_sha256=None,
                        result="skipped",
                        reason="pr_unsupported_source",
                    )
                else:
                    pr_against = str(manifest_path)
                    try:
                        source_repo_root = find_git_root(manifest_path)
                        source_artifact_relpath = (
                            str(manifest_path.relative_to(source_repo_root))
                            if source_repo_root is not None
                            else str(manifest_path)
                        )
                        pr_against = f"origin/{pr_base_branch}:{source_artifact_relpath}"
                        pr_result = create_pr(
                            source_repo_root=source_repo_root,
                            source_artifact_relpath=source_artifact_relpath,
                            artifact_name=tool_name,
                            gate_decision=decision_payload,
                            metrics={
                                "baseline_mean": avg_baseline,
                                "evolved_mean": avg_evolved,
                                "delta": improvement,
                            },
                            base_branch=pr_base_branch,
                            branch_prefix=pr_branch_prefix,
                            draft=pr_draft,
                            console=console,
                            render_artifact=lambda base: source.render_evolved(
                                base,
                                tool_name,
                                evolved_description,
                                expected_sha256=read_sha,
                                writer="create_pr",
                                target=pr_against,
                            ),
                        )
                    except Exception as exc:
                        # create_pr returns a failed result for any error once
                        # its temporary worktree exists, so an exception here
                        # means nothing was pushed: record it, write the gate
                        # and the artifacts, then re-raise at the tail.
                        pr_error = exc
                        message = f"{type(exc).__name__}: {exc}"
                        pr_result = PRResult(status="failed", reason=message)
                        record_check(
                            deploy_block,
                            writer="create_pr",
                            against=pr_against,
                            found_sha256=None,
                            result="error",
                            reason=message,
                        )
                    else:
                        held = record_pr_check(
                            deploy_block, pr_result, against=pr_against, read_sha256=read_sha
                        )
                        pr_failed = pr_failure(pr_result, base_branch=pr_base_branch)
                pr_created_block = pr_block_from_result(pr_result)
            decision_payload["pr_created"] = pr_created_block

            if growth_pass:
                if apply:
                    if isinstance(source, HermesToolSource):
                        def write() -> ApplyStatus:
                            return _locked_hermes_apply(
                                source, manifest, manifest_path, tool_name,
                                evolved_description, expected_sha256=read_sha,
                            )
                    else:
                        def write() -> ApplyStatus:
                            return source.apply_evolved(
                                manifest_path, tool_name, evolved_description,
                                expected_sha256=read_sha,
                            )
                    held = held or attempt_deploy_write(
                        deploy_block, writer="apply", against=str(manifest_path), write=write,
                    )
                decision_payload["deploy_target"] = deploy_block

            gate_path = write_gate_decision(output_dir, decision_payload)
            console.print(f"  [dim]Gate decision logged to {gate_path}[/dim]")
            deletion_summary = console_summary(deletion_report) if deletion_report else None
            if deletion_summary:
                console.print(f"  [yellow]{deletion_summary}[/yellow]")
            if val_aggregate_scores is not None:
                append_search_telemetry(
                    resolve_ledger_root(output_dir),
                    artifact=tool_name,
                    artifact_type="tool",
                    val_scores=val_aggregate_scores,
                    best_idx=best_candidate_idx,
                    decision=decision_payload["decision"],
                )
            # Lineage + maintainer-local dossier (deployed == GEPA val-argmax).
            if gepa_details is not None:
                _lineage = build_lineage(
                    gepa_details,
                    extract_text=lambda c: _candidate_description(c, tool_name),
                    deployed_idx=best_candidate_idx,
                    selection={"strategy": "val-argmax"},
                    seed_text=baseline_description,
                    live_baseline_text=baseline_description,
                    suite_sha256=(
                        closed_loop_cache.suite_sha256 if closed_loop_cache is not None else ""
                    ),
                    decision=decision_payload["decision"],
                )
                if _lineage is not None:
                    (output_dir / LINEAGE_NAME).write_text(
                        json.dumps(_lineage, indent=2) + "\n", encoding="utf-8"
                    )
                    write_dossier(output_dir, _lineage, deletion_report,
                                  decision=decision_payload["decision"])
            if pr_created_block["status"] == "created":
                console.print(
                    f"  [green]✓ PR opened: {pr_created_block['url']}[/green]"
                )
            elif pr_created_block["status"] == "skipped":
                console.print(
                    f"  [yellow]PR automation skipped: "
                    f"{pr_created_block['reason']}[/yellow]"
                )

            if not growth_pass:
                console.print("[red]✗ Evolved description REJECTED by quality gate — not deploying[/red]")
                if use_cl_primary and not regression_guard_veto:
                    console.print(
                        f"[yellow]⚠ Evolution rejected: "
                        f"CL gain {decision_payload['cl_tasks_gained']} < "
                        f"required {decision_payload['cl_required_gain']}[/yellow]"
                    )
                evolved_manifest = manifest.replace_description(tool_name, evolved_description)
                failed_path = output_dir / "evolved_FAILED.json"
                failed_path.write_text(json.dumps(_manifest_to_dict(evolved_manifest), indent=2) + "\n")
                console.print(f"  Saved failed variant to {failed_path}")
                reject_reason = decision_payload.get("reason", "growth_quality_gate")
                print_skipped_output_notices(
                    reject_reason, apply_in_place=apply, emit_patch=patch,
                )
                return {"decision": "reject", "reason": reject_reason}

            table = Table(title="Tool Description Evolution Results")
            table.add_column("Metric", style="bold")
            table.add_column("Baseline", justify="right")
            table.add_column("Evolved", justify="right")
            table.add_column("Change", justify="right")
            # Under CL-primary, the gate verdict — not the synthetic delta —
            # decides the row color; the synthetic delta is informational.
            row_color = (
                ("green" if growth_pass else "yellow")
                if use_cl_primary
                else ("green" if improvement > 0 else "red")
            )
            table.add_row(
                "Holdout Score",
                f"{avg_baseline:.3f}",
                f"{avg_evolved:.3f}",
                f"[{row_color}]{improvement:+.3f}[/{row_color}]",
            )
            if use_cl_primary:
                baseline_cl = int(sum(cached_baseline_cl_per_example))
                evolved_cl = int(sum(evolved_cl_per_example))
                table.add_row(
                    "Closed-loop (behavioral)",
                    f"{baseline_cl} tasks",
                    f"{evolved_cl} tasks",
                    f"[{row_color}]{evolved_cl - baseline_cl:+d} tasks[/{row_color}]",
                )
            table.add_row(
                "Description Size",
                f"{baseline_chars:,} chars",
                f"{evolved_chars:,} chars",
                f"{evolved_chars - baseline_chars:+,} chars",
            )
            table.add_row("Time", "", f"{elapsed:.1f}s", "")
            console.print()
            console.print(table)

            metrics = {
                "tool_name": tool_name,
                "manifest_path": str(manifest_path),
                "timestamp": timestamp,
                "iterations": iterations,
                "optimizer_model": optimizer_model,
                "eval_model": eval_model,
                "resolved_lms": resolved_lms_dump(
                    optimizer=optimizer_model, eval_=eval_model
                ),
                "baseline_score": avg_baseline,
                "evolved_score": avg_evolved,
                "improvement": improvement,
                "baseline_chars": baseline_chars,
                "evolved_chars": evolved_chars,
                "train_examples": len(dataset.train),
                "val_examples": len(dataset.val),
                "holdout_examples": len(dataset.holdout),
                "elapsed_seconds": elapsed,
                "sentinel_failures": proposer.sentinel_failures,
                "baseline_sha256": baseline_sha256,
                "evolved_sha256": evolved_sha256,
                "cost": COST_LEDGER.summary(),
            }
            (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

            console.print(f"\n  Output saved to {output_dir}/")

            if patch:
                baseline_text = json.dumps(_manifest_to_dict(manifest), indent=2) + "\n"
                evolved_text = json.dumps(_manifest_to_dict(evolved_manifest), indent=2) + "\n"
                patch_text = _emit_patch(baseline_text, evolved_text, manifest_path)
                sys.stdout.write(patch_text)
                if patch_text and not patch_text.endswith("\n"):
                    sys.stdout.write("\n")

            apply_checks = [
                c for c in (deploy_block or {}).get("checks", []) if c["writer"] == "apply"
            ]
            if apply_checks and apply_checks[0]["result"] == "matched":
                console.print(f"  --apply: wrote evolved description to {manifest_path}")

            if use_cl_primary:
                console.print(
                    f"\n[bold green]✓ Evolution improved tool description "
                    f"(CL gained +{decision_payload['cl_tasks_gained']} tasks)[/bold green]"
                )
            elif improvement > 0:
                console.print(
                    f"\n[bold green]✓ Evolution improved tool description by "
                    f"{improvement:+.3f} ({improvement/max(0.001, avg_baseline)*100:+.1f}%)[/bold green]"
                )
            else:
                console.print(
                    f"\n[yellow]⚠ Evolution did not improve tool description (change: {improvement:+.3f})[/yellow]"
                )

            if pr_error is not None:
                raise pr_error
            held = held or pr_failed
            if held is not None:
                if isinstance(held, (DeployRefused, PRFailed)):
                    held.run_dir = output_dir
                raise held
            return metrics
        except (HermesHomeError, HermesProviderError) as exc:
            logger.error("Run stopped: %s", exc)
            try:
                abort_inputs = _abort_run_inputs()
            except Exception as err:
                abort_inputs = None
                logger.warning(
                    "Could not build run inputs for the abort record: %s: %s",
                    type(err).__name__, err,
                )
            preserved_fields = _preserve_candidate(
                output_dir, manifest, tool_name, baseline_description, evolved_description,
            )
            if abort_inputs is not None:
                try_write_provider_abort(
                    exc,
                    stage=stage,
                    output_dir=output_dir,
                    run_inputs=abort_inputs,
                    extra_fields={
                        "artifact_type": "tool_description",
                        "target_tool": tool_name,
                        **preserved_fields,
                    },
                )
            raise
        except UnpricedModelRefused as exc:
            logger.error("Run stopped: %s", exc)
            raise
        except CostCeilingExceeded as exc:
            preserved_fields = _preserve_candidate(
                output_dir, manifest, tool_name, baseline_description, evolved_description,
            )
            write_cost_ceiling_abort(
                exc,
                output_dir=output_dir,
                run_inputs=_abort_run_inputs(),
                extra_fields={
                    "artifact_type": "tool_description",
                    "target_tool": tool_name,
                    **preserved_fields,
                },
                schema_version="5",
            )
            return {"decision": "aborted", "reason": exc.reason}
    finally:
        root_logger.removeHandler(file_handler)
        file_handler.close()


@click.command()
@click.option("--tool", "tool_name", required=True, help="Name of the tool to evolve")
@click.option(
    "--manifest",
    "manifest_path",
    required=True,
    type=click.Path(exists=True, dir_okay=True, file_okay=True, path_type=Path),
    help=(
        "Path to either an MCP-list_tools-shaped manifest JSON file or a "
        "directory of Python source files containing Hermes-style "
        "``*_SCHEMA`` declarations."
    ),
)
@click.option("--iterations", default=5, type=int, help="GEPA max_full_evals")
@click.option(
    "--fitness-profile",
    default="balanced",
    type=click.Choice(["compression", "balanced", "growth"]),
    help="Composite fitness weighting profile.",
)
@click.option(
    "--quality-gate",
    default="default",
    type=click.Choice(list(QUALITY_GATE_PRESETS.keys())),
    help="Preset for the deploy gate's growth-vs-improvement curve.",
)
@click.option(
    "--max-absolute-chars",
    default=None,
    type=int,
    help="Override the preset's max_absolute_chars (hard ceiling on description size).",
)
@click.option("--seed", default=42, type=int, help="RNG seed.")
@click.option(
    "--apply",
    "apply_flag",
    is_flag=True,
    default=False,
    help="On deploy, rewrite the manifest in place with the evolved description.",
)
@click.option(
    "--patch",
    "patch_flag",
    is_flag=True,
    default=False,
    help="On deploy, emit a unified diff of the manifest changes to stdout.",
)
@click.option(
    "--enable-confusable-bucket",
    "enable_confusable_bucket",
    is_flag=True,
    default=False,
    help=(
        "Allocate 30% of the synthetic eval dataset to the "
        "confusable_neighbor bucket. Off by default; when off, the share "
        "rolls into target_correct."
    ),
)
@click.option(
    "--eval-source",
    default="synthetic",
    type=click.Choice(["synthetic", "sessiondb"]),
    help=(
        "Where the eval dataset comes from. 'synthetic' (default) generates "
        "tasks via the three-bucket synthetic generator. 'sessiondb' mines "
        "real Hermes session history from the Hermes home's state.db (legacy "
        "sessions/*.json only when state.db is absent) for "
        "(task, invoked_tool) pairs and re-judges each pair against the "
        "current manifest. Claude Code and Copilot logs don't carry tool-call "
        "data and aren't mined."
    ),
)
@click.option("--accept-split-drift", is_flag=True, default=False, help="sessiondb only: proceed when this rebuild would move prompts recorded in earlier mined splits across the holdout boundary (for example after changing --seed); the new assignment is recorded.")
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help=(
        "Build the eval dataset and stop. Useful for confirming sessiondb "
        "discovery before spending judge + GEPA budget on a full run."
    ),
)
@click.option("--output-dir", default=None,
              type=click.Path(file_okay=False, path_type=Path),
              help="Write run artifacts to this exact directory instead of the default "
                   "output/tools/<tool>/<timestamp>/. Used by the cross-phase orchestrator "
                   "for deterministic run-dir capture.")
@click.option(
    "--max-total-cost-usd",
    "--max-cost-usd",
    "max_total_cost_usd",
    default=None,
    type=click.FloatRange(min=0.0),
    help="Safety net, best-effort: abort the run cleanly when cumulative LM "
         "cost (dataset gen, GEPA, holdout eval, sessiondb judge calls, agent "
         "runs) exceeds this dollar amount. Each call's cost is recorded "
         "before it returns and the next call aborts at start, so overshoot "
         "is at most one in-flight call per worker thread plus one agent run "
         "per runner. 0 is accepted (aborts on the first call after any spend "
         "is recorded; useful for testing). Negative values rejected. Off by "
         "default.",
)
@click.option(
    "--allow-unpriced-models",
    is_flag=True,
    default=False,
    help="Run models litellm cannot price even under a cost ceiling; their calls "
         "count as uncaptured and are not metered. Local endpoints never need this.",
)
@click.option(
    "--benchmark-cmd",
    default=None,
    type=str,
    help="Deploy-gate hook: shell command run AFTER the framework's own "
         "deploy gate passes; nonzero exit flips the decision to reject "
         "with reason='benchmark_failed'. Receives EVOLVED_PATH, "
         "BASELINE_PATH, RUN_DIR, TARGET_NAME, ARTIFACT_TYPE via env. Runs "
         "under /bin/sh -c with shell=True (your shell, your command — "
         "interactive aliases are not available). Trust boundary: the "
         "command string is yours; do not pass strings you didn't write.",
)
@click.option(
    "--benchmark-timeout-seconds",
    default=600,
    type=click.IntRange(min=1),
    help="Wall-clock cap for the --benchmark-cmd hook (default 600s).",
)
@click.option(
    "--closed-loop-during-evolution",
    "closed_loop_suite_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to a JSONL task suite (same shape as evolution/validation/suites/*.jsonl). "
         "When set, the framework runs the closed-loop validator on saturating GEPA "
         "iterations and appends a [CLOSED_LOOP] block to the reflection LM's feedback "
         "input. Held-out from training tasks (no overlap-detection enforcement). "
         "Requires --closed-loop-hermes-repo.",
)
@click.option(
    "--closed-loop-hermes-repo",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Path to the hermes-agent checkout the closed-loop validator should mutate "
         "in place. Required iff --closed-loop-during-evolution is set.",
)
@click.option(
    "--noise-aware-gate",
    is_flag=True,
    default=False,
    help="When the CL-primary gate fires, require the pass-count gain to exceed "
         "the suite's A/A noise floor (sum of per_task_flip from <suite>.noise.json) "
         "so a within-noise gain can't deploy. No-op without a sidecar.",
)
@click.option(
    "--closed-loop-saturation-threshold",
    default=0.95,
    type=click.FloatRange(min=0.0, max=1.0),
    help="Min judge score over the recent window for the saturation gate to open "
         "(default 0.95).",
)
@click.option(
    "--closed-loop-min-iters",
    default=3,
    type=click.IntRange(min=1),
    help="Periodic-fire floor: fire closed-loop at least every N reflective "
         "iterations even when the judge isn't saturating (default 3).",
)
@click.option(
    "--closed-loop-window-size",
    default=8,
    type=click.IntRange(min=1),
    help="Number of recent judge scores the saturation gate inspects (default 8).",
)
@click.option(
    "--closed-loop-mode",
    default="feedback",
    type=click.Choice(["feedback", "trainset", "both"]),
    help="How closed-loop signal participates in GEPA. 'feedback' (default) "
         "appends a [CLOSED_LOOP] block to the reflection LM's input — "
         "proposal-prompt signal only, no acceptance change. 'trainset' adds "
         "behavioral dspy.Examples to the training set whose score (binary "
         "pass/fail from the closed-loop validator) contributes to GEPA's "
         "sum(minibatch_scores) acceptance — lets behavioral wins break judge "
         "ties on saturated baselines. 'both' does trainset + the [CLOSED_LOOP] "
         "feedback block on non-behavioral examples (most expensive).",
)
@click.option(
    "--no-preflight",
    "skip_preflight",
    is_flag=True,
    default=False,
    help="Skip the LM credential preflight probe. By default, the framework "
         "makes one tiny ~$0.0001 litellm.completion call per unique LM "
         "before GEPA setup to validate credentials work — this catches "
         "expired tokens up front rather than 5 minutes into a run. Pass "
         "this flag to skip when you know your creds are good.",
)
@click.option(
    "--no-cost-suggest",
    "skip_cost_suggest",
    is_flag=True,
    default=False,
    help="Skip the post-preflight cost-suggestion panel. By default, when "
         "--eval-model is unset, the framework checks litellm.model_cost "
         "for a cheaper same-provider model with sufficient context window "
         "and prints a Rich panel with a paste-ready --eval-model flag. "
         "Pass this to suppress the panel.",
)
@click.option(
    "--no-saturation-check",
    "skip_saturation_check",
    is_flag=True,
    default=False,
    help="Skip the saturation pre-flight. By default, the framework "
         "scores the baseline on the holdout (and the closed-loop suite, "
         "if --closed-loop-during-evolution is set) BEFORE GEPA starts "
         "and refuses to spend on a saturated target. Pass this to skip "
         "(useful when you've already validated headroom externally).",
)
@click.option(
    "--force-saturation-check",
    "force_saturation_check",
    is_flag=True,
    default=False,
    help="Run the saturation pre-flight, render the panel, but proceed "
         "regardless of band. Required to override a non-healthy verdict "
         "in non-interactive contexts (no TTY). Without this in such a "
         "context, the framework exits cleanly without spending GEPA budget.",
)
@click.option(
    "--gepa-minibatch-size",
    "gepa_minibatch_size",
    default=3,
    type=click.IntRange(min=1),
    help="GEPA's reflective minibatch size — number of training examples "
         "sampled per reflective step for the sum() acceptance gate. "
         "Default 3 matches GEPA's own default. Bump to ~8 when the "
         "saturation pre-flight flags the weak_signal band: the wider "
         "sampling window makes discriminating examples appear in "
         "~68% of minibatches vs ~34% at default. Trade-off: larger "
         "minibatch means each accepted proposal consumes more of the "
         "metric-call budget, so consider also bumping --iterations to "
         "~10 to preserve the proposal count. Aborts at startup if the "
         "value exceeds the trainset size.",
)
@click.option(
    "--gepa-acceptance",
    "gepa_acceptance",
    default="improvement-or-equal",
    type=click.Choice(["strict-improvement", "improvement-or-equal"]),
    help="GEPA acceptance criterion. 'strict-improvement': only accept "
         "candidates with strictly better minibatch score (legacy gepa<0.1.2 "
         "default). 'improvement-or-equal' (default): allow plateau-equal "
         "candidates for more lateral exploration — the literature-recommended "
         "fix for noisy LM-judge fitness where strict acceptance rejects "
         "~50% of true-equal mutations.",
)
@click.option(
    "--create-pr/--no-create-pr",
    "create_pr_flag",
    is_flag=True,
    default=False,
    help="On a deploy decision, branch the source repo, commit the evolved "
         "artifact, push, and open a GitHub PR. Off by default — opt in "
         "per-run. No-op on reject. Skips cleanly when the source isn't "
         "git-backed (e.g. Claude Code plugin cache).",
)
@click.option(
    "--pr-base-branch",
    "pr_base_branch",
    default="main",
    type=str,
    help="Target branch for the PR opened by --create-pr (default: main).",
)
@click.option(
    "--pr-branch-prefix",
    "pr_branch_prefix",
    default="evolve/",
    type=str,
    help="Prefix for the PR's head branch under --create-pr. Branch names "
         "become '{prefix}{artifact}-{timestamp}-{hex}'.",
)
@click.option(
    "--pr-draft",
    "pr_draft",
    is_flag=True,
    default=False,
    help="Open the --create-pr PR as a draft (recommended for personal "
         "automation pipelines that want a human review gate before merge).",
)
@click.option(
    "--pr-allow-dirty",
    "pr_allow_dirty",
    is_flag=True,
    default=False,
    help="DEPRECATED. No effect: --create-pr builds the PR in a temporary "
         "worktree and never reads your working tree.",
)
@click.option(
    "--closed-loop-in-valset/--no-closed-loop-in-valset",
    "closed_loop_in_valset",
    default=False,
    help="When --closed-loop-mode is trainset or both, also include behavioral "
         "examples in the valset (adds them to the Pareto frontier + holdout "
         "scoring). Costs more — each accepted candidate triggers another full "
         "eval pass over the behavioral examples. Default off.",
)
@click.option(
    "--closed-loop-agent-model",
    "closed_loop_agent_model",
    default=None,
    type=str,
    help="Override the agent model the closed-loop validator runs `hermes -z` "
         "with (passed as `hermes -m MODEL -z ...`). When unset, the validator "
         "uses whatever's in your Hermes home's config.yaml. Useful when your "
         "daily-driver Hermes model saturates the planted-bug suite at 100%, "
         "hiding the behavioral signal — run validation against a weaker model "
         "without touching your config.",
)
@click.option(
    "--closed-loop-task-timeout-seconds",
    "closed_loop_task_timeout_seconds",
    default=None,
    type=click.IntRange(min=1),
    help="Per-task wall-clock budget for the closed-loop validator's `hermes -z` "
         "subprocess (default 120s). Bump when --closed-loop-agent-model selects "
         "a slow reasoning model that doesn't finish within the default — most "
         "OpenAI reasoning models (o1-family, o3-family) take 60-180s per "
         "debugging task. Hitting the timeout abstains the task verdict rather "
         "than failing it, and an abstained rep in the pre-flight baseline or "
         "at the closed-loop gate, or one that leaves a regression-guard veto "
         "open, aborts the run, so over-tight values produce aborted runs.",
)
@click.option(
    "--closed-loop-regression-guard/--no-closed-loop-regression-guard",
    "regression_guard",
    default=None,
    help="On by default when --closed-loop-during-evolution is given: before "
         "deploying, re-run the closed-loop suite on the baseline and the "
         "candidate description and reject a candidate that fails every rep of a "
         "task the baseline passes every rep. Applies in every saturation band, "
         "including when the closed-loop gate decides. Costs 2 x tasks x reps "
         "agent runs per deploy candidate (a rejected candidate costs nothing "
         "extra). --no-closed-loop-regression-guard turns it off. Aborts "
         "without a verdict when abstained reps leave such a veto open.",
)
@click.option(
    "--regression-guard-reps",
    "regression_guard_reps",
    default=3,
    type=click.IntRange(min=1),
    help="Reps per task for --closed-loop-regression-guard (default 3). A guard "
         "needs the baseline to pass every rep; a veto needs the candidate to "
         "fail every rep.",
)
def main(
    tool_name: str,
    manifest_path: Path,
    iterations: int,
    fitness_profile: str,
    quality_gate: str,
    max_absolute_chars: Optional[int],
    seed: int,
    apply_flag: bool,
    patch_flag: bool,
    enable_confusable_bucket: bool,
    eval_source: str,
    accept_split_drift: bool,
    dry_run: bool,
    output_dir: Optional[Path],
    max_total_cost_usd: Optional[float],
    allow_unpriced_models: bool,
    benchmark_cmd: Optional[str],
    benchmark_timeout_seconds: int,
    skip_preflight: bool,
    skip_cost_suggest: bool,
    skip_saturation_check: bool,
    force_saturation_check: bool,
    gepa_minibatch_size: int,
    gepa_acceptance: str,
    create_pr_flag: bool,
    pr_base_branch: str,
    pr_branch_prefix: str,
    pr_draft: bool,
    pr_allow_dirty: bool,
    closed_loop_suite_path: Optional[Path],
    closed_loop_hermes_repo: Optional[Path],
    closed_loop_saturation_threshold: float,
    closed_loop_min_iters: int,
    closed_loop_window_size: int,
    closed_loop_mode: str,
    closed_loop_in_valset: bool,
    closed_loop_agent_model: Optional[str],
    closed_loop_task_timeout_seconds: Optional[int],
    noise_aware_gate: bool,
    regression_guard: Optional[bool],
    regression_guard_reps: int,
) -> None:
    """Evolve one tool description in an MCP manifest using DSPy + GEPA."""
    if apply_flag and patch_flag:
        raise click.UsageError("--apply and --patch are mutually exclusive")
    if apply_flag and create_pr_flag:
        raise click.UsageError("--apply and --create-pr are mutually exclusive")
    if closed_loop_suite_path is not None and closed_loop_hermes_repo is None:
        raise click.UsageError(
            "--closed-loop-during-evolution requires --closed-loop-hermes-repo"
        )
    if closed_loop_mode != "feedback" and closed_loop_suite_path is None:
        raise click.UsageError(
            f"--closed-loop-mode={closed_loop_mode} requires "
            "--closed-loop-during-evolution to be set"
        )
    if regression_guard and closed_loop_suite_path is None:
        raise click.UsageError(
            "--closed-loop-regression-guard requires --closed-loop-during-evolution "
            "(the suite the guard re-runs)"
        )
    try:
        evolve(
            tool_name=tool_name,
            manifest_path=manifest_path,
            iterations=iterations,
            fitness_profile=fitness_profile,
            quality_gate=quality_gate,
            max_absolute_chars=max_absolute_chars,
            apply=apply_flag,
            patch=patch_flag,
            seed=seed,
            enable_confusable_bucket=enable_confusable_bucket,
            eval_source=eval_source,
            accept_split_drift=accept_split_drift,
            dry_run=dry_run,
            output_dir=output_dir,
            max_total_cost_usd=max_total_cost_usd,
            allow_unpriced_models=allow_unpriced_models,
            benchmark_cmd=benchmark_cmd,
            benchmark_timeout_seconds=benchmark_timeout_seconds,
            closed_loop_suite_path=closed_loop_suite_path,
            closed_loop_hermes_repo=closed_loop_hermes_repo,
            closed_loop_saturation_threshold=closed_loop_saturation_threshold,
            closed_loop_min_iters=closed_loop_min_iters,
            closed_loop_window_size=closed_loop_window_size,
            closed_loop_mode=closed_loop_mode,
            closed_loop_in_valset=closed_loop_in_valset,
            closed_loop_agent_model=closed_loop_agent_model,
            closed_loop_task_timeout_seconds=closed_loop_task_timeout_seconds,
            regression_guard=regression_guard,
            regression_guard_reps=regression_guard_reps,
            noise_aware_gate=noise_aware_gate,
            skip_preflight=skip_preflight,
            skip_cost_suggest=skip_cost_suggest,
            skip_saturation_check=skip_saturation_check,
            force_saturation_check=force_saturation_check,
            gepa_minibatch_size=gepa_minibatch_size,
            gepa_acceptance=gepa_acceptance,
            create_pr_flag=create_pr_flag,
            pr_base_branch=pr_base_branch,
            pr_branch_prefix=pr_branch_prefix,
            pr_draft=pr_draft,
            pr_allow_dirty=pr_allow_dirty,
        )
    except HermesProviderError as exc:
        # Render a clean error panel instead of dumping a Python traceback —
        # auth failures contain actionable per-provider recovery commands.
        title = "Hermes home" if isinstance(exc.__cause__, HermesHomeError) else "Authentication"
        console.print(Panel(escape(str(exc)), title=f"[bold]{title}[/bold]", border_style="red"))
        sys.exit(2)
    except HermesHomeError as exc:
        console.print(Panel(escape(str(exc)), title="[bold]Hermes home[/bold]", border_style="red"))
        sys.exit(2)
    except UnpricedModelRefused as exc:
        console.print(Panel(escape(str(exc)), title="[bold]Unpriced model[/bold]", border_style="red"))
        sys.exit(2)
    except DeployRefused as exc:
        message = render_refusal(
            exc,
            run_dir=exc.run_dir,
            kept=[Path("evolved_manifest.json"), Path("baseline_manifest.json")],
        )
        console.print(Panel(escape(message), title="[bold]Deploy refused[/bold]", border_style="red"))
        sys.exit(EXIT_DEPLOY_TARGET_CHANGED)
    except PRFailed as exc:
        message = render_pr_failure(
            exc,
            run_dir=exc.run_dir,
            kept=[Path("evolved_manifest.json"), Path("baseline_manifest.json")],
        )
        console.print(Panel(escape(message), title="[bold]PR not opened[/bold]", border_style="red"))
        sys.exit(EXIT_PR_FAILED)


if __name__ == "__main__":
    main()
