"""ClosedLoopValidator — orchestrate baseline vs. evolved against a task suite.

The validator owns the dangerous part of the harness: mutating the
user's hermes-agent install in place. Defenses:

  - ``fcntl.flock`` on the target file's parent dir: concurrent runs
    fail fast rather than corrupting each other's restores.
  - ``.cl_backup`` written atomically + ast-validated. On startup the
    harness refuses to start if a stale, valid backup exists.
  - sha256 verification between every task: an in-suite agent that
    mutates the spliced file (YOLO mode + terminal) aborts the phase
    rather than silently corrupting later tasks' baselines.
  - ``try/finally`` restore from backup is the primary path. If
    everything else fails, the OS releases the flock on process death.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator, Optional

from evolution.core.atomic_write import atomic_write_bytes
from evolution.core.lm_integrity import normalize_model_id
from evolution.validation.agent_runner import AgentRunner, AgentRunResult, TaskRunContext
from evolution.validation.artifact_installer import (
    ArtifactInstaller,
    sha256_of,
)
from evolution.validation.report import (
    TaskResult,
    ValidationReport,
    compute_win_loss,
    decide,
    score_task,
    skill_calls,
    summarize_phase,
)
from evolution.validation.task import Task, TaskSuite

logger = logging.getLogger(__name__)


_BACKUP_SUFFIX = ".cl_backup"
_LOCK_FILENAME = ".cl_validation.lock"
_SCHEMA_VERSION = "1"


class StaleBackupError(RuntimeError):
    """A previous harness run left a backup file that wasn't restored."""


class ConcurrentRunError(RuntimeError):
    """Another harness or interactive session holds the parent-dir lock."""


class ChecksumDriftError(RuntimeError):
    """The spliced tool file was mutated between tasks."""


@dataclass(frozen=True)
class ValidationInputs:
    tool_name: str
    suite: TaskSuite
    baseline_artifact: Path
    evolved_artifact: Path


class ClosedLoopValidator:
    """Run baseline + evolved phases against a task suite, produce a report.

    Single-run verdicts on small suites are noisy: tasks where the agent
    could plausibly pick more than one tool flip across identical-input
    runs at a rate that's been observed in the ~15-20% range. The
    decision rule (``n_wins >= 2 * n_losses``) assumes multi-run usage;
    for confident verdicts on small suites, invoke the harness 3+
    times and aggregate.
    """

    def __init__(
        self,
        installer: ArtifactInstaller,
        runner: AgentRunner,
        *,
        layer2_judge_factory: Optional[
            Callable[[Task], Optional[Callable[[list[dict]], float]]]
        ] = None,
        layer2_threshold: float = 0.7,
        reps: int = 1,
        noise_aware: bool = False,
        noise_tolerance_multiplier: float = 1.0,
    ) -> None:
        self.installer = installer
        self.runner = runner
        # Noise-aware gating (opt-in): when True and the suite has a
        # <suite>.noise.json A/A floor, per-task movements smaller than the
        # measured flip are scored as ties, not wins/losses. Off → tolerance 0,
        # byte-identical to the legacy gate.
        self.noise_aware = noise_aware
        self.noise_tolerance_multiplier = noise_tolerance_multiplier
        # Per-task repetitions. reps=1 (the default, shared with the
        # tool/skill paths) is byte-for-byte the legacy single-run gate:
        # pass_rate collapses to 0.0/1.0 and passed == (pass_rate >= 0.5).
        # reps>1 turns each per-task verdict into a rate so a stochastic
        # trigger isn't decided by a single coin-flip run.
        self.reps = reps
        # Optional compound-verdict Layer 2 (prompt-section suites). The
        # factory builds a per-task scorer from the task — prompt-section
        # judging needs the task's expected_save_content rubric and message,
        # which a single global fn couldn't carry. When unset, scoring is
        # Layer 1 only and the tool-description path is unchanged.
        self.layer2_judge_factory = layer2_judge_factory
        self.layer2_threshold = layer2_threshold

    def validate(self, inputs: ValidationInputs) -> ValidationReport:
        # A symlinked target is written through the link, so the backup, the
        # lock and any recovery advice belong to the real file.
        target = Path(os.path.realpath(self.installer.target_path))
        backup_path = target.with_suffix(target.suffix + _BACKUP_SUFFIX)
        _refuse_if_stale_backup_exists(backup_path, self.installer)

        # A task's ``skills_src`` is resolved relative to the suite file's
        # directory; synthetic suites (no path on disk) can't resolve a
        # task-relative skill, so those fall through to the installer's staged
        # skill in ``_run_one_task`` below.
        suite_dir = inputs.suite.path.parent if inputs.suite.path is not None else None
        check_skill_routing(
            inputs.suite.tasks,
            suite_dir=suite_dir,
            default_skills_src=getattr(self.installer, "skills_src", None),
            runner=self.runner,
        )

        with exclusive_target_lock(target.parent):
            atomic_write_bytes(backup_path, target.read_bytes(), mode_from=target)
            self.installer.verify_backup(backup_path)
            try:
                baseline_results = self._run_phase(
                    inputs.suite,
                    artifact=inputs.baseline_artifact,
                    suite_dir=suite_dir,
                )
                evolved_results = self._run_phase(
                    inputs.suite,
                    artifact=inputs.evolved_artifact,
                    suite_dir=suite_dir,
                )
            finally:
                atomic_write_bytes(target, backup_path.read_bytes(), mode_from=backup_path)
                backup_path.unlink(missing_ok=True)

        baseline_results, evolved_results, mismatch_notes = abstain_model_mismatches(
            baseline_results, evolved_results, reps=self.reps,
        )
        baseline = summarize_phase(baseline_results)
        evolved = summarize_phase(evolved_results)
        per_task_tol, aggregate_tol, noise_notes = self._resolve_noise_tolerances(inputs.suite)
        delta = compute_win_loss(
            baseline, evolved, per_task_tolerance=per_task_tol,
        )
        decision, reasons = decide(
            baseline, evolved, delta,
            aggregate_tolerance=aggregate_tol, per_task_tolerance=per_task_tol,
        )
        reasons.extend(mismatch_notes)
        if per_task_tol or aggregate_tol:
            # How many movements the noise floor neutralized vs the strict gate
            # (pure arithmetic — no extra agent runs), for the audit trail.
            strict = compute_win_loss(baseline, evolved)
            neutralized = (strict.n_wins + strict.n_losses) - (delta.n_wins + delta.n_losses)
            reasons.append(
                f"noise-aware: per-task + aggregate tolerance from A/A floor "
                f"neutralized {neutralized} within-noise movement(s)"
            )
        reasons.extend(noise_notes)
        if self.reps > 1 and per_task_tol:
            units_note = (
                f"noise-aware: per-task tolerances are verdict flip rates applied to "
                f"rep-rate movement at reps={self.reps}; miscalibrated "
                "(see docs/components.md)"
            )
            logger.warning(units_note)
            reasons.append(units_note)
        return ValidationReport(
            schema_version=_SCHEMA_VERSION,
            tool=inputs.tool_name,
            task_suite_path=str(inputs.suite.path),
            task_suite_sha256=inputs.suite.sha256,
            baseline=baseline,
            evolved=evolved,
            delta=delta,
            decision=decision,
            decision_reasons=reasons,
        )

    def _resolve_noise_tolerances(
        self, suite: TaskSuite
    ) -> tuple[dict[str, Fraction], Fraction | float, list[str]]:
        """Load A/A noise tolerances for ``suite`` when noise-aware gating is on.

        Returns (per_task, aggregate, notes). Measured tolerances are exact
        ``Fraction``s; they are ({}, 0.0) — a no-op equal to the legacy gate —
        when disabled, when no sidecar exists, or when the sidecar is unusable
        for this gate (see ``noise_sidecar_unusable_reason``); ``notes`` are
        decision-reason lines saying why, and which gated tasks the floor never
        measured. Lazy import breaks the validator↔noise_calibration cycle.
        """
        if not self.noise_aware:
            return {}, 0.0, []
        if suite.path is None:
            return {}, 0.0, [
                "noise-aware: no usable A/A floor (suite has no file path); zero tolerance"
            ]
        from evolution.validation.noise_calibration import (
            load_noise_sidecar,
            noise_sidecar_unusable_reason,
            noise_tolerances,
            unmeasured_task_ids,
        )

        sidecar = load_noise_sidecar(suite.path)
        if sidecar is None:
            logger.warning(
                "noise-aware gate requested but no %s.noise.json sidecar found; "
                "running with zero tolerance (no-op). Calibrate with "
                "python -m evolution.validation.noise_calibration.",
                suite.path.name,
            )
            return {}, 0.0, [
                f"noise-aware: no usable A/A floor (no {suite.path.name}.noise.json "
                "sidecar); zero tolerance"
            ]
        reason = noise_sidecar_unusable_reason(
            sidecar,
            suite_sha256=suite.sha256,
            reps=self.reps,
            agent_model=getattr(self.runner, "model", None),
        )
        if reason is not None:
            logger.warning(
                "noise sidecar for %s ignored: %s; gate runs with zero tolerance.",
                suite.path.name, reason,
            )
            return {}, 0.0, [f"noise-aware: no usable A/A floor ({reason}); zero tolerance"]
        task_ids = [t.task_id for t in suite.tasks]
        per_task, aggregate = noise_tolerances(
            sidecar, task_ids=task_ids, multiplier=self.noise_tolerance_multiplier,
        )
        notes: list[str] = []
        unmeasured = unmeasured_task_ids(sidecar, task_ids)
        if unmeasured:
            notes.append(
                f"noise-aware: {len(unmeasured)} gate task(s) not measured by the A/A floor "
                f"({', '.join(unmeasured)}); tolerance 0 for them"
            )
        return per_task, aggregate, notes

    def _run_phase(
        self, suite: TaskSuite, *, artifact: Path, suite_dir: Optional[Path]
    ) -> list[TaskResult]:
        results: list[TaskResult] = []
        for task in suite.tasks:
            expected_sha = self.installer.install(artifact)
            result = self._run_one_task(task, suite_dir=suite_dir)
            # Verify the agent didn't write to the tool file during the task.
            # Drift here means later tasks would silently run a corrupt baseline,
            # so we abort the phase before that happens.
            _verify_no_drift(self.installer.target_path, expected_sha)
            results.append(result)
        return results

    def _run_one_task(
        self, task: Task, *, suite_dir: Optional[Path] = None
    ) -> TaskResult:
        layer2_judge_fn = (
            self.layer2_judge_factory(task)
            if self.layer2_judge_factory is not None
            else None
        )
        # A task's ``skills_src`` (suite-relative) names the skill dir that task
        # stages (e.g. a stale fixture skill to patch). Otherwise fall back to the
        # installer's ``skills_src`` when it has one: a ``SkillFileInstaller``'s
        # evolved candidate, or a ``ClaudeAppendPromptInstaller``'s run-wide catalog.
        # Without this fallback, skill suites whose tasks omit ``skills_src`` (e.g.
        # systematic_debugging) run with the candidate never delivered, silently
        # scoring a no-op.
        skills_src = resolve_task_skills_src(
            task, suite_dir=suite_dir, default=getattr(self.installer, "skills_src", None)
        )
        n_pass = 0
        n_abstain = 0
        last_run = None
        runs: list[AgentRunResult] = []
        skill_calls_per_rep: list[list[str]] = []
        for _ in range(self.reps):
            with tempfile.TemporaryDirectory(prefix="cl_fixture_") as fixture_tmp:
                fixture_dir = Path(fixture_tmp)
                _materialize_fixture(fixture_dir, task.fixture_setup)
                ctx = TaskRunContext(
                    user_message=task.render_message(fixture_dir),
                    fixture_dir=fixture_dir,
                    skills_src=skills_src,
                )
                run = self.runner.run(ctx)
                passed, abstained = score_task(
                    expected_tools=task.expected_tools,
                    forbidden_tools=task.forbidden_tools,
                    run=run,
                    test_command=task.test_command,
                    fixture_dir=fixture_dir,
                    layer2_judge_fn=layer2_judge_fn,
                    layer2_threshold=self.layer2_threshold,
                    expected_action=task.expected_action,
                    target_skill=task.target_skill,
                    stale_token=task.stale_token,
                    required_cmd_substr=task.required_cmd_substr,
                    forbidden_cmd_substr=task.forbidden_cmd_substr,
                    command_tool=task.command_tool,
                    acceptable_skills=task.acceptable_skills,
                    ignored_skills=task.ignored_skills,
                )
            last_run = run
            runs.append(run)
            if abstained:
                n_abstain += 1
                continue
            skill_calls_per_rep.append(skill_calls(run))
            if passed:
                n_pass += 1

        n_scored = self.reps - n_abstain
        pass_rate = (n_pass / n_scored) if n_scored else 0.0
        return TaskResult(
            task_id=task.task_id,
            passed=pass_rate >= 0.5,
            pass_rate=pass_rate,
            # A task abstains only if every rep abstained — partial
            # abstention still yields a rate over the reps that ran.
            abstained=n_scored == 0,
            tool_calls_seq=list(last_run.tool_calls_seq),
            duration_seconds=last_run.duration_seconds,
            model_name=last_run.model_name,
            error=last_run.error,
            n_passed=n_pass,
            n_scored=n_scored,
            skill_calls_per_rep=skill_calls_per_rep,
            n_abstained=n_abstain,
            model_names=tuple(sorted({r.model_name for r in runs if r.model_name})),
            observed_models=tuple(sorted(set().union(*(r.observed_models for r in runs)))),
        )


def abstain_model_mismatches(
    baseline: list[TaskResult], evolved: list[TaskResult], *, reps: int
) -> tuple[list[TaskResult], list[TaskResult], list[str]]:
    """Abstain both arms of every task whose arms ran on different agent
    models, and return one decision-reasons note per such task.

    A task's arms differ when both recorded ``model_names`` and the two sets
    differ after ``normalize_model_id``. An arm with no model evidence is not a
    mismatch, and ``observed_models`` is never compared: Claude Code bills side
    calls to a smaller model. Every other result is returned unchanged.
    """
    evolved_by_id = {r.task_id: r for r in evolved}
    mismatched: dict[str, str] = {}
    notes: list[str] = []
    for b in baseline:
        e = evolved_by_id.get(b.task_id)
        if e is None or not b.model_names or not e.model_names:
            continue
        if {normalize_model_id(m) for m in b.model_names} != {
            normalize_model_id(m) for m in e.model_names
        }:
            models = f"baseline {list(b.model_names)} vs evolved {list(e.model_names)}"
            mismatched[b.task_id] = f"agent model mismatch: {models}"
            notes.append(f"agent model mismatch on {b.task_id}: {models}; task abstained")
            logger.warning(
                "closed-loop task %s ran on different agent models (%s); both arms "
                "abstain", b.task_id, models,
            )

    def _abstain(results: list[TaskResult]) -> list[TaskResult]:
        return [
            replace(
                r, passed=False, abstained=True, pass_rate=0.0, n_passed=0,
                n_scored=0, n_abstained=reps, error=mismatched[r.task_id],
                skill_calls_per_rep=[],
            )
            if r.task_id in mismatched else r
            for r in results
        ]

    return _abstain(baseline), _abstain(evolved), notes


def resolve_task_skills_src(
    task: Task, *, suite_dir: Optional[Path], default: Optional[Path]
) -> Optional[Path]:
    """The skill dir a task's agent run gets: the row's own ``skills_src``
    (suite-relative) when set, otherwise ``default`` (the installer's skill dir:
    a skill candidate or a run-wide catalog). A row's ``skills_src`` is ignored
    when ``suite_dir`` is None."""
    if task.skills_src and suite_dir is not None:
        return suite_dir / task.skills_src
    return default


def validate_skills_catalog(path: Path) -> None:
    """Raise ``ValueError`` unless ``path`` is a dir holding at least one
    ``<skill>/SKILL.md``. Without one no catalog skill can be invoked (a missing
    dir stages nothing; an empty one stages an empty plugin), so positive routing
    tasks always fail and negative ones pass by default."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"skill catalog {path} is not a directory")
    if not any(path.glob("*/SKILL.md")):
        raise ValueError(f"skill catalog {path} has no <skill>/SKILL.md")


def skills_tree_sha256(path: Path) -> str:
    """Content hash of a skill dir: sha256 over ``"<relpath>\\0<file sha256>\\n"`` for
    every regular file, sorted by POSIX relpath. A root-level ``manifest.json`` is
    excluded so a catalog's manifest can record the tree hash of its own catalog."""
    root = Path(path)
    lines = []
    # os.walk with followlinks: Path.rglob skips symlinked dirs, which the runner
    # stages (it copies through them), so the hash would miss those skills.
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=True):
        for name in filenames:
            file = Path(dirpath) / name
            rel = file.relative_to(root).as_posix()
            if rel == "manifest.json":
                continue
            lines.append(f"{rel}\0{hashlib.sha256(file.read_bytes()).hexdigest()}\n")
    lines.sort()
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def check_skill_routing(
    tasks: list[Task],
    *,
    suite_dir: Optional[Path],
    default_skills_src: Optional[Path],
    runner: object,
) -> None:
    """Before any agent run, raise ``ValueError`` unless every skill_select task
    can be scored: the runner emits ``Skill`` calls, the task resolves to a valid
    catalog, and each acceptable skill is a ``<skill>/`` dir in it. Any of these
    missing makes a routing task pass or fail by construction, not by behaviour."""
    routing = [t for t in tasks if t.expected_action == "skill_select"]
    if not routing:
        return
    if not getattr(runner, "supports_skill_routing", False):
        raise ValueError(
            "skill_select tasks need an agent backend that supports skill routing "
            "(the claude target); this runner never emits Skill calls"
        )
    for task in routing:
        catalog = resolve_task_skills_src(task, suite_dir=suite_dir, default=default_skills_src)
        if catalog is None:
            raise ValueError(
                f"skill_select task {task.task_id!r} has no skill catalog: set the row's "
                "skills_src or pass --skills-src"
            )
        validate_skills_catalog(catalog)
        missing = [s for s in task.acceptable_skills or () if not (catalog / s / "SKILL.md").is_file()]
        if missing:
            raise ValueError(
                f"skill_select task {task.task_id!r}: acceptable skill(s) "
                f"{', '.join(repr(s) for s in missing)} not in catalog {catalog}"
            )


def _refuse_if_stale_backup_exists(
    backup_path: Path, installer: ArtifactInstaller
) -> None:
    if not backup_path.exists():
        return
    try:
        installer.verify_backup(backup_path)
    except Exception as exc:
        raise StaleBackupError(
            f"Stale backup at {backup_path} is corrupt ({type(exc).__name__}: "
            f"{exc}). Inspect it manually; do not blindly restore."
        ) from exc
    raise StaleBackupError(
        f"Stale backup found at {backup_path} — a previous harness run did not "
        f"clean up. Restore it manually with:\n"
        f"    mv {backup_path} {backup_path.with_suffix('')}\n"
        f"then re-run the harness."
    )


@contextmanager
def exclusive_target_lock(dir_path: Path) -> Iterator[None]:
    """Hold an exclusive flock on a sentinel file inside ``dir_path`` while
    the caller splices into that directory (a validator run or a deploy
    write). A second instance attempting the same lock fails fast with
    ``ConcurrentRunError``. The lockfile persists across runs; we just rely
    on the OS to release the flock when the holder's process dies.
    """
    lock_path = dir_path / _LOCK_FILENAME
    lock_fd = open(lock_path, "w")
    try:
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConcurrentRunError(
                f"Another harness or interactive session holds {lock_path}. "
                f"Wait for it to finish or kill the other process."
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fd.close()


def _verify_no_drift(target: Path, expected_sha: str) -> None:
    actual = sha256_of(target)
    if actual != expected_sha:
        raise ChecksumDriftError(
            f"Tool file {target} mutated unexpectedly between install and task "
            f"run (expected sha256 {expected_sha[:12]}…, got {actual[:12]}…). "
            f"This usually means a prior task's agent wrote to the file — "
            f"the phase is aborted to avoid corrupting later tasks' baselines."
        )


def _materialize_fixture(fixture_dir: Path, setup: dict[str, str]) -> None:
    for relative_path, content in setup.items():
        dest = fixture_dir / relative_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)
        # Scripts (shebang) must be executable so a task can run `./wrapper`;
        # otherwise the agent hits "permission denied" and the verdict reflects
        # the fixture, not the prompt. General rule, not a bin/ special-case.
        if content.startswith("#!"):
            dest.chmod(0o755)
