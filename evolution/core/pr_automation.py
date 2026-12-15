"""Open a PR against the source repository after a successful evolve run.

GEPA writes evolved artifacts to ``output/.../evolved_skill.md`` (or the
tool equivalent). Promoting an evolution to the source repo is otherwise a
manual copy-branch-commit-push-PR dance; this helper collapses those steps
into one function.

Opt-in only: the CLI flag that wires this in defaults to ``False``. The
helper is intentionally artifact-agnostic — it takes a relative path and
content blob, not a skill/tool type discriminator.
"""

import hashlib
import os
import re
import secrets
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from rich.console import Console

from evolution.core.deletion_report import (
    PR_MAX_CHARS,
    PR_MAX_ITEM_CHARS,
    PR_MAX_ITEMS,
    has_missing,
    render_section,
)
from evolution.core.deploy_target import DeployTargetChanged

_STDERR_TAIL_BYTES = 1024
_GIT_TIMEOUT_SECONDS = 60
_GH_TIMEOUT_SECONDS = 120
_BRANCH_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class PRResult:
    status: Literal["created", "skipped", "failed"]
    reason: str = ""
    branch: Optional[str] = None
    commit_sha: Optional[str] = None
    url: Optional[str] = None
    base_sha256: Optional[str] = None
    refusal: Optional[DeployTargetChanged] = None


def disabled_pr_block() -> dict[str, Any]:
    """The `pr_created` block written when `--create-pr` is off.

    Shape-stable with `pr_block_from_result` so downstream consumers can
    index ``payload["pr_created"]["url"]`` without checking the status.
    """
    return {"status": "disabled", "reason": None, "branch": None, "commit_sha": None, "url": None}


def pr_block_from_result(result: PRResult) -> dict[str, Any]:
    """Convert a `PRResult` into the `gate_decision.json::pr_created` block."""
    return {
        "status": result.status,
        "reason": result.reason,
        "branch": result.branch,
        "commit_sha": result.commit_sha,
        "url": result.url,
    }


def find_git_root(path: Path) -> Optional[Path]:
    """Return the git worktree root for ``path``, or ``None`` if not in a repo."""
    start = path if path.is_dir() else path.parent
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(start),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return None
    if result.returncode != 0:
        return None
    return Path(result.stdout.strip())


def _tail(text: Optional[str]) -> str:
    if not text:
        return ""
    return text[-_STDERR_TAIL_BYTES:]


def _run_git(
    args: list[str],
    *,
    cwd: Path,
) -> tuple[bool, str | subprocess.CompletedProcess]:
    """Run a git command. Returns ``(True, completed)`` on success
    (returncode==0), or ``(False, formatted_reason)`` on any failure mode
    (timeout, missing git binary, non-zero exit). Centralizing the reason
    formatting keeps every callsite to a one-line ``return PRResult(... reason=res)``.
    """
    cmd_name = args[0] if args else "git"
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False, f"git {cmd_name} timed out after {_GIT_TIMEOUT_SECONDS}s"
    except FileNotFoundError:
        return False, "git not found on PATH"
    if result.returncode != 0:
        return False, f"git {cmd_name} failed: {_tail(result.stderr)}"
    return True, result


def _read_base_bytes(
    repo_root: Path, base_branch: str, relpath: str
) -> tuple[bool, bytes | None | str]:
    """Read ``relpath`` from ``origin/<base>`` in its checkout form.

    Returns ``(True, None)`` when the path is absent, ``(True, data)`` when
    present, and ``(False, reason)`` on any git failure. ``--filters`` applies
    the same smudge and eol conversion a checkout would, so the bytes decode
    like ``Path.read_text()``.
    """
    ref = f"origin/{base_branch}"
    ok, res = _run_git(["ls-tree", ref, "--", relpath], cwd=repo_root)
    if not ok:
        return False, res  # type: ignore[return-value]
    if not res.stdout.strip():  # type: ignore[union-attr]
        return True, None
    try:
        result = subprocess.run(
            ["git", "cat-file", "--filters", f"{ref}:{relpath}"],
            cwd=str(repo_root),
            capture_output=True,
            text=False,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False, f"git cat-file timed out after {_GIT_TIMEOUT_SECONDS}s"
    except FileNotFoundError:
        return False, "git not found on PATH"
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        return False, f"git cat-file failed: {_tail(stderr)}"
    return True, result.stdout


def _branch_name(prefix: str, artifact_name: str, timestamp: datetime) -> str:
    sanitized = _BRANCH_SANITIZE_RE.sub("-", artifact_name).strip("-")
    ts = timestamp.strftime("%Y%m%d-%H%M%S")
    suffix = secrets.token_hex(2)
    return f"{prefix}{sanitized}-{ts}-{suffix}"


def _atomic_copy(src: Path, dst: Path) -> None:
    # tempfile + os.replace is atomic only when src and dst share a filesystem,
    # so the tempfile is created under dst.parent.
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    with tempfile.NamedTemporaryFile(
        delete=False, dir=str(dst.parent), prefix=".pr_atomic_"
    ) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, dst)


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        delete=False, dir=str(dst.parent), prefix=".pr_atomic_"
    ) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, dst)


def _bootstrap_interval_lines(bootstrap: dict[str, Any], gate_decision: dict[str, Any]) -> list[str]:
    """The interval, and whether the decision rule actually read it: under the
    mean-only rule and the closed-loop gate it is context, not evidence."""
    confidence = bootstrap.get("confidence")
    label = f"{(confidence if confidence is not None else 0.90):.0%} interval"
    lower, upper = bootstrap.get("lower_bound"), bootstrap.get("upper_bound")
    if isinstance(lower, (int, float)) and isinstance(upper, (int, float)):
        value = f"`[{lower:+.3f}, {upper:+.3f}]`"
    elif bootstrap.get("n_groups") is not None:
        value = (f"N/A (only {bootstrap['n_groups']} independent sessions; "
                 f"at least {bootstrap.get('min_groups')} needed)")
    else:
        value = "N/A"
    lines = ["### Bootstrap interval", f"- {label}: {value}"]
    rule = gate_decision.get("decision_rule_used")
    if gate_decision.get("decision_signal") == "closed_loop":
        lines.append("- informational: the gate decided on closed-loop task gain")
    elif rule == "no_regression_only":
        lines.append("- informational: the gate decided on the mean")
    elif rule in ("non_inferiority", "dual_check"):
        lines.append(f"- used by the gate ({rule})")
    return lines + [""]


def _format_pr_body(gate_decision: dict[str, Any], metrics: dict[str, Any]) -> str:
    decision = gate_decision.get("decision", "unknown")
    signal = gate_decision.get("decision_signal", "synthetic")
    reason = gate_decision.get("reason", "")
    baseline = metrics.get("baseline_mean")
    evolved = metrics.get("evolved_mean")
    delta = metrics.get("delta")
    if delta is None and baseline is not None and evolved is not None:
        delta = evolved - baseline

    lines = [f"## Evolution decision: {decision}", ""]

    if signal == "closed_loop":
        gained = gate_decision.get("cl_tasks_gained")
        required = gate_decision.get("cl_required_gain")
        if gained is not None:
            headline = f"**Closed-loop tasks gained: +{gained}**"
            if required is not None:
                headline += f" (required ≥ {required})"
            lines += [headline, ""]
        lines += ["Decision signal: `closed_loop`", ""]
    else:
        lines += ["Decision signal: `synthetic`", ""]

    if reason:
        lines += [f"Reason: `{reason}`", ""]

    if baseline is not None and evolved is not None:
        sign = "+" if (delta or 0) >= 0 else ""
        lines += [
            "### Holdout score",
            f"- baseline: `{baseline:.2f}`",
            f"- evolved:  `{evolved:.2f}`",
            f"- delta:    `{sign}{delta:.2f}`",
            "",
        ]

    bootstrap = gate_decision.get("bootstrap")
    if isinstance(bootstrap, dict) and "lower_bound" in bootstrap:
        lines += _bootstrap_interval_lines(bootstrap, gate_decision)

    baseline_chars = gate_decision.get("baseline_chars")
    evolved_chars = gate_decision.get("evolved_chars")
    if baseline_chars is not None and evolved_chars is not None:
        size_delta = evolved_chars - baseline_chars
        lines += [
            "### Artifact size",
            f"- baseline: `{baseline_chars}` chars",
            f"- evolved:  `{evolved_chars}` chars (`{size_delta:+d}`)",
            "",
        ]

    cost_summary = gate_decision.get("cost_summary")
    total_cost = (
        cost_summary.get("total_cost_usd", cost_summary.get("total_usd"))
        if isinstance(cost_summary, dict) else None
    )
    if total_cost is not None:
        lines += ["### Cost", f"- total: `${total_cost:.4f}`", ""]

    guard = gate_decision.get("regression_guard")
    if isinstance(guard, dict) and guard.get("ran"):
        def _ids(key: str) -> str:
            return ", ".join(f"`{tid}`" for tid in guard.get(key, [])) or "none"

        # A PR exists only for a deploy, and a deploy has no vetoing task.
        lines += [
            "### Closed-loop regression guard",
            f"- {len(guard.get('guards', []))} guard task(s) held, {guard.get('reps')} reps "
            "each: the baseline passed every rep and the candidate did not fail every rep",
            f"- partial drops (reported only): {_ids('partial_drops')}",
            f"- inconclusive (an abstained rep): {_ids('inconclusive')}",
            "",
        ]

    nb = gate_decision.get("neighbor_routing")
    if isinstance(nb, dict) and nb.get("available") and (nb.get("lost") or nb.get("captured")):
        lines += [
            "### Neighbor routing (report only)",
            f"- lost {nb['lost']} of {nb['n_baseline_correct_neighbors']} baseline-correct neighbor rows "
            f"({nb['lost_to_target']} to `{nb['target_tool']}`), captured {nb['captured']}, "
            f"recovered {nb['recovered']}; labels: `{nb['label_source']}`",
            "",
        ]

    deletion_report = gate_decision.get("deletion_report")
    if isinstance(deletion_report, dict) and has_missing(deletion_report):
        lines += render_section(
            deletion_report,
            heading="### Content not found in the candidate",
            max_items=PR_MAX_ITEMS,
            max_item_chars=PR_MAX_ITEM_CHARS,
            max_chars=PR_MAX_CHARS,
        )
        lines += [
            "",
            "_A lexical comparison of the baseline and candidate text; it does not "
            "affect the decision. Review these against the diff._",
            "",
        ]

    lines += [
        "---",
        "Generated by agent-self-evolution. Review and merge or close manually.",
    ]
    return "\n".join(line for line in lines if line is not None)


def _commit_message(artifact_name: str, metrics: dict[str, Any], signal: str, gate_decision: dict[str, Any]) -> str:
    if signal == "closed_loop":
        gained = gate_decision.get("cl_tasks_gained", 0)
        summary = f"CL tasks +{gained}"
    else:
        baseline = metrics.get("baseline_mean")
        evolved = metrics.get("evolved_mean")
        delta = metrics.get("delta")
        if delta is None and baseline is not None and evolved is not None:
            delta = evolved - baseline
        if baseline is not None and evolved is not None and delta is not None:
            summary = f"holdout {baseline:.2f}->{evolved:.2f} ({delta:+.2f})"
        else:
            summary = "deploy"
    return f"evolve({artifact_name}): {summary}"


def create_pr(
    *,
    source_repo_root: Optional[Path],
    source_artifact_relpath: str,
    evolved_artifact_path: Path,
    artifact_name: str,
    gate_decision: dict[str, Any],
    metrics: dict[str, Any],
    base_branch: str,
    branch_prefix: str,
    draft: bool,
    allow_dirty: bool,
    console: Console,
    labels: Optional[list[str]] = None,
    body_override: Optional[str] = None,
    render_artifact: Optional[Callable[[Optional[bytes]], bytes]] = None,
) -> PRResult:
    """Branch from ``origin/<base>``, copy the evolved artifact in, commit, push,
    and open a PR. ``body_override`` replaces the default GEPA-shaped body (used
    by code evolution to carry its own anti-gaming evidence); ``labels`` are
    passed through to ``gh pr create`` (e.g. a ``human-review`` label).

    ``render_artifact`` receives ``origin/<base>``'s file bytes (``None`` when
    absent) and returns the bytes to commit; it raises ``DeployTargetChanged``
    when that file is not the one the run scored, which yields a ``skipped``
    result before any branch exists. Without it, ``evolved_artifact_path`` is
    copied in as-is.
    """
    if source_repo_root is None:
        return PRResult(
            status="skipped",
            reason="source repo not git-backed (e.g., Claude Code plugin cache)",
        )

    # 1. Dirty-tree check
    ok, res = _run_git(["status", "--porcelain"], cwd=source_repo_root)
    if not ok:
        return PRResult(status="failed", reason=res)  # type: ignore[arg-type]
    if res.stdout.strip() and not allow_dirty:
        console.print("[yellow]Dirty working tree detected:[/yellow]")
        console.print(res.stdout.rstrip())
        return PRResult(
            status="skipped",
            reason="dirty working tree (pass --pr-allow-dirty to override)",
        )

    # 2. Fetch origin
    ok, res = _run_git(["fetch", "origin", base_branch], cwd=source_repo_root)
    if not ok:
        return PRResult(status="failed", reason=res)  # type: ignore[arg-type]

    # Refuse before branching so a stale base never moves the user's checkout.
    rendered: Optional[bytes] = None
    base_sha256: Optional[str] = None
    if render_artifact is not None:
        ok, base = _read_base_bytes(source_repo_root, base_branch, source_artifact_relpath)
        if not ok:
            return PRResult(status="failed", reason=base)  # type: ignore[arg-type]
        base_bytes = base if isinstance(base, bytes) else None
        base_sha256 = hashlib.sha256(base_bytes).hexdigest() if base_bytes is not None else None
        try:
            rendered = render_artifact(base_bytes)
        except DeployTargetChanged as exc:
            return PRResult(
                status="skipped",
                reason=f"base_changed: {exc}",
                base_sha256=base_sha256,
                refusal=exc,
            )

    # 3. Branch from origin/<base>
    branch = _branch_name(branch_prefix, artifact_name, datetime.now())
    ok, res = _run_git(
        ["checkout", "-b", branch, f"origin/{base_branch}"], cwd=source_repo_root
    )
    if not ok:
        return PRResult(status="failed", reason=res, branch=branch, base_sha256=base_sha256)  # type: ignore[arg-type]

    # 4. Atomic write
    dst = source_repo_root / source_artifact_relpath
    try:
        if rendered is not None:
            _atomic_write_bytes(dst, rendered)
        else:
            _atomic_copy(evolved_artifact_path, dst)
    except OSError as exc:
        return PRResult(
            status="failed",
            reason=f"atomic copy failed: {exc}",
            branch=branch,
            base_sha256=base_sha256,
        )

    # 5. Stage + commit
    ok, res = _run_git(["add", source_artifact_relpath], cwd=source_repo_root)
    if not ok:
        return PRResult(status="failed", reason=res, branch=branch, base_sha256=base_sha256)  # type: ignore[arg-type]

    signal = gate_decision.get("decision_signal", "synthetic")
    message = _commit_message(artifact_name, metrics, signal, gate_decision)
    ok, res = _run_git(["commit", "-m", message], cwd=source_repo_root)
    if not ok:
        return PRResult(status="failed", reason=res, branch=branch, base_sha256=base_sha256)  # type: ignore[arg-type]

    ok, res = _run_git(["rev-parse", "HEAD"], cwd=source_repo_root)
    commit_sha: Optional[str] = None
    if ok and isinstance(res, subprocess.CompletedProcess):
        commit_sha = res.stdout.strip()

    # 6. Push
    ok, res = _run_git(["push", "origin", branch], cwd=source_repo_root)
    if not ok:
        return PRResult(status="failed", reason=res, branch=branch, commit_sha=commit_sha, base_sha256=base_sha256)  # type: ignore[arg-type]

    # 7. gh pr create
    title = _commit_message(artifact_name, metrics, signal, gate_decision)
    body = body_override if body_override is not None else _format_pr_body(gate_decision, metrics)
    gh_args = [
        "gh", "pr", "create",
        "--base", base_branch,
        "--head", branch,
        "--title", title,
        "--body", body,
    ]
    if draft:
        gh_args.append("--draft")
    for label in labels or []:
        gh_args += ["--label", label]
    try:
        gh_res = subprocess.run(
            gh_args,
            cwd=str(source_repo_root),
            capture_output=True,
            text=True,
            timeout=_GH_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return PRResult(
            status="failed",
            reason=f"gh pr create timed out after {_GH_TIMEOUT_SECONDS}s",
            branch=branch,
            commit_sha=commit_sha,
            base_sha256=base_sha256,
        )
    except FileNotFoundError:
        return PRResult(
            status="failed",
            reason="gh not found on PATH",
            branch=branch,
            commit_sha=commit_sha,
            base_sha256=base_sha256,
        )
    if gh_res.returncode != 0:
        return PRResult(
            status="failed",
            reason=f"gh pr create failed: {_tail(gh_res.stderr)}",
            branch=branch,
            commit_sha=commit_sha,
            base_sha256=base_sha256,
        )

    url = gh_res.stdout.strip().splitlines()[-1] if gh_res.stdout.strip() else ""
    return PRResult(
        status="created",
        reason="",
        branch=branch,
        commit_sha=commit_sha,
        url=url,
        base_sha256=base_sha256,
    )
