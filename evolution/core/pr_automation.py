"""Open a PR against the source repository after a successful evolve run.

Opt-in only: the CLI flag that wires this in defaults to ``False``. The helper
is artifact-agnostic: it takes the artifact's relative path and a renderer that
produces the committed bytes from the base copy of that file. ``create_pr``
fetches ``origin/<base>``, pins it to one commit, and builds the PR commit in a
detached temporary worktree at that commit: no checkout hook runs, the user's
sparse checkout is overridden for that worktree only, and the target is written
as a fresh file through directory fds with the mode taken from the base tree.
The commit is verified (one parent, exactly the target path, the rendered blob,
the expected mode) before its sha is pushed to the new branch, and the worktree
is removed afterwards. In the user's repository it changes no ref, index or
checkout state other than ``refs/remotes/origin/<base>`` and ``FETCH_HEAD``
(the fetch), ``refs/remotes/origin/<branch>`` for the branch it pushes (as any
``git push origin`` does), and its own transient worktree entry; the fetch and
the commit also add objects. Programs git runs from the user's config (hooks,
filters, signing programs, credential helpers) run as on any commit the user
makes and are outside that guarantee, so a cheap fingerprint of HEAD, the
current branch, the index, local branches and the stash taken before and after
warns when one of them changed.
"""

import errno
import functools
import hashlib
import logging
import os
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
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

logger = logging.getLogger(__name__)

_INTERNAL_ERROR_PREFIX = "internal error:"

_STDERR_TAIL_BYTES = 1024
_GIT_TIMEOUT_SECONDS = 60
_GH_TIMEOUT_SECONDS = 120
_BRANCH_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SUPPORTED_BASE_MODES = (None, "100644", "100755")
_IN_WORKTREE = ["-c", "core.sparseCheckout=false"]

PushState = Literal["yes", "no", "unknown"]

EXIT_PR_FAILED = 5


@dataclass(frozen=True)
class PRResult:
    status: Literal["created", "skipped", "failed"]
    reason: str = ""
    branch: Optional[str] = None
    commit_sha: Optional[str] = None
    url: Optional[str] = None
    base_sha256: Optional[str] = None
    refusal: Optional[DeployTargetChanged] = None
    pushed: PushState = "no"


@dataclass
class _Progress:
    """How far ``create_pr`` got, so a late failure still reports it."""

    branch: str
    commit_sha: str | None = None
    pushed: PushState = "no"
    wt: Path | None = None


def disabled_pr_block() -> dict[str, Any]:
    """The `pr_created` block written when `--create-pr` is off.

    Shape-stable with `pr_block_from_result` so downstream consumers can
    index ``payload["pr_created"]["url"]`` without checking the status.
    """
    return {
        "status": "disabled", "reason": None, "branch": None, "commit_sha": None,
        "url": None, "pushed": "no",
    }


def pr_block_from_result(result: PRResult) -> dict[str, Any]:
    """Convert a `PRResult` into the `gate_decision.json::pr_created` block."""
    return {
        "status": result.status,
        "reason": result.reason,
        "branch": result.branch,
        "commit_sha": result.commit_sha,
        "url": result.url,
        "pushed": result.pushed,
    }


class PRFailed(RuntimeError):
    """A requested ``--create-pr`` failed after the gate chose to deploy.

    Deliberately not a ``DeployRefused``: a pushed branch means something was
    written, so the "nothing was written" refusal wording would be false.
    """

    def __init__(self, result: PRResult, *, base_branch: str) -> None:
        super().__init__(result.reason)
        self.result = result
        self.base_branch = base_branch
        self.run_dir: Path | None = None


def pr_failure(result: PRResult, *, base_branch: str) -> PRFailed | None:
    if result.status != "failed":
        return None
    return PRFailed(result, base_branch=base_branch)


def render_pr_failure(exc: PRFailed, *, run_dir: Path | None, kept: list[Path]) -> str:
    result = exc.result
    branch = result.branch
    open_pr = f"gh pr create --head {branch} --base {exc.base_branch}"
    if result.pushed == "yes":
        sha = (result.commit_sha or "unknown")[:12]
        push_lines = [f"  Branch {branch} was pushed (commit {sha}); open the PR with: {open_pr}"]
    elif result.pushed == "unknown":
        push_lines = [
            f"  Branch {branch} may have been pushed; check with: "
            f"git ls-remote origin refs/heads/{branch}",
            f"    If it is there, open the PR with: {open_pr}",
        ]
    else:
        push_lines = ["  Nothing was pushed."]
    paths = [run_dir / p if run_dir is not None else p for p in kept]
    if run_dir is not None:
        paths = [p for p in paths if p.exists()]
    return "\n".join(
        [
            f"✗ --create-pr failed: {result.reason}",
            *push_lines,
            "  The gate's decision stands (deploy). The framework did not directly "
            "modify your checkout; your git hooks and filters ran in a temporary worktree.",
            "  Kept: " + (", ".join(str(p) for p in paths) or "none"),
        ]
    )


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


def _failure_output(result: subprocess.CompletedProcess) -> str:
    """The tail of stderr, else of stdout (git prints "nothing to commit" there)."""
    for stream in (result.stderr, result.stdout):
        if isinstance(stream, bytes):
            stream = stream.decode("utf-8", errors="replace")
        if stream and stream.strip():
            return _tail(stream).strip()
    return "no output"


def _run_git(
    args: list[str],
    *,
    cwd: Path,
    in_worktree: bool = False,
    input: bytes | None = None,
    text: bool = True,
) -> tuple[bool, str | subprocess.CompletedProcess]:
    """Run a git command. Returns ``(True, completed)`` on success
    (returncode==0), or ``(False, formatted_reason)`` on any failure mode
    (timeout, missing git binary, an OS error starting it, non-zero exit), so
    every callsite can turn a failure into a result in one line.

    ``in_worktree`` prefixes ``-c core.sparseCheckout=false`` for commands run
    in the temporary worktree, which ``git worktree add`` gives the user's
    sparse-checkout settings.
    """
    cmd_name = args[0] if args else "git"
    prefix = _IN_WORKTREE if in_worktree else []
    try:
        result = subprocess.run(
            ["git", *prefix, *args],
            cwd=str(cwd),
            capture_output=True,
            text=text,
            input=input,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False, f"git {cmd_name} timed out after {_GIT_TIMEOUT_SECONDS}s"
    except FileNotFoundError as exc:
        # A missing cwd also raises FileNotFoundError, naming the directory.
        if exc.filename in (None, "git"):
            return False, "git not found on PATH"
        return False, f"git {cmd_name} could not run: {type(exc).__name__}: {exc}"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"git {cmd_name} could not run: {type(exc).__name__}: {exc}"
    if result.returncode != 0:
        return False, f"git {cmd_name} failed (exit {result.returncode}): {_failure_output(result)}"
    return True, result


def _run_gh(args: list[str], *, cwd: Path) -> tuple[bool, str | subprocess.CompletedProcess]:
    """Run ``gh <args>`` with the same result convention as ``_run_git``."""
    cmd_name = " ".join(["gh", *args[:2]])
    try:
        # gh runs `git status` in the user's checkout, which would otherwise
        # refresh and rewrite its index.
        result = subprocess.run(
            ["gh", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=_GH_TIMEOUT_SECONDS,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except subprocess.TimeoutExpired:
        return False, f"{cmd_name} timed out after {_GH_TIMEOUT_SECONDS}s"
    except FileNotFoundError as exc:
        if exc.filename in (None, "gh"):
            return False, "gh not found on PATH"
        return False, f"{cmd_name} could not run: {type(exc).__name__}: {exc}"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{cmd_name} could not run: {type(exc).__name__}: {exc}"
    if result.returncode != 0:
        return False, f"{cmd_name} failed (exit {result.returncode}): {_failure_output(result)}"
    return True, result


def _safe_relpath(relpath: str) -> bool:
    """A relative, normalised POSIX path with no ``.``/``..`` part and no control character."""
    if not relpath or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in relpath):
        return False
    path = PurePosixPath(relpath)
    return (
        not path.is_absolute()
        and str(path) == relpath
        and not any(part in (".", "..") for part in path.parts)
    )


def _read_base(
    repo_root: Path, base_sha: str, relpath: str
) -> tuple[bool, tuple[str | None, bytes | None] | str]:
    """Read ``relpath`` from the commit ``base_sha`` in its checkout form.

    Returns ``(True, (mode, data))`` for a regular file, ``(True, (mode,
    None))`` for any other tree entry (the caller refuses it), ``(True, (None,
    None))`` when the path is absent, and ``(False, reason)`` on a git failure.
    ``--filters`` applies the same smudge and eol conversion a checkout would,
    so the bytes decode like ``Path.read_text()``.
    """
    ok, res = _run_git(["ls-tree", "-z", base_sha, "--", relpath], cwd=repo_root)
    if not ok:
        return False, res  # type: ignore[return-value]
    record = res.stdout.split("\0", 1)[0]  # type: ignore[union-attr]
    if not record:
        return True, (None, None)
    meta, _, path = record.partition("\t")
    if path != relpath:
        return False, f"git ls-tree listed {path!r}, expected {relpath!r}"
    mode = meta.split()[0]
    if mode not in ("100644", "100755"):
        return True, (mode, None)
    ok, res = _run_git(
        ["cat-file", "--filters", f"{base_sha}:{relpath}"], cwd=repo_root, text=False
    )
    if not ok:
        return False, res  # type: ignore[return-value]
    return True, (mode, res.stdout)  # type: ignore[union-attr]


def _write_confined(wt: Path, relpath: str, data: bytes, mode: int) -> None:
    """Write ``data`` to ``wt/relpath`` as a fresh file with ``mode``.

    Every path component is opened through the previous directory's fd with
    ``O_NOFOLLOW``, so a symlink anywhere on the way (planted before or during
    the walk) fails instead of redirecting the write. An existing target is
    unlinked and recreated with ``O_EXCL``, so a hardlink or symlink there is
    never written through. Raises ``OSError`` on any violation.
    """
    *parents, name = relpath.split("/")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(wt, flags)
    try:
        for part in parents:
            try:
                os.mkdir(part, 0o755, dir_fd=fd)
            except FileExistsError:
                pass
            nxt = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        try:
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            st = None
        if st is not None:
            if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
                raise IsADirectoryError(errno.EISDIR, "not a regular file or symlink", relpath)
            os.unlink(name, dir_fd=fd)
        out = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
        try:
            os.fchmod(out, mode)
            view = memoryview(data)
            while view:
                view = view[os.write(out, view):]
        finally:
            os.close(out)
    finally:
        os.close(fd)


def _verify_commit(
    wt: Path, *, base_sha: str, sha: str, relpath: str, expected_mode: str, rendered: bytes
) -> str | None:
    """Return the first way commit ``sha`` differs from the rendered artifact on
    top of ``base_sha``, or ``None`` when it holds exactly that."""
    ok, res = _run_git(["rev-list", "--parents", "-n1", sha], cwd=wt, in_worktree=True)
    if not ok:
        return res  # type: ignore[return-value]
    split = res.stdout.split()  # type: ignore[union-attr]
    if split != [sha, base_sha]:
        return f"parents {split[1:]!r}, expected [{base_sha!r}]"

    ok, res = _run_git(
        ["diff-tree", "-z", "--no-commit-id", "-r", "--name-only", base_sha, sha],
        cwd=wt, in_worktree=True,
    )
    if not ok:
        return res  # type: ignore[return-value]
    paths = [p for p in res.stdout.split("\0") if p]  # type: ignore[union-attr]
    if paths != [relpath]:
        return f"changed paths {paths!r}, expected [{relpath!r}]"

    ok, res = _run_git(["ls-tree", "-z", sha, "--", relpath], cwd=wt, in_worktree=True)
    if not ok:
        return res  # type: ignore[return-value]
    fields = res.stdout.split("\0", 1)[0].partition("\t")[0].split()  # type: ignore[union-attr]
    if len(fields) < 2:
        return f"no entry for {relpath!r}, expected blob at {expected_mode}"
    mode, kind = fields[0], fields[1]
    if (mode, kind) != (expected_mode, "blob"):
        return f"{kind} at mode {mode}, expected blob at {expected_mode}"

    ok, res = _run_git(["rev-parse", "--verify", f"{sha}:{relpath}"], cwd=wt, in_worktree=True)
    if not ok:
        return res  # type: ignore[return-value]
    committed = res.stdout.strip()  # type: ignore[union-attr]
    ok, res = _run_git(
        ["hash-object", f"--path={relpath}", "--stdin"],
        cwd=wt, in_worktree=True, input=rendered, text=False,
    )
    if not ok:
        return res  # type: ignore[return-value]
    if committed != res.stdout.decode("utf-8", errors="replace").strip():  # type: ignore[union-attr]
        return "the committed blob is not the rendered bytes"
    return None


def _settle_push(repo_root: Path, branch: str, sha: str) -> PushState:
    """After a push that did not report success, ask the remote whether
    ``refs/heads/<branch>`` exists, since it can accept the ref and the client
    still fail."""
    ref = f"refs/heads/{branch}"
    try:
        result = subprocess.run(
            ["git", "ls-remote", "--exit-code", "origin", ref],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not settle the push of %s with ls-remote: %s: %s", branch, type(exc).__name__, exc)
        return "unknown"
    if result.returncode == 2:
        return "no"
    if result.returncode != 0:
        logger.warning(
            "could not settle the push of %s with ls-remote (exit %s): %s",
            branch, result.returncode, _failure_output(result),
        )
        return "unknown"
    # ls-remote matches a pattern by its tail, so refs/heads/x/<branch> also lists.
    shas = [
        line.split("\t", 1)[0]
        for line in result.stdout.splitlines()
        if line.partition("\t")[2] == ref
    ]
    if not shas:
        return "no"
    return "yes" if shas == [sha] else "unknown"


def _checkout_fingerprint(repo_root: Path) -> dict[str, str] | None:
    """HEAD, the current branch, the index file's hash, and the local branches
    and stash of ``repo_root``, or ``None`` when any of them cannot be read.

    The index is hashed from the file, never through ``git status``, which
    would refresh and rewrite it.
    """
    def git(*args: str, accept: tuple[int, ...] = (0,)) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
        if result.returncode not in accept:
            raise RuntimeError(f"git {args[0]} exited {result.returncode}")
        return result.stdout.strip()

    try:
        index_path = repo_root / git("rev-parse", "--git-path", "index")
        head = git("rev-parse", "--verify", "-q", "HEAD", accept=(0, 1))
        branch = git("symbolic-ref", "-q", "HEAD", accept=(0, 1))
        local_branches = git("for-each-ref", "refs/heads", "refs/stash")
        try:
            index = hashlib.sha256(index_path.read_bytes()).hexdigest()
        except FileNotFoundError:
            index = ""
    except Exception as exc:
        logger.warning("checkout fingerprint of %s skipped, so the checkout change check is off: %s: %s", repo_root, type(exc).__name__, exc)
        return None
    return {"HEAD": head, "branch": branch, "index": index, "local branches": local_branches}


def _fingerprint_changes(
    before: dict[str, str] | None, after: dict[str, str] | None
) -> list[str]:
    """The fingerprint keys that differ; empty when either snapshot is missing."""
    if before is None or after is None:
        return []
    return [key for key in before if before[key] != after.get(key)]


def _discard_worktree(repo_root: Path, tmp: Path, wt: Path | None, console: Console) -> None:
    """Remove this run's worktree registration and temporary directory.

    Never prunes repo-wide (that would drop a user's worktree on an unmounted
    volume) and never raises: a failed remove prints the scoped command.
    """
    try:
        if wt is not None:
            ok, reason = _run_git(["worktree", "remove", "--force", str(wt)], cwd=repo_root)
            if not ok:
                console.print(
                    f"Could not remove the temporary worktree {wt} ({reason}). "
                    f"Remove it with: git -C {repo_root} worktree remove --force {wt}\n"
                    "If the directory is already gone, git worktree prune is safe only when "
                    "no other worktree of this repository is on a missing volume.",
                    style="yellow", markup=False,
                )
    except Exception:
        logger.warning("removing the temporary worktree %s failed", wt, exc_info=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _branch_name(prefix: str, artifact_name: str, timestamp: datetime) -> str:
    sanitized = _BRANCH_SANITIZE_RE.sub("-", artifact_name).strip("-")
    ts = timestamp.strftime("%Y%m%d-%H%M%S")
    suffix = secrets.token_hex(2)
    return f"{prefix}{sanitized}-{ts}-{suffix}"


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


def _logs_failed_result(fn: Callable[..., PRResult]) -> Callable[..., PRResult]:
    """Log each ``failed`` result's reason once; an internal error already logged its traceback."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> PRResult:
        result = fn(*args, **kwargs)
        if result.status == "failed" and not result.reason.startswith(_INTERNAL_ERROR_PREFIX):
            logger.warning("--create-pr failed: %s", result.reason)
        return result

    return wrapper


@_logs_failed_result
def create_pr(
    *,
    source_repo_root: Optional[Path],
    source_artifact_relpath: str,
    artifact_name: str,
    gate_decision: dict[str, Any],
    metrics: dict[str, Any],
    base_branch: str,
    branch_prefix: str,
    draft: bool,
    console: Console,
    labels: Optional[list[str]] = None,
    body_override: Optional[str] = None,
    render_artifact: Callable[[Optional[bytes]], bytes],
    allow_dirty: bool = False,
) -> PRResult:
    """Open a PR that changes exactly ``source_artifact_relpath`` on top of
    ``origin/<base>``, without touching the user's checkout.

    Steps: check the path; fetch and pin ``origin/<base>`` to one sha; read the
    target's mode and checkout bytes at that sha and render; build the title,
    body and branch name; then, in a detached temporary worktree at the pinned
    sha (``worktree add --no-checkout`` plus ``reset --hard``), write the target,
    ``add`` and ``commit`` (the user's commit hooks run), verify the commit,
    push its sha to ``refs/heads/<branch>``, run ``gh pr create --head
    <branch>``, and remove the worktree. In the user's repository this
    changes no ref, index or checkout state other than
    ``refs/remotes/origin/<base>`` and ``FETCH_HEAD`` (the fetch),
    ``refs/remotes/origin/<branch>`` for the pushed branch, and the transient
    worktree entry (the fetch and the commit also add objects); hooks and
    filters from the user's config are outside that, and a fingerprint of HEAD,
    the current branch, the index, local branches and the stash warns when one
    of them changed.

    ``render_artifact`` receives the base's file bytes (``None`` when absent)
    and returns the bytes to commit; it raises ``DeployTargetChanged`` when
    that file is not the one the run scored, which yields a ``skipped`` result
    before anything is written. Any other renderer exception yields ``failed``.
    ``body_override`` replaces the default GEPA-shaped body (code evolution
    carries its own evidence); ``labels`` are passed to ``gh pr create``.

    ``pushed`` on the result is ``"yes"`` when the branch is on the remote,
    ``"no"`` when nothing was pushed, and ``"unknown"`` when a failed push
    could not be settled with ``ls-remote``. Once its temporary directory
    exists this never raises: an unexpected exception is logged with its traceback
    and returned as ``failed`` with what was done so far. ``allow_dirty`` is
    deprecated and ignored, since the user's working tree is never read.
    """
    if allow_dirty:
        warnings.warn(
            "create_pr(allow_dirty=...) is deprecated and has no effect: the PR is built in a "
            "temporary worktree, so the working tree is never read",
            DeprecationWarning,
            stacklevel=3,
        )
    if source_repo_root is None:
        return PRResult(
            status="skipped",
            reason="source repo not git-backed (e.g., Claude Code plugin cache)",
        )
    rel = source_artifact_relpath
    if not _safe_relpath(rel):
        return PRResult(status="failed", reason=f"unsafe artifact path: {rel!r}")
    root = source_repo_root

    ok, res = _run_git(["fetch", "origin", base_branch], cwd=root)
    if not ok:
        return PRResult(status="failed", reason=res)  # type: ignore[arg-type]
    ok, res = _run_git(
        ["rev-parse", "--verify", "--end-of-options", f"origin/{base_branch}^{{commit}}"], cwd=root
    )
    if not ok:
        return PRResult(status="failed", reason=res)  # type: ignore[arg-type]
    base_sha = res.stdout.strip()  # type: ignore[union-attr]

    ok, base = _read_base(root, base_sha, rel)
    if not ok:
        return PRResult(status="failed", reason=base)  # type: ignore[arg-type]
    base_mode, base_bytes = base  # type: ignore[misc]
    if base_mode not in _SUPPORTED_BASE_MODES:
        return PRResult(status="failed", reason=f"unsupported base entry mode: {base_mode}")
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
    except Exception as exc:
        return PRResult(status="failed", reason=f"render failed: {type(exc).__name__}: {exc}")

    signal = gate_decision.get("decision_signal", "synthetic")
    message = _commit_message(artifact_name, metrics, signal, gate_decision)
    body = body_override if body_override is not None else _format_pr_body(gate_decision, metrics)
    branch = _branch_name(branch_prefix, artifact_name, datetime.now())
    gh_args = ["pr", "create", "--base", base_branch, "--head", branch, "--title", message, "--body", body]
    if draft:
        gh_args.append("--draft")
    for label in labels or []:
        gh_args += ["--label", label]

    progress = _Progress(branch=branch)

    def fail(reason: str) -> PRResult:
        return PRResult(
            status="failed",
            reason=reason,
            branch=progress.branch,
            commit_sha=progress.commit_sha,
            pushed=progress.pushed,
            base_sha256=base_sha256,
        )

    before = _checkout_fingerprint(root)
    tmp: Path | None = None
    try:
        try:
            tmp = Path(tempfile.mkdtemp(prefix="evolve_pr_"))
        except OSError as exc:
            return fail(f"temporary directory could not be created: {type(exc).__name__}: {exc}")
        return _build_and_open(
            root=root,
            wt=tmp / "wt",
            rel=rel,
            rendered=rendered,
            base_sha=base_sha,
            expected_mode=base_mode or "100644",
            message=message,
            gh_args=gh_args,
            progress=progress,
            fail=fail,
            base_sha256=base_sha256,
        )
    except Exception as exc:
        logger.exception("create_pr stopped after its first side effect")
        return fail(f"{_INTERNAL_ERROR_PREFIX} {type(exc).__name__}: {exc}")
    finally:
        if tmp is not None:
            _discard_worktree(root, tmp, progress.wt, console)
        try:
            changed = _fingerprint_changes(before, _checkout_fingerprint(root))
            if changed:
                warning = (
                    f"Your checkout's {', '.join(changed)} changed while --create-pr ran. "
                    "The framework does not write there: a git hook or filter you configured, "
                    "or another git command run meanwhile, did."
                )
                logger.warning(warning)
                console.print(warning, style="yellow", markup=False)
        except Exception:
            logger.warning("the checkout change check after --create-pr failed", exc_info=True)


def _build_and_open(
    *,
    root: Path,
    wt: Path,
    rel: str,
    rendered: bytes,
    base_sha: str,
    expected_mode: str,
    message: str,
    gh_args: list[str],
    progress: _Progress,
    fail: Callable[[str], PRResult],
    base_sha256: Optional[str],
) -> PRResult:
    ok, res = _run_git(["worktree", "add", "--no-checkout", "--detach", str(wt), base_sha], cwd=root)
    if not ok:
        return fail(res)  # type: ignore[arg-type]
    progress.wt = wt
    ok, res = _run_git(["reset", "-q", "--hard", base_sha], cwd=wt, in_worktree=True)
    if not ok:
        return fail(res)  # type: ignore[arg-type]

    try:
        _write_confined(wt, rel, rendered, 0o755 if expected_mode == "100755" else 0o644)
    except OSError as exc:
        return fail(f"unsafe worktree path: {rel!r}: {type(exc).__name__}: {exc}")

    ok, res = _run_git(["add", "--", rel], cwd=wt, in_worktree=True)
    if not ok:
        return fail(res)  # type: ignore[arg-type]
    ok, res = _run_git(["commit", "-m", message], cwd=wt, in_worktree=True)
    if not ok:
        return fail(res)  # type: ignore[arg-type]
    ok, res = _run_git(["rev-parse", "HEAD"], cwd=wt, in_worktree=True)
    if not ok:
        return fail(res)  # type: ignore[arg-type]
    sha = res.stdout.strip()  # type: ignore[union-attr]
    progress.commit_sha = sha

    problem = _verify_commit(
        wt, base_sha=base_sha, sha=sha, relpath=rel, expected_mode=expected_mode, rendered=rendered
    )
    if problem is not None:
        return fail(f"commit does not match the rendered artifact: {problem}")

    branch = progress.branch
    progress.pushed = "unknown"
    ok, res = _run_git(["push", "origin", f"{sha}:refs/heads/{branch}"], cwd=wt, in_worktree=True)
    if not ok:
        progress.pushed = _settle_push(root, branch, sha)
        return fail(res)  # type: ignore[arg-type]
    progress.pushed = "yes"

    ok, res = _run_gh(gh_args, cwd=root)
    if not ok:
        return fail(res)  # type: ignore[arg-type]
    stdout = res.stdout.strip()  # type: ignore[union-attr]
    return PRResult(
        status="created",
        reason="",
        branch=branch,
        commit_sha=sha,
        url=stdout.splitlines()[-1] if stdout else "",
        base_sha256=base_sha256,
        pushed="yes",
    )
