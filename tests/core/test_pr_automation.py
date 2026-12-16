"""Tests for ``evolution.core.pr_automation``.

The mocked tests answer each git/gh call by subcommand (``_fake_git``). The
real-git tests run against a local bare remote and a clone in ``tmp_path``,
with only ``gh`` stubbed, and check that the user's clone is left exactly as
it was.
"""

import errno
import hashlib
import io
import logging
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import warnings
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console

from evolution.core.deploy_target import (
    DeployRefused,
    DeployTargetChanged,
    text_sha256,
    whole_file_renderer,
)

from evolution.core.pr_automation import (
    EXIT_PR_FAILED,
    PRFailed,
    PRResult,
    _branch_name,
    _checkout_fingerprint,
    _discard_worktree,
    _fingerprint_changes,
    _format_pr_body,
    _run_gh,
    _run_git,
    _safe_relpath,
    _settle_push,
    _verify_commit,
    _write_confined,
    create_pr,
    disabled_pr_block,
    find_git_root,
    pr_block_from_result,
    pr_failure,
    render_pr_failure,
)


@pytest.fixture(autouse=True)
def _git_env(monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "t")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@t")


def _ok(stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=stderr)


def _fail(stderr: str, stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=1, stdout=stdout, stderr=stderr)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _subcommand(cmd) -> str:
    args = list(cmd[1:])
    while args[:1] == ["-c"]:
        args = args[2:]
    return args[0] if args else ""


BASE, SHA, BLOB = "b" * 40, "c" * 40, "d" * 40
REL = "skills/test/SKILL.md"


def _fake_git(overrides: dict | None = None):
    """Answers create_pr's git and gh calls by subcommand. `calls` records (subcommand, cmd, cwd)
    and `kwargs` records (subcommand, keyword arguments)."""
    overrides, calls, kwargs = overrides or {}, [], []

    def run(cmd, *a, **kw):
        sub = "gh" if cmd[0] == "gh" else _subcommand(cmd)
        calls.append((sub, list(cmd), kw.get("cwd")))
        kwargs.append((sub, kw))
        hit = overrides.get(sub)
        if isinstance(hit, BaseException):
            raise hit
        if hit is not None:
            return hit
        args = list(cmd)
        if sub == "worktree" and "add" in args:
            Path(args[-2]).mkdir(parents=True)
        out = {"ls-tree": f"100644 blob {BLOB}\t{REL}\0", "rev-list": f"{SHA} {BASE}\n",
               "diff-tree": f"{REL}\0", "hash-object": f"{BLOB}\n",
               "symbolic-ref": "refs/heads/main\n", "gh": "https://github.com/o/r/pull/42\n"}.get(sub, "")
        if sub == "rev-parse":
            last = args[-1]
            out = (".git/index" if "--git-path" in args else BASE if last.endswith("^{commit}")
                   else BLOB if ":" in last else SHA) + "\n"
        if sub == "cat-file":
            return subprocess.CompletedProcess(cmd, 0, stdout=b"baseline", stderr=b"")
        if sub == "hash-object":
            return subprocess.CompletedProcess(cmd, 0, stdout=out.encode(), stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    run.calls = calls
    run.kwargs = kwargs
    return run


def _kwargs(tmp_path: Path, **overrides):
    source_root = tmp_path / "source"
    (source_root / "skills" / "test").mkdir(parents=True, exist_ok=True)
    (source_root / "skills" / "test" / "SKILL.md").write_text("baseline")
    (source_root / ".git").mkdir(exist_ok=True)
    (source_root / ".git" / "index").write_bytes(b"fake index")
    defaults = dict(
        source_repo_root=source_root,
        source_artifact_relpath=REL,
        artifact_name="test-skill",
        gate_decision={"decision_signal": "synthetic", "decision": "deploy"},
        metrics={"baseline_mean": 0.40, "evolved_mean": 0.55, "delta": 0.15},
        base_branch="main",
        branch_prefix="evolve/",
        draft=False,
        console=Console(file=io.StringIO(), width=200),
        render_artifact=lambda base: b"evolved content",
    )
    defaults.update(overrides)
    return defaults


def _gh(rc: int = 0, url: str = "https://example.invalid/pr/1"):
    """A ``subprocess.run`` stand-in that answers ``gh`` and forwards git to the real one."""
    real_run = subprocess.run

    def wrapper(cmd, *args, **kwargs):
        if cmd[0] == "gh":
            wrapper.gh_calls.append(list(cmd))
            if rc == 0:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{url}\n", stderr="")
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="gh: auth required\n")
        return real_run(cmd, *args, **kwargs)

    wrapper.gh_calls = []
    return wrapper


def _recording(inner=None):
    """Wrap a ``subprocess.run`` stand-in so every command is recorded in ``calls``."""
    inner = inner or _gh()

    def wrapper(cmd, *args, **kwargs):
        wrapper.calls.append(list(cmd))
        return inner(cmd, *args, **kwargs)

    wrapper.calls = []
    wrapper.gh_calls = getattr(inner, "gh_calls", [])
    return wrapper


def _make_repo(tmp_path: Path, files: dict[str, tuple[bytes, int]]) -> tuple[Path, Path]:
    """A bare remote and a clone on ``main`` with ``files`` committed at their modes and pushed."""
    bare, clone = tmp_path / "remote.git", tmp_path / "clone"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True, capture_output=True)
    subprocess.run(["git", "clone", "-q", str(bare), str(clone)], check=True, capture_output=True)
    _git(clone, "checkout", "-q", "-b", "main")
    for rel, (data, mode) in files.items():
        path = clone / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, mode)
    _git(clone, "add", ".")
    _git(clone, "commit", "-qm", "seed")
    _git(clone, "push", "-q", "-u", "origin", "main")
    return bare, clone


DEMO = "skills/demo/SKILL.md"
RUN_SH = "tools/run.sh"
RUN_SH_BASE = b"#!/bin/sh\necho base\n"
RUN_SH_EVOLVED = b"#!/bin/sh\necho evolved\n"
_BASE_FILES = {
    DEMO: (b"v1\n", 0o644),
    RUN_SH: (RUN_SH_BASE, 0o755),
    "README.md": (b"readme\n", 0o644),
}


def _demo_renderer(expected: str = "v1\n", new: str = "v1 edited\n"):
    return whole_file_renderer(expected_sha256=text_sha256(expected), new_text=new, target=DEMO)


def _create(clone: Path, render, **overrides):
    """Run the real ``create_pr`` against ``clone`` with ``gh`` stubbed (``run=`` overrides the stub)."""
    run = overrides.pop("run", None) or _gh()
    kwargs = dict(
        source_repo_root=clone,
        source_artifact_relpath=DEMO,
        artifact_name="demo",
        gate_decision={"decision_signal": "synthetic", "decision": "deploy"},
        metrics={},
        base_branch="main",
        branch_prefix="evolve/",
        draft=False,
        console=Console(file=io.StringIO(), width=200),
        render_artifact=render,
    )
    kwargs.update(overrides)
    with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
        return create_pr(**kwargs)


def _snapshot(clone: Path) -> dict:
    def g(*a):
        return subprocess.run(["git", "--no-optional-locks", "-C", str(clone), *a],
                              capture_output=True, text=True).stdout
    git_dir = clone / ".git"
    files = {str(p.relative_to(clone)): (p.read_bytes(), p.stat().st_mode, p.stat().st_mtime_ns)
             for p in sorted(clone.rglob("*")) if p.is_file() and ".git" not in p.relative_to(clone).parts}
    logs = {str(p.relative_to(git_dir)): p.read_bytes() for p in sorted((git_dir / "logs").rglob("*"))
            if p.is_file() and "refs/remotes" not in str(p)}
    return {"index": hashlib.sha256((git_dir / "index").read_bytes()).hexdigest(),
            "head": g("rev-parse", "HEAD"), "sym": g("symbolic-ref", "-q", "HEAD"),
            "status": g("status", "--porcelain=v2", "--untracked-files=all"), "stash": g("stash", "list"),
            "heads": g("for-each-ref", "refs/heads"), "remotes": g("for-each-ref", "refs/remotes"),
            "worktrees": g("worktree", "list", "--porcelain"),
            "config": (git_dir / "config").read_bytes(),
            "sparse": (git_dir / "info/sparse-checkout").read_bytes()
                      if (git_dir / "info/sparse-checkout").exists() else None,
            "files": files, "logs": logs}


def _remote_refs(snapshot: dict) -> dict[str, str]:
    refs = {}
    for line in snapshot["remotes"].splitlines():
        meta, _, refname = line.partition("\t")
        refs[refname] = meta.split()[0]
    return refs


def _assert_only_pushed_ref_added(before: dict, after: dict, res, *, base_moves: bool = False) -> None:
    """Everything but the remote-tracking refs is equal; those differ only by
    ``origin/<branch>`` at the pushed sha (when a branch was pushed) and, when
    the scenario moved the base upstream, by what the fetch brought in."""
    assert {k: v for k, v in after.items() if k != "remotes"} == {
        k: v for k, v in before.items() if k != "remotes"}
    was, now = _remote_refs(before), _remote_refs(after)
    if base_moves:
        was.pop("refs/remotes/origin/main")
        now.pop("refs/remotes/origin/main")
    expected = dict(was)
    if res.pushed == "yes":
        expected[f"refs/remotes/origin/{res.branch}"] = res.commit_sha
    assert now == expected


def _hook(clone: Path, name: str, body: str) -> None:
    hook = clone / ".git" / "hooks" / name
    hook.write_text(f"#!/bin/sh\n{body}\n")
    hook.chmod(0o755)


def _remote_branches(bare: Path) -> list[str]:
    return _git(bare, "for-each-ref", "--format=%(refname:short)", "refs/heads/evolve").split()


def _blob(repo: Path, spec: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), "cat-file", "blob", spec], check=True, capture_output=True
    ).stdout


def _mode(repo: Path, rev: str, rel: str) -> str:
    return _git(repo, "ls-tree", rev, "--", rel).split()[0]


def _changed_paths(repo: Path, base: str, rev: str) -> list[str]:
    return _git(repo, "diff-tree", "--no-commit-id", "-r", "--name-only", base, rev).split()


@pytest.fixture
def temp_root(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "t"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


class TestPRAutomation:
    def _kwargs(self, tmp_path: Path, **overrides):
        return _kwargs(tmp_path, **overrides)

    def test_happy_path_creates_pr(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=_fake_git()):
            result = create_pr(**self._kwargs(tmp_path))
        assert result.status == "created"
        assert result.url == "https://github.com/o/r/pull/42"
        assert result.branch.startswith("evolve/test-skill-")
        assert result.commit_sha == SHA
        assert result.pushed == "yes"

    def test_happy_path_reads_base_before_branching(self, tmp_path: Path):
        kwargs = self._kwargs(tmp_path)
        source_root = kwargs["source_repo_root"]
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=_fake_git()):
            fingerprint = _checkout_fingerprint(source_root)
        assert fingerprint["index"] == hashlib.sha256(b"fake index").hexdigest()

        run = _fake_git()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
            result = create_pr(**kwargs)
        assert result.status == "created"
        assert [c[0] for c in run.calls] == [
            "fetch", "rev-parse", "ls-tree", "cat-file",
            "rev-parse", "rev-parse", "symbolic-ref", "for-each-ref",
            "worktree", "reset", "add", "commit", "rev-parse",
            "rev-list", "diff-tree", "ls-tree", "rev-parse", "hash-object",
            "push", "gh", "worktree",
            "rev-parse", "rev-parse", "symbolic-ref", "for-each-ref"]
        cmds = [c[1] for c in run.calls]
        assert cmds[1][-1] == "origin/main^{commit}"
        for read in (cmds[2], cmds[3]):
            assert any(BASE in arg for arg in read)
            assert not any("origin/main" in arg for arg in read)
        assert cmds[3][:3] == ["git", "cat-file", "--filters"]

        add = cmds[8]
        assert add[1:5] == ["worktree", "add", "--no-checkout", "--detach"] and add[-1] == BASE
        wt = Path(add[-2])
        assert wt.name == "wt" and wt.parent.name.startswith("evolve_pr_")
        in_wt = [(cmd, cwd) for _, cmd, cwd in run.calls
                 if cwd is not None and Path(cwd).is_relative_to(wt)]
        assert len(in_wt) == 10
        for cmd, _ in in_wt:
            assert cmd[:3] == ["git", "-c", "core.sparseCheckout=false"]
        push = cmds[18]
        assert push == ["git", "-c", "core.sparseCheckout=false", "push", "origin",
                        f"{SHA}:refs/heads/{result.branch}"]
        for index in (8, 19, 20):
            assert run.calls[index][2] == str(source_root)
        assert cmds[20][1:4] == ["worktree", "remove", "--force"]

    def test_skipped_when_source_repo_root_is_none(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run") as run:
            result = create_pr(**self._kwargs(tmp_path, source_repo_root=None))
        assert result.status == "skipped"
        assert "git-backed" in result.reason
        assert result.branch is None
        assert result.commit_sha is None
        assert result.url is None
        run.assert_not_called()

    def test_create_pr_accepts_deprecated_allow_dirty(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=_fake_git()), \
                pytest.warns(DeprecationWarning, match="allow_dirty"):
            result = create_pr(**self._kwargs(tmp_path, allow_dirty=True))
        assert result.status == "created"

        with patch("evolution.core.pr_automation.subprocess.run", side_effect=_fake_git()), \
                warnings.catch_warnings():
            warnings.simplefilter("error")
            result = create_pr(**self._kwargs(tmp_path, allow_dirty=False))
        assert result.status == "created"

    def test_failed_when_gh_not_on_path(self, tmp_path: Path):
        run = _fake_git({"gh": FileNotFoundError("gh: command not found")})
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
            result = create_pr(**self._kwargs(tmp_path))
        assert result.status == "failed"
        assert "gh" in result.reason.lower()
        assert result.branch is not None
        assert result.commit_sha == SHA
        assert result.pushed == "yes"

    def test_failed_when_push_fails_captures_stderr(self, tmp_path: Path):
        run = _fake_git({
            "push": _fail(stderr="remote: Permission denied to user@example.com\n"),
            "ls-remote": subprocess.CompletedProcess([], 2, "", ""),
        })
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
            result = create_pr(**self._kwargs(tmp_path))
        assert result.status == "failed"
        assert "Permission denied" in result.reason
        assert result.branch is not None
        assert result.commit_sha == SHA
        assert result.pushed == "no"
        assert "gh" not in [c[0] for c in run.calls]

    def test_branch_name_has_4char_suffix_and_sanitized(self):
        ts = datetime(2026, 5, 25, 14, 30, 45)
        name = _branch_name("evolve/", "some/skill:with spaces", ts)
        assert re.match(r"^evolve/some-skill-with-spaces-\d{8}-\d{6}-[0-9a-f]{4}$", name), name

    def test_format_pr_body_synthetic_deploy(self):
        body = _format_pr_body(
            gate_decision={
                "decision_signal": "synthetic",
                "decision": "deploy",
                "reason": "growth_quality_gate_passed",
                "baseline_chars": 1000,
                "evolved_chars": 1100,
                "cost_summary": {"total_usd": 1.23},
            },
            metrics={"baseline_mean": 0.40, "evolved_mean": 0.55, "delta": 0.15},
        )
        assert "deploy" in body.lower()
        assert "0.40" in body and "0.55" in body
        assert "+0.15" in body or "0.15" in body
        assert "Generated by agent-self-evolution" in body

    def test_pr_body_cost_prefers_combined_total(self):
        body = _format_pr_body(
            gate_decision={
                "decision_signal": "synthetic",
                "decision": "deploy",
                "reason": "growth_quality_gate_passed",
                "cost_summary": {"total_usd": 0.10, "total_cost_usd": 0.50},
            },
            metrics={"baseline_mean": 0.40, "evolved_mean": 0.55, "delta": 0.15},
        )
        assert "- total: `$0.5000`" in body
        assert "$0.1000" not in body

    def test_pr_body_cost_falls_back_to_in_process_total(self):
        body = _format_pr_body(
            gate_decision={
                "decision_signal": "synthetic",
                "decision": "deploy",
                "reason": "growth_quality_gate_passed",
                "cost_summary": {"total_usd": 1.23},
            },
            metrics={"baseline_mean": 0.40, "evolved_mean": 0.55, "delta": 0.15},
        )
        assert "- total: `$1.2300`" in body

    def test_format_pr_body_cl_primary_deploy(self):
        body = _format_pr_body(
            gate_decision={
                "decision_signal": "closed_loop",
                "decision": "deploy",
                "reason": "cl_primary_gate_passed",
                "cl_tasks_gained": 3,
                "cl_required_gain": 1,
                "cost_summary": {"total_usd": 4.50},
            },
            metrics={"baseline_mean": 0.40, "evolved_mean": 0.42, "delta": 0.02},
        )
        # CL gain should appear prominently (in the first ~400 chars, i.e. above the fold)
        assert "+3" in body[:600] or "3 task" in body[:600] or "cl_tasks_gained" in body[:600].lower()
        assert "closed" in body.lower() or "cl" in body.lower()
        assert "Generated by agent-self-evolution" in body

    def test_integration_against_ephemeral_repo(self, tmp_path: Path):
        bare = tmp_path / "remote.git"
        clone = tmp_path / "clone"
        subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
        subprocess.run(["git", "clone", str(bare), str(clone)], check=True, capture_output=True)
        # Seed the repo so origin/main exists.
        subprocess.run(["git", "-C", str(clone), "config", "user.email", "t@t"], check=True)
        subprocess.run(["git", "-C", str(clone), "config", "user.name", "t"], check=True)
        subprocess.run(["git", "-C", str(clone), "checkout", "-b", "main"], check=True, capture_output=True)
        skill_path = clone / "skills" / "test" / "SKILL.md"
        skill_path.parent.mkdir(parents=True)
        skill_path.write_text("baseline content\n")
        subprocess.run(["git", "-C", str(clone), "add", "."], check=True)
        subprocess.run(["git", "-C", str(clone), "commit", "-m", "seed"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(clone), "push", "-u", "origin", "main"], check=True, capture_output=True)

        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            # Only intercept the gh CLI call; everything else hits real git.
            if isinstance(cmd, (list, tuple)) and len(cmd) > 0 and cmd[0] == "gh":
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0,
                    stdout="https://github.com/fake/repo/pull/777\n", stderr="",
                )
            return real_run(cmd, *args, **kwargs)

        with patch("evolution.core.pr_automation.subprocess.run", side_effect=fake_run):
            result = create_pr(
                source_repo_root=clone,
                source_artifact_relpath="skills/test/SKILL.md",
                artifact_name="test-skill",
                gate_decision={"decision_signal": "synthetic", "decision": "deploy"},
                metrics={"baseline_mean": 0.40, "evolved_mean": 0.55, "delta": 0.15},
                base_branch="main",
                branch_prefix="evolve/",
                draft=False,
                console=Console(file=io.StringIO()),
                render_artifact=lambda base: b"evolved improved content\n",
            )

        assert result.status == "created"
        assert result.url == "https://github.com/fake/repo/pull/777"
        assert result.branch.startswith("evolve/test-skill-")
        assert result.commit_sha and len(result.commit_sha) >= 7

        # Branch exists on the bare remote
        ls = subprocess.run(
            ["git", "-C", str(bare), "branch", "--list", result.branch],
            check=True, capture_output=True, text=True,
        )
        assert result.branch in ls.stdout

        # File content on the new branch matches evolved artifact
        show = subprocess.run(
            ["git", "-C", str(bare), "show", f"{result.branch}:skills/test/SKILL.md"],
            check=True, capture_output=True, text=True,
        )
        assert show.stdout == "evolved improved content\n"


class TestFindGitRoot:
    def test_returns_root_inside_repo(self, tmp_path: Path):
        subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
        nested = tmp_path / "a" / "b" / "c.md"
        nested.parent.mkdir(parents=True)
        nested.write_text("x")
        root = find_git_root(nested)
        assert root is not None and root.resolve() == tmp_path.resolve()

    def test_returns_none_outside_repo(self, tmp_path: Path):
        # tmp_path is fresh and not a git repo
        assert find_git_root(tmp_path / "missing.md") is None


def _deletion_report(n_prose: int = 1) -> dict:
    return {
        "headings": {"baseline_total": 3, "not_found": ["Lessons"]},
        "prose": {"baseline_total": 40, "not_found": [f"lesson {i} ```" for i in range(n_prose)]},
        "code": {"baseline_total": 2, "not_found": ["make check"]},
    }


_BASE_DECISION = {
    "decision_signal": "synthetic",
    "decision": "deploy",
    "reason": "passed",
    "baseline_chars": 1000,
    "evolved_chars": 600,
}
_METRICS = {"baseline_mean": 0.40, "evolved_mean": 0.41, "delta": 0.01}


class TestPRBodyDeletionReport:
    def test_section_lists_missing_content_before_the_footer(self):
        body = _format_pr_body({**_BASE_DECISION, "deletion_report": _deletion_report()}, _METRICS)
        section = body.index("### Content not found in the candidate")
        assert section < body.index("Generated by agent-self-evolution")
        assert "Lessons" in body[section:] and "make check" in body[section:]
        assert "does not affect the decision" in body[section:]

    def test_item_text_cannot_break_out_of_its_fence(self):
        body = _format_pr_body({**_BASE_DECISION, "deletion_report": _deletion_report()}, _METRICS)
        assert "````" in body
        fences = [line for line in body.splitlines() if re.fullmatch(r"`{3,}", line)]
        assert len(fences) % 2 == 0

    def test_pr_caps_apply(self):
        body = _format_pr_body(
            {**_BASE_DECISION, "deletion_report": _deletion_report(n_prose=40)}, _METRICS
        )
        start = body.index("### Content not found in the candidate")
        section = body[start:body.index("\n---\nGenerated")]
        assert "more not shown" in section
        assert sum(1 for line in section.splitlines() if line.startswith("lesson ")) == 10

    def test_body_unchanged_without_missing_content(self):
        plain = _format_pr_body(_BASE_DECISION, _METRICS)
        empty = {k: {"baseline_total": 1, "not_found": []} for k in ("headings", "prose", "code")}
        assert _format_pr_body({**_BASE_DECISION, "deletion_report": empty}, _METRICS) == plain


class TestPRBodyRegressionGuard:
    _BLOCK = {
        "ran": True, "reps": 3, "guards": ["t1", "t2", "t3"], "vetoing": [],
        "partial_drops": ["t2"], "inconclusive": ["t4"], "per_task": {},
        "suite_sha256": "abc", "cost_usd": 2.0, "artifact": "evolved",
    }

    def test_section_lists_what_a_deploy_can_carry(self):
        body = _format_pr_body({**_BASE_DECISION, "regression_guard": self._BLOCK}, _METRICS)
        section = body[body.index("### Closed-loop regression guard"):body.index("\n---\nGenerated")]
        assert "3 guard task(s) held, 3 reps each" in section
        assert "`t2`" in section and "`t4`" in section
        # A PR only exists for a deploy, and a deploy has no vetoing task.
        assert "vetoing" not in section

    def test_body_unchanged_without_a_run(self):
        plain = _format_pr_body(_BASE_DECISION, _METRICS)
        assert _format_pr_body(
            {**_BASE_DECISION, "regression_guard": {"ran": False, "reps": 3}}, _METRICS
        ) == plain


class TestNeighborRoutingInPrBody:
    _BLOCK = {
        "available": True, "enforced": False, "target_tool": "search_files",
        "label_source": "synthetic", "n_baseline_correct_neighbors": 10,
        "lost": 1, "lost_to_target": 1, "recovered": 0, "captured": 1,
    }

    def test_pr_body_line_when_lost(self):
        body = _format_pr_body({**_BASE_DECISION, "neighbor_routing": self._BLOCK}, _METRICS)
        assert "### Neighbor routing (report only)" in body
        assert (
            "- lost 1 of 10 baseline-correct neighbor rows (1 to `search_files`), "
            "captured 1, recovered 0; labels: `synthetic`"
        ) in body

    def test_pr_body_line_when_only_captured(self):
        block = {**self._BLOCK, "lost": 0, "lost_to_target": 0, "captured": 2}
        body = _format_pr_body({**_BASE_DECISION, "neighbor_routing": block}, _METRICS)
        assert "### Neighbor routing (report only)" in body
        assert "captured 2, recovered 0" in body

    def test_pr_body_silent_when_clean(self):
        block = {**self._BLOCK, "lost": 0, "captured": 0, "lost_to_target": 0}
        body = _format_pr_body({**_BASE_DECISION, "neighbor_routing": block}, _METRICS)
        assert "Neighbor routing" not in body

    def test_pr_body_silent_when_unavailable(self):
        block = {"available": False, "enforced": False, "reason": "no neighbors",
                 "target_tool": "search_files"}
        body = _format_pr_body({**_BASE_DECISION, "neighbor_routing": block}, _METRICS)
        assert "Neighbor routing" not in body

    def test_pr_body_without_block_unchanged(self):
        plain = _format_pr_body(_BASE_DECISION, _METRICS)
        assert _format_pr_body({**_BASE_DECISION, "neighbor_routing": None}, _METRICS) == plain


_PLAIN_DECISION = {"decision": "deploy", "decision_signal": "synthetic", "reason": "passed",
                   "baseline_chars": 100, "evolved_chars": 90, "cost_summary": {"total_usd": 0.5}}
_PLAIN_METRICS = {"baseline_mean": 0.5, "evolved_mean": 0.55}


def _with_bootstrap(**bootstrap_and_fields):
    fields = {k: bootstrap_and_fields.pop(k) for k in ("decision_rule_used", "decision_signal")
              if k in bootstrap_and_fields}
    return {**_PLAIN_DECISION, **fields, "bootstrap": bootstrap_and_fields}


class TestPRBodyBootstrapInterval:
    """The PR body shows the bootstrap interval and whether the gate used it."""

    def test_body_without_bootstrap_is_unchanged(self):
        assert _format_pr_body(_PLAIN_DECISION, _PLAIN_METRICS) == (
            "## Evolution decision: deploy\n\nDecision signal: `synthetic`\n\nReason: `passed`\n\n"
            "### Holdout score\n- baseline: `0.50`\n- evolved:  `0.55`\n- delta:    `+0.05`\n\n"
            "### Artifact size\n- baseline: `100` chars\n- evolved:  `90` chars (`-10`)\n\n"
            "### Cost\n- total: `$0.5000`\n\n---\n"
            "Generated by agent-self-evolution. Review and merge or close manually."
        )

    def test_interval_used_by_the_gate(self):
        body = _format_pr_body(_with_bootstrap(
            decision_rule_used="non_inferiority", lower_bound=-0.01, upper_bound=0.07, confidence=0.9,
        ), _PLAIN_METRICS)
        assert "### Bootstrap interval\n- 90% interval: `[-0.010, +0.070]`\n" in body
        assert "- used by the gate (non_inferiority)\n" in body

    def test_interval_informational_under_mean_only(self):
        body = _format_pr_body(_with_bootstrap(
            decision_rule_used="no_regression_only", lower_bound=-0.01, upper_bound=0.07, confidence=0.9,
        ), _PLAIN_METRICS)
        assert "- informational: the gate decided on the mean\n" in body

    def test_interval_informational_under_closed_loop(self):
        body = _format_pr_body(_with_bootstrap(
            decision_signal="closed_loop", decision_rule_used="non_inferiority",
            lower_bound=-0.01, upper_bound=0.07, confidence=0.9,
        ), _PLAIN_METRICS)
        assert "- informational: the gate decided on closed-loop task gain\n" in body
        assert "used by the gate" not in body

    def test_unknown_rule_has_no_label_line(self):
        body = _format_pr_body(_with_bootstrap(lower_bound=-0.01, upper_bound=0.07, confidence=0.9),
                               _PLAIN_METRICS)
        assert "- 90% interval: `[-0.010, +0.070]`\n\n" in body

    def test_no_interval_shows_na_with_sessions(self):
        body = _format_pr_body(_with_bootstrap(
            decision_rule_used="non_inferiority", lower_bound=None, upper_bound=None,
            confidence=0.9, n_groups=9, min_groups=15,
        ), _PLAIN_METRICS)
        assert "- 90% interval: N/A (only 9 independent sessions; at least 15 needed)\n" in body

    def test_one_missing_bound_is_na(self):
        body = _format_pr_body(_with_bootstrap(lower_bound=0.01, upper_bound=None, confidence=0.9),
                               _PLAIN_METRICS)
        assert "- 90% interval: N/A" in body

    def test_confidence_label_follows_the_decision(self):
        body = _format_pr_body(_with_bootstrap(lower_bound=0.0, upper_bound=0.1, confidence=0.95),
                               _PLAIN_METRICS)
        assert "- 95% interval:" in body

    def test_missing_or_null_confidence_defaults_to_90(self):
        for bootstrap in ({"lower_bound": 0.0, "upper_bound": 0.1},
                          {"lower_bound": 0.0, "upper_bound": 0.1, "confidence": None}):
            body = _format_pr_body({**_PLAIN_DECISION, "bootstrap": bootstrap}, _PLAIN_METRICS)
            assert "- 90% interval:" in body


class TestBaseCheck:
    REL = "skills/demo/SKILL.md"

    @staticmethod
    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    def _repo(self, tmp_path: Path, text: str = "v1\n", *, push: bool = True):
        bare, clone = tmp_path / "remote.git", tmp_path / "clone"
        subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
        subprocess.run(["git", "clone", str(bare), str(clone)], check=True, capture_output=True)
        self._git(clone, "checkout", "-b", "main")
        (clone / "README.md").write_text("readme\n")
        self._git(clone, "add", ".")
        self._git(clone, "commit", "-m", "seed")
        self._git(clone, "push", "-u", "origin", "main")
        path = clone / self.REL
        path.parent.mkdir(parents=True)
        path.write_text(text)
        self._git(clone, "add", ".")
        self._git(clone, "commit", "-m", "skill")
        if push:
            self._git(clone, "push", "origin", "main")
        return bare, clone

    def _create(self, clone: Path, tmp_path: Path, render):
        return _create(clone, render, source_artifact_relpath=self.REL)

    def _renderer(self, expected: str, new: str):
        return whole_file_renderer(
            expected_sha256=text_sha256(expected), new_text=new, target=self.REL
        )

    def test_stale_base_is_skipped_before_checkout(self, tmp_path: Path):
        bare, clone = self._repo(tmp_path)
        other = tmp_path / "other"
        subprocess.run(
            ["git", "clone", "-b", "main", str(bare), str(other)], check=True, capture_output=True
        )
        v2 = "v1\nStep 3: SECURITY NOTE\n"
        (other / self.REL).write_text(v2)
        self._git(other, "commit", "-am", "upstream edit")
        self._git(other, "push", "origin", "main")

        res = self._create(clone, tmp_path, self._renderer("v1\n", "v1 edited\n"))

        assert res.status == "skipped" and res.reason.startswith("base_changed: ")
        assert res.refusal.found_sha256 == text_sha256(v2)
        assert isinstance(res.refusal, DeployTargetChanged)
        assert res.base_sha256 == hashlib.sha256(v2.encode()).hexdigest()
        assert self._git(clone, "rev-parse", "--abbrev-ref", "HEAD") == "main"
        assert self._git(clone, "branch", "--list", "evolve/*") == ""
        assert self._git(bare, "branch", "--list", "evolve/*") == ""

    def test_matching_base_creates_pr_with_rendered_bytes(self, tmp_path: Path):
        bare, clone = self._repo(tmp_path)
        head_before = self._git(clone, "rev-parse", "HEAD")
        res = self._create(clone, tmp_path, self._renderer("v1\n", "v1 edited\n"))
        assert res.status == "created"
        assert res.base_sha256 == hashlib.sha256(b"v1\n").hexdigest()
        assert self._git(bare, "show", f"{res.branch}:{self.REL}") == "v1 edited"
        assert self._git(clone, "rev-parse", "--abbrev-ref", "HEAD") == "main"
        assert self._git(clone, "rev-parse", "HEAD") == head_before

    def test_absent_path_at_base_is_refused(self, tmp_path: Path):
        _, clone = self._repo(tmp_path, push=False)
        res = self._create(clone, tmp_path, self._renderer("v1\n", "v1 edited\n"))
        assert res.status == "skipped"
        assert res.refusal.found_sha256 is None
        assert "absent" in res.reason
        assert res.base_sha256 is None

    def test_crlf_checkout_matches(self, tmp_path: Path):
        _, clone = self._repo(tmp_path)
        (clone / ".gitattributes").write_text("*.md text eol=crlf\n")
        self._git(clone, "add", ".")
        self._git(clone, "commit", "-m", "attrs")
        self._git(clone, "push", "origin", "main")
        (clone / self.REL).unlink()
        self._git(clone, "checkout", "--", self.REL)
        expected = (clone / self.REL).read_text()
        res = self._create(clone, tmp_path, self._renderer(expected, "edited\n"))
        assert res.status == "created", res.reason

    def test_ident_checkout_matches(self, tmp_path: Path):
        _, clone = self._repo(tmp_path, "id: $Id$\n")
        (clone / ".gitattributes").write_text("*.md ident\n")
        self._git(clone, "add", ".")
        self._git(clone, "commit", "-m", "attrs")
        self._git(clone, "push", "origin", "main")
        (clone / self.REL).unlink()
        self._git(clone, "checkout", "--", self.REL)
        expected = (clone / self.REL).read_text()
        assert "$Id:" in expected
        res = self._create(clone, tmp_path, self._renderer(expected, "edited\n"))
        assert res.status == "created", res.reason

    def test_git_read_failure_is_failed(self, tmp_path: Path):
        _, clone = self._repo(tmp_path)
        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and "ls-tree" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd, returncode=128, stdout="", stderr="fatal: boom"
                )
            return real_run(cmd, *args, **kwargs)

        with patch("evolution.core.pr_automation.subprocess.run", side_effect=fake_run):
            res = create_pr(
                source_repo_root=clone,
                source_artifact_relpath=self.REL,
                artifact_name="demo",
                gate_decision={},
                metrics={},
                base_branch="main",
                branch_prefix="evolve/",
                draft=False,
                console=Console(file=io.StringIO()),
                render_artifact=self._renderer("v1\n", "e\n"),
            )
        assert res.status == "failed" and "git ls-tree failed" in res.reason
        assert self._git(clone, "branch", "--list", "evolve/*") == ""

    def test_renderer_error_is_failed_without_branching(self, tmp_path: Path):
        bare, clone = self._repo(tmp_path)
        head_before = self._git(clone, "rev-parse", "HEAD")

        def render(base):
            raise RuntimeError("boom")

        res = self._create(clone, tmp_path, render)

        assert res.status == "failed"
        assert res.reason.startswith("render failed: RuntimeError: boom")
        assert res.refusal is None
        assert res.base_sha256 is None
        assert self._git(clone, "rev-parse", "--abbrev-ref", "HEAD") == "main"
        assert self._git(clone, "rev-parse", "HEAD") == head_before
        assert self._git(clone, "status", "--porcelain") == ""
        assert self._git(clone, "branch", "--list", "evolve/*") == ""
        assert self._git(bare, "branch", "--list", "evolve/*") == ""


def _dirty_user_clone(tmp_path: Path) -> tuple[Path, Path, str]:
    """The base repo, then the user's clone on a local branch with an unpushed
    commit, a stash entry, a staged file, an unstaged edit and an untracked file.
    Returns the bare remote, the clone and the base sha."""
    bare, clone = _make_repo(tmp_path, _BASE_FILES)
    base = _git(clone, "rev-parse", "HEAD")
    _git(clone, "checkout", "-q", "-b", "work")
    (clone / "local.txt").write_text("unpushed\n")
    _git(clone, "add", "local.txt")
    _git(clone, "commit", "-qm", "unpushed")
    (clone / "README.md").write_text("stashed\n")
    _git(clone, "stash", "push", "-q")
    (clone / "staged.txt").write_text("staged\n")
    _git(clone, "add", "staged.txt")
    (clone / "README.md").write_text("unstaged edit\n")
    (clone / "untracked.txt").write_text("untracked\n")
    # Stale stat info for a clean tracked file: a `git status` refresh would rewrite the index.
    os.utime(clone / RUN_SH, ns=(1, 1))
    return bare, clone, base


def _boom(base):
    raise RuntimeError("boom")


def _scenario(name: str, tmp_path: Path, bare: Path, clone: Path):
    """Set up one isolation scenario; returns the ``subprocess.run`` stand-in and renderer."""
    run, render = _gh(), _demo_renderer()
    if name == "push_fails":
        _git(clone, "remote", "set-url", "--push", "origin", str(tmp_path / "nope.git"))
    elif name == "gh_fails":
        run = _gh(rc=1)
    elif name == "commit_hook_fails":
        _hook(clone, "pre-commit", "exit 1")
    elif name == "hook_stages_extra":
        _hook(clone, "pre-commit", "echo x > extra.txt && git add extra.txt")
    elif name == "hook_chmods_target":
        _hook(clone, "pre-commit", f"chmod +x {DEMO} && git add {DEMO}")
    elif name == "post_checkout_symlink":
        _hook(clone, "post-checkout", f"rm -f {DEMO}; ln -s {shlex.quote(str(clone / DEMO))} {DEMO}")
    elif name == "post_checkout_hardlink":
        _hook(clone, "post-checkout", f"rm -f {DEMO}; ln {shlex.quote(str(clone / DEMO))} {DEMO}")
    elif name == "user_repo_is_sparse":
        subprocess.run(["git", "-C", str(clone), "sparse-checkout", "set", "--no-cone", "/README.md"],
                       capture_output=True)
        assert not (clone / DEMO).exists()
    elif name == "render_error":
        render = _boom
    elif name == "base_changed":
        other = tmp_path / "other"
        subprocess.run(["git", "clone", "-q", "-b", "main", str(bare), str(other)],
                       check=True, capture_output=True)
        (other / DEMO).write_text("v1\nupstream\n")
        _git(other, "commit", "-qam", "upstream edit")
        _git(other, "push", "-q", "origin", "main")
    return run, render


class TestCheckoutIsolation:
    @pytest.mark.parametrize(
        "scenario, expected_status, branch_expected",
        [
            ("success", "created", True),
            ("push_fails", "failed", False),
            ("gh_fails", "failed", True),
            ("commit_hook_fails", "failed", False),
            ("hook_stages_extra", "failed", False),
            ("hook_chmods_target", "failed", False),
            ("post_checkout_symlink", "created", True),
            ("post_checkout_hardlink", "created", True),
            ("user_repo_is_sparse", "created", True),
            ("render_error", "failed", False),
            ("base_changed", "skipped", False),
        ],
    )
    def test_checkout_untouched(
        self, tmp_path: Path, temp_root: Path, scenario, expected_status, branch_expected,
    ):
        bare, clone, base = _dirty_user_clone(tmp_path)
        run, render = _scenario(scenario, tmp_path, bare, clone)
        before = _snapshot(clone)

        res = _create(clone, render, run=run)

        _assert_only_pushed_ref_added(before, _snapshot(clone), res,
                                      base_moves=scenario == "base_changed")
        assert os.listdir(temp_root) == []
        assert res.status == expected_status, res.reason
        assert bool(_git(bare, "branch", "--list", "evolve/*")) is branch_expected
        assert res.pushed == ("yes" if branch_expected else "no")
        if branch_expected:
            assert _changed_paths(bare, base, res.branch) == [DEMO]
            assert _blob(bare, f"{res.branch}:{DEMO}") == b"v1 edited\n"
            assert _mode(bare, res.branch, DEMO) == "100644"

    def test_base_pinned_against_concurrent_fetch(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        base = _git(clone, "rev-parse", "HEAD")
        other = tmp_path / "other"
        subprocess.run(["git", "clone", "-q", "-b", "main", str(bare), str(other)],
                       check=True, capture_output=True)
        (other / DEMO).write_text("moved on\n")
        _git(other, "commit", "-qam", "elsewhere")
        _git(other, "push", "-q", "origin", "HEAD:refs/heads/other")
        _git(clone, "fetch", "-q", "origin", "other")
        moved = _git(clone, "rev-parse", "origin/other")
        real_run = _gh()

        def run(cmd, *args, **kwargs):
            result = real_run(cmd, *args, **kwargs)
            if cmd[0] == "git" and _subcommand(cmd) == "rev-parse" and cmd[-1].endswith("^{commit}"):
                real_run(["git", "-C", str(clone), "update-ref", "refs/remotes/origin/main", moved],
                         check=True, capture_output=True)
            return result

        seen = []
        renderer = _demo_renderer()

        def render(data):
            seen.append(data)
            return renderer(data)

        res = _create(clone, render, run=run)

        assert res.status == "created", res.reason
        assert seen == [b"v1\n"]
        assert _git(bare, "rev-parse", f"{res.branch}^") == base

    def test_post_checkout_hook_does_not_run(self, tmp_path: Path, temp_root: Path):
        _, clone = _make_repo(tmp_path, _BASE_FILES)
        marker = tmp_path / "marker"
        _hook(clone, "post-checkout", f"touch {shlex.quote(str(marker))}")
        res = _create(clone, _demo_renderer())
        assert res.status == "created", res.reason
        assert not marker.exists()

    def test_success_pushes_exactly_the_rendered_file(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        base = _git(clone, "rev-parse", "HEAD")
        seen = []

        def render(data):
            seen.append(data)
            return RUN_SH_EVOLVED

        res = _create(clone, render, source_artifact_relpath=RUN_SH)

        assert res.status == "created", res.reason
        assert seen == [RUN_SH_BASE]
        assert _changed_paths(bare, base, res.branch) == [RUN_SH]
        assert _blob(bare, f"{res.branch}:{RUN_SH}") == RUN_SH_EVOLVED
        assert _mode(bare, res.branch, RUN_SH) == "100755"
        assert _git(bare, "rev-parse", f"{res.branch}^") == base

    def test_new_path_commits_as_100644(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        base = _git(clone, "rev-parse", "HEAD")
        new = "skills/new/SKILL.md"
        seen = []

        def render(data):
            seen.append(data)
            return b"brand new\n"

        res = _create(clone, render, source_artifact_relpath=new)

        assert res.status == "created", res.reason
        assert seen == [None]
        assert _changed_paths(bare, base, res.branch) == [new]
        assert _blob(bare, f"{res.branch}:{new}") == b"brand new\n"
        assert _mode(bare, res.branch, new) == "100644"
        assert not (clone / "skills" / "new").exists()

    def test_no_local_branch_is_created(self, tmp_path: Path, temp_root: Path):
        _, clone, _ = _dirty_user_clone(tmp_path)
        before = _git(clone, "for-each-ref", "refs/heads")
        res = _create(clone, _demo_renderer())
        assert res.status == "created", res.reason
        assert _git(clone, "for-each-ref", "refs/heads") == before

    def test_unpushed_local_commit_not_in_pr(self, tmp_path: Path, temp_root: Path):
        bare, clone, _ = _dirty_user_clone(tmp_path)
        res = _create(clone, _demo_renderer())
        assert res.status == "created", res.reason
        tree = _git(bare, "ls-tree", "-r", "--name-only", res.branch).split()
        assert "local.txt" not in tree and DEMO in tree

    def test_dirty_tree_does_not_block_or_leak(self, tmp_path: Path, temp_root: Path):
        bare, clone, base = _dirty_user_clone(tmp_path)
        res = _create(clone, _demo_renderer())
        assert res.status == "created", res.reason
        assert _changed_paths(bare, base, res.branch) == [DEMO]
        assert (clone / "README.md").read_text() == "unstaged edit\n"

    def test_target_edited_after_read_still_opens_pr(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        renderer = _demo_renderer()

        def render(data):
            (clone / DEMO).write_text("local edit\n")
            return renderer(data)

        res = _create(clone, render)

        assert res.status == "created", res.reason
        assert _blob(bare, f"{res.branch}:{DEMO}") == b"v1 edited\n"
        assert (clone / DEMO).read_text() == "local edit\n"

    def test_source_root_may_be_a_linked_worktree(self, tmp_path: Path, temp_root: Path):
        _, clone = _make_repo(tmp_path, _BASE_FILES)
        src = tmp_path / "src"
        _git(clone, "worktree", "add", "-q", "--detach", str(src), "HEAD")
        head = _git(src, "rev-parse", "HEAD")

        res = _create(src, _demo_renderer())

        assert res.status == "created", res.reason
        listed = _git(clone, "worktree", "list", "--porcelain")
        assert f"worktree {src.resolve()}" in listed or f"worktree {src}" in listed
        assert _git(src, "rev-parse", "HEAD") == head
        assert os.listdir(temp_root) == []

    def test_cleanup_failure_is_reported_not_raised(self, tmp_path: Path, temp_root: Path):
        _, clone = _make_repo(tmp_path, _BASE_FILES)
        inner = _gh()

        def run(cmd, *args, **kwargs):
            if cmd[0] == "git" and _subcommand(cmd) == "worktree" and "remove" in cmd:
                return subprocess.CompletedProcess(cmd, 1, "", "fatal: cannot remove\n")
            return inner(cmd, *args, **kwargs)

        out = io.StringIO()
        res = _create(clone, _demo_renderer(), run=run, console=Console(file=out, width=200))

        assert res.status == "created", res.reason
        assert os.listdir(temp_root) == []
        text = " ".join(out.getvalue().split())
        assert "Could not remove the temporary worktree" in text
        assert "worktree remove --force" in text
        assert ("If the directory is already gone, git worktree prune is safe only when no "
                "other worktree of this repository is on a missing volume.") in text

    def test_cleanup_never_prunes_repo_wide(self, tmp_path: Path, temp_root: Path):
        _, clone = _make_repo(tmp_path, _BASE_FILES)
        user_wt = tmp_path / "user_wt"
        _git(clone, "worktree", "add", "-q", "--detach", str(user_wt), "HEAD")
        user_wt_path = _git(user_wt, "rev-parse", "--show-toplevel")
        shutil.rmtree(user_wt)
        run = _recording()

        res = _create(clone, _demo_renderer(), run=run)

        assert res.status == "created", res.reason
        assert f"worktree {user_wt_path}\n" in _git(clone, "worktree", "list", "--porcelain") + "\n"
        assert not [c for c in run.calls if _subcommand(c) == "worktree" and "prune" in c]

    def test_filemode_false_repo_keeps_exec_bit(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        _git(clone, "config", "core.fileMode", "false")
        res = _create(clone, lambda data: RUN_SH_EVOLVED, source_artifact_relpath=RUN_SH)
        assert res.status == "created", res.reason
        assert _mode(bare, res.branch, RUN_SH) == "100755"


class TestConfinedWrite:
    @pytest.fixture
    def wt(self, tmp_path: Path) -> Path:
        wt = tmp_path / "wt"
        wt.mkdir()
        return wt

    @pytest.fixture
    def outside(self, tmp_path: Path) -> Path:
        outside = tmp_path / "user.txt"
        outside.write_bytes(b"user data\n")
        return outside

    @pytest.fixture
    def elsewhere(self, tmp_path: Path) -> Path:
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        return elsewhere

    def test_hardlinked_target_is_replaced_not_written_through(self, wt: Path, outside: Path):
        os.link(outside, wt / "a.txt")
        _write_confined(wt, "a.txt", b"new\n", 0o644)
        assert outside.read_bytes() == b"user data\n"
        assert os.stat(wt / "a.txt").st_ino != os.stat(outside).st_ino
        assert (wt / "a.txt").read_bytes() == b"new\n"
        assert stat.S_IMODE(os.stat(wt / "a.txt").st_mode) == 0o644

    def test_symlinked_target_is_replaced_not_followed(self, wt: Path, outside: Path):
        os.symlink(outside, wt / "a.txt")
        _write_confined(wt, "a.txt", b"new\n", 0o644)
        assert outside.read_bytes() == b"user data\n"
        assert not (wt / "a.txt").is_symlink()
        assert (wt / "a.txt").read_bytes() == b"new\n"

    def test_symlinked_parent_dir_is_refused(self, wt: Path, elsewhere: Path):
        os.symlink(elsewhere, wt / "skills")
        with pytest.raises(OSError):
            _write_confined(wt, "skills/x.md", b"new\n", 0o644)
        assert os.listdir(elsewhere) == []

    def test_parent_swapped_after_walk_cannot_redirect(
        self, wt: Path, elsewhere: Path, monkeypatch,
    ):
        (wt / "skills").mkdir()
        real_open = os.open
        swapped = []

        def fake_open(path, flags, mode=0o777, *, dir_fd=None):
            fd = real_open(path, flags, mode, dir_fd=dir_fd)
            if path == "skills" and not swapped:
                os.rename(wt / "skills", wt / "skills_orig")
                os.symlink(elsewhere, wt / "skills")
                swapped.append(True)
            return fd

        monkeypatch.setattr(os, "open", fake_open)
        _write_confined(wt, "skills/x.md", b"new\n", 0o644)
        monkeypatch.undo()

        assert swapped
        assert (wt / "skills_orig" / "x.md").read_bytes() == b"new\n"
        assert os.listdir(elsewhere) == []

    def test_target_replaced_by_directory_is_refused(self, wt: Path):
        (wt / "a.txt").mkdir()
        with pytest.raises(IsADirectoryError):
            _write_confined(wt, "a.txt", b"new\n", 0o644)

    @pytest.mark.parametrize("mode", [0o644, 0o755])
    def test_mode_set_explicitly(self, wt: Path, mode: int):
        old = os.umask(0o077)
        try:
            _write_confined(wt, "a.txt", b"new\n", mode)
        finally:
            os.umask(old)
        assert stat.S_IMODE(os.stat(wt / "a.txt").st_mode) == mode

    @pytest.mark.parametrize(
        "existing, requested", [(0o600, 0o755), (0o644, 0o755), (0o755, 0o644)],
    )
    def test_existing_target_gets_the_requested_mode(self, wt: Path, existing: int, requested: int):
        (wt / "a.txt").write_bytes(b"old\n")
        os.chmod(wt / "a.txt", existing)
        old = os.umask(0o077)
        try:
            _write_confined(wt, "a.txt", b"new\n", requested)
        finally:
            os.umask(old)
        assert stat.S_IMODE(os.stat(wt / "a.txt").st_mode) == requested
        assert (wt / "a.txt").read_bytes() == b"new\n"

    def test_missing_parent_dirs_are_created(self, wt: Path):
        _write_confined(wt, "skills/new/SKILL.md", b"new\n", 0o644)
        assert (wt / "skills/new/SKILL.md").read_bytes() == b"new\n"
        assert (wt / "skills/new").is_dir()

    def test_symlink_planted_at_missing_parent_is_refused(
        self, wt: Path, elsewhere: Path, monkeypatch,
    ):
        def fake_mkdir(name, mode=0o777, *, dir_fd=None):
            os.symlink(elsewhere, name, dir_fd=dir_fd)
            raise FileExistsError(errno.EEXIST, "exists", name)

        monkeypatch.setattr(os, "mkdir", fake_mkdir)
        with pytest.raises(OSError):
            _write_confined(wt, "skills/x.md", b"new\n", 0o644)
        monkeypatch.undo()
        assert os.listdir(elsewhere) == []

    @pytest.mark.parametrize(
        "relpath",
        ["/abs", "a/../b", "./a", "a/./b", "", "a//b", "a/", "a\x00b", "a\tb", "a\nb", "a\x7fb"],
        ids=["abs", "dotdot", "dot", "inner_dot", "empty", "double_slash", "trailing_slash",
             "nul", "tab", "newline", "del"],
    )
    def test_unsafe_relpath_refused_before_git(self, tmp_path: Path, relpath: str):
        assert not _safe_relpath(relpath)
        with patch("evolution.core.pr_automation.subprocess.run") as run:
            res = create_pr(**_kwargs(tmp_path, source_artifact_relpath=relpath))
        assert res.status == "failed"
        assert res.reason == f"unsafe artifact path: {relpath!r}"
        run.assert_not_called()

    def test_safe_relpaths_are_accepted(self):
        for relpath in ("SKILL.md", "skills/café/SKILL.md", "a\\b/c.md", "skills/.hidden/x"):
            assert _safe_relpath(relpath), relpath

    def test_absolute_path_without_repo_is_still_skipped(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run") as run:
            res = create_pr(**_kwargs(
                tmp_path, source_repo_root=None, source_artifact_relpath="/abs/SKILL.md"
            ))
        assert res.status == "skipped"
        run.assert_not_called()


class TestCommitVerification:
    def test_hook_staging_extra_file_fails_before_push(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        _hook(clone, "pre-commit", "echo x > extra.txt && git add extra.txt")
        res = _create(clone, _demo_renderer())
        assert res.status == "failed"
        assert res.reason.startswith("commit does not match the rendered artifact: changed paths")
        assert "extra.txt" in res.reason
        assert _remote_branches(bare) == []
        assert res.pushed == "no"

    def test_hook_rewriting_target_fails_before_push(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        _hook(clone, "pre-commit", f"echo tampered > {DEMO} && git add {DEMO}")
        res = _create(clone, _demo_renderer())
        assert res.status == "failed"
        assert res.reason.startswith("commit does not match the rendered artifact: ")
        assert "blob" in res.reason
        assert _remote_branches(bare) == []

    def test_hook_changing_mode_fails_before_push(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        _hook(clone, "pre-commit", f"chmod +x {DEMO} && git add {DEMO}")
        res = _create(clone, _demo_renderer())
        assert res.status == "failed"
        assert "100755" in res.reason and "100644" in res.reason
        assert _remote_branches(bare) == []

    @pytest.mark.parametrize("kind, mode", [("symlink", "120000"), ("submodule", "160000")])
    def test_unsupported_base_mode_refused(self, tmp_path: Path, temp_root: Path, kind, mode):
        bare, clone = _make_repo(tmp_path, {"README.md": (b"readme\n", 0o644)})
        if kind == "symlink":
            (clone / "skills/demo").mkdir(parents=True)
            os.symlink("../../README.md", clone / DEMO)
            _git(clone, "add", DEMO)
        else:
            head = _git(clone, "rev-parse", "HEAD")
            _git(clone, "update-index", "--add", "--cacheinfo", f"160000,{head},{DEMO}")
        _git(clone, "commit", "-qm", kind)
        _git(clone, "push", "-q", "origin", "main")
        run = _recording()

        res = _create(clone, _demo_renderer(), run=run)

        assert res.status == "failed"
        assert res.reason == f"unsupported base entry mode: {mode}"
        assert not [c for c in run.calls if c[0] == "git" and _subcommand(c) == "worktree"]

    def test_push_uses_verified_sha_not_head(self, tmp_path: Path):
        run = _fake_git()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
            res = create_pr(**_kwargs(tmp_path))
        assert res.status == "created"
        push = next(cmd for sub, cmd, _ in run.calls if sub == "push")
        assert push[-1].startswith(f"{SHA}:")
        assert not push[-1].startswith("HEAD")

    def test_non_ascii_path_verifies(self, tmp_path: Path, temp_root: Path):
        rel = "skills/café/SKILL.md"
        bare, clone = _make_repo(tmp_path, {rel: (b"v1\n", 0o644)})
        res = _create(clone, lambda data: b"v2\n", source_artifact_relpath=rel)
        assert res.status == "created", res.reason
        assert _blob(bare, f"{res.branch}:{rel}") == b"v2\n"


class TestPushOutcome:
    @staticmethod
    def _wrapper(on_push):
        inner = _gh()

        def run(cmd, *args, **kwargs):
            if cmd[0] == "git" and _subcommand(cmd) == "push":
                return on_push(inner, cmd, *args, **kwargs)
            return inner(cmd, *args, **kwargs)

        run.gh_calls = inner.gh_calls
        return run

    def test_push_failure_after_remote_update_reports_yes(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)

        def on_push(inner, cmd, *args, **kwargs):
            inner(cmd, *args, **kwargs)
            return subprocess.CompletedProcess(cmd, 1, "", "fatal: the remote end hung up unexpectedly")

        run = self._wrapper(on_push)
        res = _create(clone, _demo_renderer(), run=run)

        assert res.status == "failed"
        assert res.pushed == "yes"
        assert "hung up" in res.reason
        assert run.gh_calls == []
        assert _git(bare, "rev-parse", res.branch) == res.commit_sha

    def test_push_timeout_after_remote_update_reports_yes(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)

        def on_push(inner, cmd, *args, **kwargs):
            inner(cmd, *args, **kwargs)
            raise subprocess.TimeoutExpired(cmd, 60)

        run = self._wrapper(on_push)
        res = _create(clone, _demo_renderer(), run=run)

        assert res.status == "failed"
        assert res.pushed == "yes"
        assert res.reason == "git push timed out after 60s"
        assert run.gh_calls == []
        assert _git(bare, "rev-parse", res.branch) == res.commit_sha

    def test_rejected_push_reports_no(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        hook = bare / "hooks" / "pre-receive"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        res = _create(clone, _demo_renderer())
        assert res.status == "failed"
        assert res.pushed == "no"
        assert "pre-receive hook declined" in res.reason

    def test_unverifiable_push_reports_unknown(self, tmp_path: Path, temp_root: Path):
        _, clone = _make_repo(tmp_path, _BASE_FILES)
        _git(clone, "remote", "set-url", "--push", "origin", str(tmp_path / "bogus.git"))
        inner = _gh()

        def run(cmd, *args, **kwargs):
            if cmd[0] == "git" and _subcommand(cmd) == "ls-remote":
                return subprocess.CompletedProcess(cmd, 128, "", "fatal: unreachable")
            return inner(cmd, *args, **kwargs)

        res = _create(clone, _demo_renderer(), run=run)
        assert res.status == "failed"
        assert res.pushed == "unknown"

    def test_exception_after_push_started_reports_unknown(self, tmp_path: Path, temp_root: Path):
        _, clone = _make_repo(tmp_path, _BASE_FILES)

        def on_push(inner, cmd, *args, **kwargs):
            raise RuntimeError("boom")

        res = _create(clone, _demo_renderer(), run=self._wrapper(on_push))

        assert res.status == "failed"
        assert res.reason == "internal error: RuntimeError: boom"
        assert res.pushed == "unknown"
        assert os.listdir(temp_root) == []

    @pytest.mark.parametrize(
        "stdout, rc, expected",
        [
            ("{sha}\trefs/heads/{b}\n", 0, "yes"),
            ("{other}\trefs/heads/{b}\n", 0, "unknown"),
            ("{sha}\trefs/heads/x/{b}\n", 0, "no"),
            ("", 2, "no"),
            ("", 128, "unknown"),
            (OSError("cannot run"), None, "unknown"),
        ],
        ids=["exact", "other_sha", "other_ref", "absent", "error", "oserror"],
    )
    def test_settle_push_compares_refname_and_sha(self, tmp_path: Path, stdout, rc, expected):
        b, sha, other = "evolve/x-1", "1" * 40, "2" * 40
        if isinstance(stdout, BaseException):
            effect = stdout
        else:
            effect = [subprocess.CompletedProcess(
                [], rc, stdout.format(sha=sha, other=other, b=b), "")]
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=effect) as run:
            assert _settle_push(tmp_path, b, sha) == expected
        cmd = run.call_args.args[0]
        assert cmd == ["git", "ls-remote", "--exit-code", "origin", f"refs/heads/{b}"]
        assert run.call_args.kwargs["cwd"] == str(tmp_path)


class TestCheckoutChangeWarning:
    def test_hook_that_moves_user_head_is_reported(self, tmp_path: Path, temp_root: Path, caplog):
        _, clone = _make_repo(tmp_path, _BASE_FILES)
        _hook(clone, "pre-commit",
              f"unset GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE; git -C {shlex.quote(str(clone))} checkout -q -b moved")
        out = io.StringIO()
        with caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
            res = _create(clone, _demo_renderer(), console=Console(file=out, width=200))

        assert res.status == "created", res.reason
        assert _git(clone, "symbolic-ref", "HEAD") == "refs/heads/moved"
        [message] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        match = re.fullmatch(
            r"Your checkout's (.+) changed while --create-pr ran\. The framework does not write "
            r"there: a git hook or filter you configured, or another git command run meanwhile, did\.",
            message,
        )
        assert match
        # Whether checkout -b rewrites the index depends on the git version.
        assert {"branch", "local branches"} <= set(match.group(1).split(", ")) <= {
            "branch", "index", "local branches"}
        assert message in " ".join(out.getvalue().split())

    def test_side_effecting_filter_runs_outside_the_guarantee(self, tmp_path: Path, temp_root: Path):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        marker = tmp_path / "marker"
        _git(clone, "config", "filter.side.clean", "sh -c " + shlex.quote(f"echo x >> {shlex.quote(str(marker))}; cat"))
        (clone / ".gitattributes").write_text("*.md filter=side\n")
        _git(clone, "add", ".gitattributes")
        _git(clone, "commit", "-qm", "attrs")
        _git(clone, "push", "-q", "origin", "main")
        before = _snapshot(clone)
        marker.unlink(missing_ok=True)
        out = io.StringIO()

        res = _create(clone, _demo_renderer(), console=Console(file=out, width=200))

        assert res.status == "created", res.reason
        assert marker.exists()
        _assert_only_pushed_ref_added(before, _snapshot(clone), res)
        assert "changed while" not in out.getvalue()

    def test_no_warning_when_unchanged(self, tmp_path: Path, temp_root: Path, caplog):
        _, clone = _make_repo(tmp_path, _BASE_FILES)
        out = io.StringIO()
        with caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
            res = _create(clone, _demo_renderer(), console=Console(file=out, width=200))
        assert res.status == "created", res.reason
        assert out.getvalue() == ""
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_index_is_hashed_not_refreshed(self, tmp_path: Path):
        kwargs = _kwargs(tmp_path)
        run = _fake_git()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
            assert create_pr(**kwargs).status == "created"
        in_source = [sub for sub, _, cwd in run.calls if cwd == str(kwargs["source_repo_root"])]
        assert in_source
        assert not set(in_source) & {"status", "update-index", "diff-files", "diff-index"}
        assert not [cmd for _, cmd, _ in run.calls if "-C" in cmd]

    def test_gh_and_worktree_remove_run_in_source_root(self, tmp_path: Path, temp_root: Path):
        kwargs = _kwargs(tmp_path)
        run = _fake_git()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
            assert create_pr(**kwargs).status == "created"
        root = str(kwargs["source_repo_root"])
        picked = [(sub, cwd) for sub, cmd, cwd in run.calls
                  if sub in ("gh", "fetch") or (sub == "worktree" and "remove" in cmd)]
        assert sorted(sub for sub, _ in picked) == ["fetch", "gh", "worktree"]
        assert {cwd for _, cwd in picked} == {root}

    def test_gh_runs_without_optional_locks(self, tmp_path: Path):
        run = _fake_git()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
            assert create_pr(**_kwargs(tmp_path)).status == "created"
        [gh_kwargs] = [kw for sub, kw in run.kwargs if sub == "gh"]
        assert gh_kwargs["env"]["GIT_OPTIONAL_LOCKS"] == "0"

    def test_warning_that_cannot_print_keeps_the_result(self, tmp_path: Path, caplog):
        class BrokenConsole(Console):
            def print(self, *args, **kwargs):
                raise BrokenPipeError(errno.EPIPE, "broken pipe")

        with patch("evolution.core.pr_automation.subprocess.run", side_effect=_fake_git()), \
                patch("evolution.core.pr_automation._fingerprint_changes", return_value=["HEAD"]), \
                caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
            res = create_pr(**_kwargs(tmp_path, console=BrokenConsole(file=io.StringIO())))
        assert res.status == "created", res.reason
        assert res.pushed == "yes"
        assert "BrokenPipeError" in caplog.text

    def test_fingerprint_on_detached_linked_worktree(self, tmp_path: Path, temp_root: Path):
        _, clone = _make_repo(tmp_path, _BASE_FILES)
        src = tmp_path / "src"
        _git(clone, "worktree", "add", "-q", "--detach", str(src), "HEAD")

        fingerprint = _checkout_fingerprint(src)

        assert fingerprint is not None
        assert fingerprint["branch"] == ""
        assert re.fullmatch(r"[0-9a-f]{64}", fingerprint["index"])
        assert fingerprint["HEAD"] == _git(src, "rev-parse", "HEAD")
        out = io.StringIO()
        res = _create(src, _demo_renderer(), console=Console(file=out, width=200))
        assert res.status == "created", res.reason
        assert "changed while --create-pr ran" not in out.getvalue()

    def test_fingerprint_changes_ignores_missing_snapshots(self):
        assert _fingerprint_changes(None, {"HEAD": "a"}) == []
        assert _fingerprint_changes({"HEAD": "a"}, None) == []
        assert _fingerprint_changes({"HEAD": "a"}, {"HEAD": "b"}) == ["HEAD"]

    def test_fingerprint_failure_is_none(self, tmp_path: Path):
        assert _checkout_fingerprint(tmp_path / "gone") is None


class TestOsErrorsBecomeFailed:
    @pytest.mark.parametrize(
        "sub, exc, pushed",
        [
            ("fetch", PermissionError(13, "denied"), "no"),
            ("worktree", NotADirectoryError(20, "nd"), "no"),
            ("add", PermissionError(13, "denied"), "no"),
            ("push", PermissionError(13, "denied"), "no"),
            ("gh", PermissionError(13, "denied"), "yes"),
        ],
    )
    def test_os_error_is_failed(self, tmp_path: Path, temp_root: Path, sub, exc, pushed):
        overrides = {sub: exc}
        if sub == "push":
            overrides["ls-remote"] = subprocess.CompletedProcess([], 2, "", "")
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=_fake_git(overrides)):
            res = create_pr(**_kwargs(tmp_path))
        assert res.status == "failed"
        assert type(exc).__name__ in res.reason
        assert res.pushed == pushed
        assert os.listdir(temp_root) == []

    def test_mkdtemp_oserror_is_failed(self, tmp_path: Path):
        run = _fake_git()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run), \
                patch("evolution.core.pr_automation.tempfile.mkdtemp", side_effect=OSError("no space")):
            res = create_pr(**_kwargs(tmp_path))
        assert res.status == "failed"
        assert res.reason.startswith("temporary directory could not be created: OSError")
        assert res.pushed == "no"
        assert "worktree" not in [c[0] for c in run.calls]

    def test_confined_write_oserror_is_failed(self, tmp_path: Path, temp_root: Path):
        run = _fake_git()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run), \
                patch("evolution.core.pr_automation._write_confined", side_effect=OSError("loop")):
            res = create_pr(**_kwargs(tmp_path))
        assert res.status == "failed"
        assert res.reason.startswith(f"unsafe worktree path: {REL!r}: OSError")
        assert "add" not in [c[0] for c in run.calls]
        assert os.listdir(temp_root) == []

    def test_missing_cwd_is_not_reported_as_git_missing(self, tmp_path: Path):
        res = create_pr(**_kwargs(tmp_path, source_repo_root=tmp_path / "gone"))
        assert res.status == "failed"
        assert res.reason.startswith("git fetch could not run: FileNotFoundError")
        assert "not found on PATH" not in res.reason


class TestPostSideEffectExceptions:
    def test_exception_after_push_keeps_pushed_state(self, tmp_path: Path, temp_root: Path, caplog):
        bare, clone = _make_repo(tmp_path, _BASE_FILES)
        with patch("evolution.core.pr_automation._run_gh", side_effect=RuntimeError("late")), \
                caplog.at_level(logging.ERROR, logger="evolution.core.pr_automation"):
            res = _create(clone, _demo_renderer())
        assert res.status == "failed"
        assert res.pushed == "yes"
        assert res.branch and res.commit_sha
        assert _git(bare, "rev-parse", res.branch) == res.commit_sha
        assert res.reason.startswith("internal error: RuntimeError: late")
        assert "Traceback" in caplog.text
        assert os.listdir(temp_root) == []

    def test_exception_before_side_effects_propagates(self, tmp_path: Path):
        run = _fake_git()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run), \
                patch("evolution.core.pr_automation._format_pr_body", side_effect=RuntimeError("fmt")), \
                pytest.raises(RuntimeError, match="fmt"):
            create_pr(**_kwargs(tmp_path))
        assert "worktree" not in [c[0] for c in run.calls]


class TestFailureReasonDetail:
    def test_git_failure_that_prints_only_to_stdout_keeps_the_text_and_exit_code(self, tmp_path: Path):
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        ok, reason = _run_git(["commit", "-m", "x"], cwd=repo)
        assert not ok
        assert re.match(r"git commit failed \(exit 1\): .*nothing", reason, re.DOTALL)

    def test_git_failure_without_output_says_so(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run",
                   return_value=subprocess.CompletedProcess([], 3, b"", b"")):
            ok, reason = _run_git(["fetch"], cwd=tmp_path, text=False)
        assert (ok, reason) == (False, "git fetch failed (exit 3): no output")

    def test_binary_stdout_is_decoded(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run",
                   return_value=subprocess.CompletedProcess([], 1, b"only stdout", b"")):
            ok, reason = _run_git(["fetch"], cwd=tmp_path, text=False)
        assert reason == "git fetch failed (exit 1): only stdout"

    def test_gh_failure_prefers_stderr_then_stdout(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run",
                   return_value=subprocess.CompletedProcess([], 1, "out text", "")):
            _, reason = _run_gh(["pr", "create"], cwd=tmp_path)
        assert reason == "gh pr create failed (exit 1): out text"
        with patch("evolution.core.pr_automation.subprocess.run",
                   return_value=subprocess.CompletedProcess([], 4, "out text", "err text")):
            _, reason = _run_gh(["pr", "create"], cwd=tmp_path)
        assert reason == "gh pr create failed (exit 4): err text"


class TestFailureLogging:
    def test_push_failure_is_logged_once_with_its_reason(self, tmp_path: Path, temp_root: Path, caplog):
        run = _fake_git({"push": _fail("fatal: denied")})
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run), \
                caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
            res = create_pr(**_kwargs(tmp_path))
        assert res.status == "failed"
        messages = [r.getMessage() for r in caplog.records if "--create-pr failed" in r.getMessage()]
        assert messages == [f"--create-pr failed: {res.reason}"]
        assert "denied" in messages[0]

    def test_early_failure_is_logged(self, tmp_path: Path, caplog):
        run = _fake_git({"fetch": _fail("fatal: no remote")})
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run), \
                caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
            res = create_pr(**_kwargs(tmp_path))
        assert "--create-pr failed: " + res.reason in caplog.text

    def test_internal_error_is_not_logged_twice(self, tmp_path: Path, temp_root: Path, caplog):
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=_fake_git()), \
                patch("evolution.core.pr_automation._verify_commit", side_effect=RuntimeError("boom")), \
                caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
            res = create_pr(**_kwargs(tmp_path))
        assert res.reason.startswith("internal error: RuntimeError")
        assert "--create-pr failed" not in caplog.text

    def test_fingerprint_failure_is_a_warning(self, tmp_path: Path, caplog):
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=OSError("no git")), \
                caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
            assert _checkout_fingerprint(tmp_path) is None
        [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert "checkout fingerprint" in record.getMessage()
        assert "no git" in record.getMessage()

    def test_unsettled_push_is_a_warning(self, tmp_path: Path, caplog):
        for result in (OSError("gone"), subprocess.CompletedProcess([], 128, "", "fatal: unreachable")):
            caplog.clear()
            with patch("evolution.core.pr_automation.subprocess.run",
                       **({"side_effect": result} if isinstance(result, Exception) else {"return_value": result})), \
                    caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
                assert _settle_push(tmp_path, "b", SHA) == "unknown"
            [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
            assert "ls-remote" in record.getMessage()
            assert ("gone" in record.getMessage()) or ("unreachable" in record.getMessage())

class TestDiscardWorktree:
    def test_never_raises_and_removes_temp_root(self, tmp_path: Path, caplog):
        tmp = tmp_path / "evolve_pr_x"
        (tmp / "wt").mkdir(parents=True)
        out = io.StringIO()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=RuntimeError("x")), \
                caplog.at_level(logging.WARNING, logger="evolution.core.pr_automation"):
            _discard_worktree(tmp_path, tmp, tmp / "wt", Console(file=out, width=200))
        assert not tmp.exists()
        [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert record.getMessage().startswith("removing the temporary worktree")
        assert record.exc_info is not None

    def test_without_a_worktree_only_the_temp_root_is_removed(self, tmp_path: Path):
        tmp = tmp_path / "evolve_pr_x"
        tmp.mkdir()
        out = io.StringIO()
        with patch("evolution.core.pr_automation.subprocess.run") as run:
            _discard_worktree(tmp_path, tmp, None, Console(file=out, width=200))
        assert not tmp.exists()
        run.assert_not_called()
        assert out.getvalue() == ""


class TestVerifyCommit:
    def test_wrong_parent_is_reported(self, tmp_path: Path):
        run = _fake_git({"rev-list": subprocess.CompletedProcess([], 0, f"{SHA} {'e' * 40}\n", "")})
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=run):
            problem = _verify_commit(tmp_path, base_sha=BASE, sha=SHA, relpath=REL,
                                     expected_mode="100644", rendered=b"x")
        assert problem == f"parents {['e' * 40]!r}, expected [{BASE!r}]"

    def test_matching_commit_has_no_problem(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=_fake_git()):
            assert _verify_commit(tmp_path, base_sha=BASE, sha=SHA, relpath=REL,
                                  expected_mode="100644", rendered=b"x") is None


class TestPrFailure:
    @pytest.mark.parametrize("status", ["created", "skipped"])
    def test_only_a_failed_result_is_a_failure(self, status):
        assert pr_failure(PRResult(status), base_branch="main") is None

    def test_failed_result_becomes_an_exception(self):
        result = PRResult("failed", reason="push failed", pushed="yes")
        exc = pr_failure(result, base_branch="main")
        assert isinstance(exc, PRFailed)
        assert str(exc) == "push failed"
        assert exc.result is result
        assert exc.base_branch == "main"
        assert exc.run_dir is None
        assert EXIT_PR_FAILED == 5

    def test_a_failed_pr_is_not_a_refused_deploy(self):
        exc = PRFailed(PRResult("failed"), base_branch="main")
        assert not isinstance(exc, DeployRefused)
        assert isinstance(exc, RuntimeError)

    def test_block_carries_the_push_state(self):
        assert pr_block_from_result(PRResult("failed", pushed="unknown"))["pushed"] == "unknown"

    def test_disabled_block_matches_the_result_block_keys(self):
        assert set(disabled_pr_block()) == set(pr_block_from_result(PRResult("created")))
        assert disabled_pr_block()["pushed"] == "no"

    @pytest.mark.parametrize("pushed", ["yes", "unknown", "no"])
    def test_render_pr_failure(self, tmp_path: Path, pushed):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "evolved_skill.md").write_text("x")
        result = PRResult(
            "failed", reason="gh failed", branch="evolve/x", commit_sha="c" * 40, pushed=pushed,
        )
        text = render_pr_failure(
            PRFailed(result, base_branch="main"),
            run_dir=run_dir, kept=[Path("evolved_skill.md"), Path("missing.md")],
        )
        assert text.startswith("✗ --create-pr failed: gh failed")
        assert ("gh pr create --head evolve/x --base main" in text) == (pushed != "no")
        assert ("git ls-remote origin refs/heads/evolve/x" in text) == (pushed == "unknown")
        assert ("Nothing was pushed." in text) == (pushed == "no")
        assert ("(commit " + "c" * 12 + ")" in text) == (pushed == "yes")
        assert "did not directly modify your checkout" in text
        kept_line = next(line for line in text.splitlines() if line.startswith("  Kept:"))
        assert str(run_dir / "evolved_skill.md") in kept_line
        assert "missing.md" not in kept_line

    def test_render_pr_failure_without_a_commit_sha(self):
        result = PRResult("failed", reason="gh failed", branch="evolve/x", pushed="yes")
        text = render_pr_failure(PRFailed(result, base_branch="main"), run_dir=None, kept=[])
        assert "Branch evolve/x was pushed (commit unknown)" in text

    def test_render_pr_failure_without_a_run_dir_lists_kept_paths_as_given(self):
        result = PRResult("failed", reason="push failed", pushed="no")
        text = render_pr_failure(
            PRFailed(result, base_branch="main"), run_dir=None, kept=[Path("evolved_skill.md")],
        )
        assert "  Kept: evolved_skill.md" in text.splitlines()

    def test_render_pr_failure_with_nothing_kept(self, tmp_path: Path):
        result = PRResult("failed", reason="push failed", pushed="no")
        text = render_pr_failure(
            PRFailed(result, base_branch="main"), run_dir=tmp_path, kept=[Path("missing.md")],
        )
        assert text.splitlines()[-1] == "  Kept: none"
