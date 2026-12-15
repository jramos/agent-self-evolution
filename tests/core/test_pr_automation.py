"""Tests for ``evolution.core.pr_automation``.

Covers the orchestration paths (skip / failed / created) with mocked
subprocess plus a single integration test against an ephemeral local
git pair to confirm the real `git`/file-copy choreography works.
"""

import hashlib
import re
import subprocess
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console

from evolution.core.deploy_target import DeployTargetChanged, text_sha256, whole_file_renderer

from evolution.core.pr_automation import (
    _branch_name,
    _format_pr_body,
    create_pr,
    find_git_root,
)


def _ok(stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=stderr)


def _fail(stderr: str, stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=1, stdout=stdout, stderr=stderr)


_LS_TREE = _ok(stdout="100644 blob abc\tskills/test/SKILL.md\n")
_CAT_FILE = subprocess.CompletedProcess(args=[], returncode=0, stdout=b"baseline", stderr=b"")


def _happy_path_side_effect(pr_url: str = "https://github.com/o/r/pull/42"):
    """Return a side_effect that walks the happy-path subprocess sequence.

    Order mirrors create_pr's orchestration: status, fetch, ls-tree,
    cat-file --filters, checkout, add, commit, rev-parse, push, gh pr create.
    """
    responses = [
        _ok(stdout=""),               # git status --porcelain (clean)
        _ok(),                         # git fetch
        _ok(stdout="100644 blob abc\tskills/test/SKILL.md\n"),  # git ls-tree
        subprocess.CompletedProcess(args=[], returncode=0, stdout=b"baseline", stderr=b""),  # git cat-file
        _ok(),                         # git checkout -b
        _ok(),                         # git add
        _ok(),                         # git commit
        _ok(stdout="abc1234\n"),       # git rev-parse HEAD
        _ok(),                         # git push
        _ok(stdout=f"{pr_url}\n"),     # gh pr create
    ]
    return responses


class TestPRAutomation:
    def _kwargs(self, tmp_path: Path, **overrides):
        source_root = tmp_path / "source"
        (source_root / "skills" / "test").mkdir(parents=True)
        (source_root / "skills" / "test" / "SKILL.md").write_text("baseline")
        defaults = dict(
            source_repo_root=source_root,
            source_artifact_relpath="skills/test/SKILL.md",
            artifact_name="test-skill",
            gate_decision={"decision_signal": "synthetic", "decision": "deploy"},
            metrics={"baseline_mean": 0.40, "evolved_mean": 0.55, "delta": 0.15},
            base_branch="main",
            branch_prefix="evolve/",
            draft=False,
            allow_dirty=False,
            console=Console(),
            render_artifact=lambda base: b"evolved content",
        )
        defaults.update(overrides)
        return defaults

    def test_happy_path_creates_pr(self, tmp_path: Path):
        responses = _happy_path_side_effect("https://github.com/o/r/pull/123")
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=responses):
            result = create_pr(**self._kwargs(tmp_path))
        assert result.status == "created"
        assert result.url == "https://github.com/o/r/pull/123"
        assert result.branch.startswith("evolve/test-skill-")
        assert result.commit_sha == "abc1234"

    def test_happy_path_reads_base_before_branching(self, tmp_path: Path):
        responses = _happy_path_side_effect()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=responses) as run:
            create_pr(**self._kwargs(tmp_path))
        cmds = [c.args[0] for c in run.call_args_list]
        assert len(cmds) == 10
        assert [c[1] for c in cmds[:5]] == ["status", "fetch", "ls-tree", "cat-file", "checkout"]
        assert cmds[3][:3] == ["git", "cat-file", "--filters"]
        assert cmds[9][0] == "gh"

    def test_skipped_when_source_repo_root_is_none(self, tmp_path: Path):
        with patch("evolution.core.pr_automation.subprocess.run") as run:
            result = create_pr(**self._kwargs(tmp_path, source_repo_root=None))
        assert result.status == "skipped"
        assert "git-backed" in result.reason
        assert result.branch is None
        assert result.commit_sha is None
        assert result.url is None
        run.assert_not_called()

    def test_skipped_on_dirty_tree_when_allow_dirty_false(self, tmp_path: Path):
        responses = [_ok(stdout=" M file.txt\n?? other.txt\n")]
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=responses):
            result = create_pr(**self._kwargs(tmp_path))
        assert result.status == "skipped"
        assert "dirty" in result.reason.lower()

    def test_proceeds_on_dirty_tree_when_allow_dirty_true(self, tmp_path: Path):
        responses = [
            _ok(stdout=" M file.txt\n"),    # dirty status — but ignored
            _ok(),                            # fetch
            _ok(stdout="100644 blob abc\tskills/test/SKILL.md\n"),  # ls-tree
            subprocess.CompletedProcess(args=[], returncode=0, stdout=b"baseline", stderr=b""),  # cat-file
            _ok(),                            # checkout
            _ok(),                            # add
            _ok(),                            # commit
            _ok(stdout="deadbee\n"),          # rev-parse
            _ok(),                            # push
            _ok(stdout="https://github.com/o/r/pull/9\n"),  # gh pr create
        ]
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=responses):
            result = create_pr(**self._kwargs(tmp_path, allow_dirty=True))
        assert result.status == "created"
        assert result.url == "https://github.com/o/r/pull/9"

    def test_failed_when_gh_not_on_path(self, tmp_path: Path):
        responses = [
            _ok(stdout=""),
            _ok(), _LS_TREE, _CAT_FILE, _ok(), _ok(), _ok(),
            _ok(stdout="abc1234\n"),
            _ok(),
            FileNotFoundError("gh: command not found"),
        ]
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=responses):
            result = create_pr(**self._kwargs(tmp_path))
        assert result.status == "failed"
        assert "gh" in result.reason.lower()
        assert result.branch is not None
        assert result.commit_sha == "abc1234"

    def test_failed_when_push_fails_captures_stderr(self, tmp_path: Path):
        responses = [
            _ok(stdout=""),
            _ok(), _LS_TREE, _CAT_FILE, _ok(), _ok(), _ok(),
            _ok(stdout="abc1234\n"),
            _fail(stderr="remote: Permission denied to user@example.com\n"),
        ]
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=responses):
            result = create_pr(**self._kwargs(tmp_path))
        assert result.status == "failed"
        assert "Permission denied" in result.reason
        assert result.branch is not None
        assert result.commit_sha == "abc1234"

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
                allow_dirty=False,
                console=Console(),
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

    @pytest.fixture(autouse=True)
    def _git_env(self, monkeypatch):
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
        for who in ("AUTHOR", "COMMITTER"):
            monkeypatch.setenv(f"GIT_{who}_NAME", "t")
            monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@t")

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
        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "gh":
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="https://example.invalid/pr/1\n", stderr=""
                )
            return real_run(cmd, *args, **kwargs)

        with patch("evolution.core.pr_automation.subprocess.run", side_effect=fake_run):
            return create_pr(
                source_repo_root=clone,
                source_artifact_relpath=self.REL,
                artifact_name="demo",
                gate_decision={"decision_signal": "synthetic", "decision": "deploy"},
                metrics={},
                base_branch="main",
                branch_prefix="evolve/",
                draft=False,
                allow_dirty=False,
                console=Console(),
                render_artifact=render,
            )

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
        res = self._create(clone, tmp_path, self._renderer("v1\n", "v1 edited\n"))
        assert res.status == "created"
        assert res.base_sha256 == hashlib.sha256(b"v1\n").hexdigest()
        assert self._git(clone, "show", f"HEAD:{self.REL}") == "v1 edited"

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
                allow_dirty=False,
                console=Console(),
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
