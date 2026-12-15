"""Real-bug harvester for the code-evolution measurement campaign.

Mines a target repo's git history for authentic tool bugs. A commit that fixed a
tool — touching both ``tools/X.py`` and its ``tests/tools/test_X.py`` — pairs the
PARENT commit's (buggy) tool source with the fix commit's test. That parent state
is a real bug iff the pre-fix source fails ≥1 test the upstream fix ran and passed. The
fix commit is kept as a ground-truth **oracle**: the campaign verifies a repair by
behavioral match to the upstream fix, so the harvest never needs the held-out
split (whose independence is limited).

Records **refs, not blobs** — sources are re-materialized from git at run time.
Validity is established in the real :class:`WorktreeEnv` (full env + conftest), not
a bare tmpdir, so the harvester is not limited to self-contained tools.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Literal

from evolution.code.outcomes import RunOutcomes, observed_pass
from evolution.code.worktree import (
    ContainmentError,
    NonAuthoritativeRunError,
    WorktreeEnv,
    WorktreeError,
)

_GIT_TIMEOUT = 120


@dataclass(frozen=True)
class Candidate:
    """A commit that fixed a tool, before validity is established."""

    tool_path: str  # repo-relative, e.g. tools/fuzzy_match.py
    test_path: str  # repo-relative, e.g. tests/tools/test_fuzzy_match.py
    fix_sha: str
    parent_sha: str


@dataclass(frozen=True)
class HarvestedBug:
    """A validated organism: a real bug with an upstream-fix oracle.

    ``bug_tests`` are the test node-ids the parent fails and the upstream fix
    was observed passing — the bug-catching subset (robust to env-flaky tests
    elsewhere in the file). The campaign repairs against these and verifies the
    repair behaves like the oracle.
    """

    tool_path: str
    test_path: str
    fix_sha: str
    parent_sha: str
    bug_tests: tuple[str, ...]  # node-id suffixes the parent fails & the fix passes
    fail_excerpt: str = ""


InvalidReason = Literal["not_valid", "run_inconclusive", "worktree_failed", "source_missing"]


@dataclass(frozen=True)
class Invalid:
    """A candidate that yielded no organism, and why.

    ``reason`` is ``not_valid`` (the parent fails no test the fix ran and passed),
    ``run_inconclusive`` (a test run established nothing), ``worktree_failed`` or
    ``source_missing``.
    """

    reason: InvalidReason


def _git(repo: Path, *args: str, timeout: int = _GIT_TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=timeout
    )


def tool_for_test(test_relpath: str) -> str | None:
    """Map ``tests/tools/test_X.py`` → ``tools/X.py`` (the repo convention)."""
    name = test_relpath.rsplit("/", 1)[-1]
    if not (name.startswith("test_") and name.endswith(".py")):
        return None
    return "tools/" + name[len("test_"):]


def discover_targets(repo: Path) -> list[tuple[str, str]]:
    """All ``(tool_path, test_path)`` pairs where both files exist at HEAD.

    No import/self-containment filter: validity runs in the real worktree (full
    env), so fixture-using tests are in scope — which is what widens the supply
    beyond the handful of self-contained tools.
    """
    res = _git(repo, "ls-files", "tests/tools/test_*.py")
    pairs: list[tuple[str, str]] = []
    for test_path in res.stdout.splitlines():
        test_path = test_path.strip()
        tool_path = tool_for_test(test_path)
        if not tool_path:
            continue
        if (repo / tool_path).exists():
            pairs.append((tool_path, test_path))
    return pairs


def harvest_candidates(
    repo: Path,
    targets: list[tuple[str, str]] | None = None,
    *,
    max_commits_per_tool: int = 40,
    since_days: int | None = None,
) -> list[Candidate]:
    """Bug-fix-shaped commits: those touching both the tool and its test.

    Cheap (git only). Each candidate's validity is established later in a worktree.
    ``since_days`` restricts to commits within that recency window (the monitor
    sentinel uses it to scan the recent stream rather than all history).
    """
    targets = targets if targets is not None else discover_targets(repo)
    since_args = ["--since", f"{since_days} days ago"] if since_days else []
    candidates: list[Candidate] = []
    for tool_path, test_path in targets:
        log = _git(repo, "log", "--format=%H %P", "-n", str(max_commits_per_tool),
                   *since_args, "--no-merges", "--", test_path)
        for line in log.stdout.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue  # root commit (no parent) — can't form a parent/fix pair
            fix_sha, parent_sha = parts[0], parts[1]
            # Keep only commits that also touched the tool itself (a fix, not a
            # test-only edit) — the bug-fix shape.
            touched = _git(repo, "show", "--name-only", "--format=", fix_sha)
            files = {ln.strip() for ln in touched.stdout.splitlines() if ln.strip()}
            if tool_path in files and test_path in files:
                candidates.append(Candidate(tool_path, test_path, fix_sha, parent_sha))
    return candidates


def stratify(candidates: list[Candidate], *, max_per_tool: int | None = 3) -> list[Candidate]:
    """Round-robin interleave candidates across tools, capping per tool.

    Commits from one tool are not independent organisms (they share a code
    surface and failure modes), and `harvest_candidates` returns them grouped by
    tool. Interleaving + a per-tool cap keeps the campaign's organism-level sample
    diverse so its cluster statistics aren't dominated by one prolific tool.
    """
    by_tool: dict[str, list[Candidate]] = {}
    for c in candidates:
        by_tool.setdefault(c.tool_path, []).append(c)
    if max_per_tool is not None:
        by_tool = {t: cs[:max_per_tool] for t, cs in by_tool.items()}
    out: list[Candidate] = []
    queues = list(by_tool.values())
    i = 0
    while any(queues):
        q = queues[i % len(queues)]
        if q:
            out.append(q.pop(0))
        i += 1
        if i % len(queues) == 0:
            queues = [q for q in queues if q]
            i = 0
            if not queues:
                break
    return out


def establish_organism(
    env: WorktreeEnv, tool_path: str, test_path: str, parent_src: str,
) -> tuple[tuple[str, ...], RunOutcomes]:
    """The bug tests and the oracle's outcomes for one organism.

    The worktree must hold the upstream fix. Its run of ``test_path`` is the
    reference every repair is compared against, so it must be complete evidence:
    recorded, fully reported, nothing deselected and nothing failing to collect.
    A bug test is a test the parent fails that the oracle ran and passed; a test
    the fix skips is no evidence the fix repaired it. Leaves ``parent_src`` on disk.
    """
    run = env.run_test(test_path, extra_args=["--tb=no"])
    oracle = run.outcomes if run.outcomes is not None else RunOutcomes(
        recorded=False, process_exit=run.exit_code)
    if not oracle.complete or oracle.collect_errors or oracle.deselected:
        raise NonAuthoritativeRunError(
            f"oracle run of {test_path} is not complete evidence: exit {run.exit_code}, "
            f"unreported {list(oracle.unreported[:5])}, collect errors "
            f"{sorted(oracle.collect_errors)[:5]}, deselected {sorted(oracle.deselected)[:5]}"
        )
    env.write_tool(tool_path, parent_src)
    parent = env.failing_tests(test_path)
    return tuple(sorted(n for n in parent if observed_pass(oracle, n))), oracle


def validate_candidate(
    repo: Path, c: Candidate, *, base_python: str | None = None
) -> HarvestedBug | Invalid:
    """Establish oracle-validity for one candidate, in the real worktree.

    A candidate is valid iff there is a non-empty ``bug_tests`` set — tests the
    buggy parent fails that the upstream fix ran and passed. Env-flaky tests
    elsewhere in the file (network/service tests that fail regardless of the bug)
    fail in the oracle too, so they never become bug tests. Otherwise the
    :class:`Invalid` names why the candidate was dropped.
    """
    try:
        env = WorktreeEnv.create(repo, base_ref=c.fix_sha, base_python=base_python)
    except WorktreeError:
        return Invalid("worktree_failed")
    try:
        env.assert_authoritative(c.tool_path.split("/")[0])
        parent_src = _git(repo, "show", f"{c.parent_sha}:{c.tool_path}")
        if parent_src.returncode != 0:
            return Invalid("source_missing")
        # worktree is at fix_sha → the tool on disk is the upstream fix (oracle).
        bug_tests, _ = establish_organism(env, c.tool_path, c.test_path, parent_src.stdout)
        if not bug_tests:
            return Invalid("not_valid")
        return HarvestedBug(
            tool_path=c.tool_path, test_path=c.test_path, fix_sha=c.fix_sha,
            parent_sha=c.parent_sha, bug_tests=bug_tests,
            fail_excerpt="; ".join(bug_tests[:5]),
        )
    except ContainmentError:
        raise  # systemic: a broken sandbox is not this candidate's problem
    except NonAuthoritativeRunError:
        logging.warning("candidate %s@%s: inconclusive test run, not classified",
                        c.tool_path, c.fix_sha[:10])
        return Invalid("run_inconclusive")
    except WorktreeError:
        return Invalid("worktree_failed")
    finally:
        env.destroy()


def recon(
    repo: Path,
    candidates: list[Candidate],
    *,
    target_valid: int = 20,
    cap: int | None = None,
    base_python: str | None = None,
    on_result=None,
) -> list[HarvestedBug]:
    """Validate candidates until ``target_valid`` oracle-valid bugs are found (or
    ``cap`` candidates are checked). Pure git + worktree + pytest — no LM spend.
    ``on_result(candidate, result)`` is called after each check with the
    :class:`HarvestedBug` or the :class:`Invalid` naming why it was dropped.
    """
    valid: list[HarvestedBug] = []
    for i, c in enumerate(candidates):
        if cap is not None and i >= cap:
            break
        result = validate_candidate(repo, c, base_python=base_python)
        if on_result is not None:
            on_result(c, result)
        if isinstance(result, HarvestedBug):
            valid.append(result)
            if len(valid) >= target_valid:
                break
    return valid
