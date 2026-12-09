"""Shape of the committed skill-routing suite, its catalog snapshot and policy baseline."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

from evolution.validation.task import TaskSuite, split_train_holdout
from evolution.validation.validator import check_skill_routing, skills_tree_sha256

SUITES = Path(__file__).resolve().parents[2] / "evolution" / "validation" / "suites"
SUITE = SUITES / "skill_routing.jsonl"
CATALOG = SUITES / "skill_routing_catalog"
POLICY = SUITES / "skill_routing_policy.txt"

FULLSTACK = {
    "code-reviewer", "security-reviewer", "secure-code-guardian", "fullstack-guardian",
    "test-master", "playwright-expert", "debugging-wizard", "architecture-designer",
    "microservices-architect", "cloud-architect", "api-designer", "graphql-architect",
    "database-optimizer", "sql-pro", "postgres-pro", "django-expert", "fastapi-expert",
    "python-pro", "react-expert", "nextjs-developer", "vue-expert", "typescript-pro",
    "devops-engineer", "kubernetes-specialist", "terraform-engineer", "sre-engineer",
    "monitoring-expert", "prompt-engineer", "rag-architect", "fine-tuning-expert",
}
SUPERPOWERS = {
    "brainstorming", "diagnosing-superpowers", "dispatching-parallel-agents",
    "executing-plans", "finishing-a-development-branch", "receiving-code-review",
    "requesting-code-review", "subagent-driven-development", "systematic-debugging",
    "test-driven-development", "using-git-worktrees", "using-superpowers",
    "verification-before-completion", "writing-plans", "writing-skills",
}
LICENSE_SHA256 = {
    "LICENSE-superpowers": "a37e0e9697144819e1d965176ac4ae5bc3fa02d11e7812036bbcadf6dafe2400",
    "LICENSE-fullstack-dev-skills": "06dcddbb6908a0c6dd4a9e8ec822eea41d5a460a53089fecccc8a68049e99241",
}
POLICY_SHA256 = "d328fe8fcbd7930899eaef3c963ce901ef69b023c67f05ad16be488a24aeca39"


def _suite() -> TaskSuite:
    return TaskSuite.from_jsonl(SUITE)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def test_suite_loads_and_is_pinned():
    tasks = _suite().tasks
    assert len(tasks) == 136
    train, holdout = split_train_holdout(tasks, holdout_ratio=0.5, seed=0)
    assert (len(train), len(holdout)) == (56, 80)
    for side, expected in ((train, (40, 16)), (holdout, (40, 40))):
        positives = sum(1 for t in side if t.acceptable_skills)
        assert (positives, len(side) - positives) == expected


def test_every_row_is_skill_select_with_ignored_meta():
    for t in _suite().tasks:
        assert t.expected_action == "skill_select"
        assert t.ignored_skills == ("using-superpowers",)


def test_catalog_has_expected_45_skills():
    dirs = {p.name for p in CATALOG.iterdir() if p.is_dir()}
    assert dirs == FULLSTACK | SUPERPOWERS
    assert all((CATALOG / name / "SKILL.md").is_file() for name in dirs)
    assert all(sorted(p.name for p in (CATALOG / n).iterdir()) == ["SKILL.md"] for n in dirs)


def test_manifest_matches_files():
    manifest = json.loads((CATALOG / "manifest.json").read_text())
    files = {p.relative_to(CATALOG).as_posix() for p in CATALOG.rglob("*") if p.is_file()}
    files.discard("manifest.json")
    assert set(manifest["files"]) == files
    for rel, sha in manifest["files"].items():
        assert hashlib.sha256((CATALOG / rel).read_bytes()).hexdigest() == sha
    assert manifest["tree_sha256"] == skills_tree_sha256(CATALOG)


def test_manifest_sources_cover_every_skill_once():
    sources = json.loads((CATALOG / "manifest.json").read_text())["sources"]
    assert set(sources["fullstack-dev-skills"]["skills"]) == FULLSTACK
    assert set(sources["superpowers"]["skills"]) == SUPERPOWERS
    assert (sources["fullstack-dev-skills"]["version"], sources["superpowers"]["version"]) == (
        "0.4.12", "7.0.2")
    for src in sources.values():
        lic = (CATALOG / src["license_file"]).read_bytes()
        assert hashlib.sha256(lic).hexdigest() == src["license_sha256"]


def test_license_hashes_pinned():
    for name, sha in LICENSE_SHA256.items():
        assert hashlib.sha256((CATALOG / name).read_bytes()).hexdigest() == sha


def test_policy_file_sha_pinned():
    assert hashlib.sha256(POLICY.read_bytes()).hexdigest() == POLICY_SHA256


def test_routing_checks_pass_on_real_catalog():
    suite = _suite()
    check_skill_routing(suite.tasks, suite_dir=SUITE.parent, default_skills_src=CATALOG,
                        runner=SimpleNamespace(supports_skill_routing=True))


def test_no_prompt_in_both_splits():
    train, holdout = split_train_holdout(_suite().tasks, holdout_ratio=0.5, seed=0)

    def norm(t):
        return " ".join(t.user_message.casefold().split())

    assert not ({norm(t) for t in train} & {norm(t) for t in holdout})


def test_no_near_duplicate_across_splits():
    train, holdout = split_train_holdout(_suite().tasks, holdout_ratio=0.5, seed=0)
    worst = max(_jaccard(h.user_message, t.user_message) for h in holdout for t in train)
    assert worst < 0.5


def test_holdout_positives_cover_unused_skills():
    train, holdout = split_train_holdout(_suite().tasks, holdout_ratio=0.5, seed=0)
    targeted = {s for t in train for s in t.acceptable_skills or ()}
    unused = (FULLSTACK | SUPERPOWERS) - targeted - {"using-superpowers"}
    covered = {s for t in holdout for s in t.acceptable_skills or ()}
    assert unused <= covered


def test_real_routing_suite_dry_runs(tmp_path):
    from click.testing import CliRunner

    from evolution.prompts.evolve_prompt_section import main

    out = tmp_path / "out"
    res = CliRunner().invoke(main, [
        "--target", "claude", "--section", "SKILL_USE_POLICY",
        "--claude-md", str(tmp_path / "CLAUDE.md"), "--baseline-override-file", str(POLICY),
        "--tasks", str(SUITE), "--skills-src", str(CATALOG), "--saturation-ceiling", "0.85",
        "--max-growth", "2.0", "--dry-run", "--output-dir", str(out),
    ])
    assert res.exit_code == 0, res.output
    ri = json.loads((out / "gate_decision.json").read_text())["run_inputs"]
    assert (ri["split"], ri["n_train"], ri["n_holdout"], ri["valset"]) == ("pinned", 56, 80, "train")
    assert ri["baseline_sha256"] == POLICY_SHA256
    manifest = json.loads((CATALOG / "manifest.json").read_text())
    assert ri["skills_src_tree_sha256"] == manifest["tree_sha256"]
