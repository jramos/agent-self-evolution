"""metrics.json records the sha256 of the exact bytes written to
baseline_skill.md and evolved_skill.md, so a hand-edited artifact can be
detected before it is applied."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tests.skills.test_evolve_skill_cl_aware_gate import (
    _SKILL_FRONTMATTER,
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _patch_stack,
    _run_evolve,
)
from tests.skills.test_evolve_skill_deletion_report import _cl_cache, _run_healthy
from tests.skills.test_evolve_skill_unchanged_candidate import (
    _FLOOR_TEXT,
    _compiled_floor,
    _floor_report,
)

_BODY = "Use this skill for the café deploy — always tag the release first."
_EVOLVED_BODY = "Use this skill for the café deploy — tag, then push the tags."


@pytest.fixture
def skills_root(tmp_path: Path) -> Path:
    root = tmp_path / "skills"
    (root / "demo-skill").mkdir(parents=True)
    (root / "demo-skill" / "SKILL.md").write_text(
        f"---\n{_SKILL_FRONTMATTER}\n---\n\n{_BODY}\n", encoding="utf-8",
    )
    return root


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "metrics.json").read_text())


class TestSkillArtifactHashes:
    def test_metrics_hashes_match_the_files_on_disk(
        self, skills_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        _run_healthy(skills_root, _EVOLVED_BODY)

        assert _latest_gate_decision(tmp_path)["decision"] == "deploy"
        run_dir = _latest_run_dir(tmp_path)
        metrics = _metrics(run_dir)
        baseline, evolved = run_dir / "baseline_skill.md", run_dir / "evolved_skill.md"
        assert metrics["baseline_sha256"] == _sha256(baseline)
        assert metrics["evolved_sha256"] == _sha256(evolved)
        assert metrics["baseline_sha256"] != metrics["evolved_sha256"]
        assert "café" in evolved.read_text(encoding="utf-8")
        for path in (baseline, evolved):
            assert b"\r\n" not in path.read_bytes()

    def test_floor_deploy_hashes_the_floor_not_the_evolved_candidate(
        self, skills_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_floor_report([1.0] * 7),
            fake_cache=_cl_cache([True, True, True, True, True, False, False]),
            evolved_body=_EVOLVED_BODY,
        ), _compiled_floor():
            _run_evolve(skill_dir=skills_root, extra_kwargs={"compile_floor": True})

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("deploy", "floor_fallback")
        run_dir = _latest_run_dir(tmp_path)
        evolved = run_dir / "evolved_skill.md"
        assert _FLOOR_TEXT in evolved.read_text(encoding="utf-8")
        assert _metrics(run_dir)["evolved_sha256"] == _sha256(evolved)

    def test_hash_matches_after_a_passing_benchmark_hook(
        self, skills_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_body=_EVOLVED_BODY,
        ), patch(
            "evolution.skills.evolve_skill.run_benchmark_hook",
            return_value={"passed": True, "exit_code": 0},
        ) as hook:
            _run_evolve(skill_dir=skills_root, extra_kwargs={"benchmark_cmd": "x"})

        hook.assert_called_once()
        assert _latest_gate_decision(tmp_path)["decision"] == "deploy"
        run_dir = _latest_run_dir(tmp_path)
        metrics = _metrics(run_dir)
        assert metrics["baseline_sha256"] == _sha256(run_dir / "baseline_skill.md")
        assert metrics["evolved_sha256"] == _sha256(run_dir / "evolved_skill.md")
