"""metrics.json records the sha256 of the exact bytes written to
baseline_manifest.json and evolved_manifest.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evolution.tools.evolve_tool import _manifest_text, _manifest_to_dict
from evolution.tools.tool_source import ToolManifest
from tests.tools.test_evolve_tool_cl_aware_gate import FIXTURES
from tests.tools.test_evolve_tool_deletion_report import _run

BASELINE = "Find files by name — café-safe glob patterns, sorted by modification time."
EVOLVED = "Find files by name — café-safe globs, newest first."


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    data = json.loads((FIXTURES / "multiple_tools.json").read_text())
    for tool in data["tools"]:
        if tool["name"] == "search_files":
            tool["description"] = BASELINE
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "metrics.json").read_text())


class TestManifestText:
    def test_manifest_text_is_the_unchanged_serialisation(self, manifest: Path):
        loaded = ToolManifest.from_json_file(manifest)
        assert _manifest_text(loaded) == json.dumps(_manifest_to_dict(loaded), indent=2) + "\n"


class TestToolArtifactHashes:
    def test_metrics_hashes_match_the_manifests_on_disk(self, manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        payload = _run(manifest, run_dir, evolved=EVOLVED)

        assert payload["decision"] == "deploy"
        metrics = _metrics(run_dir)
        baseline, evolved = run_dir / "baseline_manifest.json", run_dir / "evolved_manifest.json"
        assert metrics["baseline_sha256"] == _sha256(baseline)
        assert metrics["evolved_sha256"] == _sha256(evolved)
        assert metrics["baseline_sha256"] != metrics["evolved_sha256"]
        for path in (baseline, evolved):
            assert b"\r\n" not in path.read_bytes()

    def test_hash_matches_after_a_passing_benchmark_hook(self, manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        with patch(
            "evolution.tools.evolve_tool.run_benchmark_hook",
            return_value={"passed": True, "exit_code": 0},
        ) as hook:
            payload = _run(manifest, run_dir, evolved=EVOLVED, benchmark_cmd="x")

        hook.assert_called_once()
        assert payload["decision"] == "deploy"
        metrics = _metrics(run_dir)
        assert metrics["baseline_sha256"] == _sha256(run_dir / "baseline_manifest.json")
        assert metrics["evolved_sha256"] == _sha256(run_dir / "evolved_manifest.json")
