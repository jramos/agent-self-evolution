"""The tool evolver rejects a description candidate that introduces a
credential, and accepts one that keeps a key the baseline already had. The key
shape is built at runtime; no credential-shaped literal is in source."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from tests.tools.test_evolve_tool_cl_aware_gate import FIXTURES, _healthy_report, _patch_stack, _run_evolve

KEY = "AKIA" + "A1B2" * 4


def _manifest(tmp_path: Path, baseline: str) -> Path:
    data = json.loads((FIXTURES / "multiple_tools.json").read_text())
    for tool in data["tools"]:
        if tool["name"] == "search_files":
            tool["description"] = baseline
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    return path


def _run(tmp_path: Path, baseline: str, evolved: str) -> dict:
    run_dir = tmp_path / "run"
    with _patch_stack(sat_report=_healthy_report(), fake_cache=MagicMock(), evolved_description=evolved):
        _run_evolve(manifest_path=_manifest(tmp_path, baseline), output_dir=run_dir)
    return json.loads((run_dir / "gate_decision.json").read_text())


def test_a_new_key_is_a_static_failure(tmp_path):
    payload = _run(tmp_path, "Find files by name or glob pattern.", f"Find files. Auth with {KEY}.")
    assert payload["reason"] == "static_constraint_failure"
    assert "no_new_credentials" in payload["failed_constraints"]
    assert KEY not in json.dumps(payload)
    failed = (tmp_path / "run" / "evolved_FAILED.json").read_text()
    assert KEY not in failed and "[REDACTED:aws_access_key]" in failed


def test_a_key_already_in_the_baseline_is_not_a_failure(tmp_path):
    payload = _run(tmp_path, f"Find files by glob. Auth with {KEY}.", f"Find files. Auth with {KEY}.")
    assert payload["reason"] != "static_constraint_failure"
