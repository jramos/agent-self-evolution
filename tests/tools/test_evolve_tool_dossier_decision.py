"""The tool evolver passes its real decision to build_lineage and write_dossier,
so a reject dossier says "rejected" instead of "deployed"."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tests.tools.test_evolve_tool_cl_aware_gate import (
    FIXTURES,
    _healthy_report,
    _patch_stack,
    _run_evolve,
)

_LINEAGE = {
    "deployed_idx": 1, "best_idx": 1, "n_candidates": 2,
    "seed_text": "Find things.", "live_baseline_text": "Find things.", "selection": {},
    "candidates": [
        {"idx": 0, "parents": None, "val_aggregate": 0.5, "text": "Find things."},
        {"idx": 1, "parents": [0], "val_aggregate": 0.6, "text": "Find files by glob."},
    ],
}
_LONG = ("Find files in the repository by name pattern or glob; "
         "returns matching file paths from anywhere under the project root. ") * 4


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    dst = tmp_path / "manifest.json"
    dst.write_text((FIXTURES / "multiple_tools.json").read_text())
    return dst


def _run(manifest: Path, run_dir: Path, *, extra=None, **stack) -> tuple[dict, MagicMock, str]:
    with _patch_stack(sat_report=_healthy_report(), fake_cache=MagicMock(), **stack), \
            patch("evolution.tools.evolve_tool.build_lineage", return_value=_LINEAGE) as lineage:
        _run_evolve(manifest_path=manifest, output_dir=run_dir, extra_kwargs=extra)
    payload = json.loads((run_dir / "gate_decision.json").read_text())
    return payload, lineage, (run_dir / "dossier.md").read_text()


def test_deploy_passes_deploy(manifest, tmp_path):
    payload, lineage, dossier = _run(manifest, tmp_path / "run")
    assert payload["decision"] == lineage.call_args.kwargs["decision"] == "deploy"
    assert "## Deploy diff" in dossier


def test_lineage_records_the_suite_hash_the_cache_loaded(manifest, tmp_path):
    cache = MagicMock()
    cache.suite_sha256 = "abc123"
    with _patch_stack(sat_report=_healthy_report(), fake_cache=cache), \
            patch("evolution.tools.evolve_tool.build_lineage", return_value=_LINEAGE) as lineage:
        _run_evolve(manifest_path=manifest, output_dir=tmp_path / "run")
    assert lineage.call_args.kwargs["suite_sha256"] == "abc123"


def test_lineage_suite_hash_is_empty_without_a_suite(manifest, tmp_path):
    _, lineage, _ = _run(manifest, tmp_path / "run", extra={"closed_loop_suite_path": None})
    assert lineage.call_args.kwargs["suite_sha256"] == ""


def test_reject_passes_reject(manifest, tmp_path):
    payload, lineage, dossier = _run(manifest, tmp_path / "run", extra={"max_absolute_chars": 50},
                                     evolved_description=_LONG)
    assert payload["decision"] == lineage.call_args.kwargs["decision"] == "reject"
    assert "## Diff (live baseline → rejected candidate)" in dossier
    assert "**Decision: reject — this artifact was not deployed.**" in dossier
