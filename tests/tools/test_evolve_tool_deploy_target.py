"""``evolve_tool --apply`` refuses a manifest whose selector surface changed
after the run read it, and records every deploy attempt in
``gate_decision.json`` before surfacing a refusal.

Runs the real ``evolve()`` through the CL-aware gate harness; drift is
injected from inside the fake GEPA ``compile``, i.e. after the run read the
manifest and before the deploy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.core.deploy_target import (
    EXIT_DEPLOY_TARGET_CHANGED,
    DeployTargetChanged,
    DeployTargetLocked,
)
from evolution.core.holdout_eval import HoldoutRows
from evolution.core.quality_gate import write_gate_decision
from evolution.tools import evolve_tool
from evolution.tools.tool_source import MCPManifestSource
from evolution.validation.validator import exclusive_target_lock
from tests.tools.test_evolve_tool_cl_aware_gate import (
    _healthy_report,
    _make_fake_gepa,
    _patch_stack,
    _run_evolve,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "tool_manifests"
EVOLVED_DESCRIPTION = (
    "Find files in the repository by name or glob pattern. "
    "Returns matching file paths."
)

_HERMES_MODULE = '''\
SEARCH_FILES_SCHEMA = {
    "name": "search_files",
    "description": "Find things.",
    "parameters": {"type": "object", "properties": {}},
}

LIST_DIRECTORY_SCHEMA = {
    "name": "list_directory",
    "description": "List the entries of a directory.",
    "parameters": {"type": "object", "properties": {}},
}
'''


@pytest.fixture
def temp_manifest(tmp_path: Path) -> Path:
    dst = tmp_path / "manifest.json"
    dst.write_text((FIXTURES / "multiple_tools.json").read_text())
    return dst


@pytest.fixture
def hermes_tools(tmp_path: Path) -> Path:
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    (tools_dir / "search.py").write_text(_HERMES_MODULE)
    return tools_dir


def _drifting_gepa(edit: Callable[[], None]):
    base = _make_fake_gepa(EVOLVED_DESCRIPTION)

    class _DriftingGEPA(base):
        def compile(self, baseline_module, *, trainset, valset):
            edit()
            return super().compile(baseline_module, trainset=trainset, valset=valset)

    return _DriftingGEPA


def _run_deploy(
    manifest_path: Path,
    run_dir: Path,
    *,
    edit: Callable[[], None] | None = None,
    **extra,
):
    with _patch_stack(
        sat_report=_healthy_report(), fake_cache=MagicMock(),
        evolved_description=EVOLVED_DESCRIPTION, holdout_evolved_mean=0.5,
    ), patch(
        "evolution.tools.evolve_tool._holdout_evaluate_with_metric",
        return_value=HoldoutRows(0.5, [0.5] * 10),
    ), patch(
        "evolution.tools.evolve_tool.dspy.GEPA",
        new=_drifting_gepa(edit or (lambda: None)),
    ):
        return _run_evolve(
            manifest_path=manifest_path, output_dir=run_dir,
            extra_kwargs={"apply": True, **extra},
        )


def _gate(run_dir: Path) -> dict:
    return json.loads((run_dir / "gate_decision.json").read_text())


def _target(manifest_path: Path) -> dict:
    return next(t for t in json.loads(manifest_path.read_text())["tools"] if t["name"] == "search_files")


class TestApplyDeployTarget:
    def test_apply_refuses_neighbour_edit_made_mid_run(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"

        def edit():
            temp_manifest.write_text(temp_manifest.read_text().replace("Run grep over", "Run ripgrep over"))

        with patch(
            "evolution.tools.evolve_tool.write_gate_decision", wraps=write_gate_decision,
        ) as gate_spy, pytest.raises(DeployTargetChanged) as excinfo:
            _run_deploy(temp_manifest, run_dir, edit=edit)

        assert excinfo.value.run_dir == run_dir
        assert "Run ripgrep over" in temp_manifest.read_text()
        assert _target(temp_manifest)["description"] == "Find things."
        gate = _gate(run_dir)
        assert gate["decision"] == "deploy"
        assert gate["deploy_target"]["unit"] == "selector_surface"
        assert gate["deploy_target"]["path"] == str(temp_manifest.resolve())
        assert gate["deploy_target"]["refused"] is True
        check = gate["deploy_target"]["checks"][0]
        assert check["writer"] == "apply"
        assert check["result"] == "refused"
        assert check["reason"] == "target_changed"
        assert (run_dir / "evolved_manifest.json").exists()
        assert (run_dir / "baseline_manifest.json").exists()
        assert (run_dir / "metrics.json").exists()
        assert gate_spy.call_count == 1

    def test_apply_schema_only_edit_mid_run_is_applied(self, temp_manifest: Path, tmp_path: Path, capsys):
        run_dir = tmp_path / "run"

        def edit():
            temp_manifest.write_text(temp_manifest.read_text().replace('"File name pattern"', '"Glob pattern"'))

        _run_deploy(temp_manifest, run_dir, edit=edit)

        target = _target(temp_manifest)
        assert target["description"] == EVOLVED_DESCRIPTION
        assert target["inputSchema"]["properties"]["pattern"]["description"] == "Glob pattern"
        block = _gate(run_dir)["deploy_target"]
        assert block["refused"] is False
        assert block["checks"][0]["result"] == "matched"
        assert block["checks"][0]["found_sha256"] == block["read_sha256"]
        assert "--apply: wrote" in capsys.readouterr().out

    def test_plugin_cache_skip_is_recorded_and_not_announced(
        self, temp_manifest: Path, tmp_path: Path, capsys,
    ):
        run_dir = tmp_path / "run"
        before = temp_manifest.read_bytes()
        with patch(
            "evolution.tools.tool_source._is_claude_code_plugin_cache_path", return_value=True,
        ):
            _run_deploy(temp_manifest, run_dir)

        check = _gate(run_dir)["deploy_target"]["checks"][0]
        assert check == {
            "writer": "apply",
            "against": str(temp_manifest.resolve()),
            "found_sha256": None,
            "result": "skipped",
            "reason": "plugin_cache",
        }
        assert temp_manifest.read_bytes() == before
        assert "--apply: wrote" not in capsys.readouterr().out

    def test_hermes_lock_held_refuses(self, hermes_tools: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        source_file = hermes_tools / "search.py"
        before = source_file.read_bytes()

        with exclusive_target_lock(hermes_tools), pytest.raises(DeployTargetLocked):
            _run_deploy(hermes_tools, run_dir)

        assert source_file.read_bytes() == before
        block = _gate(run_dir)["deploy_target"]
        assert block["unit"] == "selector_surface"
        assert block["checks"][0]["result"] == "refused"
        assert block["checks"][0]["reason"] == "target_locked"

    def test_hermes_apply_writes_under_lock(self, hermes_tools: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        _run_deploy(hermes_tools, run_dir)

        assert EVOLVED_DESCRIPTION in (hermes_tools / "search.py").read_text()
        assert _gate(run_dir)["deploy_target"]["checks"][0]["result"] == "matched"
        with exclusive_target_lock(hermes_tools):
            pass

    def test_os_error_recorded_then_reraised(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        with patch.object(
            MCPManifestSource, "apply_evolved", side_effect=OSError("disk full"),
        ), pytest.raises(OSError, match="disk full"):
            _run_deploy(temp_manifest, run_dir)

        block = _gate(run_dir)["deploy_target"]
        assert block["refused"] is False
        assert block["checks"][0]["result"] == "error"
        assert block["checks"][0]["reason"] == "OSError: disk full"
        assert (run_dir / "metrics.json").exists()


class TestCli:
    def test_apply_and_create_pr_are_mutually_exclusive(self, temp_manifest: Path):
        with patch("evolution.tools.evolve_tool.evolve") as fake_evolve:
            result = CliRunner().invoke(evolve_tool.main, [
                "--tool", "search_files", "--manifest", str(temp_manifest),
                "--apply", "--create-pr",
            ])

        assert result.exit_code == 2
        assert "mutually exclusive" in result.output
        fake_evolve.assert_not_called()

    def test_refusal_exits_four_with_panel(self, temp_manifest: Path, tmp_path: Path):
        refusal = DeployTargetChanged(
            writer="apply", target=str(temp_manifest), unit="selector_surface",
            expected_sha256="a" * 64, found_sha256="b" * 64,
        )
        refusal.run_dir = tmp_path
        with patch("evolution.tools.evolve_tool.evolve", side_effect=refusal):
            result = CliRunner().invoke(evolve_tool.main, [
                "--tool", "search_files", "--manifest", str(temp_manifest), "--apply",
            ])

        assert result.exit_code == EXIT_DEPLOY_TARGET_CHANGED == 4
        assert "Deploy refused" in result.output
        assert "--apply refused" in result.output
