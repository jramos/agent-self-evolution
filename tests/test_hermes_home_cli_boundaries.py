"""A profile Hermes would refuse reaches the evolve CLIs as a clean exit 2, not a traceback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from evolution.core.external_importers import ClaudeCodeImporter, CopilotImporter
from evolution.skills.evolve_skill import main as evolve_skill_main
from evolution.tools.evolve_tool import main as evolve_tool_main


WIDE = {"COLUMNS": "200"}
PROFILE_NAME_RULE = "[a-z0-9][a-z0-9_-]{0,63}"


def _activate(name: str) -> None:
    root = Path.home() / ".hermes"
    root.mkdir(parents=True, exist_ok=True)
    (root / "active_profile").write_text(name)


@pytest.fixture(autouse=True)
def _ghost_profile() -> None:
    _activate("ghost")


@pytest.fixture(params=["ghost", "Bad Name!"])
def refused_profile(request) -> str:
    _activate(request.param)
    return request.param


def _assert_clean_refusal(result, profile: str = "ghost") -> None:
    assert result.exit_code == 2, result.output
    if profile == "ghost":
        assert "hermes profile create ghost" in result.output
    else:
        assert PROFILE_NAME_RULE in result.output
    assert "Hermes home" in result.output
    assert isinstance(result.exception, SystemExit)


def test_evolve_skill_sessiondb_refused_profile_exits_cleanly(tmp_path, refused_profile):
    skills_root = tmp_path / "skills"
    (skills_root / "demo-skill").mkdir(parents=True)
    (skills_root / "demo-skill" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
    )
    with patch.object(ClaudeCodeImporter, "extract_messages", return_value=[]), \
         patch.object(CopilotImporter, "extract_messages", return_value=[]):
        result = CliRunner().invoke(
            evolve_skill_main,
            ["--skill", "demo-skill", "--skill-source-dir", str(skills_root),
             "--eval-source", "sessiondb",
             "--optimizer-model", "openai/x", "--eval-model", "openai/x",
             "--no-preflight", "--output-dir", str(tmp_path / "run")],
            env=WIDE,
        )
    _assert_clean_refusal(result, refused_profile)
    assert "Run stopped: " in (tmp_path / "run" / "run.log").read_text()


def test_evolve_tool_sessiondb_refused_profile_exits_cleanly(tmp_path, refused_profile):
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    (tools_dir / "__init__.py").write_text("")
    (tools_dir / "my_tools.py").write_text(
        'WRITE_FILE_SCHEMA = {\n'
        '    "name": "write_file",\n'
        '    "description": "Write to a file.",\n'
        '    "input_schema": {"type": "object", "properties": {}},\n'
        '}\n'
    )
    result = CliRunner().invoke(
        evolve_tool_main,
        ["--tool", "write_file", "--manifest", str(tools_dir),
         "--eval-source", "sessiondb", "--dry-run", "--no-preflight"],
        env=WIDE,
    )
    _assert_clean_refusal(result, refused_profile)


def _activate_invalid_profile() -> None:
    _activate("Bad Name!")


def _assert_unmangled_provider_refusal(result, run_dir: Path) -> None:
    assert result.exit_code == 2, result.output
    assert "Hermes home" in result.output
    assert "Authentication" not in result.output
    assert PROFILE_NAME_RULE in result.output
    assert isinstance(result.exception, SystemExit)
    run_log = (run_dir / "run.log").read_text()
    assert "Run stopped: " in run_log
    assert PROFILE_NAME_RULE in run_log


def test_evolve_skill_provider_refusal_keeps_its_brackets(tmp_path):
    _activate_invalid_profile()
    skills_root = tmp_path / "skills"
    (skills_root / "demo-skill").mkdir(parents=True)
    (skills_root / "demo-skill" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
    )
    with patch("evolution.skills.evolve_skill.SyntheticDatasetBuilder") as builder:
        result = CliRunner().invoke(
            evolve_skill_main,
            ["--skill", "demo-skill", "--skill-source-dir", str(skills_root), "--no-preflight",
             "--output-dir", str(tmp_path / "run")],
            env=WIDE,
        )
    builder.assert_not_called()
    _assert_unmangled_provider_refusal(result, tmp_path / "run")


def test_evolve_tool_provider_refusal_keeps_its_brackets(tmp_path):
    _activate_invalid_profile()
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    (tools_dir / "__init__.py").write_text("")
    (tools_dir / "my_tools.py").write_text(
        'WRITE_FILE_SCHEMA = {\n'
        '    "name": "write_file",\n'
        '    "description": "Write to a file.",\n'
        '    "input_schema": {"type": "object", "properties": {}},\n'
        '}\n'
    )
    with patch("evolution.tools.evolve_tool.SyntheticDatasetBuilder") as builder:
        result = CliRunner().invoke(
            evolve_tool_main,
            ["--tool", "write_file", "--manifest", str(tools_dir), "--no-preflight",
             "--output-dir", str(tmp_path / "run")],
            env=WIDE,
        )
    builder.assert_not_called()
    _assert_unmangled_provider_refusal(result, tmp_path / "run")
