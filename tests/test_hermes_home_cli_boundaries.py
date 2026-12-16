"""A profile Hermes would refuse reaches the evolve CLIs as a clean exit 2, not a traceback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.core.external_importers import ClaudeCodeImporter, CopilotImporter
from evolution.core.hermes_home import HermesHomeError
from evolution.skills.evolve_skill import (
    _maybe_build_closed_loop_cache_skill,
    main as evolve_skill_main,
)
from evolution.tools.evolve_tool import (
    _maybe_build_closed_loop_cache,
    main as evolve_tool_main,
)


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


def test_evolve_tool_sessiondb_refused_profile_exits_cleanly(tmp_path, refused_profile, monkeypatch):
    monkeypatch.chdir(tmp_path)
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


_SUITE_ROW = '{"task_id": "t1", "user_message": "do", "expected_tools": ["patch"]}\n'


@pytest.fixture
def suite_path(tmp_path) -> Path:
    path = tmp_path / "suite.jsonl"
    path.write_text(_SUITE_ROW)
    return path


@pytest.fixture
def fake_hermes_repo(tmp_path) -> Path:
    repo = tmp_path / "hermes-agent"
    tools = repo / "tools"
    tools.mkdir(parents=True)
    (tools / "__init__.py").write_text("")
    (tools / "registry.py").write_text(
        "class _Registry:\n"
        "    def register(self, *a, **kw):\n"
        "        pass\n"
        "registry = _Registry()\n"
    )
    (tools / "file_tools.py").write_text(
        "from tools.registry import registry\n\n"
        "WRITE_FILE_SCHEMA = {\n"
        '    "name": "write_file",\n'
        '    "description": "Write to a file.",\n'
        '    "parameters": {"type": "object", "properties": {}, "required": []},\n'
        "}\n\n"
        "registry.register(WRITE_FILE_SCHEMA, lambda **kw: None)\n"
    )
    return repo


def _skill_root(tmp_path) -> Path:
    root = tmp_path / "skills"
    (root / "demo-skill").mkdir(parents=True)
    (root / "demo-skill" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
    )
    return root


def _tool_dir(tmp_path) -> Path:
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
    return tools_dir


def _examples(n: int) -> list[EvalExample]:
    return [EvalExample(task_input=f"t{i}", expected_behavior=f"r{i}") for i in range(n)]


@pytest.mark.parametrize("builder", ["skill", "tool"])
def test_closed_loop_cache_build_refuses_before_gepa(builder, tmp_path, suite_path, fake_hermes_repo):
    with pytest.raises(HermesHomeError):
        if builder == "skill":
            _maybe_build_closed_loop_cache_skill(
                skill_name="demo-skill",
                skill_path=_skill_root(tmp_path) / "demo-skill" / "SKILL.md",
                baseline_skill_body="Do X.",
                frontmatter="---\nname: demo-skill\n---\n",
                suite_path=suite_path,
                saturation_threshold=0.95,
                min_iters=3,
                window_size=8,
            )
        else:
            _maybe_build_closed_loop_cache(
                tool_name="write_file",
                baseline_description="desc",
                suite_path=suite_path,
                hermes_repo=fake_hermes_repo,
                saturation_threshold=0.95,
                min_iters=3,
                window_size=8,
            )


def test_evolve_skill_closed_loop_refused_profile_exits_cleanly(tmp_path, suite_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_builder = MagicMock()
    fake_builder.generate.return_value = EvalDataset(
        train=_examples(30), val=_examples(10), holdout=_examples(10)
    )
    with patch("evolution.skills.evolve_skill.SyntheticDatasetBuilder", return_value=fake_builder), \
         patch("evolution.skills.evolve_skill._preflight_lm_credentials"), \
         patch("evolution.skills.evolve_skill.dspy.GEPA") as gepa:
        result = CliRunner().invoke(
            evolve_skill_main,
            ["--skill", "demo-skill", "--skill-source-dir", str(_skill_root(tmp_path)),
             "--optimizer-model", "openai/x", "--eval-model", "openai/x",
             "--no-preflight", "--no-saturation-check",
             "--closed-loop-during-evolution", str(suite_path)],
            env=WIDE,
        )
    fake_builder.generate.assert_called_once()
    gepa.assert_not_called()
    _assert_clean_refusal(result)


def test_evolve_tool_closed_loop_refused_profile_exits_cleanly(
    tmp_path, suite_path, fake_hermes_repo, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    fake_builder = MagicMock()
    fake_builder.generate_tool_selection.return_value = _examples(30)
    with patch("evolution.tools.evolve_tool.SyntheticDatasetBuilder", return_value=fake_builder), \
         patch("evolution.tools.evolve_tool._preflight_lm_credentials"), \
         patch("evolution.tools.evolve_tool.resolve_default_lm"), \
         patch("evolution.tools.evolve_tool.instantiate_lm"), \
         patch("evolution.tools.evolve_tool.dspy.configure"), \
         patch("evolution.tools.evolve_tool.dspy.GEPA") as gepa:
        result = CliRunner().invoke(
            evolve_tool_main,
            ["--tool", "write_file", "--manifest", str(_tool_dir(tmp_path)),
             "--no-preflight", "--no-saturation-check",
             "--closed-loop-during-evolution", str(suite_path),
             "--closed-loop-hermes-repo", str(fake_hermes_repo)],
            env=WIDE,
        )
    fake_builder.generate_tool_selection.assert_called_once()
    gepa.assert_not_called()
    _assert_clean_refusal(result)
