"""The LM provider and both session miners read one Hermes home in every case."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from evolution.core.external_importers import HermesSessionImporter, _load_skill_text
from evolution.core.hermes_home import HermesHomeError
from evolution.core.hermes_provider import HermesProviderError, resolve_default_lm
from evolution.tools.session_mining import HermesToolImporter
from evolution.tools.tool_source import ToolManifest
from evolution.validation.hermes_runner import HermesAgentRunner
from tests.hermes_state_db import (
    MINEABLE_TURNS,
    expected_unusable_warning,
    importer_warnings,
    make_hermes_state_db,
)

CONFIG = "model:\n  provider: openai\n  default: gpt-agreement\n"

CASES = [
    "env_set",
    "env_unset",
    "env_empty",
    "env_whitespace",
    "env_profile_path",
    "env_custom_root_own_profile",
    "env_custom_root_ignores_native_profile",
    "env_under_native",
    "env_symlink_to_native",
    "win32_localappdata",
    "win32_no_localappdata",
    "active_valid",
    "active_default",
    "active_invalid",
    "active_dangling",
]


@pytest.fixture
def manifest() -> ToolManifest:
    return ToolManifest.from_json_file(
        Path(__file__).parent / "fixtures" / "tool_manifests" / "multiple_tools.json"
    )


def _activate(name: str) -> None:
    root = Path.home() / ".hermes"
    root.mkdir(parents=True, exist_ok=True)
    (root / "active_profile").write_text(name)


def arrange(case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path | None:
    """Apply the case; return the home every consumer must use, or None if all must refuse."""
    native = Path.home() / ".hermes"
    if case == "env_set":
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
        expected = tmp_path / "hh"
    elif case == "env_unset":
        expected = native
    elif case == "env_empty":
        monkeypatch.setenv("HERMES_HOME", "")
        expected = native
    elif case == "env_whitespace":
        monkeypatch.setenv("HERMES_HOME", "   ")
        expected = native
    elif case == "env_profile_path":
        (native / "profiles" / "coder").mkdir(parents=True)
        _activate("coder")
        expected = native / "profiles" / "other"
        monkeypatch.setenv("HERMES_HOME", str(expected))
    elif case == "env_custom_root_own_profile":
        custom = tmp_path / "custom"
        (custom / "profiles" / "coder").mkdir(parents=True)
        (custom / "active_profile").write_text("coder")
        monkeypatch.setenv("HERMES_HOME", str(custom))
        expected = custom / "profiles" / "coder"
    elif case == "env_custom_root_ignores_native_profile":
        (native / "profiles" / "coder").mkdir(parents=True)
        _activate("coder")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "custom"))
        expected = tmp_path / "custom"
    elif case == "env_under_native":
        (native / "profiles" / "coder").mkdir(parents=True)
        _activate("coder")
        monkeypatch.setenv("HERMES_HOME", str(native / "sub"))
        expected = native / "profiles" / "coder"
    elif case == "env_symlink_to_native":
        (native / "profiles" / "coder").mkdir(parents=True)
        _activate("coder")
        try:
            (tmp_path / "link").symlink_to(native, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "link"))
        expected = native / "profiles" / "coder"
    elif case == "win32_localappdata":
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
        expected = Path(str(tmp_path / "la")) / "hermes"
    elif case == "win32_no_localappdata":
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        expected = Path.home() / "AppData" / "Local" / "hermes"
    elif case == "active_valid":
        (native / "profiles" / "coder").mkdir(parents=True)
        _activate("coder")
        expected = native / "profiles" / "coder"
    elif case == "active_default":
        _activate("default")
        expected = native
    elif case == "active_invalid":
        _activate("Bad Name!")
        return None
    elif case == "active_dangling":
        _activate("ghost")
        return None
    else:
        raise ValueError(f"unknown case: {case}")
    expected.mkdir(parents=True, exist_ok=True)
    return expected


@pytest.mark.parametrize("case", CASES)
def test_provider_and_miners_agree(case, tmp_path, monkeypatch, manifest):
    expected = arrange(case, tmp_path, monkeypatch)
    if expected is None:
        with pytest.raises(HermesProviderError):
            resolve_default_lm(role="optimizer")
        with pytest.raises(HermesHomeError):
            HermesSessionImporter.extract_messages()
        with pytest.raises(HermesHomeError):
            HermesToolImporter.extract_candidates(manifest)
        return

    (expected / "config.yaml").write_text(CONFIG)
    make_hermes_state_db(expected / "state.db", [("agree", "cli", 1.0, MINEABLE_TURNS)])

    assert resolve_default_lm(role="optimizer").model == "openai/gpt-agreement"
    assert [m["session_id"] for m in HermesSessionImporter.extract_messages()] == ["agree"]
    assert len(HermesToolImporter.extract_candidates(manifest)[0]) == 1
    assert HermesSessionImporter.state_db() == expected / "state.db"
    assert HermesSessionImporter.session_dir() == expected / "sessions"


@pytest.mark.parametrize("case", CASES)
def test_runner_config_source_agrees(case, tmp_path, monkeypatch):
    expected = arrange(case, tmp_path, monkeypatch)
    if expected is None:
        with pytest.raises(HermesHomeError):
            HermesAgentRunner()
        return
    assert HermesAgentRunner().user_config_path == expected / "config.yaml"


def test_unpinned_importer_paths_follow_hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    assert HermesSessionImporter.state_db() == tmp_path / "hh" / "state.db"
    assert HermesSessionImporter.session_dir() == tmp_path / "hh" / "sessions"
    assert HermesSessionImporter.STATE_DB is None


def test_assigned_importer_paths_win(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "elsewhere"))
    with monkeypatch.context() as mp:
        mp.setattr(HermesSessionImporter, "STATE_DB", tmp_path / "x.db")
        assert HermesSessionImporter.state_db() == tmp_path / "x.db"
    assert HermesSessionImporter.STATE_DB is None


def test_unusable_db_warning_names_resolved_paths(tmp_path, monkeypatch, caplog):
    home = tmp_path / "hh"
    monkeypatch.setenv("HERMES_HOME", str(home))
    home.mkdir()
    (home / "state.db").write_bytes(b"")
    with caplog.at_level(logging.WARNING, logger="evolution.core.external_importers"):
        assert HermesSessionImporter.extract_messages() == []
    assert importer_warnings(caplog) == [
        expected_unusable_warning("zero_byte", home / "state.db", home / "sessions")
    ]


def test_load_skill_text_defaults_to_hermes_home_skills(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    skill_file = tmp_path / "hh" / "skills" / "cat" / "my-skill" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text("---\nname: my-skill\n---\nBody.\n")
    assert _load_skill_text("my-skill") == ("my-skill", "---\nname: my-skill\n---\nBody.\n")
