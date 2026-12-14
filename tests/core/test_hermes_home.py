import ast
import errno
import logging
import os
import sys
import types
from pathlib import Path

import pytest

from evolution.core import hermes_home
from evolution.core.hermes_home import HermesHomeError, display_path, get_hermes_home

LOGGER_NAME = "evolution.core.hermes_home"

SKIP_IF_PRIVILEGED = pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="file modes do not deny root or apply on Windows",
)

UNREADABLE_FIX = "Hermes ignores it too; fix it with: hermes profile use <name>"


def native() -> Path:
    return Path.home() / ".hermes"


def set_active(root: Path, content: str | bytes) -> Path:
    path = root / "active_profile"
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return path


def make_profile(root: Path, name: str) -> Path:
    profile = root / "profiles" / name
    profile.mkdir(parents=True)
    return profile


def _records(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER_NAME and r.levelno == level
    ]


@pytest.fixture(autouse=True)
def _capture_info(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


class TestEnvironmentVariable:
    def test_env_set_is_used_literally(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "custom"))
        assert get_hermes_home() == tmp_path / "custom"

    def test_env_value_is_stripped(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", f"  {tmp_path / 'custom'}\n")
        assert get_hermes_home() == tmp_path / "custom"

    def test_tilde_is_not_expanded(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HERMES_HOME", "~/hh")
        assert get_hermes_home() == Path("~/hh")

    def test_relative_value_is_not_resolved(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HERMES_HOME", "rel/hh")
        assert get_hermes_home() == Path("rel/hh")

    def test_env_unset_uses_platform_default(self, monkeypatch):
        monkeypatch.delenv("HERMES_HOME", raising=False)
        assert get_hermes_home() == native()

    def test_env_empty_follows_active_profile(self, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", "")
        set_active(native(), "coder\n")
        make_profile(native(), "coder")
        assert get_hermes_home() == native() / "profiles" / "coder"

    def test_env_whitespace_ignores_active_profile_and_warns(
        self, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HERMES_HOME", "   ")
        set_active(native(), "coder\n")
        make_profile(native(), "coder")
        assert get_hermes_home() == native()
        assert _records(caplog, logging.WARNING) == [
            "HERMES_HOME is set but blank, so Hermes ignores the active profile "
            "'coder' named in ~/.hermes/active_profile and uses ~/.hermes; "
            "unset HERMES_HOME to follow the profile"
        ]

    def test_env_whitespace_warning_is_emitted_once(self, tmp_path, monkeypatch, caplog):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HERMES_HOME", "   ")
        set_active(native(), "coder\n")
        make_profile(native(), "coder")
        for _ in range(3):
            assert get_hermes_home() == native()
        assert len(_records(caplog, logging.WARNING)) == 1

    def test_env_whitespace_without_profile_is_silent(self, tmp_path, monkeypatch, caplog):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HERMES_HOME", "   ")
        assert get_hermes_home() == native()
        assert _records(caplog, logging.WARNING) == []

    def test_env_profile_path_beats_active_profile(self, monkeypatch):
        make_profile(native(), "coder")
        other = make_profile(native(), "other")
        set_active(native(), "coder")
        monkeypatch.setenv("HERMES_HOME", str(other))
        assert get_hermes_home() == other

    def test_env_root_follows_its_own_active_profile(self, tmp_path, monkeypatch):
        custom = tmp_path / "custom"
        make_profile(custom, "coder")
        set_active(custom, "coder")
        monkeypatch.setenv("HERMES_HOME", str(custom))
        assert get_hermes_home() == custom / "profiles" / "coder"

    def test_env_custom_root_ignores_native_active_profile(self, tmp_path, monkeypatch):
        set_active(native(), "coder")
        make_profile(native(), "coder")
        custom = tmp_path / "custom"
        custom.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(custom))
        assert get_hermes_home() == custom

    def test_env_native_root_follows_active_profile(self, monkeypatch):
        set_active(native(), "coder")
        make_profile(native(), "coder")
        monkeypatch.setenv("HERMES_HOME", str(native()))
        assert get_hermes_home() == native() / "profiles" / "coder"


class TestEnvUnderPlatformDefault:
    """A ``HERMES_HOME`` that resolves inside the platform default uses the
    default root's ``active_profile``, as ``get_default_hermes_root`` does."""

    def test_subdirectory_follows_native_active_profile(self, monkeypatch):
        set_active(native(), "coder")
        make_profile(native(), "coder")
        monkeypatch.setenv("HERMES_HOME", str(native() / "sub"))
        assert get_hermes_home() == native() / "profiles" / "coder"

    def test_subdirectory_without_active_profile_is_used(self, monkeypatch):
        make_profile(native(), "coder")
        monkeypatch.setenv("HERMES_HOME", str(native() / "sub"))
        assert get_hermes_home() == native() / "sub"

    def test_symlink_to_native_follows_native_profile(self, tmp_path, monkeypatch):
        set_active(native(), "coder")
        make_profile(native(), "coder")
        link = tmp_path / "link"
        _symlink_or_skip(link, native())
        monkeypatch.setenv("HERMES_HOME", str(link))
        assert get_hermes_home() == native() / "profiles" / "coder"

    def test_symlink_to_custom_root_is_its_own_root(self, tmp_path, monkeypatch):
        custom = tmp_path / "custom"
        make_profile(custom, "coder")
        set_active(custom, "coder")
        link = tmp_path / "link"
        _symlink_or_skip(link, custom)
        monkeypatch.setenv("HERMES_HOME", str(link))
        assert get_hermes_home() == link / "profiles" / "coder"

    def test_dotdot_spelling_of_native_is_native(self, monkeypatch):
        set_active(native(), "coder")
        make_profile(native(), "coder")
        monkeypatch.setenv("HERMES_HOME", str(native() / "x" / ".."))
        assert get_hermes_home() == native() / "profiles" / "coder"


def _symlink_or_skip(link: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


class TestPlatformDefault:
    def test_win32_uses_localappdata(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
        assert get_hermes_home() == Path(str(tmp_path / "la")) / "hermes"

    def test_win32_without_localappdata_uses_home_appdata_local(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        assert get_hermes_home() == Path.home() / "AppData" / "Local" / "hermes"

    def test_win32_blank_localappdata_counts_as_missing(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", "  ")
        assert get_hermes_home() == Path.home() / "AppData" / "Local" / "hermes"

    def test_win32_active_profile_lives_under_localappdata(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
        root = Path(str(tmp_path / "la")) / "hermes"
        profile = make_profile(root, "coder")
        set_active(root, "coder")
        assert get_hermes_home() == profile

    def test_linux_uses_dot_hermes(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        assert get_hermes_home() == native()


class TestActiveProfile:
    def test_named_profile_with_directory(self):
        make_profile(native(), "coder")
        set_active(native(), "coder\n")
        assert get_hermes_home() == native() / "profiles" / "coder"

    def test_profile_name_is_normalized(self):
        make_profile(native(), "coder")
        set_active(native(), "  Coder ")
        assert get_hermes_home() == native() / "profiles" / "coder"

    @pytest.mark.parametrize("text", ["default", "Default", "DEFAULT", "", "  \n"])
    def test_default_or_empty_selects_the_root(self, text, caplog):
        set_active(native(), text)
        assert get_hermes_home() == native()
        assert _records(caplog, logging.WARNING) == []

    @pytest.mark.parametrize(
        "kind",
        ["directory", "non_utf8", pytest.param("mode_000", marks=SKIP_IF_PRIVILEGED)],
    )
    def test_unreadable_file_selects_the_root(self, kind):
        make_profile(native(), "coder")
        if kind == "directory":
            (native() / "active_profile").mkdir()
            assert get_hermes_home() == native()
        elif kind == "non_utf8":
            set_active(native(), b"\xff\xfe")
            assert get_hermes_home() == native()
        else:
            path = set_active(native(), "coder")
            path.chmod(0)
            try:
                assert get_hermes_home() == native()
            finally:
                path.chmod(0o644)

    def test_non_utf8_file_warns_and_logs_the_reason(self, caplog):
        make_profile(native(), "coder")
        set_active(native(), b"\xff\xfe")
        assert get_hermes_home() == native()
        [warning] = _records(caplog, logging.WARNING)
        assert "~/.hermes/active_profile" in warning
        assert "UnicodeDecodeError" in warning
        assert "can't decode byte 0xff" in warning
        assert warning.endswith(UNREADABLE_FIX)
        assert _records(caplog, logging.INFO) == [
            "Hermes home: ~/.hermes (default; active_profile unreadable)"
        ]

    @SKIP_IF_PRIVILEGED
    def test_mode_000_file_warns_and_logs_the_reason(self, caplog):
        make_profile(native(), "coder")
        path = set_active(native(), "coder")
        path.chmod(0)
        try:
            if os.access(path, os.R_OK):
                pytest.skip("mode 000 still grants read here")
            assert get_hermes_home() == native()
        finally:
            path.chmod(0o644)
        [warning] = _records(caplog, logging.WARNING)
        assert "~/.hermes/active_profile" in warning
        assert "(PermissionError: Permission denied)" in warning
        assert str(Path.home()) not in warning
        assert warning.endswith(UNREADABLE_FIX)
        assert _records(caplog, logging.INFO) == [
            "Hermes home: ~/.hermes (default; active_profile unreadable)"
        ]

    def test_unresolvable_root_warns_and_uses_hermes_home(self, tmp_path, monkeypatch, caplog):
        def broken_root(env_raw: str, native_root: Path) -> Path:
            raise OSError(errno.ELOOP, "Too many levels of symbolic links", env_raw)

        monkeypatch.setattr(hermes_home, "_profile_root", broken_root)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "custom"))
        assert get_hermes_home() == tmp_path / "custom"
        [warning] = _records(caplog, logging.WARNING)
        assert "(OSError: Too many levels of symbolic links)" in warning
        assert warning.count(str(tmp_path)) == 1  # only display_path, not the OSError text
        assert warning.endswith(UNREADABLE_FIX)
        assert _records(caplog, logging.INFO) == [
            f"Hermes home: {tmp_path / 'custom'} (HERMES_HOME; active_profile unreadable)"
        ]

    def test_unreadable_file_warns_once(self, caplog):
        make_profile(native(), "coder")
        set_active(native(), b"\xff\xfe")
        for _ in range(3):
            assert get_hermes_home() == native()
        assert len(_records(caplog, logging.WARNING)) == 1

    def test_dangling_profile_refuses(self):
        set_active(native(), "ghost")
        with pytest.raises(HermesHomeError) as exc_info:
            get_hermes_home()
        assert str(exc_info.value) == (
            "~/.hermes/active_profile names profile 'ghost', which does not exist. "
            "Create it with: hermes profile create ghost, or switch back with: "
            "hermes profile use default"
        )

    @pytest.mark.parametrize("text", ["Bad Name!", "-lead", "a" * 65, "hermes", "tmp"])
    def test_invalid_profile_name_refuses(self, text):
        make_profile(native(), text.lower())
        set_active(native(), text)
        with pytest.raises(HermesHomeError) as exc_info:
            get_hermes_home()
        message = str(exc_info.value)
        assert message.startswith("~/.hermes/active_profile names profile ")
        assert "which Hermes rejects" in message


class TestResolutionLog:
    def test_logs_source_once_per_process(self, caplog):
        get_hermes_home()
        get_hermes_home()
        assert _records(caplog, logging.INFO) == ["Hermes home: ~/.hermes (default)"]

    @pytest.mark.parametrize("arrangement", ["env", "profile", "default"])
    def test_log_names_the_source(self, arrangement, tmp_path, monkeypatch, caplog):
        if arrangement == "env":
            monkeypatch.setenv("HERMES_HOME", str(tmp_path / "custom"))
            expected = f"Hermes home: {tmp_path / 'custom'} (HERMES_HOME)"
        elif arrangement == "profile":
            make_profile(native(), "coder")
            set_active(native(), "coder")
            expected = "Hermes home: ~/.hermes/profiles/coder (active profile 'coder')"
        else:
            expected = "Hermes home: ~/.hermes (default)"
        get_hermes_home()
        assert _records(caplog, logging.INFO) == [expected]

    def test_resolves_on_every_call(self, tmp_path, monkeypatch):
        assert get_hermes_home() == native()
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "custom"))
        assert get_hermes_home() == tmp_path / "custom"

    def test_change_during_run_is_logged_once_per_change(self, tmp_path, monkeypatch, caplog):
        custom = tmp_path / "custom"
        get_hermes_home()
        monkeypatch.setenv("HERMES_HOME", str(custom))
        get_hermes_home()
        get_hermes_home()
        monkeypatch.delenv("HERMES_HOME")
        get_hermes_home()
        assert _records(caplog, logging.INFO) == ["Hermes home: ~/.hermes (default)"]
        assert _records(caplog, logging.WARNING) == [
            f"Hermes home changed during this run: ~/.hermes → {custom} (HERMES_HOME)",
            f"Hermes home changed during this run: {custom} → ~/.hermes (default)",
        ]

    def test_reason_change_alone_is_logged(self, monkeypatch, caplog):
        get_hermes_home()
        monkeypatch.setenv("HERMES_HOME", str(native()))
        get_hermes_home()
        assert _records(caplog, logging.WARNING) == [
            "Hermes home changed during this run: ~/.hermes → ~/.hermes (HERMES_HOME)",
        ]

    def test_refusal_does_not_log_a_home(self, caplog):
        set_active(native(), "ghost")
        with pytest.raises(HermesHomeError):
            get_hermes_home()
        assert _records(caplog, logging.INFO) == []


class TestScope:
    def test_in_process_hermes_override_is_not_consulted(self, tmp_path, monkeypatch):
        elsewhere = tmp_path / "elsewhere"
        fake = types.ModuleType("hermes_constants")
        fake.get_hermes_home_override = lambda: str(elsewhere)
        fake.get_hermes_home = lambda: elsewhere
        monkeypatch.setitem(sys.modules, "hermes_constants", fake)
        assert get_hermes_home() == native()

    def test_module_imports_only_the_stdlib(self):
        tree = ast.parse(Path(hermes_home.__file__).read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, "relative import"
                imported.append(node.module or "")
        assert imported
        allowed = set(sys.stdlib_module_names) | {"__future__"}
        assert [name for name in imported if name.split(".")[0] not in allowed] == []


class TestNonParity:
    def test_s6_supervised_child_flag_is_ignored(self, monkeypatch):
        monkeypatch.setenv("HERMES_S6_SUPERVISED_CHILD", "1")
        make_profile(native(), "coder")
        set_active(native(), "coder")
        assert get_hermes_home() == native() / "profiles" / "coder"

    def test_profile_flag_in_argv_is_ignored(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["evolve", "-p", "other"])
        make_profile(native(), "coder")
        make_profile(native(), "other")
        set_active(native(), "coder")
        assert get_hermes_home() == native() / "profiles" / "coder"

    def test_sudo_user_fallback_is_not_applied(self, monkeypatch):
        monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
        monkeypatch.setenv("SUDO_USER", "someone")
        set_active(native(), "ghost")
        with pytest.raises(HermesHomeError):
            get_hermes_home()


class TestDisplayPath:
    def test_home_relative_path_uses_tilde(self):
        assert display_path(Path.home() / ".hermes" / "x") == str(Path("~") / ".hermes" / "x")

    def test_other_path_is_unchanged(self, tmp_path):
        assert display_path(tmp_path / "custom") == str(tmp_path / "custom")
