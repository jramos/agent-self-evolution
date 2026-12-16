"""The console environment tests run in, whatever the developer's shell exports.

Rich fixes a Console's width, height and colour system when the Console is built,
and the CLI modules build theirs at import. ``tests/conftest.py`` scrubs the
ambient overrides before that happens and hides the terminal per test; these
tests fail if either stops being true.
"""

import fcntl
import importlib
import importlib.metadata
import io
import os
import pkgutil
import re
import shutil
import struct
import termios
from pathlib import Path

import click
import pytest
from click.testing import CliRunner
from rich.console import Console

import evolution

_RICH_MAJOR = int(importlib.metadata.version("rich").split(".")[0])


def _module_consoles() -> dict[str, Console]:
    consoles = {}
    for info in pkgutil.walk_packages(evolution.__path__, "evolution."):
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if isinstance(value, Console):
                consoles[f"{info.name}.{name}"] = value
    return consoles


# Collected at import: conftest's scrub has run by then but no per-test fixture
# has, so a missing scrub shows up even when this file runs alone.
_CONSOLES = _module_consoles()


def test_module_consoles_size_per_print_and_never_colour(monkeypatch):
    consoles = _CONSOLES
    assert len(consoles) >= 12
    assert "evolution.skills.evolve_skill.console" in consoles
    for columns, lines in ((41, 17), (199, 33)):
        monkeypatch.setenv("COLUMNS", str(columns))
        monkeypatch.setenv("LINES", str(lines))
        stale = sorted(n for n, c in consoles.items() if (c.width, c.height) != (columns, lines))
        assert stale == [], f"consoles not sized at print time for {columns}x{lines}: {stale}"
    if _RICH_MAJOR >= 14:
        coloured = sorted(n for n, c in consoles.items() if c.color_system is not None)
        assert coloured == [], f"consoles with a colour system: {coloured}"


def test_the_terminal_is_hidden():
    leader, follower = os.openpty()
    try:
        fcntl.ioctl(follower, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 132, 0, 0))
        with pytest.raises(OSError):
            os.get_terminal_size(follower)
    finally:
        os.close(leader)
        os.close(follower)
    assert Console(file=io.StringIO()).width == 80


class _TtyStream(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.skipif(_RICH_MAJOR < 14, reason="TTY_COMPATIBLE needs rich >= 14")
def test_a_tty_stream_is_not_a_terminal():
    console = Console(file=_TtyStream())
    assert console.is_terminal is False
    assert console.color_system is None


def test_a_console_built_inside_a_test_follows_columns(monkeypatch):
    console = Console(file=io.StringIO())
    monkeypatch.setenv("COLUMNS", "57")
    assert console.width == 57


def test_cli_runner_columns_reach_a_module_console():
    from evolution.code.campaign import console as campaign_console

    @click.command()
    def say():
        campaign_console.print("word " * 30)

    narrow = CliRunner().invoke(say, env={"COLUMNS": "40"})
    wide = CliRunner().invoke(say, env={"COLUMNS": "200"})
    assert narrow.exit_code == 0, narrow.exception
    assert wide.exit_code == 0, wide.exception
    assert max(len(line) for line in narrow.output.splitlines()) <= 40
    assert len(wide.output.splitlines()) == 1


def test_shutil_falls_back_to_80_by_24():
    assert tuple(shutil.get_terminal_size()) == (80, 24)


_CONSOLE_VARS = "COLUMNS|LINES|FORCE_COLOR|TTY_COMPATIBLE"
_CONSOLE_ENV_WRITE = re.compile(
    rf"""os\.environ\[\s*["'](?:{_CONSOLE_VARS})["']\s*\]\s*=(?!=)"""
    rf"""|os\.putenv\(\s*["'](?:{_CONSOLE_VARS})["']"""
    rf"""|os\.environ\.(?:update|setdefault)\([^)]*\b(?:{_CONSOLE_VARS})\b"""
)


def test_no_test_writes_the_console_env_directly():
    tests_dir = Path(__file__).resolve().parent
    offenders = sorted(
        str(p.relative_to(tests_dir))
        for p in tests_dir.rglob("*.py")
        if p != tests_dir / "conftest.py" and _CONSOLE_ENV_WRITE.search(p.read_text())
    )
    assert offenders == []


# Written without their leading "os" so the scan above does not flag this file.
@pytest.mark.parametrize(
    "write",
    [
        '.environ["COLUMNS"] = "1"',
        ".environ['LINES']=\"1\"",
        '.putenv("FORCE_COLOR", "1")',
        '.environ.update({"TTY_COMPATIBLE": "1"})',
        '.environ.update(COLUMNS="1")',
        '.environ.setdefault("LINES", "1")',
    ],
)
def test_the_scan_catches_a_direct_write(write):
    assert _CONSOLE_ENV_WRITE.search("os" + write)


@pytest.mark.parametrize(
    "snippet",
    [
        'monkeypatch.setenv("COLUMNS", "1")',
        'os.environ["COLUMNS"] == "1"',
        'os.environ.update({"OTHER": "1"})',
    ],
)
def test_the_scan_ignores_monkeypatch_and_comparisons(snippet):
    assert _CONSOLE_ENV_WRITE.search(snippet) is None
