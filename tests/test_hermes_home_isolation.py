import os
from pathlib import Path

import pytest

from evolution.core import hermes_home
from evolution.core.hermes_home import get_hermes_home

pwd = pytest.importorskip("pwd")


class TestHermesPathsUnderDecoy:
    def test_hermes_home_env_is_cleared(self):
        assert "HERMES_HOME" not in os.environ

    def test_decoy_home_is_outside_tmp_path(self, tmp_path):
        home = Path.home()
        assert home.name.startswith("hermes_decoy_home")
        assert not home.is_relative_to(tmp_path)
        assert home != Path(pwd.getpwuid(os.getuid()).pw_dir)

    def test_every_hermes_path_resolves_under_the_decoy(self):
        assert get_hermes_home() == Path.home() / ".hermes"

    def test_root_isolation_fixture_is_defined_once(self):
        tests_root = Path(__file__).parent
        needle = "def " + "_isolate_hermes_env("  # split so this file is not a hit
        hits = [p for p in tests_root.rglob("*.py") if needle in p.read_text(encoding="utf-8")]
        assert hits == [tests_root / "conftest.py"]

    def test_logged_once_flags_start_clear(self):
        assert hermes_home._resolution_logged is False
        assert hermes_home._last_resolution is None
        assert hermes_home._blank_env_warned is False
