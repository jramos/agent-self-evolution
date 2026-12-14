"""Shared fixtures for the tool-evolution tests."""
import pytest

from tests.hermes_state_db import pin_hermes_home


@pytest.fixture(autouse=True)
def _isolate_hermes_home(tmp_path, monkeypatch):
    """Pin ``HOME``, ``SESSION_DIR`` and ``STATE_DB`` inside ``tmp_path``.

    Unassigned paths resolve the Hermes home at call time, so the fixture pins them
    inside ``tmp_path`` to keep every test off the developer's Hermes history.
    """
    pin_hermes_home(tmp_path, monkeypatch)
