"""Shared fixtures for the tool-evolution tests."""
import pytest

from tests.hermes_state_db import pin_hermes_home


@pytest.fixture(autouse=True)
def _isolate_hermes_home(tmp_path, monkeypatch):
    """Pin ``HOME``, ``SESSION_DIR`` and ``STATE_DB`` inside ``tmp_path``.

    The class attributes are frozen to the real home at import, so a test that patches
    neither would read the developer's Hermes history.
    """
    pin_hermes_home(tmp_path, monkeypatch)
