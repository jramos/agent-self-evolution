"""Shared Hermes ``state.db`` builders and home pinning for the importer suites."""

import json
import sqlite3
from pathlib import Path

import pytest

from evolution.core.external_importers import HermesSessionImporter

MINEABLE_TURNS: list[dict] = [
    {"role": "user", "content": "Find every TODO comment in the source tree"},
    {
        "role": "assistant",
        "content": "done",
        "tool_calls": [{"function": {"name": "search_files"}}],
    },
]


def make_hermes_state_db(path, sessions):
    """Write a minimal hermes-shaped ``state.db``.

    ``sessions``: list of ``(session_id, source, started_at, messages)``. Each message
    is ``{"role", "content"?, "tool_calls"?, "tool_calls_raw"?}`` — ``tool_calls`` is
    JSON-serialized; ``tool_calls_raw`` is inserted verbatim (to exercise malformed text).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, model TEXT, started_at REAL);"
        "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, "
        "role TEXT, content TEXT, tool_calls TEXT);"
    )
    for session_id, source, started_at, messages in sessions:
        conn.execute(
            "INSERT INTO sessions (id, source, model, started_at) VALUES (?, ?, ?, ?)",
            (session_id, source, "m", started_at),
        )
        for m in messages:
            if "tool_calls_raw" in m:
                tc = m["tool_calls_raw"]
            elif m.get("tool_calls") is not None:
                tc = json.dumps(m["tool_calls"])
            else:
                tc = None
            conn.execute(
                "INSERT INTO messages (session_id, role, content, tool_calls) VALUES (?, ?, ?, ?)",
                (session_id, m["role"], m.get("content"), tc),
            )
    conn.commit()
    conn.close()


def write_legacy_session(session_dir: Path, session_id: str) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / f"{session_id}.json").write_text(
        json.dumps({"session_id": session_id, "messages": MINEABLE_TURNS})
    )


def populate_hermes_home(home: Path) -> None:
    """Fill a home with a readable state.db and a legacy session, each with a recognisable
    decoy id, so a leaking test is detectable."""
    make_hermes_state_db(
        home / ".hermes" / "state.db", [("decoy-db", "cli", 1.0, MINEABLE_TURNS)]
    )
    write_legacy_session(home / ".hermes" / "sessions", "decoy-json")


def pin_hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(HermesSessionImporter, "SESSION_DIR", home / ".hermes" / "sessions")
    monkeypatch.setattr(HermesSessionImporter, "STATE_DB", home / ".hermes" / "state.db")
    return home
