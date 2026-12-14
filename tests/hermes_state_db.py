"""Shared Hermes ``state.db`` builders and home pinning for the importer suites."""

import json
import logging
import os
import sqlite3
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

import pytest

from evolution.core.external_importers import HermesSessionImporter, _read_hermes_state_db

T = TypeVar("T")

MINEABLE_TURNS: list[dict] = [
    {"role": "user", "content": "Find every TODO comment in the source tree"},
    {
        "role": "assistant",
        "content": "done",
        "tool_calls": [{"function": {"name": "search_files"}}],
    },
]


def make_hermes_state_db(
    path: Path,
    sessions: list[tuple[str, str, float, list[dict]]],
    parents: dict[str, str] | None = None,
) -> None:
    """Write a minimal hermes-shaped ``state.db``.

    ``sessions``: list of ``(session_id, source, started_at, messages)``. Each message
    is ``{"role", "content"?, "tool_calls"?, "tool_calls_raw"?}`` — ``tool_calls`` is
    JSON-serialized; ``tool_calls_raw`` is inserted verbatim (to exercise malformed text).

    ``parents``: ``None`` keeps the four-column ``sessions`` table with no
    ``parent_session_id``. Otherwise that column is added and each session gets
    ``parents.get(session_id)``, so ``{}`` models a pruned db (column present, all NULL).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    parent_column = "" if parents is None else ", parent_session_id TEXT"
    conn.executescript(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, model TEXT, "
        f"started_at REAL{parent_column});"
        "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, "
        "role TEXT, content TEXT, tool_calls TEXT);"
    )
    for session_id, source, started_at, messages in sessions:
        if parents is None:
            conn.execute(
                "INSERT INTO sessions (id, source, model, started_at) VALUES (?, ?, ?, ?)",
                (session_id, source, "m", started_at),
            )
        else:
            conn.execute(
                "INSERT INTO sessions (id, source, model, started_at, parent_session_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, source, "m", started_at, parents.get(session_id)),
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


SKIP_IF_PRIVILEGED = pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="file modes do not deny root or apply on Windows",
)

FIFO_KIND = pytest.param(
    "fifo", marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs")
)

UNREADABLE_KINDS: list = [
    "locked",
    "malformed_schema",
    "not_a_database",
    "zero_byte",
    "directory",
    "dangling_symlink",
    FIFO_KIND,
    pytest.param("file_mode_000", marks=SKIP_IF_PRIVILEGED),
    pytest.param("parent_mode_000", marks=SKIP_IF_PRIVILEGED),
    "missing_messages_table",
    "symlink_to_dir",
    pytest.param("wal_readonly_dir", marks=SKIP_IF_PRIVILEGED),
]

EMPTY_KINDS: list[str] = ["no_rows", "no_user_or_assistant_turns", "sessions_without_messages"]

WAL_ONLY_SESSION = "wal-only"

BUSY_HINT = "(the database is busy; retry when Hermes is idle)"
EMPTY_HINT = "(move state.db aside to mine legacy session files)"

UNREADABLE_CAUSES: dict[str, tuple[type[BaseException], str | None]] = {
    "locked": (sqlite3.OperationalError, BUSY_HINT),
    "malformed_schema": (sqlite3.OperationalError, None),
    "not_a_database": (sqlite3.DatabaseError, None),
    "zero_byte": (sqlite3.OperationalError, None),
    "directory": (OSError, None),
    "dangling_symlink": (FileNotFoundError, None),
    "fifo": (OSError, None),
    "file_mode_000": (sqlite3.OperationalError, None),
    "parent_mode_000": (PermissionError, None),
    "missing_messages_table": (sqlite3.OperationalError, None),
    "symlink_to_dir": (OSError, None),
    "wal_readonly_dir": (sqlite3.OperationalError, None),
}


@contextmanager
def state_db_of_kind(kind: str, root: Path) -> Iterator[Path]:
    """Build ``root/hermes/state.db`` in the named shape and yield its path.

    ``"locked"`` holds an exclusive lock for the whole block, so the caller must shrink
    ``_STATE_DB_BUSY_TIMEOUT_S`` or the reader waits out the full busy timeout.
    ``"wal_concurrent_writer"`` holds an open write transaction over a WAL db whose
    ``WAL_ONLY_SESSION`` is committed only to the ``-wal`` file. The chmod kinds skip when
    the mode is not enforced. On exit, modes are restored so pytest can clean up and any
    held connection is released.
    """
    db = root / "hermes" / "state.db"
    valid = [("s1", "cli", 1.0, MINEABLE_TURNS)]
    lock_conn: sqlite3.Connection | None = None
    writer: sqlite3.Connection | None = None
    try:
        if kind == "locked":
            make_hermes_state_db(db, valid)
            lock_conn = sqlite3.connect(db, isolation_level=None)
            lock_conn.execute("PRAGMA locking_mode=EXCLUSIVE")
            lock_conn.execute("BEGIN EXCLUSIVE")
            lock_conn.execute(
                "INSERT INTO sessions (id, source, model, started_at) "
                "VALUES ('s2', 'cli', 'm', 2.0)"
            )
        elif kind == "malformed_schema":
            db.parent.mkdir(parents=True)
            conn = sqlite3.connect(db)
            conn.executescript(
                "CREATE TABLE sessions (id TEXT); CREATE TABLE messages (id INTEGER);"
                "INSERT INTO sessions (id) VALUES ('s1');"
            )
            conn.commit()
            conn.close()
        elif kind == "not_a_database":
            db.parent.mkdir(parents=True)
            db.write_bytes(b"not a sqlite database " * 8)
        elif kind == "zero_byte":
            db.parent.mkdir(parents=True)
            db.write_bytes(b"")
        elif kind == "directory":
            db.mkdir(parents=True)
        elif kind == "dangling_symlink":
            db.parent.mkdir(parents=True)
            db.symlink_to(db.parent / "gone.db")
        elif kind == "fifo":
            db.parent.mkdir(parents=True)
            os.mkfifo(db)
        elif kind == "file_mode_000":
            make_hermes_state_db(db, valid)
            db.chmod(0)
            _skip_if_still_readable(db)
        elif kind == "parent_mode_000":
            make_hermes_state_db(db, valid)
            db.parent.chmod(0)
            _skip_if_still_readable(db)
        elif kind == "missing_messages_table":
            db.parent.mkdir(parents=True)
            conn = sqlite3.connect(db)
            conn.executescript(
                "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, model TEXT, "
                "started_at REAL); INSERT INTO sessions VALUES ('s1', 'cli', 'm', 1.0);"
            )
            conn.close()
        elif kind == "symlink_to_dir":
            (db.parent / "a_directory").mkdir(parents=True)
            db.symlink_to(db.parent / "a_directory")
        elif kind == "wal_readonly_dir":
            make_hermes_state_db(db, valid)
            conn = sqlite3.connect(db)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.close()
            db.parent.chmod(0o500)
            if os.access(db.parent, os.W_OK):
                pytest.skip("file modes are not enforced for this user or filesystem")
        elif kind == "valid_symlink":
            make_hermes_state_db(db.parent / "real.db", valid)
            db.symlink_to(db.parent / "real.db")
        elif kind == "wal_concurrent_writer":
            make_hermes_state_db(db, valid)
            writer = sqlite3.connect(db, isolation_level=None)
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute(
                "INSERT INTO sessions VALUES (?, 'cli', 'm', 2.0)", (WAL_ONLY_SESSION,)
            )
            for m in MINEABLE_TURNS:
                writer.execute(
                    "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
                    (WAL_ONLY_SESSION, m["role"], m["content"]),
                )
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("INSERT INTO sessions VALUES ('uncommitted', 'cli', 'm', 3.0)")
        elif kind == "sessions_without_messages":
            make_hermes_state_db(db, [("s1", "cli", 1.0, []), ("s2", "cli", 2.0, [])])
        elif kind == "no_rows":
            make_hermes_state_db(db, [])
        elif kind == "no_user_or_assistant_turns":
            make_hermes_state_db(
                db,
                [("s1", "cli", 1.0, [
                    {"role": "tool", "content": "x"},
                    {"role": "system", "content": "y"},
                ])],
            )
        else:
            raise ValueError(f"unknown state.db kind: {kind}")
        yield db
    finally:
        for conn in (lock_conn, writer):
            if conn is not None:
                conn.rollback()
                conn.close()
        if db.parent.exists():
            db.parent.chmod(0o700)
        if db.is_file() and not db.is_symlink():
            db.chmod(0o600)


def _skip_if_still_readable(db: Path) -> None:
    if os.access(db, os.R_OK):
        pytest.skip("file modes are not enforced for this user or filesystem")


def call_with_deadline(seconds: float, fn: Callable[[], T]) -> T:
    """Run ``fn`` in a daemon thread and fail the test if it is still running after ``seconds``.

    Unlike ``SIGALRM`` this works on every platform, cannot be swallowed by an
    ``except OSError`` in the code under test, and catches a hang inside C code such as
    ``open()`` on a FIFO. The call's return value or exception is handed back to the caller.
    """
    outcome: dict[str, Any] = {}

    def run() -> None:
        try:
            outcome["value"] = fn()
        except BaseException as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        pytest.fail(f"blocked for more than {seconds}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def importer_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "evolution.core.external_importers" and r.levelno == logging.WARNING
    ]


def unusable_db_warning(
    db: Path,
    status: str,
    session_dir: Path,
    cause: BaseException | None = None,
    hint: str | None = None,
) -> str:
    """Mirror the production unusable-db ``logger.warning`` in ``iter_hermes_session_lineages``."""
    text = (
        f"Hermes state.db at {db} is {status}, so no Hermes sessions were mined; "
        f"legacy session files in {session_dir} were not read"
    )
    if cause is not None:
        text += f": {type(cause).__name__}: {cause}"
    if hint is not None:
        text += f" {hint}"
    return text


def expected_unusable_warning(kind: str, db: Path, session_dir: Path) -> str:
    """Check the reader's status and cause class for ``kind``; return the warning it should log."""
    if kind in EMPTY_KINDS:
        assert _read_hermes_state_db(db) == ("empty", [], None)
        return unusable_db_warning(db, "empty", session_dir, hint=EMPTY_HINT)
    status, sessions, cause = call_with_deadline(5, lambda: _read_hermes_state_db(db))
    expected_class, hint = UNREADABLE_CAUSES[kind]
    assert (status, sessions) == ("unreadable", [])
    assert type(cause) is expected_class
    return unusable_db_warning(db, "unreadable", session_dir, cause, hint)
