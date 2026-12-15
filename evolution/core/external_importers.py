"""Import session data from external AI tools into golden eval datasets.

Bridges the gap between existing tool usage (Claude Code, GitHub Copilot)
and Hermes self-evolution by mining real session history for skill-relevant
evaluation examples. Solves the cold-start problem: new Hermes users don't
have golden datasets, but they do have session history from tools they
already use.

Supported sources:
  - Claude Code (~/.claude/history.jsonl) — user inputs only
  - GitHub Copilot (~/.copilot/session-state/*/events.jsonl) — full conversations
  - Hermes Agent (<Hermes home>/state.db, or legacy sessions/*.json when absent) — user + assistant turns

Usage as standalone CLI:
    python -m evolution.core.external_importers \\
        --source all --skill my-skill --dry-run

    python -m evolution.core.external_importers \\
        --source claude-code --skill my-skill --model openrouter/google/gemini-2.5-flash

    Without ``--model``, relevance scoring uses the judge role from the Hermes
    config.

Usage from evolve_skill.py:
    python -m evolution.skills.evolve_skill --skill my-skill --eval-source sessiondb
"""

import json
import logging
import re
from functools import lru_cache
import random
import sqlite3
import stat
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Literal, Optional

import click
import dspy
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress

# Installs the BaseLM guard that feeds lm_role scopes; without it a standalone
# run would accept an incomplete relevance verdict as complete.
import evolution.core.lm_timing_callback  # noqa: F401
from evolution.core.dataset_builder import (
    VALID_DIFFICULTIES,
    EvalDataset,
    EvalExample,
    _iter_top_level,
    drop_cross_split_prompts,
    mined_group_of,
    mined_split_of,
    mined_split_ratios,
    prompt_dedup_key,
    split_examples,
)
from evolution.core.hermes_content import HERMES_CONTENT_JSON_PREFIX, mined_turn_text
from evolution.core.hermes_home import HermesHomeError, get_hermes_home
from evolution.core.hermes_provider import HermesProviderError, instantiate_lm, resolve_default_lm
from evolution.core.lm_integrity import lm_role
from evolution.core.split_snapshot import SplitDriftError, accepted_drift_notice, save_mined_split

console = Console()
logger = logging.getLogger(__name__)

# Anchored to known key formats so prose-mining doesn't drop text that merely
# contains "password" or "token". Prefixed tokens must not follow a word character
# or "-", so identifiers like `disk-usage-...` survive; Proxy-Authorization is
# matched explicitly because "-" is in that exclusion. AWS key IDs and 20+-char
# Bearer tokens match anywhere: their shape makes a false positive unlikely and a
# miss costly.
SECRET_PATTERNS = re.compile(
    r'('
    r'(?<![\w-])sk-ant-api\S+'          # Anthropic API keys
    r'|(?<![\w-])sk-or-v1-\S+'          # OpenRouter API keys
    r'|(?<![\w-])sk-\S{20,}'            # Generic OpenAI-style keys (20+ chars after sk-)
    r'|(?<![\w-])gh[pousr]_\S+'         # GitHub personal, OAuth, user, server and refresh tokens
    r'|(?<![\w-])github_pat_\S+'        # GitHub fine-grained personal access tokens
    r'|(?<![\w-])xox[abeprs][-.]\S+'    # Slack bot/user/legacy-app/config/refresh/session tokens (incl. xoxe.xoxp-)
    r'|(?<![\w-])xapp-\S+'              # Slack app-level tokens
    r'|(?<![\w-])ntn_\S+'               # Notion integration tokens
    r'|AKIA[0-9A-Z]{16}'                # AWS access key IDs
    r'|(?<![\w-])(?:proxy-)?authorization["\']?\s*:\s*["\']?(?:bearer|basic|token|digest)\s+\S+'  # (Proxy-)Authorization: Bearer|Basic|Token|Digest, any credential length
    r'|Bearer\s+\S{20,}'                # Bearer tokens of 20+ chars, with or without a header
    r'|-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----'  # PEM private keys (RSA, EC, DSA, OPENSSH, ENCRYPTED, bare)
    r'|ANTHROPIC_API_KEY'               # Known env var names (case-insensitive substring)
    r'|OPENAI_API_KEY'
    r'|OPENROUTER_API_KEY'
    r'|SLACK_BOT_TOKEN'
    r'|GITHUB_TOKEN'
    r'|AWS_SECRET_ACCESS_KEY'
    r'|DATABASE_URL'
    r'|\bpassword\s*[=:]\s*\S+'         # password assignments (password=xxx, password: xxx)
    r'|\bsecret\s*[=:]\s*\S+'           # secret assignments (secret=xxx, secret: xxx)
    r'|\btoken\s*[=:]\s*\S{10,}'        # token assignments with 10+ char values
    r')',
    re.IGNORECASE,
)


MIN_DATASET_SIZE = 3  # Minimum examples needed to produce a meaningful split


def contains_secret(text: str) -> bool:
    """Check if text contains potential API keys or tokens.

    Public helper — `evolution.tools.session_mining` imports it for the
    tool-mining path's secret scrub.
    """
    return bool(SECRET_PATTERNS.search(text))


def _relevance_flag(value: object) -> Optional[bool]:
    """Read a scorer's ``relevant`` field strictly.

    Only a boolean, or the strings ``"true"``/``"false"`` (any case, surrounding
    whitespace ignored), counts. Anything else — ``"no"``, ``1``, a missing key
    — is a malformed reply rather than a truthy or falsy one, because
    ``"false"`` is truthy and used to admit the very messages the scorer had
    rejected.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "false"):
            return normalized == "true"
    return None


def _validate_eval_example(
    task_input: str,
    expected_behavior: str,
    difficulty: str,
    category: str,
) -> Optional[dict]:
    """Validate and normalize fields before creating an EvalExample.

    Returns:
        Dict of validated fields, or None if the example should be skipped.
    """
    if not isinstance(task_input, str) or not task_input.strip():
        return None
    if not isinstance(expected_behavior, str) or not expected_behavior.strip():
        return None

    difficulty = difficulty.strip().lower() if isinstance(difficulty, str) and difficulty else "medium"
    if difficulty not in VALID_DIFFICULTIES:
        difficulty = "medium"

    category = category.strip() if isinstance(category, str) and category else "general"
    if not category:
        category = "general"

    task_input = task_input[:2000]

    return {
        "task_input": task_input,
        "expected_behavior": expected_behavior.strip(),
        "difficulty": difficulty,
        "category": category,
    }


@lru_cache(maxsize=8)
def _skill_keywords(skill_text: str) -> frozenset[str]:
    """Vocabulary a message can overlap with, drawn from the skill's opening.

    Cached because it depends only on ``skill_text`` while its caller runs once
    per message. The previous boolean pre-filter short-circuited before building
    this set whenever the skill name matched; scoring every tier removes that
    escape, so without the cache a large corpus would rebuild an identical set
    tens of thousands of times.
    """
    keywords = set()
    for word in skill_text[:500].lower().split():
        word = re.sub(r'[^a-z]', '', word)
        if len(word) > 4:
            keywords.add(word)
    return frozenset(keywords)


def _relevance_score(text: str, skill_name: str, skill_text: str) -> tuple[int, int, int]:
    """Graded relevance of a message to a skill, strongest signal first.

    Returns ``(name_match, name_words, keyword_overlap)`` so candidates sort
    lexicographically by signal tier. A tuple rather than a weighted sum,
    because ``skill_name`` is caller-supplied and unbounded in length: no fixed
    set of weights can stop a long name's word count from outranking a
    full-name match.

    An all-zero tuple means "not relevant". The tiers reproduce the conditions
    of the original boolean pre-filter exactly, so scoring changes only the
    *order* of candidates, never which ones qualify. Note that
    ``keyword_overlap`` is thresholded rather than raw: it is 0 unless at least
    two keywords overlap, matching the pre-filter's requirement.
    """
    text_lower = text.lower()
    skill_lower = skill_name.lower().replace("-", " ").replace("_", " ")

    name_match = 1 if skill_lower in text_lower else 0

    # Words ≤ 3 chars are skipped to avoid matching "run", "use", etc.
    name_words = sum(
        1 for word in skill_lower.split()
        if len(word) > 3 and word in text_lower
    )

    message_words = set(re.sub(r'[^a-z\s]', '', text_lower).split())
    skill_keywords = _skill_keywords(skill_text)
    overlap = len(message_words & skill_keywords)
    # One overlapping keyword was never a match; awarding partial credit for it
    # would widen the qualifying set rather than reorder it.
    keyword_overlap = overlap if overlap >= 2 else 0

    return (name_match, name_words, keyword_overlap)


def _is_relevant_to_skill(text: str, skill_name: str, skill_text: str) -> bool:
    """Boolean view of :func:`_relevance_score`: does this message qualify at all?

    Has no production callers — :meth:`RelevanceFilter.filter_and_score` needs the
    graded score for ordering. It is kept as the equivalence surface for the
    pre-filter's original tests, which are what pin the guarantee that adding the
    score changed only candidate *order* and never which messages qualify. Delete
    it and that guarantee stops being tested.
    """
    return any(_relevance_score(text, skill_name, skill_text))


class ClaudeCodeImporter:
    """Import user prompts from Claude Code history.jsonl.

    Claude Code stores a flat JSONL of user messages at ~/.claude/history.jsonl.
    Each line has: display (user text), timestamp, project, sessionId.
    Only user inputs are available — no assistant responses.
    """

    HISTORY_PATH = Path.home() / ".claude" / "history.jsonl"

    @staticmethod
    def extract_messages(limit: int = 0) -> list[dict]:
        """Read user messages from Claude Code history.

        Args:
            limit: Maximum messages to return (0 = no limit).

        Returns:
            List of dicts with keys: source, task_input, project, session_id, timestamp.
        """
        if not ClaudeCodeImporter.HISTORY_PATH.exists():
            return []

        messages = []
        # Read bytes and decode per line, so an undecodable line is skipped
        # rather than aborting the whole read — this log is long-lived and the
        # likelier of the two session sources to be mixed-encoding. Deliberately
        # not errors="replace": bad bytes inside a JSON *string* would then still
        # parse, admitting corrupted text into the dataset instead of dropping
        # it, which is a quieter failure than the crash being fixed.
        with open(ClaudeCodeImporter.HISTORY_PATH, "rb") as f:
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    entry = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue

                text = entry.get("display", "")
                if not text or len(text) < 10:
                    continue
                if contains_secret(text):
                    continue

                messages.append({
                    "source": "claude-code",
                    "task_input": text,
                    "project": entry.get("project", ""),
                    "session_id": entry.get("sessionId", ""),
                    "timestamp": entry.get("timestamp", 0),
                })

                if limit and len(messages) >= limit:
                    break

        return messages


class CopilotImporter:
    """Import conversations from GitHub Copilot session events.

    Copilot stores sessions at ~/.copilot/session-state/<session-id>/.
    Each session has workspace.yaml (project context) and events.jsonl
    (chronological stream of user.message / assistant.message events).
    Files can be 100MB+ so we stream line-by-line.

    Note: This path is the default Copilot CLI session storage location.
    Override SESSION_DIR for non-standard installations.
    """

    SESSION_DIR = Path.home() / ".copilot" / "session-state"

    @staticmethod
    def extract_messages(limit: int = 0) -> list[dict]:
        """Read user/assistant message pairs from Copilot sessions.

        Args:
            limit: Maximum messages to return (0 = no limit).

        Returns:
            List of dicts with keys: source, task_input, assistant_response,
            project, session_id.
        """
        if not CopilotImporter.SESSION_DIR.exists():
            return []

        messages = []
        event_files = list(CopilotImporter.SESSION_DIR.glob("*/events.jsonl"))

        with Progress() as progress:
            task = progress.add_task("Reading Copilot sessions...", total=len(event_files))

            for events_path in event_files:
                session_id = events_path.parent.name
                project = _read_copilot_workspace(events_path.parent / "workspace.yaml")

                pairs = _parse_copilot_events(events_path, session_id, project)
                messages.extend(pairs)

                progress.update(task, advance=1)

                if limit and len(messages) >= limit:
                    messages = messages[:limit]
                    break

        return messages


def _read_copilot_workspace(workspace_path: Path) -> str:
    """Extract cwd from a Copilot workspace.yaml file."""
    if not workspace_path.exists():
        return ""
    try:
        for line in workspace_path.read_text().split("\n"):
            if line.startswith("cwd:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


def _parse_copilot_events(
    events_path: Path, session_id: str, project: str,
) -> list[dict]:
    """Parse a single Copilot events.jsonl into user/assistant pairs."""
    pairs = []
    current_user_msg = None
    current_assistant_msg = None

    try:
        with open(events_path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type", "")
                data = event.get("data", {})

                if event_type == "user.message":
                    if current_user_msg and current_assistant_msg:
                        if not contains_secret(current_user_msg) and not contains_secret(current_assistant_msg):
                            pairs.append({
                                "source": "copilot",
                                "task_input": current_user_msg,
                                "assistant_response": current_assistant_msg,
                                "project": project,
                                "session_id": session_id,
                            })

                    current_user_msg = data.get("content", "")
                    current_assistant_msg = None

                elif event_type == "assistant.message":
                    content = data.get("content", "")
                    if content and current_user_msg:
                        if current_assistant_msg:
                            current_assistant_msg += "\n" + content
                        else:
                            current_assistant_msg = content

        if current_user_msg and current_assistant_msg:
            if not contains_secret(current_user_msg) and not contains_secret(current_assistant_msg):
                pairs.append({
                    "source": "copilot",
                    "task_input": current_user_msg,
                    "assistant_response": current_assistant_msg,
                    "project": project,
                    "session_id": session_id,
                })

    except Exception as e:
        console.print(f"[dim]Skipped {session_id}: {e}[/dim]")

    return pairs


class HermesSessionImporter:
    """Import conversations from Hermes Agent sessions.

    Hermes persists sessions in the SQLite ``state.db`` of the Hermes home; older
    installs wrote OpenAI-format JSON files to its ``sessions/``, read only when
    ``state.db`` is absent. The Hermes home is resolved by
    ``evolution.core.hermes_home.get_hermes_home``. Sessions carry user and
    assistant turns, with assistant ``tool_calls`` preserved for the tool-path
    miner.

    This mines user messages paired with the assistant's first non-empty reply,
    giving the LLM judge both the task and how it was actually handled.
    """

    # Class-level paths would freeze the home at import time, before `HERMES_HOME`
    # or a profile change takes effect. `None` defers resolution to call time;
    # assign a `Path` to pin it.
    SESSION_DIR: Optional[Path] = None
    STATE_DB: Optional[Path] = None

    @classmethod
    def session_dir(cls) -> Path:
        """The legacy ``sessions/`` dir: ``SESSION_DIR`` if pinned, else the Hermes home's."""
        return cls.SESSION_DIR if cls.SESSION_DIR is not None else get_hermes_home() / "sessions"

    @classmethod
    def state_db(cls) -> Path:
        """The ``state.db`` path: ``STATE_DB`` if pinned, else the Hermes home's."""
        return cls.STATE_DB if cls.STATE_DB is not None else get_hermes_home() / "state.db"

    @staticmethod
    def extract_messages(limit: int = 0) -> list[dict]:
        """Read user/assistant pairs from Hermes sessions.

        Args:
            limit: Maximum messages to return (0 = no limit).

        Returns:
            List of dicts with keys: source, task_input, assistant_response,
            session_id, lineage_id (the session's conversation root; equal to
            session_id when no lineage is known).
        """
        messages = []
        for session_id, lineage_id, msg_list in iter_hermes_session_lineages():
            for i, msg in enumerate(msg_list):
                if msg.get("role") != "user":
                    continue
                user_text = msg.get("content", "")
                if not user_text or len(user_text) < 10:
                    continue
                if contains_secret(user_text):
                    continue

                assistant_text = ""
                for j in range(i + 1, len(msg_list)):
                    if msg_list[j].get("role") == "assistant":
                        content = msg_list[j].get("content", "")
                        if content:
                            assistant_text = content
                            break
                    elif msg_list[j].get("role") == "user":
                        break

                if assistant_text and contains_secret(assistant_text):
                    continue

                messages.append({
                    "source": "hermes",
                    "task_input": user_text,
                    "assistant_response": assistant_text,
                    "session_id": session_id,
                    "lineage_id": lineage_id,
                })

                if limit and len(messages) >= limit:
                    return messages

        return messages


# Hermes prepends a model-switch note onto the user's turn (not a standalone
# message), e.g. "[Note: model was just switched from X to Y ...]\n\n<real text>".
# The note carries no nested ']'. Strip it and keep the genuine instruction.
_MODEL_SWITCH_NOTE = re.compile(r"^\s*\[Note: model was just switched from[^\]]*\]\s*")


def _strip_model_switch_note(content: str) -> str:
    """Drop a leading Hermes model-switch note, preserving the real user text."""
    return _MODEL_SWITCH_NOTE.sub("", content, count=1)


HermesDbStatus = Literal["absent", "unreadable", "empty", "ok"]

# Bounded so a db held by a running hermes fails as "unreadable" instead of hanging the miner.
_STATE_DB_BUSY_TIMEOUT_S = 5.0


def _read_hermes_state_db(
    db_path: Path,
) -> tuple[HermesDbStatus, list[tuple[str, str, list[dict]]], Optional[BaseException]]:
    """Read ``(session_id, lineage_id, messages)`` for every session in a Hermes ``state.db``.

    ``lineage_id`` is the session's topmost ancestor through ``parent_session_id``
    (compression continuations, branches and delegate children), resolved over every
    session row, so a session with no turns still links its neighbours. A db without
    that column makes every session its own lineage, as does a pruned db whose links
    are all NULL.

    ``state.db`` is the canonical store; older installs wrote ``sessions/*.json``. Mines
    ALL sessions: it never reads or filters ``sessions.source`` (that column records
    launch origin, not relevance; filtering it would starve mining). Each message is
    ``{"role", "content", "tool_calls"}`` with ``tool_calls`` decoded to a list (``None``
    if absent, malformed or not a list), the same shape the JSON path yields. Rows whose
    ``content`` is not text are skipped. Opened read-only. Dangling symlinks and
    non-regular files count as ``unreadable``; only a missing path or parent is
    ``absent``.

    Returns:
        ``(status, sessions, error)``. ``status`` is one of:

        - ``absent``: no such path, or its parent is missing or not a directory.
        - ``unreadable``: present, but not a regular file or any stat/open/SQLite error.
        - ``empty``: every query succeeded but no session had a user/assistant turn.
        - ``ok``: at least one session was read.

        ``error`` is the exception behind ``unreadable`` (``None`` otherwise); a path that
        exists but is not a regular file reports ``OSError("not a regular file")``.
    """
    # Classify the path before opening it: a FIFO would block sqlite3, and a dangling
    # symlink is present-but-unusable, not absent.
    try:
        db_path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return "absent", [], None
    except OSError as exc:
        return "unreadable", [], exc
    try:
        st = db_path.stat()
    except OSError as exc:
        return "unreadable", [], exc
    if not stat.S_ISREG(st.st_mode):
        return "unreadable", [], OSError("not a regular file")
    try:
        # as_uri() percent-encodes the path; an interpolated f-string would misparse "?" or "#".
        conn = sqlite3.connect(
            db_path.absolute().as_uri() + "?mode=ro",
            uri=True,
            timeout=_STATE_DB_BUSY_TIMEOUT_S,
        )
    except sqlite3.Error as exc:
        return "unreadable", [], exc
    out: list[tuple[str, str, list[dict]]] = []
    decoded = blanked = 0
    try:
        conn.row_factory = sqlite3.Row
        # Hand-built or very old databases have no parent_session_id column.
        cols = {r["name"].lower() for r in conn.execute("PRAGMA table_info(sessions)")}
        # Links are matched as text: a hand-built db can store ids and parents as
        # INTEGER or BLOB, which would otherwise never equal each other or crash the walk.
        parent_text = (
            "CAST(parent_session_id AS TEXT)" if "parent_session_id" in cols else "NULL"
        )
        session_rows = conn.execute(
            f"SELECT id, CAST(id AS TEXT) AS id_text, {parent_text} AS parent_text "
            "FROM sessions ORDER BY started_at DESC"
        ).fetchall()
        roots = resolve_lineage_roots(
            {r["id_text"]: r["parent_text"] for r in session_rows if r["id_text"] is not None}
        )
        for srow in session_rows:
            session_id = srow["id"]
            msg_rows = conn.execute(
                "SELECT role, content, tool_calls FROM messages "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
            msgs: list[dict] = []
            for m in msg_rows:
                role = m["role"]
                if role not in ("user", "assistant"):
                    continue
                content = m["content"] or ""
                if not isinstance(content, str):
                    continue
                structured = content.startswith(HERMES_CONTENT_JSON_PREFIX)
                content = mined_turn_text(role, content) or ""
                if role == "user":
                    content = _strip_model_switch_note(content)
                if structured:
                    decoded += 1
                    blanked += role == "user" and not content
                raw_tc = m["tool_calls"]
                tool_calls = None
                if raw_tc:
                    try:
                        tool_calls = json.loads(raw_tc)
                    except (json.JSONDecodeError, ValueError, TypeError):
                        tool_calls = None
                if not isinstance(tool_calls, list):
                    tool_calls = None
                msgs.append({"role": role, "content": content, "tool_calls": tool_calls})
            if msgs:
                out.append((session_id, roots.get(srow["id_text"]), msgs))
    except sqlite3.Error as exc:
        return "unreadable", [], exc
    finally:
        conn.close()
    if decoded:
        logger.info(
            "Decoded %d structured Hermes messages (%d user turns blanked)", decoded, blanked
        )
    return ("ok" if out else "empty"), out, None


def resolve_lineage_roots(parents: Mapping[str, Optional[str]]) -> dict[str, str]:
    """Map every session id in ``parents`` to its topmost ancestor id.

    ``parents`` maps a session id to its ``parent_session_id``. A parent that is
    ``None``, empty or whitespace-only means "no parent", so the id is its own root. A
    parent id that is not itself a key of ``parents`` (pruned or never recorded) is the
    root. A cycle, including a session that is its own parent, maps every member and
    every id leading into it to the lexicographically smallest cycle member, so the
    result does not depend on iteration order.

    The walk is iterative and memoised with no depth cap: a cap would cut a long
    continuation chain in two and let one conversation straddle train and holdout.
    """
    roots: dict[str, str] = {}
    for start in parents:
        if start in roots:
            continue
        path: list[str] = []
        seen: set[str] = set()
        cur = start
        while True:
            if cur in roots:
                root = roots[cur]
                break
            if cur in seen:
                root = min(path[path.index(cur):])
                break
            seen.add(cur)
            path.append(cur)
            parent = parents[cur]
            if parent is None or not parent.strip():
                root = cur
                break
            if parent not in parents:
                root = parent
                break
            cur = parent
        for node in path:
            roots[node] = root
    return roots


def _is_busy_error(exc: BaseException) -> bool:
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    if code is not None:
        return code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    message = str(exc).lower()
    return "locked" in message or "busy" in message


def _unusable_db_suffix(status: HermesDbStatus, exc: Optional[BaseException]) -> str:
    """The cause and remedy appended to the unusable-``state.db`` warning."""
    suffix = f": {type(exc).__name__}: {exc}" if exc is not None else ""
    if status == "empty":
        suffix += " (move state.db aside to mine legacy session files)"
    elif exc is not None and _is_busy_error(exc):
        suffix += " (the database is busy; retry when Hermes is idle)"
    return suffix


def iter_hermes_sessions() -> Iterator[tuple[str, list[dict]]]:
    """Yield ``(session_id, messages)`` for each Hermes session.

    The pair view of ``iter_hermes_session_lineages``; see it for the sources read.
    """
    for session_id, _, messages in iter_hermes_session_lineages():
        yield session_id, messages


def iter_hermes_session_lineages() -> Iterator[tuple[str, str, list[dict]]]:
    """Yield ``(session_id, lineage_id, messages)`` for each Hermes session.

    Reads the canonical SQLite ``state.db``. The Hermes home's legacy ``sessions/*.json`` files
    (newest-first by mtime) are read only when ``state.db`` is absent. A present but
    unreadable or empty ``state.db`` yields nothing and logs one warning per call, naming
    the cause, since stale legacy files would silently stand in for the real history.
    The yielded ``messages`` is a list of ``{"role", "content", "tool_calls"}`` dicts;
    callers do their own pair / tool-call extraction. User turns have any leading Hermes
    model-switch note removed on both paths.

    ``lineage_id`` is the session's conversation root from ``state.db`` (see
    ``_read_hermes_state_db``); when it merges sessions, one INFO line per call reports
    how many mined sessions became how many lineages. Legacy JSON files record no
    lineage, so each session is its own (``lineage_id == session_id``) and one warning
    per call, logged before the first legacy session is yielded, says so.

    Shared by ``HermesSessionImporter`` (skill-path) and
    ``evolution.tools.session_mining`` (tool-path).
    """
    state_db = HermesSessionImporter.state_db()
    session_dir = HermesSessionImporter.session_dir()
    status, db_sessions, exc = _read_hermes_state_db(state_db)
    if status == "ok":
        n_lineages = len({lineage_id for _, lineage_id, _ in db_sessions})
        if n_lineages != len(db_sessions):
            logger.info(
                "Merged %d physical Hermes sessions into %d lineages",
                len(db_sessions),
                n_lineages,
            )
        yield from db_sessions
        return
    if status != "absent":
        logger.warning(
            "Hermes state.db at %s is %s, so no Hermes sessions were mined; "
            "legacy session files in %s were not read%s",
            state_db,
            status,
            session_dir,
            _unusable_db_suffix(status, exc),
        )
        return

    if not session_dir.exists():
        return

    session_files = sorted(
        session_dir.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,  # newest first
    )

    warned = False
    for session_file in session_files:
        try:
            data = json.loads(session_file.read_text())
        except (UnicodeDecodeError, json.JSONDecodeError, OSError):
            # UnicodeDecodeError derives from ValueError, not OSError, so a stray
            # non-UTF8 file used to crash the importer rather than being skipped.
            continue

        msg_list = data.get("messages", [])
        if not msg_list:
            continue

        session_id = data.get("session_id", session_file.stem)
        if not warned:
            logger.warning(
                "Hermes legacy session files in %s carry no lineage; compressed or "
                "branched conversations may straddle the train/holdout split",
                session_dir,
            )
            warned = True
        yield session_id, session_id, [_legacy_message(m) for m in msg_list]


def _legacy_message(m: object) -> object:
    if not isinstance(m, dict):
        return m
    if isinstance(m.get("content"), list):
        m = {**m, "content": mined_turn_text(str(m.get("role")), m["content"])}
    if m.get("role") == "user" and isinstance(m.get("content"), str):
        return {**m, "content": _strip_model_switch_note(m["content"])}
    return m


def dedupe_mined_messages(messages: list[dict]) -> tuple[list[dict], int]:
    """Keep one message per ``prompt_dedup_key``; return ``(survivors, n_dropped)``.

    Each prompt keeps the position of its first copy. The copy kept is the first
    one carrying a non-blank assistant response, since the relevance scorer reads it,
    and otherwise the first copy.
    """
    def has_response(msg: dict) -> bool:
        return bool((msg.get("assistant_response") or "").strip())

    chosen: dict[str, dict] = {}
    for msg in messages:
        key = prompt_dedup_key(msg["task_input"])
        current = chosen.get(key)
        if current is None or (not has_response(current) and has_response(msg)):
            chosen[key] = msg
    return list(chosen.values()), len(messages) - len(chosen)


class RelevanceFilter:
    """Use LLM-as-judge to determine which messages are relevant to a skill.

    Two-stage pipeline:
      1. Cheap heuristic pre-filter, graded for ordering (_relevance_score)
      2. LLM scoring for final relevance + eval metadata generation
    """

    class ScoreRelevance(dspy.Signature):
        """Score whether a user message is relevant to a specific agent skill.

        Return a JSON object with:
        - relevant: boolean (true if the message relates to what this skill does)
        - expected_behavior: string (if relevant, what should a good response do?)
        - difficulty: string (easy, medium, or hard)
        - category: string (what aspect of the skill this tests)
        """
        skill_name: str = dspy.InputField(desc="Name of the skill")
        skill_description: str = dspy.InputField(desc="First 800 chars of the skill file")
        user_message: str = dspy.InputField(desc="The user's message to evaluate")
        assistant_response: str = dspy.InputField(desc="The assistant's actual response (may be empty)")
        scoring: str = dspy.OutputField(desc="JSON object with: relevant, expected_behavior, difficulty, category")

    # Class-level default load-bearing for tests that bypass __init__ via
    # __new__; runtime instances overwrite it.
    seed: int = 42

    def __init__(self, model: Optional[str], seed: int = 42):
        self.scorer = dspy.ChainOfThought(self.ScoreRelevance)
        self.model = model
        self.seed = seed

    def filter_and_score(
        self,
        messages: list[dict],
        skill_name: str,
        skill_text: str,
        max_examples: int = 50,
    ) -> list[EvalExample]:
        """Filter messages by relevance and generate eval examples.

        Repeated prompts are collapsed first (``dedupe_mined_messages``), so
        each prompt is ranked and scored once.

        Args:
            messages: Raw messages from importers.
            skill_name: Name of the target skill.
            skill_text: Full text of the SKILL.md file.
            max_examples: Maximum eval examples to produce.

        Returns:
            List of EvalExample objects for relevant messages.
        """
        skill_desc = skill_text[:800]

        messages = [m for m in messages if m.get("task_input") and m.get("source")]
        messages, n_cross = drop_cross_split_prompts(messages, mined_split_of(self.seed))
        if n_cross:
            logger.info("sessiondb: dropped %d prompt(s) mined on both sides of the split", n_cross)
            console.print(f"  Dropped {n_cross} prompt(s) mined in conversations on both sides of the split")
        messages, n_duplicates = dedupe_mined_messages(messages)
        if n_duplicates:
            logger.info("sessiondb: dropped %d repeated prompt(s) before scoring", n_duplicates)
            console.print(f"  Dropped {n_duplicates} repeated prompt(s)")

        # Strongest first. The candidate-count cap (max_examples * 3) and the
        # examples-count cap (the scoring loop's early break) both consume this
        # list in order, so its ordering decides which messages ever reach the
        # LLM scorer. sorted() is stable, so equally-scored messages keep their
        # import order and source priority survives the caps.
        scored = [
            (_relevance_score(m["task_input"], skill_name, skill_text), m)
            for m in messages
        ]
        candidates = [
            m for _, m in sorted(
                (pair for pair in scored if any(pair[0])),
                key=lambda pair: pair[0],
                reverse=True,
            )
        ]

        # Backfill from random non-matching messages so the LLM sees a useful
        # sample even when the cheap heuristic misses everything.
        if len(candidates) < max_examples:
            candidate_ids = {id(m) for m in candidates}
            remaining = [m for m in messages if id(m) not in candidate_ids]
            random.Random(self.seed).shuffle(remaining)
            candidates.extend(remaining[:max_examples * 2])

        candidates = candidates[:max_examples * 3]

        console.print(f"  Pre-filtered to {len(candidates)} candidates (from {len(messages)} total)")

        examples = []
        errors = 0
        scored = 0
        first_error_logged = False
        _lm = resolve_default_lm(role="judge", explicit_model=self.model)
        console.print(f"  Relevance model: {escape(_lm.model)} ({escape(_lm.source)})")
        lm = instantiate_lm(_lm, temperature=0.0, max_tokens=2000)

        with Progress() as progress:
            task = progress.add_task("Scoring relevance...", total=len(candidates))

            for msg in candidates:
                scored += 1
                try:
                    with dspy.context(lm=lm), lm_role("relevance") as scope:
                        result = self.scorer(
                            skill_name=skill_name,
                            skill_description=skill_desc,
                            user_message=msg["task_input"][:1000],
                            assistant_response=msg.get("assistant_response", "")[:1000],
                        )
                    scope.raise_if_incomplete()

                    scoring = parse_scoring_json(result.scoring)
                    relevant = None if scoring is None else _relevance_flag(scoring.get("relevant"))
                    # A reply whose flag can't be read, or that claims relevance
                    # with the rubric missing or not a string, is malformed and
                    # counted. An empty rubric string is still a plain drop.
                    if relevant is None or (
                        relevant and not isinstance(scoring.get("expected_behavior"), str)
                    ):
                        errors += 1
                        progress.update(task, advance=1)
                        continue

                    if relevant:
                        validated = _validate_eval_example(
                            task_input=msg["task_input"],
                            expected_behavior=scoring.get("expected_behavior", ""),
                            difficulty=scoring.get("difficulty", "medium"),
                            category=scoring.get("category", "general"),
                        )
                        if validated:
                            examples.append(EvalExample(
                                source=msg["source"],
                                split_group=mined_group_of(msg),
                                **validated,
                            ))

                except Exception as e:
                    errors += 1
                    if not first_error_logged:
                        first_error_logged = True
                        logger.warning(
                            "Relevance scoring failed (%s: %s); later failures are only counted",
                            type(e).__name__, e,
                        )

                progress.update(task, advance=1)

                if len(examples) >= max_examples:
                    break

        if errors > 0:
            console.print(
                f"  [yellow]LLM scoring: {errors}/{scored} failed "
                f"({errors / max(1, scored) * 100:.0f}% error rate)[/yellow]"
            )

        return examples


def parse_scoring_json(text: object) -> Optional[dict]:
    """Extract the scorer's JSON object from LLM scoring output.

    Scans the top-level JSON values in the reply (see ``_iter_top_level``), so
    a brace in surrounding prose can't discard the real object and an object
    nested in another can't be mistaken for it. Candidates are the top-level
    objects, or — when there are none — the objects that are direct elements of
    a top-level list. If the candidates carrying ``"relevant"`` all agree, that
    object is the reply; if they differ (an echoed example plus the answer,
    say) the reply is ambiguous, a warning is logged and None is returned.
    Otherwise the first candidate is returned. Never raises; None for
    non-string input or when no object is found.

    Public helper — `evolution.tools.session_mining` imports it for the
    tool-mining path's judge-response parse.
    """
    if not isinstance(text, str) or not text:
        return None
    values = list(_iter_top_level(text))
    candidates = [value for value in values if isinstance(value, dict)]
    if not candidates:
        candidates = [
            item for value in values if isinstance(value, list)
            for item in value if isinstance(item, dict)
        ]
    flagged: list[dict] = []
    for obj in candidates:
        if "relevant" in obj and obj not in flagged:
            flagged.append(obj)
    if len(flagged) == 1:
        return flagged[0]
    if flagged:
        logger.warning(
            "Scorer reply is ambiguous: %d different objects carry \"relevant\"", len(flagged),
        )
        return None
    return candidates[0] if candidates else None


def build_dataset_from_external(
    skill_name: str,
    skill_text: str,
    sources: list[str],
    output_path: Path,
    model: Optional[str],
    max_examples: int = 50,
    seed: int = 42,
    accept_split_drift: bool = False,
) -> EvalDataset:
    """Extract messages from external tools, filter for relevance, and save.

    This is the main entry point called by both the standalone CLI and
    evolve_skill.py when --eval-source sessiondb is used.

    Args:
        skill_name: Name of the target skill.
        skill_text: Full text of the SKILL.md file.
        sources: List of source names ("claude-code", "copilot").
        output_path: Directory to write train/val/holdout JSONL files.
        model: LiteLLM model string for relevance scoring.
        max_examples: Maximum eval examples to generate.
        accept_split_drift: Save even when the rebuild would move prompts
            recorded in earlier mined splits across the holdout boundary.

    Returns:
        EvalDataset with train/val/holdout splits.

    Raises:
        SplitDriftError: The rebuild drifts and ``accept_split_drift`` is
            false; nothing was saved.
    """
    all_messages = []

    importers = {
        "claude-code": ("Claude Code", ClaudeCodeImporter),
        "copilot": ("Copilot", CopilotImporter),
        "hermes": ("Hermes Agent", HermesSessionImporter),
    }

    for source in sources:
        if source not in importers:
            continue
        label, importer_cls = importers[source]
        console.print(f"\n[bold]Importing from {label}...[/bold]")
        msgs = importer_cls.extract_messages()
        console.print(f"  Found {len(msgs)} messages")
        if source == "hermes" and not msgs:
            console.print(
                f"  [yellow]No Hermes messages were mined from "
                f"{escape(str(HermesSessionImporter.state_db()))}; "
                f"if it is unusable, the warning above names the cause.[/yellow]"
            )
        all_messages.extend(msgs)

    if not all_messages:
        console.print("[red]No messages found from any source.[/red]")
        return EvalDataset()

    console.print(f"\n[bold]Total messages: {len(all_messages)}[/bold]")
    console.print(f"[bold]Filtering for relevance to skill: {skill_name}[/bold]")

    relevance_filter = RelevanceFilter(model=model, seed=seed)
    examples = relevance_filter.filter_and_score(
        all_messages, skill_name, skill_text, max_examples=max_examples,
    )

    console.print(f"\n[bold green]Found {len(examples)} relevant examples[/bold green]")

    if not examples:
        console.print("[yellow]No relevant examples found. Try a different skill or broader sources.[/yellow]")
        return EvalDataset()

    if len(examples) < MIN_DATASET_SIZE:
        console.print(
            f"[yellow]⚠ Only {len(examples)} examples found (minimum {MIN_DATASET_SIZE} "
            f"recommended for meaningful train/val/holdout split)[/yellow]"
        )

    ratios = mined_split_ratios()
    dataset = split_examples(examples, seed=seed, **ratios)

    save_mined_split(
        dataset,
        output_path,
        miner="skill",
        sources=sorted(sources),
        seed=seed,
        ratios=(ratios["train_ratio"], ratios["val_ratio"], ratios["holdout_ratio"]),
        accept_split_drift=accept_split_drift,
    )
    console.print(f"\n[bold]Saved to {output_path}/[/bold]")
    console.print(f"  train: {len(dataset.train)}  val: {len(dataset.val)}  holdout: {len(dataset.holdout)}")

    source_counts: dict[str, int] = {}
    for ex in examples:
        source_counts[ex.source] = source_counts.get(ex.source, 0) + 1
    for src, count in sorted(source_counts.items()):
        console.print(f"  {src}: {count}")

    drift = dataset.rebuild_drift
    if drift is not None and drift["accepted"]:
        notice = accepted_drift_notice(drift)
        logger.warning("%s", notice)
        console.print(f"[yellow]{notice}[/yellow]")

    return dataset


def _load_skill_text(skill_name: str, skills_dir: Optional[Path] = None) -> tuple[str, str]:
    """Load skill text from the installed Hermes skills directory.

    This is used by the standalone CLI only. When called via evolve_skill.py,
    skill loading goes through skill_module.find_skill() + load_skill() instead,
    which searches the hermes-agent repo path rather than installed skills.

    Args:
        skill_name: Name of the skill directory.
        skills_dir: Override skills directory (default: the Hermes home's skills/).

    Returns:
        Tuple of (skill_name, skill_file_contents).

    Raises:
        FileNotFoundError: If no SKILL.md found for the given name.
    """
    if skills_dir is None:
        skills_dir = get_hermes_home() / "skills"

    for pattern in [skill_name, f"*/{skill_name}"]:
        for skill_dir in skills_dir.glob(pattern):
            skill_file = skill_dir / "SKILL.md"
            if skill_file.exists():
                return skill_name, skill_file.read_text()

    raise FileNotFoundError(f"Skill '{skill_name}' not found in {skills_dir}")


@click.command()
@click.option(
    "--source",
    type=click.Choice(["claude-code", "copilot", "hermes", "all"]),
    default="all",
    help="Which tool to import from",
)
@click.option("--skill", required=True, help="Skill name to generate eval data for")
@click.option("--output", type=click.Path(), default=None,
              help="Output directory (default: datasets/skills/<skill>/)")
@click.option("--model", default=None,
              help="LiteLLM model for relevance scoring (default: the judge role resolved from your Hermes config, as evolve_skill does)")
@click.option("--max-examples", default=50, help="Max eval examples to generate")
@click.option("--dry-run", is_flag=True, help="Show message counts without LLM scoring")
@click.option("--accept-split-drift", is_flag=True, default=False, help="Proceed when the rebuild would move prompts recorded in earlier mined splits across the holdout boundary; the new assignment is recorded.")
def main(source, skill, output, model, max_examples, dry_run, accept_split_drift):
    """Import external session data into golden eval datasets for self-evolution."""
    console.print(f"\n[bold cyan]External Session Importer[/bold cyan] — skill: [bold]{skill}[/bold]\n")

    try:
        _run_import(source, skill, output, model, max_examples, dry_run, accept_split_drift)
    except HermesHomeError as exc:
        console.print(f"[red]✗ {escape(str(exc))}[/red]")
        raise SystemExit(2)
    except SplitDriftError as exc:
        console.print(f"[red]✗ {escape(str(exc))}[/red]")
        sys.exit(1)
    except HermesProviderError as exc:
        console.print(f"[red]✗ {escape(str(exc))}[/red]")
        raise SystemExit(2)


def _run_import(
    source: str,
    skill: str,
    output: Optional[str],
    model: Optional[str],
    max_examples: int,
    dry_run: bool,
    accept_split_drift: bool = False,
) -> None:
    """Body of the CLI, split out so ``main`` can turn ``HermesHomeError``, ``SplitDriftError`` and ``HermesProviderError`` into clean exits."""
    try:
        skill_name, skill_text = _load_skill_text(skill)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise SystemExit(1)

    console.print(f"  Loaded skill: {skill_name} ({len(skill_text):,} chars)")

    sources = [source] if source != "all" else ["claude-code", "copilot", "hermes"]

    if dry_run:
        importers = {
            "claude-code": ClaudeCodeImporter,
            "copilot": CopilotImporter,
            "hermes": HermesSessionImporter,
        }
        for src in sources:
            msgs = importers[src].extract_messages()
            console.print(f"  {src}: {len(msgs)} messages")
        console.print("\n[bold green]DRY RUN — no LLM calls made.[/bold green]")
        return

    if output is None:
        output = Path(__file__).parent.parent.parent / "datasets" / "skills" / skill_name
    else:
        output = Path(output)

    build_dataset_from_external(
        skill_name=skill_name,
        skill_text=skill_text,
        sources=sources,
        output_path=output,
        model=model,
        max_examples=max_examples,
        accept_split_drift=accept_split_drift,
    )


if __name__ == "__main__":
    main()
