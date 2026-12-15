"""Drive Hermes Agent via ``hermes -z`` one-shot mode and parse the result.

Sandboxes the subprocess by overriding ``HERMES_HOME`` (Hermes's own
config seam) and the process's ``HOME`` to the same tmp dir, and
running with ``cwd`` set to the task's per-task fixture directory.
That keeps the agent's interactive-shell aliases and personal
``.config`` paths invisible, and any file writes the agent does default
into a directory the harness controls.

The agent runs with ``HERMES_YOLO_MODE=1`` (Hermes one-shot mode sets
this itself) so it auto-approves tool prompts; v1 has no further
sandboxing. The agent can still write anywhere it has UID for.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from evolution.core.external_importers import resolve_lineage_roots
from evolution.core.hermes_content import hermes_content_text
from evolution.core.hermes_home import display_path, get_hermes_home
from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    CostLedger,
)
from evolution.validation.agent_cost import (
    INVALID,
    UsageReading,
    price_agent_tokens,
    read_usd,
    warn_invalid_usd,
)
from evolution.validation.agent_runner import (
    AgentCostSource,
    AgentRunResult,
    TaskRunContext,
)

logger = logging.getLogger(__name__)

_missing_config_warned: bool = False


_FINAL_TEXT_TAIL_BYTES = 4096
DEFAULT_TASK_TIMEOUT_SECONDS = 120

# Known LiteLLM provider prefixes the rest of the framework uses
# (DSPy / litellm convention: ``<provider>/<model>``). The hermes -m flag
# interprets the same shape as openrouter-style routing — passing
# ``openai/gpt-4o-mini`` silently switches base_url to openrouter.ai and
# breaks auth for direct-provider configs, producing a 0-turn session that
# the saturation pre-flight misreports as "validator too weak". We strip
# these prefixes at the hermes boundary so users get the behavior they
# expect when they pass the same model string they use elsewhere.
_LITELLM_PROVIDER_PREFIXES = (
    "openai/",
    "anthropic/",
    "azure/",
    "gemini/",
    "cohere/",
    "bedrock/",
    "mistral/",
)


def _strip_litellm_provider_prefix(model: str) -> str:
    """Strip a known LiteLLM provider prefix from a model name.

    Returns ``model`` unchanged when no recognized prefix is present, so
    openrouter-style routing through an unrecognized vendor still works.
    """
    for prefix in _LITELLM_PROVIDER_PREFIXES:
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


def _warn_if_missing(config_path: Path) -> None:
    global _missing_config_warned
    if _missing_config_warned or config_path.exists():
        return
    _missing_config_warned = True
    logger.warning(
        "No Hermes config at %s; the agent under test will run with Hermes's built-in defaults",
        display_path(config_path),
    )


class HermesAgentRunner:
    """Invoke ``hermes -z`` and parse the resulting session JSON.

    The exit code is intentionally ignored — Hermes one-shot returns 0
    on almost every code path including agent-loop crashes. The session
    JSON is the only source of truth for what the agent did.
    """

    def __init__(
        self,
        hermes_command: str = "hermes",
        timeout_seconds: int = DEFAULT_TASK_TIMEOUT_SECONDS,
        user_config_path: Optional[Path] = None,
        model: Optional[str] = None,
        cost_ledger: CostLedger = COST_LEDGER,
    ) -> None:
        self.hermes_command = hermes_command
        self.timeout_seconds = timeout_seconds
        self.cost_ledger = cost_ledger
        # If set, copied into the sandboxed HERMES_HOME so the agent runs with the
        # same provider and model settings as the Hermes home the framework
        # resolved. Credentials (``auth.json``, ``.env``) are not copied.
        if user_config_path is None:
            user_config_path = get_hermes_home() / "config.yaml"
            _warn_if_missing(user_config_path)
        self.user_config_path = user_config_path
        # Optional per-invocation model override (passed as ``hermes -z -m
        # <model>``). When unset, Hermes uses whatever is configured in
        # the sandboxed ``config.yaml``. Useful for closed-loop validation
        # against a deliberately weaker agent model than the user's
        # daily-driver default — saturation on capable models hides
        # behavioral signal that a weaker model would expose.
        #
        # Normalize LiteLLM-style provider prefixes (``openai/``, etc.)
        # before storing: hermes -m treats ``<provider>/<model>`` as
        # openrouter routing which silently switches the base_url. See
        # ``_strip_litellm_provider_prefix`` for the full rationale.
        if model is not None:
            normalized = _strip_litellm_provider_prefix(model)
            if normalized != model:
                logger.info(
                    "Stripped LiteLLM provider prefix from hermes -m model: "
                    "%r → %r (avoids accidental openrouter routing)",
                    model, normalized,
                )
            self.model = normalized
        else:
            self.model = None

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        # A row the executor queued before the ceiling tripped must not
        # launch another paid agent run.
        pending = self.cost_ledger.abort_exception()
        if pending is not None:
            raise pending
        message = ctx.user_message
        sandbox = Path(tempfile.mkdtemp(prefix="cl_hermes_home_"))
        try:
            self._prime_sandbox(sandbox, ctx)
            env = {
                **os.environ,
                "HERMES_HOME": str(sandbox),
                "HOME": str(sandbox),
                **ctx.extra_env,
            }
            argv = [self.hermes_command, "-z", message]
            if self.model is not None:
                # Insert before the -z so hermes parses it as a global flag,
                # not as part of the -z prompt value.
                argv = [self.hermes_command, "-m", self.model, "-z", message]
            start = time.time()
            try:
                subprocess.run(
                    argv,
                    env=env,
                    cwd=str(ctx.fixture_dir),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                result = AgentRunResult(
                    tool_calls_seq=[],
                    final_text_tail="",
                    duration_seconds=time.time() - start,
                    error=f"hermes -z timed out after {self.timeout_seconds}s",
                )
            except FileNotFoundError as exc:
                result = AgentRunResult(
                    tool_calls_seq=[],
                    final_text_tail="",
                    duration_seconds=time.time() - start,
                    error=f"hermes command not found: {exc}",
                )
            else:
                duration = time.time() - start

                # Modern hermes persists the session to a SQLite ``state.db`` in
                # HERMES_HOME (one-shot ``-z`` no longer writes ``session_*.json``).
                db_path = sandbox / "state.db"
                if not db_path.is_file():
                    result = AgentRunResult(
                        tool_calls_seq=[],
                        final_text_tail="",
                        duration_seconds=duration,
                        error="no session written by hermes -z (state.db absent)",
                    )
                else:
                    try:
                        result = parse_session_from_db(db_path, duration_seconds=duration)
                    except Exception as exc:  # noqa: BLE001 — keep result bound so the run is recorded
                        logger.warning("failed to parse session db: %s", exc, exc_info=True)
                        result = AgentRunResult(
                            tool_calls_seq=[],
                            final_text_tail="",
                            duration_seconds=duration,
                            error=f"session db parse failed: {type(exc).__name__}: {exc}",
                        )
        finally:
            shutil.rmtree(sandbox, ignore_errors=True)
        self.cost_ledger.record_agent_cost(
            result.agent_cost_usd, partial=result.agent_cost_partial
        )
        # Enforce the ceiling eagerly: Layer-1/test_command scoring makes no
        # in-process LM call, so the BaseLM.__call__ guard would never fire for
        # an agent-cost overrun. Check + raise here instead.
        exc = self.cost_ledger.abort_exception()
        if exc is not None:
            raise exc
        return result

    def _prime_sandbox(self, sandbox: Path, ctx: TaskRunContext) -> None:
        (sandbox / "sessions").mkdir(parents=True, exist_ok=True)
        if self.user_config_path.exists():
            shutil.copy2(self.user_config_path, sandbox / "config.yaml")
        if ctx.skills_src is not None and ctx.skills_src.is_dir():
            # Copy (not symlink) so an in-task write by the agent corrupts
            # only this sandbox, not the installer's persistent candidate.
            shutil.copytree(ctx.skills_src, sandbox / "skills")


def parse_session_result(
    session_path: Path,
    *,
    duration_seconds: float,
) -> AgentRunResult:
    """Read a Hermes session JSON and extract the tool-call sequence + final text.

    Retained for the legacy ``session_*.json`` shape and unit tests that
    exercise the message extractors with hand-crafted fixtures. The live
    runner reads ``state.db`` via ``parse_session_from_db``.
    """
    try:
        data = json.loads(session_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return AgentRunResult(
            tool_calls_seq=[],
            final_text_tail="",
            duration_seconds=duration_seconds,
            error=f"could not parse session JSON at {session_path}: {exc}",
            session_path=session_path,
        )

    messages = data.get("messages") or []
    return _result_from_messages(
        messages,
        duration_seconds=duration_seconds,
        model_name=data.get("model"),
        session_path=session_path,
    )


_SESSION_REQUIRED = ("id", "started_at")
_MESSAGE_REQUIRED = ("id", "session_id", "role", "content", "tool_calls")
_COST_COLUMNS = (
    "actual_cost_usd", "estimated_cost_usd", "input_tokens", "output_tokens",
    "cache_read_tokens", "cache_write_tokens",
)
_SESSION_COLUMNS = (
    "id", "started_at", "model", "parent_session_id", "model_config", "end_reason",
    "ended_at", *_COST_COLUMNS, "reasoning_tokens",
)
_MESSAGE_COLUMNS = ("session_id", "role", "content", "tool_calls", "compacted")
# Weakest last: a sum is only as trustworthy as its weakest priced part.
_SOURCE_STRENGTH: tuple[AgentCostSource, ...] = ("actual", "computed", "estimated")


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _select(
    conn: sqlite3.Connection,
    table: str,
    wanted: Sequence[str],
    present: set[str],
    tail: str,
    params: Sequence[Any] = (),
) -> list[sqlite3.Row]:
    cols = ", ".join(c if c in present else f"NULL AS {c}" for c in wanted)
    return conn.execute(f"SELECT {cols} FROM {table} {tail}", tuple(params)).fetchall()


def _is_delegate(row: sqlite3.Row) -> bool:
    try:
        config = json.loads(row["model_config"])
    except (TypeError, ValueError):
        return False
    return isinstance(config, dict) and "_delegate_from" in config


def _is_time(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_continuation(child: sqlite3.Row, parent: sqlite3.Row) -> bool:
    ended, started = parent["ended_at"], child["started_at"]
    return (
        not _is_delegate(child)
        and parent["end_reason"] == "compression"
        and _is_time(ended) and _is_time(started)
        and started >= ended
    )


def _lineage(rows: Sequence[sqlite3.Row]) -> tuple[list[str], list[str]] | str:
    """Split ``rows`` into ``(top_level_ids, nested_ids)``, or an abstain message.

    The top level is the single root, listed first, plus its compression
    continuation chain; every other row is nested. A parent that is blank or not a row of this db
    counts as no parent, so two orphans of one missing parent are two roots
    rather than one.
    """
    ids = [r["id"] for r in rows]
    known = set(ids)

    def _parent(raw: object) -> Optional[str]:
        if raw is None:
            return None
        text = str(raw)
        return text if text.strip() and text in known else None

    parents = {r["id"]: _parent(r["parent_session_id"]) for r in rows}
    roots = resolve_lineage_roots(parents)
    if any(roots[i] == i and parents[i] is not None for i in ids):
        return "hermes state.db has a parent cycle"
    tops = [i for i in ids if parents[i] is None]
    if len(tops) != 1:
        return f"hermes state.db has {len(tops)} root sessions"

    by_id = {r["id"]: r for r in rows}
    children: dict[str, list[str]] = {}
    for i in ids:
        if parents[i] is not None:
            children.setdefault(parents[i], []).append(i)
    top_level = {tops[0]}
    queue = [tops[0]]
    while queue:
        parent_id = queue.pop(0)
        for child_id in children.get(parent_id, []):
            if parent_id in top_level and _is_continuation(by_id[child_id], by_id[parent_id]):
                top_level.add(child_id)
            queue.append(child_id)
    root = tops[0]
    return ([root, *(i for i in ids if i in top_level and i != root)],
            [i for i in ids if i not in top_level])


def _row_usd(session: sqlite3.Row, column: str) -> Optional[float]:
    usd = read_usd(session[column])
    if usd is INVALID:
        warn_invalid_usd(column, session[column])
        return None
    return usd


def _price_row(session: sqlite3.Row) -> tuple[Optional[float], AgentCostSource, UsageReading]:
    """One session row's dollars and source, resolved in this order:

    actual (> 0, or == 0 with zero tokens as a genuine zero), then computed via
    litellm from tokens, then estimated (> 0), then uncaptured. A $0 hermes cost
    alongside real token usage is an unpriced model, not a free run. A row with
    an invalid counter is never priced, its reported costs included: they
    describe the same malformed row.
    """
    reading = UsageReading.from_counts(
        input_tokens=session["input_tokens"],
        output_tokens=session["output_tokens"],
        cache_read_tokens=session["cache_read_tokens"],
        cache_write_tokens=session["cache_write_tokens"],
        reasoning_tokens=session["reasoning_tokens"],
    )
    if reading.invalid:
        return None, "uncaptured", reading
    actual = _row_usd(session, "actual_cost_usd")
    if actual is not None and (actual > 0.0 or reading.total() == 0):
        return actual, "actual", reading
    computed = price_agent_tokens(session["model"], reading)
    if computed is not None:
        return computed, "computed", reading
    estimated = _row_usd(session, "estimated_cost_usd")
    if estimated is not None and estimated > 0.0:
        return estimated, "estimated", reading
    return None, "uncaptured", reading


def _sum_cost(
    sessions: Sequence[sqlite3.Row],
) -> tuple[Optional[float], AgentCostSource, bool, dict]:
    """Sum every session's cost: ``(usd, source, partial, agent_tokens)``.

    ``source`` is the weakest source that priced a row. ``partial`` means some
    row used tokens it could not price, or had an invalid counter, while
    another row priced. ``agent_tokens`` sums the valid rows. A total that
    overflows to a non-finite value is uncaptured.
    """
    total: Optional[float] = None
    sources: list[AgentCostSource] = []
    unpriced = False
    tokens = UsageReading()
    for session in sessions:
        usd, source, reading = _price_row(session)
        if reading.invalid:
            unpriced = True
        else:
            tokens = tokens + reading
        if usd is None:
            unpriced = unpriced or reading.total() > 0
            continue
        total = usd if total is None else total + usd
        sources.append(source)
    if total is None:
        return None, "uncaptured", False, tokens.as_tokens(reported_only=True)
    if not math.isfinite(total):
        logger.warning("hermes session costs sum to a non-finite total; the run's cost is "
                       "left uncaptured")
        return None, "uncaptured", False, tokens.as_tokens(reported_only=True)
    source = max(sources, key=_SOURCE_STRENGTH.index)
    return total, source, unpriced, tokens.as_tokens(reported_only=True)


def _abstain(db_path: Path, duration_seconds: float, error: str) -> AgentRunResult:
    return AgentRunResult(
        tool_calls_seq=[],
        final_text_tail="",
        duration_seconds=duration_seconds,
        error=error,
        session_path=db_path,
    )


def parse_session_from_db(
    db_path: Path,
    *,
    duration_seconds: float,
) -> AgentRunResult:
    """Reconstruct an ``AgentRunResult`` from a Hermes ``state.db``.

    The sandbox db is fresh per run, so its sessions form one lineage: the root
    session, its compression continuations, and the delegates the agent
    launched (with their own continuations). The root and its continuation
    chain are the agent: their messages, in ``messages.id`` order, give the
    tool calls and final text. A delegate's calls go to ``nested_tool_calls``.
    Tokens and cost are summed over every session, since Hermes keeps a
    delegate's spend out of its parent's row. More than one root, or a parent
    cycle, abstains. A db without ``parent_session_id`` has no lineage, so only
    its latest-started session is read.

    The ``messages.tool_calls`` column holds the tool-call list verbatim —
    current hermes writes the flat ``{"name", "arguments"}`` shape; the
    extractors also accept the older OpenAI-nested ``{"function": {...}}``
    shape. A row whose ``tool_calls`` won't parse as JSON, in any session,
    abstains rather than being read as "agent invoked no tools" — that would
    score a DB-format regression as a behavioral failure.

    Columns are discovered up front. A missing required column abstains; each
    optional group (model, lineage, delegate marker, continuation, cost,
    compaction) degrades on its own when one of its columns is missing.
    """
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return _abstain(db_path, duration_seconds, f"could not open session DB at {db_path}: {exc}")
    try:
        conn.row_factory = sqlite3.Row
        session_cols = _columns(conn, "sessions")
        message_cols = _columns(conn, "messages")
        for table, required, present in (
            ("sessions", _SESSION_REQUIRED, session_cols),
            ("messages", _MESSAGE_REQUIRED, message_cols),
        ):
            for col in required:
                if col not in present:
                    return _abstain(
                        db_path, duration_seconds,
                        f"could not read session DB: hermes state.db lacks required column {table}.{col}",
                    )
        if "parent_session_id" in session_cols:
            sessions = _select(conn, "sessions", _SESSION_COLUMNS, session_cols,
                               "ORDER BY started_at, id")
        else:
            sessions = _select(conn, "sessions", _SESSION_COLUMNS, session_cols,
                               "ORDER BY started_at DESC LIMIT 1")
        if not sessions:
            return _abstain(db_path, duration_seconds, f"session DB at {db_path} has no sessions")
        lineage = _lineage(sessions)
        if isinstance(lineage, str):
            return _abstain(db_path, duration_seconds, lineage)
        top_level, nested = lineage
        ids = [*top_level, *nested]
        rows = _select(
            conn, "messages", _MESSAGE_COLUMNS, message_cols,
            f"WHERE session_id IN ({', '.join('?' * len(ids))}) ORDER BY id", ids,
        )
    except sqlite3.Error as exc:
        return _abstain(db_path, duration_seconds, f"could not read session DB at {db_path}: {exc}")
    finally:
        conn.close()

    if session_cols.issuperset(_COST_COLUMNS):
        agent_cost_usd, agent_cost_source, partial, agent_tokens = _sum_cost(sessions)
    else:
        agent_cost_usd, agent_cost_source, partial, agent_tokens = None, "uncaptured", False, {}

    top_ids = set(top_level)
    chain_rank = {sid: n for n, sid in enumerate(top_level)}
    seen_archived: set[str] = set()
    earlier_sessions: list[tuple[int, list[str]]] = []
    messages: list[dict] = []
    nested_tool_calls: list[dict] = []
    for row in rows:
        raw_calls = row["tool_calls"]
        parsed_calls: Any = None
        if raw_calls:
            try:
                parsed_calls = json.loads(raw_calls)
            except (json.JSONDecodeError, TypeError) as exc:
                logger.warning(
                    "malformed tool_calls JSON in session %s at %s (%s); "
                    "abstaining rather than scoring the task as a no-op",
                    row["session_id"], db_path, exc,
                )
                return _abstain(
                    db_path, duration_seconds,
                    f"malformed tool_calls JSON in session DB at {db_path}: {exc}",
                )
        message = {
            "role": row["role"],
            "content": hermes_content_text(row["content"])[0] or "",
            "tool_calls": parsed_calls,
        }
        if row["session_id"] in top_ids:
            rank = chain_rank[row["session_id"]]
            for earlier_rank, earlier_ids in earlier_sessions:
                if earlier_rank < rank:
                    seen_archived.update(earlier_ids)
            if isinstance(parsed_calls, list):
                row_ids = [
                    c["id"] for c in parsed_calls
                    if isinstance(c, dict) and isinstance(c.get("id"), str) and c["id"]
                ]
                message["tool_calls"] = [
                    c for c in parsed_calls
                    if not (isinstance(c, dict) and isinstance(c.get("id"), str)
                            and c["id"] in seen_archived)
                ]
                if row["compacted"] == 1:
                    seen_archived.update(row_ids)
                else:
                    earlier_sessions.append((rank, row_ids))
            messages.append(message)
        else:
            nested_tool_calls.extend(
                {**call, "parent": row["session_id"]}
                for call in _extract_tool_calls_with_args([message])
            )
    root = sessions[[s["id"] for s in sessions].index(top_level[0])]
    observed_models = tuple(sorted({
        s["model"] for s in sessions if isinstance(s["model"], str) and s["model"]
    }))
    return _result_from_messages(
        messages,
        duration_seconds=duration_seconds,
        model_name=root["model"],
        session_path=db_path,
        agent_cost_usd=agent_cost_usd,
        agent_cost_source=agent_cost_source,
        agent_cost_partial=partial,
        agent_tokens=agent_tokens,
        nested_tool_calls=nested_tool_calls,
        observed_models=observed_models,
    )


def _result_from_messages(
    messages: list[dict],
    *,
    duration_seconds: float,
    model_name: Optional[str],
    session_path: Optional[Path],
    agent_cost_usd: Optional[float] = None,
    agent_cost_source: AgentCostSource = "uncaptured",
    agent_cost_partial: bool = False,
    agent_tokens: Optional[dict] = None,
    nested_tool_calls: Optional[list[dict]] = None,
    observed_models: tuple[str, ...] = (),
) -> AgentRunResult:
    """Build an ``AgentRunResult`` from a normalized message list."""
    return AgentRunResult(
        tool_calls_seq=_extract_tool_call_names(messages),
        final_text_tail=_extract_final_text_tail(messages),
        duration_seconds=duration_seconds,
        model_name=model_name,
        session_path=session_path,
        tool_calls_with_args=_extract_tool_calls_with_args(messages),
        agent_cost_usd=agent_cost_usd,
        agent_cost_source=agent_cost_source,
        agent_cost_partial=agent_cost_partial,
        agent_tokens=agent_tokens if agent_tokens is not None else {},
        nested_tool_calls=nested_tool_calls if nested_tool_calls is not None else [],
        observed_models=observed_models,
    )


def _extract_tool_call_names(messages: list[dict]) -> list[str]:
    """Pull tool names from every assistant turn's tool_calls.

    Hermes session JSON has been observed to carry tool_calls in two
    shapes depending on the model:
      - OpenAI-style nested:   {"function": {"name": "X", "arguments": ...}}
      - Flat:                  {"name": "X", "arguments": ...}
    Handle both. Multi-tool-call assistant turns contribute each call
    in order.
    """
    out: list[str] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls") or []
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            name = _call_name(call)
            if name:
                out.append(name)
    return out


def _call_name(call: dict) -> Optional[str]:
    fn = call.get("function")
    if isinstance(fn, dict):
        nested = fn.get("name")
        if nested:
            return str(nested)
    flat = call.get("name")
    return str(flat) if flat else None


def _extract_tool_calls_with_args(messages: list[dict]) -> list[dict]:
    """Return ``[{name, arguments}, ...]`` for each assistant tool call.

    Arguments are parsed from the LLM-emitted JSON string. Malformed or
    non-object arguments fall back to ``{}`` rather than dropping the
    call — the Layer 2 judge can still treat "memory was invoked with
    empty args" as a behavior signal. Handles both OpenAI-nested and flat
    tool_call shapes, mirroring ``_extract_tool_call_names``.
    """
    out: list[dict] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            name = _call_name(call)
            if not name:
                continue
            args_raw = _call_arguments_raw(call)
            try:
                args = json.loads(args_raw) if args_raw else {}
            except (json.JSONDecodeError, TypeError):
                logger.warning(
                    "malformed arguments for tool call %r (%r); using {} — a "
                    "content judge will see an empty-args call",
                    name, args_raw[:120],
                )
                args = {}
            if not isinstance(args, dict):
                args = {}
            out.append({"name": name, "arguments": args})
    return out


def _call_arguments_raw(call: dict) -> str:
    fn = call.get("function")
    if isinstance(fn, dict):
        nested = fn.get("arguments")
        if isinstance(nested, str):
            return nested
        if isinstance(nested, dict):
            return json.dumps(nested)
    flat = call.get("arguments")
    if isinstance(flat, str):
        return flat
    if isinstance(flat, dict):
        return json.dumps(flat)
    return ""


def _extract_final_text_tail(messages: list[dict]) -> str:
    """Last 4096 chars of the last assistant message with text content."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content[-_FINAL_TEXT_TAIL_BYTES:]
    return ""
