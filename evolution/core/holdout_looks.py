"""Holdout digests and an append-only ledger of verdicts per holdout.

A rerun scores a new candidate on the same holdout, so a deploy verdict is only
as independent as the holdout is fresh. ``holdout_digest`` fingerprints the
scored content of a holdout; ``record_holdout_looks`` appends one ledger row per
surface and reports how many earlier verdicts the same digest already has.

The counter covers this machine's ``output/`` tree only. It is POSIX-only
because it serialises count-and-append with ``fcntl.flock``, like the rest of
the closed-loop stack. Ledger rows hold digests, counts and ids, never task text.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from evolution.core.search_telemetry import resolve_ledger_root

logger = logging.getLogger(__name__)

LEDGER_NAME = "holdout_looks.jsonl"

SCORED_TASK_FIELDS: tuple[str, ...] = (
    "task_id", "user_message", "expected_tools", "forbidden_tools",
    "fixture_setup", "test_command", "expected_save_content", "expected_action",
    "target_skill", "stale_token", "required_cmd_substr", "forbidden_cmd_substr",
    "command_tool", "acceptable_skills", "ignored_skills",
)
# Task fields deliberately left out of the digest: neither changes what is
# scored. The field-coverage test locks SCORED + EXCLUDED to every Task field.
EXCLUDED_TASK_FIELDS: tuple[str, ...] = ("skills_src", "split")


def holdout_digest(rows: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 over the sorted canonical rows: order-insensitive, duplicates count."""
    canon = sorted(
        json.dumps(dict(r), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        for r in rows
    )
    if not canon:
        raise ValueError("holdout_digest needs at least one row")
    payload = json.dumps(canon, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def synthetic_holdout_rows(examples: Iterable[Any]) -> list[dict[str, Any]]:
    return [
        {"task_input": ex.task_input, "expected_behavior": ex.expected_behavior}
        for ex in examples
    ]


def _jsonable(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def task_holdout_rows(tasks: Iterable[Any]) -> list[dict[str, Any]]:
    return [
        {f: _jsonable(getattr(t, f, None)) for f in SCORED_TASK_FIELDS} for t in tasks
    ]


def _count_prior(text: str, surface: str, digest: str) -> int:
    count = skipped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(row, dict) and row.get("surface") == surface and row.get("sha256") == digest:
            count += 1
    if skipped:
        logger.warning("holdout look ledger: skipped %d malformed line(s)", skipped)
    return count


def record_and_count_look(
    ledger_root: Path,
    *,
    surface: str,
    digest: str,
    n: int,
    artifact: str,
    artifact_type: str,
    run_id: str,
    decision: str,
) -> int:
    """Append this verdict and return how many earlier ones share (surface, digest).

    Counting and appending happen under one exclusive lock, so concurrent runs
    on the same holdout never both see zero. ``OSError`` propagates.
    """
    path = Path(ledger_root) / LEDGER_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "surface": surface, "sha256": digest, "n": n, "artifact": artifact,
        "artifact_type": artifact_type, "run_id": run_id, "decision": decision,
    }
    with path.open("a+", encoding="utf-8", errors="replace") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            text = fh.read()
            prior = _count_prior(text, surface, digest)
            fh.seek(0, os.SEEK_END)
            if text and not text.endswith("\n"):
                fh.write("\n")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return prior


def record_holdout_looks(
    output_dir: Path,
    *,
    surfaces: Mapping[str, tuple[str, int]],
    artifact: str,
    artifact_type: str,
    decision: str,
) -> dict[str, Any]:
    """Record one look per surface and return the ``gate_decision.json`` block.

    A run directory outside any ``output/`` tree, or one that is itself named
    ``output``, cannot see other runs, so its counts are unknown (``None``) and
    nothing is appended. A ledger I/O failure also yields unknown counts, for the
    failing surface and every later one, rather than failing the run. Undecodable
    bytes are not a failure: they are skipped like any other malformed line.
    """
    output_dir = Path(output_dir)
    root = resolve_ledger_root(output_dir)
    run_local = root == output_dir.resolve()
    block: dict[str, Any] = {
        "ledger_scope": "run_local" if run_local else "shared",
        "counter": "local_ledger",
        "surfaces": {},
    }
    ledger_failed = False
    for name, (digest, n) in surfaces.items():
        prior: int | None = None
        if not run_local and not ledger_failed:
            try:
                prior = record_and_count_look(
                    root, surface=name, digest=digest, n=n, artifact=artifact,
                    artifact_type=artifact_type, run_id=output_dir.name, decision=decision,
                )
            except OSError as exc:
                ledger_failed = True
                block["ledger_error"] = type(exc).__name__
                logger.warning("holdout look ledger unavailable: %s", exc)
        block["surfaces"][name] = {"sha256": digest, "n": n, "prior_looks": prior}
    return block


def prior_looks_warnings(block: Mapping[str, Any]) -> list[str]:
    out = []
    for surface, info in block.get("surfaces", {}).items():
        k = info.get("prior_looks")
        if k is not None and k >= 1:
            out.append(
                f"Holdout reused: {surface} holdout {info['sha256'][:12]} has {k} "
                "earlier verdict(s) on this machine's output/ ledger"
            )
    return out
