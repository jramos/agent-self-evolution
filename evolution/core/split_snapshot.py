"""The record of a mined dataset's split, kept across rebuilds.

Each mined build writes ``mined_split.json`` beside its split files: one
digest per prompt and the side it landed on. The record accumulates over the
mined builds in that directory, and starts afresh from a build that found no
record, a split that is not mined, or an incompatible or unreadable record. A
later mined build that would move a recorded prompt across the holdout
boundary, or whose record cannot be checked, stops before writing anything
unless the caller accepts the drift. A build holds an exclusive lock on the
directory from reading the record to writing the new one, so concurrent builds
into one directory take turns. The record holds digests only, never prompt
text. POSIX-only (``fcntl``).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from evolution.core.dataset_builder import EvalDataset, prompt_dedup_key

SNAPSHOT_NAME = "mined_split.json"
SNAPSHOT_VERSION = 1
SPLIT_ASSIGNMENT = "group-hash-v1"

RecordState = Literal["none", "not_mined", "incompatible", "unreadable", "snapshot", "bootstrap"]

_SPLITS = ("train", "val", "holdout")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_COMPARED: tuple[RecordState, ...] = ("snapshot", "bootstrap")
_UNVERIFIABLE: tuple[RecordState, ...] = ("unreadable", "incompatible")
_BLOCKING: tuple[RecordState, ...] = ("bootstrap", *_UNVERIFIABLE)
_RESTARTS = "accepting starts a new record (prior recorded assignments are discarded)."


def prompt_digest(task_input: str) -> str:
    """The digest a prompt is recorded under: two prompts with one
    ``prompt_dedup_key`` are the same recorded prompt."""
    return hashlib.sha256(prompt_dedup_key(task_input).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RecordedSplit:
    """What an output directory says about its earlier mined splits.

    ``prompts`` maps digests to sides and is only filled for ``snapshot`` and
    ``bootstrap``; ``seed``, ``ratios`` and ``assignment`` only for
    ``snapshot``. ``reason`` says why an ``unreadable`` or ``incompatible``
    record could not be compared: the file, and the exception or the field at
    fault. It never quotes a row.
    """
    previous: RecordState
    prompts: dict[str, str] = field(default_factory=dict)
    seed: Optional[int] = None
    ratios: Optional[tuple[float, float, float]] = None
    assignment: Optional[str] = None
    reason: Optional[str] = None


class SplitDriftError(Exception):
    """A mined rebuild would move recorded prompts across the holdout boundary,
    or the record could not be checked; nothing was saved."""

    def __init__(self, drift: dict[str, Any]):
        super().__init__(split_drift_message(drift))
        self.drift = drift


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _snapshot_problem(snap: dict[str, Any]) -> Optional[str]:
    """What is malformed in a version-1 snapshot, or ``None``. Names the field
    only: a malformed key or value could be prompt text."""
    prompts = snap.get("prompts")
    if not isinstance(prompts, dict):
        return "prompts is not an object"
    if not all(isinstance(k, str) and _DIGEST.fullmatch(k) for k in prompts):
        return "a prompts key is not a lowercase SHA-256 hex digest"
    if not all(v in _SPLITS for v in prompts.values()):
        return "a prompts value is not train, val or holdout"
    if not _is_int(snap.get("seed")):
        return f"seed is {type(snap.get('seed')).__name__}, expected an integer"
    ratios = snap.get("ratios")
    if not (isinstance(ratios, list) and len(ratios) == 3 and all(map(_is_finite_number, ratios))):
        return "ratios is not a list of three finite numbers"
    if not isinstance(snap.get("assignment"), str):
        return f"assignment is {type(snap.get('assignment')).__name__}, expected a string"
    return None


def _assignments(rows_by_split: dict[str, list[str]]) -> dict[str, str]:
    """Digest → side. A prompt present on several sides is recorded as holdout
    if it is there, so a later train copy still counts as a crossing."""
    prompts: dict[str, str] = {}
    for split in _SPLITS:
        for text in rows_by_split[split]:
            prompts[prompt_digest(text)] = split
    return prompts


def read_recorded_split(path: Path, *, miner: str) -> RecordedSplit:
    """Read ``path``'s split record: ``mined_split.json`` if present, else the
    saved split files."""
    snapshot = path / SNAPSHOT_NAME
    if not snapshot.exists():
        return _read_saved_mined_split(path)
    try:
        snap = json.loads(snapshot.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        return RecordedSplit("unreadable", reason=f"{SNAPSHOT_NAME}: {type(exc).__name__}: {exc}")
    if not isinstance(snap, dict):
        return RecordedSplit("unreadable", reason=f"{SNAPSHOT_NAME}: not a JSON object")
    version = snap.get("version")
    if not _is_int(version):
        return RecordedSplit(
            "unreadable",
            reason=f"{SNAPSHOT_NAME}: version is {type(version).__name__}, expected an integer",
        )
    if version != SNAPSHOT_VERSION:
        return RecordedSplit(
            "incompatible",
            reason=f"{SNAPSHOT_NAME}: version is {version}, expected {SNAPSHOT_VERSION}",
        )
    problem = _snapshot_problem(snap)
    if problem is not None:
        return RecordedSplit("unreadable", reason=f"{SNAPSHOT_NAME}: {problem}")
    for name, expected in (("kind", "mined"), ("miner", miner), ("assignment", SPLIT_ASSIGNMENT)):
        if snap.get(name) != expected:
            return RecordedSplit(
                "incompatible",
                reason=f"{SNAPSHOT_NAME}: {name} is {snap.get(name)!r}, expected {expected!r}",
            )
    return RecordedSplit(
        "snapshot",
        prompts=dict(snap["prompts"]),
        seed=snap["seed"],
        ratios=tuple(float(r) for r in snap["ratios"]),
        assignment=snap["assignment"],
    )


def _read_saved_mined_split(path: Path) -> RecordedSplit:
    """Bootstrap a record from split files saved before ``mined_split.json``
    existed. Rows without ``split_group`` were never a mined split."""
    files = {split: path / f"{split}.jsonl" for split in _SPLITS}
    missing = [f.name for f in files.values() if not f.exists()]
    if len(missing) == len(files):
        return RecordedSplit("none")
    if missing:
        return RecordedSplit(
            "unreadable",
            reason=f"{', '.join(missing)} missing while other split files are present",
        )

    rows_by_split: dict[str, list[str]] = {}
    ungrouped = False
    for split, file in files.items():
        try:
            lines = file.read_text(encoding="utf-8").splitlines()
        except (OSError, ValueError) as exc:
            return RecordedSplit("unreadable", reason=f"{file.name}: {type(exc).__name__}: {exc}")
        texts = []
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            where = f"{file.name} line {number}"
            try:
                row = json.loads(line)
            except (ValueError, RecursionError) as exc:
                return RecordedSplit("unreadable", reason=f"{where}: {type(exc).__name__}: {exc}")
            if not isinstance(row, dict):
                return RecordedSplit("unreadable", reason=f"{where}: not a JSON object")
            task_input = row.get("task_input")
            if not isinstance(task_input, str):
                return RecordedSplit("unreadable", reason=f"{where}: task_input is not a string")
            try:
                task_input.encode("utf-8")
            except UnicodeEncodeError:
                return RecordedSplit("unreadable", reason=f"{where}: task_input is not valid Unicode")
            group = row.get("split_group")
            if group is None:
                ungrouped = True
            elif not isinstance(group, str):
                return RecordedSplit("unreadable", reason=f"{where}: split_group is not a string")
            texts.append(task_input)
        rows_by_split[split] = texts

    if ungrouped:
        return RecordedSplit("not_mined")
    if not any(rows_by_split.values()):
        return RecordedSplit("none")
    return RecordedSplit("bootstrap", prompts=_assignments(rows_by_split))


def split_drift(
    recorded: RecordedSplit,
    current: EvalDataset,
    *,
    seed: int,
    ratios: tuple[float, float, float],
) -> dict[str, Any]:
    """How ``current`` moves the prompts ``recorded`` holds, counted over
    distinct digests. ``seed_changed`` and ``ratios_changed`` are ``None``
    unless the record is a snapshot, which alone records them."""
    current_ratios = tuple(float(r) for r in ratios)
    sides: dict[str, set[str]] = {}
    for split in _SPLITS:
        for ex in getattr(current, split):
            sides.setdefault(prompt_digest(ex.task_input), set()).add(split)

    prompts = recorded.prompts if recorded.previous in _COMPARED else {}
    held = [d for d, side in prompts.items() if side == "holdout"]
    trained = [d for d, side in prompts.items() if side != "holdout"]
    snapshot = recorded.previous == "snapshot"
    return {
        "previous": recorded.previous,
        "reason": recorded.reason,
        "accepted": False,
        "recorded_prompts": len(prompts),
        "recorded_holdout": len(held),
        "holdout_kept": sum("holdout" in sides.get(d, ()) for d in held),
        "holdout_to_train": sum("train" in sides.get(d, ()) for d in held),
        "holdout_to_val": sum("val" in sides.get(d, ()) for d in held),
        "train_val_to_holdout": sum("holdout" in sides.get(d, ()) for d in trained),
        "seed_changed": recorded.seed != seed if snapshot else None,
        "ratios_changed": recorded.ratios != current_ratios if snapshot else None,
        "recorded_seed": recorded.seed,
        "seed": seed,
        "recorded_ratios": list(recorded.ratios) if recorded.ratios is not None else None,
        "ratios": list(current_ratios),
    }


def blocks(drift: dict[str, Any]) -> bool:
    """Whether ``drift`` stops the save unless accepted."""
    return drift["previous"] in _BLOCKING or (
        drift["holdout_to_train"] + drift["holdout_to_val"] + drift["train_val_to_holdout"] > 0
    )


def _cause(drift: dict[str, Any]) -> str:
    previous = drift["previous"]
    if previous == "bootstrap":
        return (
            "This is the first mined build since split assignment became stable; "
            "accepting migrates this dataset once."
        )
    if previous == "unreadable":
        return (
            f"The recorded split could not be read ({drift['reason']}), so drift cannot be "
            f"ruled out; {_RESTARTS}"
        )
    if previous == "incompatible":
        return (
            f"mined_split.json was written for a different version, dataset kind, miner or "
            f"split assignment ({drift['reason']}), so drift cannot be ruled out; {_RESTARTS}"
        )
    if drift["seed_changed"] is True:
        return f"The seed changed from {drift['recorded_seed']} to {drift['seed']}."
    if drift["ratios_changed"] is True:
        return (
            f"The split ratios changed from {tuple(drift['recorded_ratios'])} "
            f"to {tuple(drift['ratios'])}."
        )
    return "Likely causes: a re-rooted Hermes lineage or a vanished copy of a quarantined prompt."


def split_drift_message(drift: dict[str, Any]) -> str:
    """The stop message. An unverifiable record was never compared, so its
    message carries no crossing counts."""
    a = drift["holdout_to_train"]
    b = drift["holdout_to_val"]
    c = drift["train_val_to_holdout"]
    counts = "" if drift["previous"] in _UNVERIFIABLE else (
        f" {a + b + c} recorded prompt(s) would cross the holdout boundary "
        f"(holdout→train {a}, holdout→val {b}, train/val→holdout {c})."
    )
    return (
        f"Mined split drift:{counts} {_cause(drift)} "
        f"Nothing was saved. Re-run with --accept-split-drift to accept the new assignment."
    )


def accepted_drift_notice(drift: dict[str, Any]) -> str:
    a = drift["holdout_to_train"]
    b = drift["holdout_to_val"]
    c = drift["train_val_to_holdout"]
    return (
        f"⚠ Accepted split drift: {a + b + c} recorded prompt(s) crossed the holdout "
        f"boundary (holdout→train {a}, holdout→val {b}, train/val→holdout {c}); "
        f"the new assignment is recorded."
    )


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write the snapshot so a crash leaves the previous one whole: a torn
    file would read as unreadable and stop every later run."""
    fh = tempfile.NamedTemporaryFile(
        "w", dir=path, suffix=".tmp", delete=False, encoding="utf-8",
    )
    try:
        with fh:
            json.dump(payload, fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        # The temp file is created 0600; give the record the split files' mode.
        os.chmod(fh.name, stat.S_IMODE(os.stat(path / "train.jsonl").st_mode))
        os.replace(fh.name, path / SNAPSHOT_NAME)
    except BaseException:
        Path(fh.name).unlink(missing_ok=True)
        raise


@contextmanager
def _directory_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive ``flock`` on the directory itself, so no lock file
    is added and a blocked build leaves the directory as it found it."""
    path.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def save_mined_split(
    dataset: EvalDataset,
    path: Path,
    *,
    miner: str,
    sources: list[str],
    seed: int,
    ratios: tuple[float, float, float],
    accept_split_drift: bool,
) -> None:
    """Save a mined ``dataset`` to ``path`` and record its assignment.

    Raises ``SplitDriftError`` before writing anything when the rebuild
    blocks and ``accept_split_drift`` is false. Sets ``dataset.rebuild_drift``.
    The directory lock is held from reading the record to writing the new one,
    so a concurrent build cannot check against a record this one replaces.
    """
    with _directory_lock(path):
        recorded = read_recorded_split(path, miner=miner)
        drift = split_drift(recorded, dataset, seed=seed, ratios=ratios)
        blocking = blocks(drift)
        if blocking and not accept_split_drift:
            raise SplitDriftError(drift)
        drift["accepted"] = blocking

        dataset.save(path)
        prompts = dict(recorded.prompts) if recorded.previous in _COMPARED else {}
        prompts.update(_assignments({
            split: [ex.task_input for ex in getattr(dataset, split)] for split in _SPLITS
        }))
        _write_atomic(path, {
            "version": SNAPSHOT_VERSION,
            "kind": "mined",
            "miner": miner,
            "sources": list(sources),
            "assignment": SPLIT_ASSIGNMENT,
            "seed": seed,
            "ratios": [float(r) for r in ratios],
            "prompts": prompts,
        })
    dataset.rebuild_drift = drift
