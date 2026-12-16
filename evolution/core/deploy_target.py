"""Drift detection for deploy targets.

A run scores a candidate against the target text it read at the start; hours
later ``--apply`` or ``--create-pr`` writes it. This module snapshots that
read as a sha256 and refuses the write when the target no longer matches.

The check is best-effort: it closes the hours-long window between the run's
read and the deploy, but a millisecond window between the final check and the
replace remains. Only the standard library is imported here so every tier can
use it.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Callable, Literal

EXIT_DEPLOY_TARGET_CHANGED = 4

Writer = Literal["apply", "create_pr"]


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decode_checkout_text(data: bytes) -> str:
    # decodes exactly as Path.read_text(), which is how every baseline was read
    return io.TextIOWrapper(io.BytesIO(data), newline=None).read()


def _short(sha: str | None) -> str:
    return sha[:12] if sha else "absent"


class DeployRefused(RuntimeError):
    """A requested deploy write was refused; nothing was written."""

    def __init__(
        self,
        message: str,
        *,
        writer: Writer,
        target: str,
        unit: str,
        reason: str,
        found_sha256: str | None,
    ) -> None:
        super().__init__(message)
        self.writer = writer
        self.target = target
        self.unit = unit
        self.reason = reason
        self.found_sha256 = found_sha256
        self.run_dir: Path | None = None


class DeployTargetChanged(DeployRefused):
    def __init__(
        self,
        *,
        writer: Writer,
        target: str,
        unit: str,
        expected_sha256: str | None,
        found_sha256: str | None,
    ) -> None:
        super().__init__(
            f"{target} changed after this run read it "
            f"(scored {_short(expected_sha256)}…, now {_short(found_sha256)}…)",
            writer=writer,
            target=target,
            unit=unit,
            reason="target_changed",
            found_sha256=found_sha256,
        )
        self.expected_sha256 = expected_sha256


class DeployTargetLocked(DeployRefused):
    def __init__(self, *, writer: Writer, target: str, unit: str, detail: str) -> None:
        super().__init__(
            f"{target} is locked: {detail}",
            writer=writer,
            target=target,
            unit=unit,
            reason="target_locked",
            found_sha256=None,
        )
        self.detail = detail


def require_unchanged(
    *,
    writer: Writer,
    target: str,
    unit: str,
    expected_sha256: str | None,
    found_text: str | None,
) -> None:
    found = text_sha256(found_text) if found_text is not None else None
    if found != expected_sha256:
        raise DeployTargetChanged(
            writer=writer,
            target=target,
            unit=unit,
            expected_sha256=expected_sha256,
            found_sha256=found,
        )


def require_path_unchanged(
    *,
    writer: Writer,
    target: str,
    unit: str,
    expected_sha256: str | None,
    path: Path,
) -> str | None:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        require_unchanged(
            writer=writer,
            target=target,
            unit=unit,
            expected_sha256=expected_sha256,
            found_text=None,
        )
        return None
    try:
        text = decode_checkout_text(data)
    except UnicodeDecodeError:
        raise DeployTargetChanged(
            writer=writer,
            target=target,
            unit=unit,
            expected_sha256=expected_sha256,
            found_sha256=hashlib.sha256(data).hexdigest(),
        ) from None
    require_unchanged(
        writer=writer,
        target=target,
        unit=unit,
        expected_sha256=expected_sha256,
        found_text=text,
    )
    return text


def whole_file_renderer(
    *, expected_sha256: str, new_text: str, target: str, unit: str = "file"
) -> Callable[[bytes | None], bytes]:
    def render(base: bytes | None) -> bytes:
        try:
            found_text = None if base is None else decode_checkout_text(base)
        except UnicodeDecodeError:
            raise DeployTargetChanged(
                writer="create_pr",
                target=target,
                unit=unit,
                expected_sha256=expected_sha256,
                found_sha256=hashlib.sha256(base).hexdigest(),
            ) from None
        require_unchanged(
            writer="create_pr",
            target=target,
            unit=unit,
            expected_sha256=expected_sha256,
            found_text=found_text,
        )
        return new_text.encode("utf-8")

    return render


def deploy_target_block(*, unit: str, path: str, read_sha256: str | None) -> dict:
    return {
        "unit": unit,
        "path": path,
        "read_sha256": read_sha256,
        "checks": [],
        "refused": False,
    }


def record_check(
    block: dict,
    *,
    writer: Writer,
    against: str,
    found_sha256: str | None,
    result: Literal["matched", "refused", "skipped", "error"],
    reason: str | None = None,
) -> None:
    block["checks"].append(
        {
            "writer": writer,
            "against": against,
            "found_sha256": found_sha256,
            "result": result,
            "reason": reason,
        }
    )
    block["refused"] = block["refused"] or result == "refused"


def record_pr_check(
    block: dict,
    pr_result: object,
    *,
    against: str,
    read_sha256: str | None,
) -> BaseException | None:
    """Record ``create_pr``'s base check from its result; return the refusal.

    A failed PR records one ``error`` check, carrying the base hash only when
    the renderer had read and accepted ``origin/<base>``. Otherwise a result
    with neither a refusal nor a base hash (and not created) stopped before
    the check and records nothing.
    """
    refusal = getattr(pr_result, "refusal", None)
    if refusal is not None:
        record_check(
            block,
            writer="create_pr",
            against=against,
            found_sha256=refusal.found_sha256,
            result="refused",
            reason="target_changed",
        )
        return refusal
    if getattr(pr_result, "status", None) == "failed":
        record_check(
            block,
            writer="create_pr",
            against=against,
            found_sha256=(
                read_sha256 if getattr(pr_result, "base_sha256", None) is not None else None
            ),
            result="error",
            reason=getattr(pr_result, "reason", None) or None,
        )
        return None
    if (
        getattr(pr_result, "status", None) == "created"
        or getattr(pr_result, "base_sha256", None) is not None
    ):
        record_check(
            block,
            writer="create_pr",
            against=against,
            found_sha256=read_sha256,
            result="matched",
        )
    return None


def attempt_deploy_write(
    block: dict,
    *,
    writer: Writer,
    against: str,
    write: Callable[[], str],
) -> BaseException | None:
    """Run ``write`` and record its outcome without raising.

    The caller decides what to do with the returned exception, so a refused or
    failed write never skips the gate record.
    """
    try:
        status = write()
    except DeployRefused as exc:
        record_check(
            block,
            writer=writer,
            against=against,
            found_sha256=getattr(exc, "found_sha256", None),
            result="refused",
            reason=exc.reason,
        )
        return exc
    except Exception as exc:
        record_check(
            block,
            writer=writer,
            against=against,
            found_sha256=None,
            result="error",
            reason=f"{type(exc).__name__}: {exc}",
        )
        return exc
    if status == "applied":
        record_check(
            block,
            writer=writer,
            against=against,
            found_sha256=block["read_sha256"],
            result="matched",
        )
        return None
    if status == "skipped_plugin_cache":
        record_check(
            block,
            writer=writer,
            against=against,
            found_sha256=None,
            result="skipped",
            reason="plugin_cache",
        )
        return None
    err = ValueError(f"unknown write status {status!r}")
    record_check(
        block,
        writer=writer,
        against=against,
        found_sha256=None,
        result="error",
        reason=f"ValueError: {err}",
    )
    return err


def render_refusal(
    exc: DeployRefused, *, run_dir: Path | None, kept: list[Path]
) -> str:
    flag = "--create-pr" if exc.writer == "create_pr" else "--apply"
    if isinstance(exc, DeployTargetLocked):
        first = (
            f"✗ {flag} refused: {exc.target}: another harness run holds the "
            f"target's lock; nothing was written ({exc.detail})."
        )
    else:
        scored = _short(getattr(exc, "expected_sha256", None))
        now = _short(exc.found_sha256)
        what = (
            "differs from the scored baseline (upstream edits, or local "
            "changes not pushed)"
            if exc.writer == "create_pr"
            else "changed after this run read it"
        )
        first = (
            f"✗ {flag} refused: {exc.target} {what} "
            f"(scored {scored}…, now {now}…)."
        )
    paths = [run_dir / p if run_dir is not None else p for p in kept]
    if run_dir is not None:
        paths = [p for p in paths if p.exists()]
    return "\n".join(
        [
            first,
            "  The gate's verdict covers the baseline it scored, not the "
            "current target. Nothing was written.",
            "  Kept: " + (", ".join(str(p) for p in paths) or "none"),
            "  Rerun against the current target, or diff the kept baseline "
            "against it and merge by hand.",
        ]
    )
