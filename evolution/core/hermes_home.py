"""Resolve the Hermes home the way a separate ``hermes`` CLI process does.

A behavioural port of ``hermes_cli/main.py`` ``_apply_profile_override`` and
``hermes_constants.get_hermes_home``: ``HERMES_HOME`` is stripped of
surrounding whitespace and otherwise taken literally (no ``~`` expansion).
When it names a profile directory it is the home; otherwise the root's sticky
``active_profile`` selects a profile; otherwise ``HERMES_HOME`` or the platform
default is the home. The root is the platform default when ``HERMES_HOME`` is
unset or resolves inside it (so a ``HERMES_HOME`` nested under the default
still follows the default root's profile), else ``HERMES_HOME`` itself. Where
Hermes refuses to start, so does :func:`get_hermes_home`, by raising
:class:`HermesHomeError`.

Hermes's in-process context override applies only inside Hermes and is not
consulted.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_RESERVED_PROFILE_NAMES = frozenset({"hermes", "default", "test", "tmp", "root", "sudo"})

_resolution_logged: bool = False
_last_resolution: tuple[Path, str] | None = None
_blank_env_warned: bool = False
_unreadable_warned: bool = False


class HermesHomeError(RuntimeError):
    """The active profile names a profile Hermes would refuse."""


def display_path(path: Path) -> str:
    """Render ``path`` as ``~/...`` when it lies under the home directory."""
    try:
        return str(Path("~") / path.relative_to(Path.home()))
    except ValueError:
        return str(path)


def _platform_default_home() -> Path:
    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_appdata) if local_appdata else Path.home() / "AppData" / "Local"
        return base / "hermes"
    return Path.home() / ".hermes"


def _profile_root(env_raw: str, native: Path) -> Path:
    if not env_raw:
        return native
    env_path = Path(env_raw)
    try:
        # Mirrors Hermes: a HERMES_HOME inside the platform default still follows
        # the default root's active_profile.
        env_path.resolve().relative_to(native.resolve())
        return native
    except ValueError:
        pass
    if env_path.parent.name == "profiles":
        return env_path.parent.parent
    return env_path


def _read_active_profile(root: Path) -> str:
    path = root / "active_profile"
    return path.read_text().strip() if path.exists() else ""


def _warn_unreadable(path: Path, exc: BaseException) -> None:
    global _unreadable_warned
    if _unreadable_warned:
        return
    _unreadable_warned = True
    # An OSError's str() embeds the absolute path; the message names it with ``~``.
    detail = exc.strerror if isinstance(exc, OSError) else str(exc)
    cause = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    logger.warning(
        "Could not read %s (%s), so its active profile is ignored. "
        "Hermes ignores it too; fix it with: hermes profile use <name>",
        display_path(path),
        cause,
    )


def _resolved(home: Path, why: str) -> Path:
    global _resolution_logged, _last_resolution
    if not _resolution_logged:
        _resolution_logged = True
        logger.info("Hermes home: %s (%s)", display_path(home), why)
    elif _last_resolution is not None and (home, why) != _last_resolution:
        logger.warning(
            "Hermes home changed during this run: %s → %s (%s)",
            display_path(_last_resolution[0]),
            display_path(home),
            why,
        )
    _last_resolution = (home, why)
    return home


def _warn_blank_env(native: Path) -> None:
    global _blank_env_warned
    if _blank_env_warned:
        return
    try:
        ignored = _read_active_profile(native)
    except (UnicodeDecodeError, OSError):
        return
    if ignored and ignored != "default":
        _blank_env_warned = True
        logger.warning(
            "HERMES_HOME is set but blank, so Hermes ignores the active profile %r "
            "named in %s and uses %s; unset HERMES_HOME to follow the profile",
            ignored,
            display_path(native / "active_profile"),
            display_path(native),
        )


def get_hermes_home() -> Path:
    """Return the Hermes home a ``hermes`` CLI process would use right now.

    Re-resolved on every call. The INFO line naming the source is emitted
    once per process; a later call that resolves a different home or source
    logs a WARNING instead.

    Raises:
        HermesHomeError: ``active_profile`` names an invalid, reserved or
            missing profile, so ``hermes`` itself would refuse to start.
    """
    env_raw = os.environ.get("HERMES_HOME", "")
    env = env_raw.strip()
    if env_raw and Path(env_raw).parent.name == "profiles":
        return _resolved(Path(env), "HERMES_HOME")
    native = _platform_default_home()
    name, unreadable = "", ""
    try:
        root = _profile_root(env_raw, native)
    except OSError as exc:
        root = native
        _warn_unreadable(Path(env_raw) / "active_profile", exc)
        unreadable = "; active_profile unreadable"
    else:
        try:
            name = _read_active_profile(root)
        except (UnicodeDecodeError, OSError) as exc:
            _warn_unreadable(root / "active_profile", exc)
            unreadable = "; active_profile unreadable"
    if name and name != "default":
        # Hermes matches "default" case-insensitively before lowercasing.
        canon = "default" if name.casefold() == "default" else name.lower()
        if canon == "default":
            return _resolved(root, "active profile 'default'")
        file = display_path(root / "active_profile")
        if not _PROFILE_ID_RE.match(canon) or canon in _RESERVED_PROFILE_NAMES:
            raise HermesHomeError(
                f"{file} names profile {canon!r}, which Hermes rejects: a profile "
                f"name must match [a-z0-9][a-z0-9_-]{{0,63}} and not be one of "
                f"hermes, test, tmp, root, sudo. Fix it with: hermes profile use default"
            )
        profile_dir = root / "profiles" / canon
        if not profile_dir.is_dir():
            raise HermesHomeError(
                f"{file} names profile {canon!r}, which does not exist. Create it "
                f"with: hermes profile create {canon}, or switch back with: "
                f"hermes profile use default"
            )
        return _resolved(profile_dir, f"active profile {canon!r}")
    if env:
        return _resolved(Path(env), "HERMES_HOME" + unreadable)
    if env_raw:
        _warn_blank_env(native)
    return _resolved(native, "default" + unreadable)
