"""Atomic file replacement that keeps the target's mode, group and symlink.

``os.replace`` swaps the inode, so the replacement would otherwise carry the
temp file's mode and the process's group, and a symlinked target would be
replaced by a regular file. The helper re-applies those before the swap.
Only a missing target (with no ``mode_from``) means "create"; a missing
explicit ``mode_from`` is an error.
Unix-only.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import secrets
import stat
from pathlib import Path

logger = logging.getLogger(__name__)

# Id-mapped, FUSE and network mounts refuse a chown with these rather than EPERM.
_CHOWN_UNSUPPORTED = frozenset({errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})


def _try_fchown(fd: int, uid: int, gid: int) -> bool:
    try:
        os.fchown(fd, uid, gid)
    except OSError as exc:
        if isinstance(exc, PermissionError) or exc.errno in _CHOWN_UNSUPPORTED:
            return False
        raise
    return True


def _match_owner(fd: int, reference: os.stat_result, target: Path) -> tuple[bool, bool]:
    """Give ``fd`` the reference's owner and group where permitted.

    Returns whether the uid and the gid now match the reference.
    """
    current = os.fstat(fd)
    uid = reference.st_uid if reference.st_uid != current.st_uid else -1
    gid = reference.st_gid if reference.st_gid != current.st_gid else -1
    if uid == -1 and gid == -1:
        return True, True
    # One call that is refused for the uid would also drop a gid the caller may set.
    if not _try_fchown(fd, uid, gid) and uid != -1 and gid != -1:
        _try_fchown(fd, -1, gid)
    after = os.fstat(fd)
    uid_ok = after.st_uid == reference.st_uid
    gid_ok = after.st_gid == reference.st_gid
    if not (uid_ok and gid_ok):
        logger.warning(
            "could not keep the owner of %s: wanted %d:%d, got %d:%d",
            target,
            reference.st_uid,
            reference.st_gid,
            after.st_uid,
            after.st_gid,
        )
    return uid_ok, gid_ok


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    mode_from: Path | None = None,
    new_file_mode: int | None = None,
) -> None:
    """Replace ``path`` with ``data``, following symlinks.

    The mode, group and (when permitted) owner come from ``mode_from`` when
    given, else from the existing target. A setuid or setgid bit is dropped
    when the owner or group it belongs to could not be kept. A brand-new file gets ``new_file_mode`` when given, else
    the umask-governed default. A ``mode_from`` that does not exist raises
    ``FileNotFoundError`` before anything is written.
    """
    target = Path(os.path.realpath(path))
    if mode_from is not None:
        reference = os.stat(mode_from)
    else:
        try:
            reference = os.stat(target)
        except FileNotFoundError:
            reference = None
    tmp = target.parent / f".{target.name}.{secrets.token_hex(6)}.tmp"
    # Only a umask-governed new file is created with its final mode; any other
    # temp stays private until fchmod sets the mode.
    create_mode = 0o666 if reference is None and new_file_mode is None else 0o600
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, create_mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            # fchown clears setuid/setgid, and a later write would too, so the
            # mode is applied after both.
            if reference is not None:
                uid_ok, gid_ok = _match_owner(fh.fileno(), reference, target)
                file_mode = stat.S_IMODE(reference.st_mode)
                if not uid_ok:
                    file_mode &= ~stat.S_ISUID
                if not gid_ok:
                    file_mode &= ~stat.S_ISGID
                os.fchmod(fh.fileno(), file_mode)
            elif new_file_mode is not None:
                os.fchmod(fh.fileno(), new_file_mode)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(
    path: Path,
    text: str,
    *,
    mode_from: Path | None = None,
    new_file_mode: int | None = None,
) -> None:
    atomic_write_bytes(
        path, text.encode("utf-8"), mode_from=mode_from, new_file_mode=new_file_mode
    )
