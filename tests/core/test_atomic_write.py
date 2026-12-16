import ast
import errno
import logging
import os
import stat
import sys
import types
from pathlib import Path

import pytest

from evolution.core import atomic_write
from evolution.core.atomic_write import atomic_write_bytes, atomic_write_text


_real_stat = os.stat
_real_fchmod = os.fchmod


def mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def _host_keeps(tmp_path: Path, bits: int) -> bool:
    probe = tmp_path / ".probe"
    probe.write_bytes(b"")
    probe.chmod(bits)
    kept = mode(probe) == bits
    probe.unlink()
    return kept


def _fake_reference(monkeypatch, src: Path, *, uid: int, gid: int, st_mode: int) -> None:
    monkeypatch.setattr(
        os,
        "stat",
        lambda p, *a, **k: types.SimpleNamespace(st_uid=uid, st_gid=gid, st_mode=st_mode)
        if Path(p) == src
        else _real_stat(p, *a, **k),
    )


class TestExistingFileMode:
    @pytest.mark.parametrize("want", [0o644, 0o755, 0o640, 0o600, 0o444, 0o664])
    def test_existing_mode_kept(self, tmp_path, want):
        p = tmp_path / "f.txt"
        p.write_bytes(b"old")
        p.chmod(want)
        atomic_write_bytes(p, b"new")
        assert oct(mode(p)) == oct(want)
        assert p.read_bytes() == b"new"

    @pytest.mark.parametrize("want", [0o4755, 0o2755, 0o1755])
    def test_special_bits_survive(self, tmp_path, want):
        p = tmp_path / "f.txt"
        p.write_bytes(b"old")
        p.chmod(want)
        if mode(p) != want:
            pytest.skip("host does not keep this special bit")
        atomic_write_bytes(p, b"new")
        assert oct(mode(p)) == oct(want)


class TestNewFileMode:
    @pytest.mark.parametrize("mask,want", [(0o022, 0o644), (0o027, 0o640), (0o077, 0o600)])
    def test_new_file_follows_umask(self, tmp_path, set_umask, mask, want):
        set_umask(mask)
        p = tmp_path / "new.txt"
        atomic_write_bytes(p, b"x")
        assert oct(mode(p)) == oct(want)

    @pytest.mark.parametrize("mask", [0o000, 0o022, 0o077])
    def test_new_file_mode_explicit(self, tmp_path, set_umask, mask):
        set_umask(mask)
        p = tmp_path / "new.txt"
        atomic_write_bytes(p, b"x", new_file_mode=0o600)
        assert oct(mode(p)) == oct(0o600)

    def test_new_file_mode_ignored_when_file_exists(self, tmp_path):
        p = tmp_path / "f.txt"
        p.write_bytes(b"old")
        p.chmod(0o644)
        atomic_write_bytes(p, b"new", new_file_mode=0o600)
        assert oct(mode(p)) == oct(0o644)


class TestModeFrom:
    def test_mode_from_other_file(self, tmp_path, set_umask):
        set_umask(0o022)
        src = tmp_path / "src.txt"
        src.write_bytes(b"s")
        src.chmod(0o600)
        dst = tmp_path / "dst.txt"
        atomic_write_bytes(dst, b"s", mode_from=src)
        assert oct(mode(dst)) == oct(0o600)

    def test_mode_from_beats_existing_target(self, tmp_path):
        src = tmp_path / "src.txt"
        src.write_bytes(b"s")
        src.chmod(0o600)
        dst = tmp_path / "dst.txt"
        dst.write_bytes(b"d")
        dst.chmod(0o644)
        atomic_write_bytes(dst, b"s", mode_from=src)
        assert oct(mode(dst)) == oct(0o600)

    def test_missing_mode_from_raises(self, tmp_path):
        dst = tmp_path / "dst.txt"
        dst.write_bytes(b"d")
        dst.chmod(0o600)
        before = sorted(os.listdir(tmp_path))
        with pytest.raises(FileNotFoundError):
            atomic_write_bytes(dst, b"new", mode_from=tmp_path / "absent.txt")
        assert dst.read_bytes() == b"d"
        assert oct(mode(dst)) == oct(0o600)
        assert sorted(os.listdir(tmp_path)) == before


class TestSymlinks:
    def test_symlink_kept(self, tmp_path):
        real = tmp_path / "real.txt"
        real.write_bytes(b"old")
        link = tmp_path / "link.txt"
        link.symlink_to(real)
        atomic_write_bytes(link, b"new")
        assert link.is_symlink()
        assert real.read_bytes() == b"new"

    def test_relative_symlink_kept(self, tmp_path):
        (tmp_path / "sub").mkdir()
        real = tmp_path / "sub" / "real.txt"
        real.write_bytes(b"old")
        link = tmp_path / "link.txt"
        link.symlink_to("sub/real.txt")
        atomic_write_bytes(link, b"new")
        assert link.is_symlink()
        assert real.read_bytes() == b"new"

    def test_symlink_chain_kept(self, tmp_path):
        real = tmp_path / "real.txt"
        real.write_bytes(b"old")
        b = tmp_path / "b.txt"
        b.symlink_to(real)
        a = tmp_path / "a.txt"
        a.symlink_to(b)
        atomic_write_bytes(a, b"new")
        assert a.is_symlink()
        assert b.is_symlink()
        assert real.read_bytes() == b"new"

    def test_dangling_symlink_creates_target(self, tmp_path):
        link = tmp_path / "link.txt"
        link.symlink_to("missing.txt")
        atomic_write_bytes(link, b"new")
        assert link.is_symlink()
        assert (tmp_path / "missing.txt").read_bytes() == b"new"


class TestOwnership:
    @pytest.fixture
    def fd_and_ids(self, tmp_path):
        p = tmp_path / "t.bin"
        fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o600)
        st = os.fstat(fd)
        yield fd, st.st_uid, st.st_gid
        os.close(fd)

    @staticmethod
    def _recorder():
        calls = []
        return calls, lambda *a: calls.append(a)

    def test_differing_uid_is_forwarded(self, fd_and_ids, monkeypatch):
        fd, u, g = fd_and_ids
        calls, rec = self._recorder()
        monkeypatch.setattr(os, "fchown", rec)
        atomic_write._match_owner(fd, types.SimpleNamespace(st_uid=u + 1, st_gid=g), Path("t"))
        assert calls == [(fd, u + 1, -1)]

    def test_differing_gid_is_forwarded(self, fd_and_ids, monkeypatch):
        fd, u, g = fd_and_ids
        calls, rec = self._recorder()
        monkeypatch.setattr(os, "fchown", rec)
        atomic_write._match_owner(fd, types.SimpleNamespace(st_uid=u, st_gid=g + 1), Path("t"))
        assert calls == [(fd, -1, g + 1)]

    def test_both_differ(self, fd_and_ids, monkeypatch):
        fd, u, g = fd_and_ids
        calls, rec = self._recorder()
        monkeypatch.setattr(os, "fchown", rec)
        atomic_write._match_owner(
            fd, types.SimpleNamespace(st_uid=u + 1, st_gid=g + 1), Path("t")
        )
        assert calls == [(fd, u + 1, g + 1)]

    def test_refused_uid_retries_gid_alone(self, fd_and_ids, monkeypatch):
        fd, u, g = fd_and_ids
        owner = {"uid": u, "gid": g}
        calls = []
        real_fstat = os.fstat

        def fchown(f, uid, gid):
            calls.append((f, uid, gid))
            if uid != -1:
                raise PermissionError(errno.EPERM, "uid")
            owner["gid"] = gid

        def fstat(f):
            if f != fd:
                return real_fstat(f)
            return types.SimpleNamespace(st_uid=owner["uid"], st_gid=owner["gid"])

        monkeypatch.setattr(os, "fchown", fchown)
        monkeypatch.setattr(os, "fstat", fstat)
        kept = atomic_write._match_owner(
            fd, types.SimpleNamespace(st_uid=u + 1, st_gid=g + 1), Path("t")
        )
        assert calls == [(fd, u + 1, g + 1), (fd, -1, g + 1)]
        assert owner["gid"] == g + 1
        assert kept == (False, True)

    @pytest.mark.parametrize(
        "code", sorted({errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})
    )
    def test_unsupported_fchown_is_best_effort(self, fd_and_ids, monkeypatch, code):
        fd, u, g = fd_and_ids

        def refuse(*a):
            raise OSError(code, os.strerror(code))

        monkeypatch.setattr(os, "fchown", refuse)
        kept = atomic_write._match_owner(
            fd, types.SimpleNamespace(st_uid=u, st_gid=g + 1), Path("t")
        )
        assert kept == (True, False)

    def test_other_fchown_errors_propagate(self, fd_and_ids, monkeypatch):
        fd, u, g = fd_and_ids

        def fail(*a):
            raise OSError(errno.EIO, "io")

        monkeypatch.setattr(os, "fchown", fail)
        with pytest.raises(OSError) as exc:
            atomic_write._match_owner(
                fd, types.SimpleNamespace(st_uid=u, st_gid=g + 1), Path("t")
            )
        assert exc.value.errno == errno.EIO

    def test_lost_owner_is_logged(self, fd_and_ids, monkeypatch, caplog):
        fd, u, g = fd_and_ids

        def deny(*a):
            raise PermissionError(errno.EPERM, "denied")

        monkeypatch.setattr(os, "fchown", deny)
        with caplog.at_level(logging.WARNING, logger=atomic_write.__name__):
            atomic_write._match_owner(
                fd, types.SimpleNamespace(st_uid=u + 1, st_gid=g + 1), Path("/x/target.py")
            )
        [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
        msg = record.getMessage()
        assert "/x/target.py" in msg
        assert f"{u + 1}:{g + 1}" in msg
        assert f"{u}:{g}" in msg

    def test_matched_owner_is_not_logged(self, fd_and_ids, caplog):
        fd, u, g = fd_and_ids
        with caplog.at_level(logging.WARNING, logger=atomic_write.__name__):
            kept = atomic_write._match_owner(
                fd, types.SimpleNamespace(st_uid=u, st_gid=g), Path("t")
            )
        assert kept == (True, True)
        assert not caplog.records

    def test_matching_owner_does_not_call_fchown(self, fd_and_ids, monkeypatch):
        fd, u, g = fd_and_ids
        calls, rec = self._recorder()
        monkeypatch.setattr(os, "fchown", rec)
        atomic_write._match_owner(fd, types.SimpleNamespace(st_uid=u, st_gid=g), Path("t"))
        assert calls == []

    def test_fchown_permission_error_is_swallowed(
        self, fd_and_ids, tmp_path, monkeypatch
    ):
        fd, u, g = fd_and_ids
        calls = []

        def deny(*a):
            calls.append(a)
            raise PermissionError(errno.EPERM, "denied")

        monkeypatch.setattr(os, "fchown", deny)
        atomic_write._match_owner(
            fd, types.SimpleNamespace(st_uid=u + 1, st_gid=g + 1), Path("t")
        )
        assert calls

        calls.clear()
        src = tmp_path / "src.txt"
        src.write_bytes(b"s")
        src.chmod(0o600)
        _fake_reference(monkeypatch, src, uid=u + 1, gid=g + 1, st_mode=stat.S_IFREG | 0o600)
        dst = tmp_path / "dst.txt"
        atomic_write_bytes(dst, b"x", mode_from=src)
        assert calls
        assert dst.read_bytes() == b"x"
        assert oct(mode(dst)) == oct(0o600)

    def test_fchown_runs_before_fchmod(self, tmp_path, monkeypatch):
        if not _host_keeps(tmp_path, 0o4755):
            pytest.skip("host does not keep setuid")
        src = tmp_path / "src.txt"
        src.write_bytes(b"s")
        dst = tmp_path / "dst.txt"
        dst.write_bytes(b"d")
        st = _real_stat(dst)
        order = []

        def fchown(fd, uid, gid):
            order.append("fchown")
            m = stat.S_IMODE(os.fstat(fd).st_mode)
            _real_fchmod(fd, m & ~(stat.S_ISUID | stat.S_ISGID))

        def fchmod(fd, m):
            order.append("fchmod")
            _real_fchmod(fd, m)

        _fake_reference(
            monkeypatch, src, uid=st.st_uid, gid=st.st_gid + 1, st_mode=stat.S_IFREG | 0o4755
        )
        monkeypatch.setattr(os, "fchown", fchown)
        monkeypatch.setattr(os, "fchmod", fchmod)
        atomic_write_bytes(dst, b"new", mode_from=src)
        assert order == ["fchown", "fchmod"]
        assert oct(mode(dst)) == oct(0o4755)

    @pytest.mark.parametrize(
        "uid_delta,gid_delta,ref_mode,want",
        [
            (1, 1, 0o6755, 0o755),
            (1, 0, 0o4755, 0o755),
            (0, 1, 0o2755, 0o755),
        ],
    )
    def test_unmatched_owner_drops_setid_bits(
        self, tmp_path, monkeypatch, uid_delta, gid_delta, ref_mode, want
    ):
        src = tmp_path / "src.txt"
        src.write_bytes(b"s")
        dst = tmp_path / "dst.txt"
        dst.write_bytes(b"d")
        st = _real_stat(dst)

        def deny(*a):
            raise PermissionError(errno.EPERM, "denied")

        _fake_reference(
            monkeypatch,
            src,
            uid=st.st_uid + uid_delta,
            gid=st.st_gid + gid_delta,
            st_mode=stat.S_IFREG | ref_mode,
        )
        monkeypatch.setattr(os, "fchown", deny)
        atomic_write_bytes(dst, b"new", mode_from=src)
        assert oct(mode(dst)) == oct(want)

    def test_group_kept(self, tmp_path):
        p = tmp_path / "g.txt"
        p.write_bytes(b"old")
        current = os.stat(tmp_path).st_gid
        g = next((x for x in os.getgroups() if x != current), None)
        if g is None:
            pytest.skip("needs a second group")
        os.chown(p, -1, g)
        atomic_write_bytes(p, b"new")
        assert os.stat(p).st_gid == g


class TestFailureAndTemp:
    def test_replace_failure_cleans_up(self, tmp_path, monkeypatch):
        p = tmp_path / "f.txt"
        p.write_bytes(b"orig")

        def boom(*a, **k):
            raise OSError("boom")

        monkeypatch.setattr(os, "replace", boom)
        with pytest.raises(OSError):
            atomic_write_bytes(p, b"new")
        assert p.read_bytes() == b"orig"
        assert sorted(os.listdir(tmp_path)) == ["f.txt"]

    def test_cleanup_failure_does_not_mask_the_error(self, tmp_path, monkeypatch):
        p = tmp_path / "f.txt"
        p.write_bytes(b"orig")

        def boom(*a, **k):
            raise OSError("boom")

        def unlink_fails(self, *a, **k):
            raise OSError("unlink")

        monkeypatch.setattr(os, "replace", boom)
        monkeypatch.setattr(Path, "unlink", unlink_fails)
        with pytest.raises(OSError, match="boom"):
            atomic_write_bytes(p, b"new")
        assert p.read_bytes() == b"orig"

    @pytest.mark.parametrize("kind", ["existing", "mode_from", "new_file_mode"])
    def test_temp_is_private_until_mode_applied(
        self, tmp_path, set_umask, monkeypatch, kind
    ):
        set_umask(0o022)
        seen = []

        def spy(fd, m):
            seen.append(stat.S_IMODE(os.fstat(fd).st_mode))
            _real_fchmod(fd, m)

        dst = tmp_path / "dst.txt"
        kwargs = {}
        if kind == "existing":
            dst.write_bytes(b"d")
            dst.chmod(0o644)
        elif kind == "mode_from":
            src = tmp_path / "src.txt"
            src.write_bytes(b"s")
            src.chmod(0o644)
            kwargs["mode_from"] = src
        else:
            kwargs["new_file_mode"] = 0o644
        monkeypatch.setattr(os, "fchmod", spy)
        atomic_write_bytes(dst, b"new", **kwargs)
        assert [oct(m) for m in seen] == [oct(0o600)]
        assert oct(mode(dst)) == oct(0o644)

    def test_inflight_temp_is_not_a_py_file(self, tmp_path, monkeypatch):
        p = tmp_path / "mod.py"
        p.write_bytes(b"old")
        seen = []
        real_replace = os.replace

        def spy(src, dst):
            seen.append(sorted(os.listdir(tmp_path)))
            real_replace(src, dst)

        monkeypatch.setattr(os, "replace", spy)
        atomic_write_bytes(p, b"new")
        others = [n for n in seen[0] if n != "mod.py"]
        assert len(others) == 1
        assert others[0].endswith(".tmp")
        assert others[0].startswith("." + p.name)

    def test_empty_data(self, tmp_path):
        p = tmp_path / "f.txt"
        p.write_bytes(b"old")
        atomic_write_bytes(p, b"")
        assert p.read_bytes() == b""

    def test_read_only_target_replaced_and_mode_kept(self, tmp_path):
        p = tmp_path / "f.txt"
        p.write_bytes(b"old")
        p.chmod(0o444)
        atomic_write_bytes(p, b"new")
        assert p.read_bytes() == b"new"
        assert oct(mode(p)) == oct(0o444)


class TestText:
    def test_text_round_trips_crlf(self, tmp_path):
        p = tmp_path / "f.txt"
        atomic_write_text(p, "a\r\nb")
        assert p.read_bytes() == b"a\r\nb"

    def test_text_is_utf8(self, tmp_path):
        p = tmp_path / "f.txt"
        atomic_write_text(p, "é")
        assert p.read_bytes() == b"\xc3\xa9"


class TestLayering:
    def test_module_imports_only_stdlib(self):
        tree = ast.parse(Path(atomic_write.__file__).read_text())
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
            elif isinstance(node, ast.Import):
                names.extend(a.name for a in node.names)
        assert names
        for name in names:
            assert name.split(".")[0] in sys.stdlib_module_names, name
