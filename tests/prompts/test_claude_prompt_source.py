"""ClaudeCodePromptSource — sentinel-region read/write on a CLAUDE.md."""
import stat

import pytest

from evolution.prompts.claude_prompt_source import ClaudeCodePromptSource


def _md(tmp_path, body):
    p = tmp_path / "CLAUDE.md"
    p.write_text(body)
    return p


def test_read_extracts_region(tmp_path):
    p = _md(tmp_path, "# Top\n<!-- evolve:CONV start -->\nuse bin/check\n<!-- evolve:CONV end -->\n# Tail\n")
    assert ClaudeCodePromptSource(p).read("CONV").strip() == "use bin/check"


def test_write_replaces_only_region(tmp_path):
    p = _md(tmp_path, "# Top\n<!-- evolve:CONV start -->\nold\n<!-- evolve:CONV end -->\n# Tail\n")
    ClaudeCodePromptSource(p).write("CONV", "new conventions")
    out = p.read_text()
    assert "new conventions" in out and "old" not in out
    assert "# Top" in out and "# Tail" in out  # user content preserved
    assert ClaudeCodePromptSource(p).read("CONV").strip() == "new conventions"


def test_read_missing_region_raises(tmp_path):
    with pytest.raises(KeyError):
        ClaudeCodePromptSource(_md(tmp_path, "# no markers\n")).read("CONV")


def test_write_appends_when_absent(tmp_path):
    p = _md(tmp_path, "# existing\n")
    ClaudeCodePromptSource(p).write("CONV", "fresh")
    out = p.read_text()
    assert "# existing" in out and "evolve:CONV start" in out and "fresh" in out
    assert ClaudeCodePromptSource(p).read("CONV").strip() == "fresh"


def test_write_creates_file_when_missing(tmp_path):
    p = tmp_path / "CLAUDE.md"  # does not exist
    ClaudeCodePromptSource(p).write("CONV", "brand new")
    assert p.exists() and "brand new" in p.read_text()


def test_duplicate_markers_raise_on_read(tmp_path):
    p = _md(tmp_path, "<!-- evolve:CONV start -->\na\n<!-- evolve:CONV end -->\n"
                      "<!-- evolve:CONV start -->\nb\n<!-- evolve:CONV end -->\n")
    with pytest.raises(ValueError):
        ClaudeCodePromptSource(p).read("CONV")


OPEN = b"<!-- evolve:S start -->"
CLOSE = b"<!-- evolve:S end -->"


def _md_bytes(tmp_path, data: bytes):
    p = tmp_path / "CLAUDE.md"
    p.write_bytes(data)
    return p


def mode(p) -> int:
    return stat.S_IMODE(p.stat().st_mode)


class TestWriteKeepsFileIdentity:
    @pytest.mark.parametrize("want", [0o644, 0o755])
    def test_region_replace_keeps_mode(self, tmp_path, want):
        p = _md_bytes(tmp_path, b"# T\n" + OPEN + b"\nold\n" + CLOSE + b"\n")
        p.chmod(want)
        ClaudeCodePromptSource(p).write("S", "new")
        assert oct(mode(p)) == oct(want)

    @pytest.mark.parametrize("want", [0o644, 0o755])
    def test_first_time_append_keeps_mode(self, tmp_path, want):
        p = _md_bytes(tmp_path, b"# T\n")
        p.chmod(want)
        ClaudeCodePromptSource(p).write("S", "new")
        assert oct(mode(p)) == oct(want)

    @pytest.mark.parametrize("mask,want", [(0o022, 0o644), (0o077, 0o600)])
    def test_absent_file_follows_umask(self, tmp_path, set_umask, mask, want):
        set_umask(mask)
        p = tmp_path / "sub" / "dir" / "CLAUDE.md"
        ClaudeCodePromptSource(p).write("S", "fresh")
        assert oct(mode(p)) == oct(want)
        assert ClaudeCodePromptSource(p).read("S") == "fresh"

    def test_write_goes_through_a_symlink(self, tmp_path):
        real = tmp_path / "real.md"
        real.write_bytes(b"# T\n" + OPEN + b"\nold\n" + CLOSE + b"\n")
        lnk = tmp_path / "CLAUDE.md"
        lnk.symlink_to(real)
        ClaudeCodePromptSource(lnk).write("S", "new")
        assert lnk.is_symlink()
        assert "new" in real.read_text()


class TestByteFaithfulSplice:
    def _write(self, tmp_path, data, new_text="line1\nline2"):
        p = _md_bytes(tmp_path, data)
        ClaudeCodePromptSource(p).write("S", new_text)
        return p

    def test_crlf_file_bytes_outside_region_unchanged(self, tmp_path):
        p = self._write(tmp_path, b"# T\r\nkeep\r\n" + OPEN + b"\r\nold\r\n" + CLOSE + b"\r\ntail\r\n")
        assert p.read_bytes() == (
            b"# T\r\nkeep\r\n" + OPEN + b"\r\nline1\r\nline2\r\n" + CLOSE + b"\r\ntail\r\n"
        )

    def test_lf_file_unchanged_outside_region(self, tmp_path):
        p = self._write(tmp_path, b"# T\nkeep\n" + OPEN + b"\nold\n" + CLOSE + b"\ntail\n")
        assert p.read_bytes() == b"# T\nkeep\n" + OPEN + b"\nline1\nline2\n" + CLOSE + b"\ntail\n"

    def test_no_trailing_newline_stays_without_one(self, tmp_path):
        p = self._write(tmp_path, b"# T\n" + OPEN + b"\nold\n" + CLOSE)
        assert p.read_bytes() == b"# T\n" + OPEN + b"\nline1\nline2\n" + CLOSE

    def test_mixed_endings_region_follows_opening_marker(self, tmp_path):
        p = self._write(tmp_path, b"# T\r\n" + OPEN + b"\nold\r\n" + CLOSE + b"\r\n")
        assert p.read_bytes() == b"# T\r\n" + OPEN + b"\nline1\nline2\n" + CLOSE + b"\r\n"

    def test_append_into_crlf_file_uses_crlf(self, tmp_path):
        p = self._write(tmp_path, b"# T\r\nkeep\r\n")
        assert p.read_bytes() == (
            b"# T\r\nkeep\r\n" + OPEN + b"\r\nline1\r\nline2\r\n" + CLOSE + b"\r\n"
        )

    def test_append_to_file_without_trailing_newline(self, tmp_path):
        p = self._write(tmp_path, b"# T")
        assert p.read_bytes() == b"# T\n" + OPEN + b"\nline1\nline2\n" + CLOSE + b"\n"

    def test_new_text_with_crlf_into_lf_file(self, tmp_path):
        p = self._write(tmp_path, b"# T\n" + OPEN + b"\nold\n" + CLOSE + b"\n", "a\r\nb")
        assert p.read_bytes() == b"# T\n" + OPEN + b"\na\nb\n" + CLOSE + b"\n"

    def test_read_round_trips_after_write_in_crlf_file(self, tmp_path):
        p = self._write(tmp_path, b"# T\r\n" + OPEN + b"\r\nold\r\n" + CLOSE + b"\r\n")
        assert ClaudeCodePromptSource(p).read("S") == "line1\nline2"


def test_one_line_region_in_crlf_file_uses_crlf(tmp_path):
    p = _md_bytes(tmp_path, b"# T\r\n" + OPEN + b"old" + CLOSE + b"\r\n")
    ClaudeCodePromptSource(p).write("S", "line1\nline2")
    assert p.read_bytes() == (
        b"# T\r\n" + OPEN + b"\r\nline1\r\nline2\r\n" + CLOSE + b"\r\n"
    )


def test_one_line_region_in_lf_file_uses_lf(tmp_path):
    p = _md_bytes(tmp_path, b"# T\n" + OPEN + b"old" + CLOSE + b"\n")
    ClaudeCodePromptSource(p).write("S", "line1\nline2")
    assert p.read_bytes() == b"# T\n" + OPEN + b"\nline1\nline2\n" + CLOSE + b"\n"


def test_dangling_symlink_into_a_missing_directory(tmp_path):
    real = tmp_path / "dotfiles" / "claude" / "CLAUDE.md"
    lnk = tmp_path / "CLAUDE.md"
    lnk.symlink_to(real)
    ClaudeCodePromptSource(lnk).write("S", "fresh")
    assert lnk.is_symlink()
    assert real.is_file()
    assert ClaudeCodePromptSource(real).read("S") == "fresh"
