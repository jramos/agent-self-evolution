"""ClaudeCodePromptSource — read/write a sentinel-delimited region in a CLAUDE.md.

Implements the PromptSource contract (read/write) for the Claude Code backend. The
evolvable region is delimited by ``<!-- evolve:NAME start -->`` / ``<!-- evolve:NAME
end -->`` so GEPA evolves only that block and the user's hand-written CLAUDE.md content
outside it survives byte-for-byte. Used to seed GEPA (read the baseline region) and to
deploy the evolved region on ``--apply``.
"""
from __future__ import annotations

import os
from pathlib import Path

from evolution.core.atomic_write import atomic_write_text


def _open(section_name: str) -> str:
    return f"<!-- evolve:{section_name} start -->"


def _close(section_name: str) -> str:
    return f"<!-- evolve:{section_name} end -->"


class ClaudeCodePromptSource:
    """Read/write the named evolve-region in a CLAUDE.md file."""

    name = "claude_prompt_source"

    def __init__(self, claude_md_path: Path) -> None:
        self.claude_md_path = Path(claude_md_path)

    def _locate(self, text: str, section_name: str) -> tuple[int, int]:
        """Return (inner_start, inner_end) byte offsets of the region body.

        Raises KeyError if markers are absent, ValueError if malformed/duplicated.
        """
        open_m, close_m = _open(section_name), _close(section_name)
        if text.count(open_m) == 0 or text.count(close_m) == 0:
            raise KeyError(
                f"evolve region {section_name!r} not found in {self.claude_md_path}"
            )
        if text.count(open_m) > 1 or text.count(close_m) > 1:
            raise ValueError(
                f"evolve region {section_name!r} appears multiple times in "
                f"{self.claude_md_path}"
            )
        inner_start = text.index(open_m) + len(open_m)
        inner_end = text.index(close_m)
        if inner_end < inner_start:
            raise ValueError(
                f"closing marker precedes opening marker for {section_name!r}"
            )
        return inner_start, inner_end

    def read(self, section_name: str) -> str:
        if not self.claude_md_path.is_file():
            raise FileNotFoundError(
                f"CLAUDE.md not found at {self.claude_md_path}. Point --claude-md at an "
                f"existing file containing an '<!-- evolve:{section_name} start -->' region, "
                f"or pass --baseline-override-file to seed a new region."
            )
        text = self.claude_md_path.read_text(encoding="utf-8")
        start, end = self._locate(text, section_name)
        return text[start:end].strip()

    def write(self, section_name: str, new_text: str) -> None:
        """Replace the region body with ``new_text``.

        When the file or markers are absent, append a fresh delimited block at EOF
        (leaving any existing content intact), so first-time evolution targets a
        CLAUDE.md that doesn't yet carry the region. Line endings follow the file:
        ``new_text`` is normalized to LF, then written with the region's (or the
        file's) line ending, so a CRLF file stays CRLF.
        """
        path = self.claude_md_path
        if path.exists():
            with open(path, encoding="utf-8", newline="") as fh:
                text = fh.read()
        else:
            text = ""
        open_m, close_m = _open(section_name), _close(section_name)
        file_nl = "\r\n" if "\r\n" in text else "\n"
        if open_m in text and close_m in text:
            start, end = self._locate(text, section_name)
            if text.startswith("\r\n", start):
                nl = "\r\n"
            elif text.startswith("\n", start):
                nl = "\n"
            else:
                nl = file_nl
            body = new_text.replace("\r\n", "\n").replace("\n", nl)
            updated = text[:start] + nl + body + nl + text[end:]
        else:
            nl = file_nl
            body = new_text.replace("\r\n", "\n").replace("\n", nl)
            lead = nl if text and not text.endswith("\n") else ""
            updated = text + lead + f"{open_m}{nl}{body}{nl}{close_m}{nl}"
        Path(os.path.realpath(path)).parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, updated)
