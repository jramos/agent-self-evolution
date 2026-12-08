"""Split SKILL.md-style text into its ``---`` frontmatter header and body.

Shared by the skill loader and the static structure check, so both agree on
what counts as a header: a first non-blank line of ``---`` closed by the next
whole ``---`` line.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrontmatterParts:
    has_opening: bool
    has_closing: bool
    frontmatter: str
    body: str


def is_delimiter(line: str) -> bool:
    """A ``---`` line, allowing trailing spaces or tabs and a CRLF ending."""
    return line.rstrip("\r").rstrip(" \t") == "---"


def parse_frontmatter(raw: str) -> FrontmatterParts:
    """Report whether a header is opened and closed, with both parts stripped.
    Without a closed header the whole text is body."""
    lines = raw.lstrip().split("\n")
    if not is_delimiter(lines[0]):
        return FrontmatterParts(False, False, "", raw)
    for i in range(1, len(lines)):
        if is_delimiter(lines[i]):
            return FrontmatterParts(
                True, True, "\n".join(lines[1:i]).strip(), "\n".join(lines[i + 1:]).strip(),
            )
    return FrontmatterParts(True, False, "", raw)


def split_frontmatter(raw: str) -> tuple[str, str]:
    """Split a SKILL.md text into ``(frontmatter, body)``.

    A header is a first non-blank line of ``---`` and the next line of
    ``---``; both parts come back stripped. Text without one is all body:
    ``("", raw)`` with ``raw`` unchanged.
    """
    parts = parse_frontmatter(raw)
    return parts.frontmatter, parts.body
