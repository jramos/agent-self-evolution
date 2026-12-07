"""Frontmatter splitting, shared by the skill loader and the static check."""

import pytest

from evolution.core.frontmatter import parse_frontmatter, split_frontmatter


def _legacy_split(raw: str) -> tuple[str, str]:
    """Verbatim copy of the splitter before it moved to core."""
    def is_delim(line):
        return line.rstrip("\r").rstrip(" \t") == "---"
    lines = raw.lstrip().split("\n")
    if not is_delim(lines[0]):
        return "", raw
    for i in range(1, len(lines)):
        if is_delim(lines[i]):
            return "\n".join(lines[1:i]).strip(), "\n".join(lines[i + 1:]).strip()
    return "", raw


CASES = [
    "---\nname: a\ndescription: d\n---\n\nBody\n",
    "# No frontmatter\n\nBody.\n",
    "---\nonly one marker\n",
    "  ---\nx: 1\n---\nBody\n",
    "---\nname: a\ndescription: x --- y\n---\nBody\n",
    "---\nname: a\n---\nIntro\n\n---\n\nMore\n",
    "---\nname: a\n---  \nBody\n",
    "---\r\nname: a\r\n---\r\nBody\r\n",
    "---\nname: a\n---",
    "---\n---\nBody\n",
    "---\ndescription: |\n  ---\n  more\n---\nBody\n",
    "---\ndescription: a ---\nb: c\n---\nBody\n",
    "\n\n---\nname: a\n---\nB",
    "----\nname: a\n----\nBody\n",
    "---x\nname: a\n---\nBody\n",
    "---\nname: a\n--- not a closer\n",
    "---\nname: a\n  ---\nBody\n",
    "\n  ---\nname: a\nnever closed\n",
    "",
]


@pytest.mark.parametrize("raw", CASES)
def test_split_matches_the_previous_splitter(raw):
    assert split_frontmatter(raw) == _legacy_split(raw)


class TestParseFrontmatter:
    def test_closed_header(self):
        parts = parse_frontmatter("---\nname: a\n---\nBody\n")
        assert (parts.has_opening, parts.has_closing) == (True, True)
        assert (parts.frontmatter, parts.body) == ("name: a", "Body")

    def test_unopened(self):
        parts = parse_frontmatter("# Title\nBody\n")
        assert (parts.has_opening, parts.has_closing, parts.frontmatter) == (False, False, "")

    def test_opened_but_not_closed(self):
        parts = parse_frontmatter("---\nname: a\ndescription: d\nBody text\n")
        assert (parts.has_opening, parts.has_closing, parts.frontmatter) == (True, False, "")

    def test_crlf_and_trailing_spaces(self):
        parts = parse_frontmatter("---\r\nname: a\r\n---  \r\nBody\r\n")
        assert parts.has_closing and parts.frontmatter == "name: a"

    def test_skill_module_still_exports_split(self):
        from evolution.skills.skill_module import split_frontmatter as from_skill_module
        assert from_skill_module is split_frontmatter
