"""List the baseline content a candidate artifact no longer contains.

A verdict-neutral review aid: it never feeds a deploy decision. It parses a
documented Markdown subset into headings, prose units (paragraphs, list
items, table rows, blockquotes) and code (inline spans and fenced-block
lines), then reports each baseline unit the candidate does not carry.

Headings and code match on normalised text. A prose unit counts as missing
when no single candidate unit retains at least half of its content words
(recall, so a paragraph merged into a longer one still counts as kept). That
is a lexical test: a reworded unit can be reported, and a deleted
near-duplicate of a surviving unit is not — hence "low lexical retention",
never "deleted".

Not recognised (read as prose): indented non-fenced code blocks, tables
without leading pipes, setext headings over multi-line paragraphs.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple

PROSE_RETENTION_THRESHOLD = 0.5
MIN_CONTENT_WORDS = 3

PR_MAX_ITEMS = 10
PR_MAX_ITEM_CHARS = 120
PR_MAX_CHARS = 4000

_STOPWORDS = frozenset(
    "the and for are but not you your with this that from have has had was were will "
    "would should can could into onto than then them they their there these those its "
    "our out over under when what which while who whom why how all any each both more "
    "most other some such only own same very also just been being about after before "
    "again does did doing done".split()
)

_KINDS = (
    ("headings", "Headings"),
    ("prose", "Prose units, low lexical retention"),
    ("code", "Code"),
)

_FENCE_OPEN = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_COMMENT_OPEN = re.compile(r"^ {0,3}<!--")
_ATX = re.compile(r"^ {0,3}#{1,6}(?:[ \t]+|$)(.*?)(?:[ \t]+#+)?[ \t]*$")
_SETEXT = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_THEMATIC = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])[ \t]+(.*)$")
_QUOTE = re.compile(r"^ {0,3}> ?(.*)$")
_WORD = re.compile(r"[a-z0-9]+")
_ABBREVIATIONS = frozenset({"e.g.", "i.e.", "etc.", "vs.", "cf.", "no.", "fig."})
_SENTENCE_END = ".!?"
_CLOSERS = "\"'\u201d\u2019]"
PROSE_UNITS = ("paragraph", "sentence")


class _Parsed(NamedTuple):
    headings: list[str]
    prose: list[str]
    code: list[str]


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _norm(text: str) -> str:
    return _collapse(text).lower()


def _inline_code(text: str) -> list[str]:
    spans: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] != "`":
            i += 1
            continue
        end = i
        while end < n and text[end] == "`":
            end += 1
        run = end - i
        backslashes = 0
        k = i - 1
        while k >= 0 and text[k] == "\\":
            backslashes += 1
            k -= 1
        if backslashes % 2:
            i = end
            continue
        close = -1
        m = end
        while m < n:
            if text[m] != "`":
                m += 1
                continue
            stop = m
            while stop < n and text[stop] == "`":
                stop += 1
            if stop - m == run:
                close = m
                break
            m = stop
        if close < 0:
            i = end
            continue
        content = _collapse(text[end:close])
        if content:
            spans.append(content)
        i = close + run
    return spans


def _fence_opener(line: str) -> tuple[str, int] | None:
    match = _FENCE_OPEN.match(line)
    if not match:
        return None
    run, info = match.group(1), match.group(2)
    if run[0] == "`" and "`" in info:
        return None
    return run[0], len(run)


def _sentences(text: str) -> list[str]:
    """Split prose into sentences, never inside inline code or parentheses and
    never after a common abbreviation or a single initial."""
    pieces: list[str] = []
    start = 0
    depth = 0
    code_run = 0
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "`":
            j = i
            while j < n and text[j] == "`":
                j += 1
            run = j - i
            if code_run == 0:
                code_run = run
            elif run == code_run:
                code_run = 0
            i = j
            continue
        if code_run:
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
        elif ch in _SENTENCE_END and depth == 0:
            end = i + 1
            while end < n and text[end] in _CLOSERS:
                end += 1
            if end == n or text[end].isspace():
                k = i
                while k > 0 and not text[k - 1].isspace():
                    k -= 1
                token = text[k:i + 1].lstrip("\"'[(\u201c\u2018")
                initial = len(token) == 2 and token[0].isupper()
                if token.lower() not in _ABBREVIATIONS and not initial:
                    piece = text[start:end].strip()
                    if piece:
                        pieces.append(piece)
                    start = end
            i = end
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _parse(text: str, sentences: bool = False) -> _Parsed:
    headings: list[str] = []
    prose: list[str] = []
    code: list[str] = []
    unit: list[str] = []
    unit_kind = ""
    fence_char = ""
    fence_len = 0
    in_comment = False
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    def flush() -> None:
        nonlocal unit, unit_kind
        joined = " ".join(unit)
        display = _collapse(joined)
        if display:
            if sentences and unit_kind in ("para", "item"):
                prose.extend(_sentences(display))
            else:
                prose.append(display)
            code.extend(_inline_code(joined))
        unit, unit_kind = [], ""

    def add_heading(raw: str) -> None:
        title = _collapse(raw)
        if title:
            headings.append(title)
            code.extend(_inline_code(raw))

    for index, line in enumerate(lines):
        if fence_char:
            stripped = line.strip()
            run = len(stripped) - len(stripped.lstrip(fence_char))
            if run >= fence_len and stripped == fence_char * run:
                fence_char, fence_len = "", 0
            elif stripped:
                code.append(_collapse(line))
            continue

        if in_comment:
            if "-->" in line:
                in_comment = False
            continue
        # A comment block opens only at the start of a line and only when it
        # closes somewhere; a mid-line or never-closed "<!--" stays text, so it
        # can't hide the rest of the document from the comparison.
        if _COMMENT_OPEN.match(line):
            after_opener = line.split("<!--", 1)[1]
            if "-->" in after_opener:
                flush()
                continue
            if any("-->" in later for later in lines[index + 1:]):
                flush()
                in_comment = True
                continue

        opener = _fence_opener(line)
        if opener:
            flush()
            fence_char, fence_len = opener
            continue
        if not line.strip():
            flush()
            continue
        if unit_kind == "para" and len(unit) == 1 and _SETEXT.match(line):
            title = unit[0]
            unit, unit_kind = [], ""
            add_heading(title)
            continue
        if _THEMATIC.match(line):
            flush()
            continue
        atx = _ATX.match(line)
        if atx:
            flush()
            add_heading(atx.group(1))
            continue
        if line.strip().startswith("|"):
            flush()
            if not _TABLE_SEPARATOR.match(line):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                unit, unit_kind = [" ".join(c for c in cells if c)], "row"
                flush()
            continue
        item = _LIST_ITEM.match(line)
        if item:
            flush()
            unit, unit_kind = [item.group(1)], "item"
            continue
        quote = _QUOTE.match(line)
        if quote:
            if unit_kind != "quote":
                flush()
                unit_kind = "quote"
            unit.append(quote.group(1))
            continue
        if not unit_kind:
            unit_kind = "para"
        unit.append(line.strip())
    flush()
    return _Parsed(headings, prose, code)


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 3 and w not in _STOPWORDS}


def _unique(items: list[str], key) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        k = key(item)
        if k not in seen:
            seen.add(k)
            out.append(item)
    return out


def build_deletion_report(
    baseline: str, candidate: str, *, prose_units: str = "paragraph",
) -> dict[str, dict[str, Any]]:
    """Each kind maps to ``{"baseline_total": int, "not_found": [str, ...]}``.

    Totals and items count unique normalised baseline units, in baseline order.
    ``prose_units="sentence"`` compares paragraphs and list items sentence by
    sentence, on both sides; tables and blockquotes stay whole.
    """
    if prose_units not in PROSE_UNITS:
        raise ValueError(f"prose_units must be one of {PROSE_UNITS}, got {prose_units!r}")
    sentences = prose_units == "sentence"
    base = _parse(baseline, sentences)
    cand = _parse(candidate, sentences)

    headings = _unique(base.headings, _norm)
    candidate_headings = {_norm(h) for h in cand.headings}

    prose = _unique(base.prose, _norm)
    candidate_units = [_content_words(p) for p in cand.prose]
    candidate_prose = {_norm(p) for p in cand.prose}
    missing_prose = []
    for unit in prose:
        words = _content_words(unit)
        if len(words) < MIN_CONTENT_WORDS:
            if sentences:
                # A short sentence is often merged into a longer one, so it is
                # kept when one candidate unit has all of its content words.
                kept = (
                    any(words <= c for c in candidate_units) if words
                    else any(_norm(unit).rstrip(".!?") in p for p in candidate_prose)
                )
            else:
                kept = _norm(unit) in candidate_prose
            if not kept:
                missing_prose.append(unit)
            continue
        best = max((len(words & c) / len(words) for c in candidate_units), default=0.0)
        if best < PROSE_RETENTION_THRESHOLD:
            missing_prose.append(unit)

    code = _unique(base.code, lambda s: s)
    candidate_code = set(cand.code)

    return {
        "headings": {
            "baseline_total": len(headings),
            "not_found": [h for h in headings if _norm(h) not in candidate_headings],
        },
        "prose": {"baseline_total": len(prose), "not_found": missing_prose},
        "code": {
            "baseline_total": len(code),
            "not_found": [c for c in code if c not in candidate_code],
        },
    }


def has_missing(report: dict[str, Any]) -> bool:
    return any(report[kind]["not_found"] for kind, _ in _KINDS)


def console_summary(report: dict[str, Any]) -> str | None:
    if not has_missing(report):
        return None
    h, p, c = (report[kind] for kind, _ in _KINDS)
    return (
        "Not found in the candidate: "
        f"{len(h['not_found'])}/{h['baseline_total']} headings, "
        f"{len(p['not_found'])}/{p['baseline_total']} prose units (low lexical retention), "
        f"{len(c['not_found'])}/{c['baseline_total']} code — see gate_decision.json"
    )


def _truncate(item: str, limit: int | None) -> str:
    if limit is None or len(item) <= limit:
        return item
    return item[: limit - 1] + "…"


def _fence_for(items: list[str]) -> str:
    longest = max((len(run) for item in items for run in re.findall(r"`+", item)), default=0)
    return "`" * max(3, longest + 1)


def _tail(omitted: int) -> str:
    return f"… {omitted} more not shown — the full list is in the run's gate_decision.json"


def _size(lines: list[str]) -> int:
    return len("\n".join(lines))


def render_section(
    report: dict[str, Any],
    *,
    heading: str,
    max_items: int | None = None,
    max_item_chars: int | None = None,
    max_chars: int | None = None,
) -> list[str]:
    """Markdown lines listing the missing items; ``[]`` when nothing is missing.

    Each kind's items sit in one backtick fence longer than any backtick run
    they contain, so item text can't alter the surrounding markdown. Items are
    added whole; the section never ends inside a fence, and anything left out
    is counted in a final tail line.
    """
    if not has_missing(report):
        return []
    total_items = sum(len(report[kind]["not_found"]) for kind, _ in _KINDS)
    # The tail follows a closing fence and a blank line: two newlines.
    reserve = len(_tail(total_items)) + 2
    lines = [heading, ""]
    shown = 0
    stopped = False
    for kind, label in _KINDS:
        items = report[kind]["not_found"]
        if not items or stopped:
            continue
        capped = [_truncate(i, max_item_chars) for i in items[:max_items]]
        fence = _fence_for(capped)
        block = [f"**{label} ({len(items)} of {report[kind]['baseline_total']})**", fence]
        added: list[str] = []
        for item in capped:
            if max_chars is not None and (
                _size(lines + block + added + [item, fence]) + reserve > max_chars
            ):
                stopped = True
                break
            added.append(item)
        if not added:
            stopped = True
            continue
        lines += block + added + [fence, ""]
        shown += len(added)
    omitted = total_items - shown
    if omitted:
        lines.append(_tail(omitted))
    elif lines[-1] == "":
        lines.pop()
    return lines
