"""Projection of Hermes structured message content to plain text."""

from __future__ import annotations

import json

HERMES_CONTENT_JSON_PREFIX = "\x00json:"
TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})


def hermes_content_text(content: object) -> tuple[str | None, bool]:
    """Return ``(text, had_non_text)`` for a stored Hermes message content value.

    A string without the envelope prefix is returned unchanged. An envelope is
    decoded once; its text parts are joined with newlines and every other part,
    including a malformed one, sets ``had_non_text``. An envelope that does not
    decode as JSON gives ``(None, False)``. Otherwise ``text`` is ``None`` when
    nothing textual survives or the value is not text at all.
    """
    if isinstance(content, str):
        if not content.startswith(HERMES_CONTENT_JSON_PREFIX):
            return content, False
        try:
            decoded = json.loads(content[len(HERMES_CONTENT_JSON_PREFIX):])
        except (ValueError, RecursionError):
            return None, False
        if isinstance(decoded, dict):
            decoded = [decoded]
    else:
        decoded = content
    if isinstance(decoded, str):
        return decoded, False
    if not isinstance(decoded, list):
        return None, False

    texts: list[str] = []
    had_non_text = False
    for part in decoded:
        if isinstance(part, str):
            text = part.strip()
        elif (
            isinstance(part, dict)
            and part.get("type") in TEXT_PART_TYPES
            and isinstance(part.get("text"), str)
        ):
            text = part["text"].strip()
        else:
            had_non_text = True
            continue
        if text:
            texts.append(text)
    return "\n".join(texts) or None, had_non_text


def mined_turn_text(role: str, content: object) -> str | None:
    """Text a mined turn should carry, or ``None`` when ``content`` is not text-like.

    A user turn with any non-text or malformed part, or an undecodable envelope,
    is blanked so it is not mined as a prompt; an assistant turn keeps its text.
    """
    if not isinstance(content, (str, list)):
        return None
    text, had_non_text = hermes_content_text(content)
    if role == "user" and (had_non_text or text is None):
        return ""
    return text or ""
