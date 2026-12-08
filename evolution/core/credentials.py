"""Credential-shaped strings, matched by fixed provider prefixes and length floors.

Deliberately stricter than the import-path scrubber in ``external_importers``
(which also flags env-var names and ``password=`` assignments): this one gates
evolved skill and tool text, where docs legitimately show placeholders, so it
matches real key shapes and nothing looser. A private key needs its base64
body, not just the ``BEGIN`` line, and AWS's documented ``…EXAMPLE`` key is not
a credential. Keys split across lines or encoded (base64, percent-encoding,
escape sequences) are not detected.
"""

from __future__ import annotations

import re

# A key may follow a ``-`` only when that ``-`` doesn't itself follow a word
# character: ``${VAR:-sk-…}`` is a key, ``foo-sk-…`` is not.
_LEFT = r"(?<![A-Za-z0-9_])(?<![A-Za-z0-9_]-)"
_RIGHT = r"(?![A-Za-z0-9_-])"

_PEM = (
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"
    r"\s+(?:[A-Za-z-]+:[^\n]*\n\s*)*"
    r"[A-Za-z0-9+/=]{16,}(?:\s+[A-Za-z0-9+/=]{16,})*"
)

# Provider-specific shapes run first and mask what they match, so a key is
# counted once even if a later, broader shape would also match it.
CREDENTIAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("anthropic", re.compile(_LEFT + r"sk-ant-(?:api|admin|oat|ort|sid)\d{2}-[A-Za-z0-9_-]{80,}" + _RIGHT)),
    ("openrouter", re.compile(_LEFT + r"sk-or-v1-[0-9a-f]{64}" + _RIGHT)),
    ("openai_project", re.compile(_LEFT + r"sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,}" + _RIGHT)),
    ("openai_legacy", re.compile(_LEFT + r"sk-[A-Za-z0-9]{48}" + _RIGHT)),
    ("github", re.compile(_LEFT + r"(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{82})" + _RIGHT)),
    ("slack", re.compile(_LEFT + (
        r"(?:xoxp-\d+-\d+-\d+-[a-f0-9]{32}"
        r"|xox[bp]-\d{6,}-\d{6,}-[A-Za-z0-9]{20,}"
        r"|xapp-\d-[A-Z0-9]{8,}-\d{6,}-[a-f0-9]{32,})"
    ) + _RIGHT)),
    ("aws_access_key", re.compile(_LEFT + r"AKIA(?![0-9A-Z]{9}EXAMPLE)[0-9A-Z]{16}" + _RIGHT)),
    ("private_key", re.compile(_PEM)),
]


def _scan(text: str) -> list[tuple[str, str, int, int]]:
    """``(kind, token, start, end)`` per match; whitespace is dropped from the
    token so a re-wrapped private key compares equal to the original."""
    hits: list[tuple[str, str, int, int]] = []
    work = text
    for kind, pattern in CREDENTIAL_PATTERNS:
        for match in pattern.finditer(work):
            hits.append((kind, "".join(match.group(0).split()), match.start(), match.end()))
        work = pattern.sub(lambda m: " " * len(m.group(0)), work)
    return hits


def find_credentials(text: str) -> set[tuple[str, str]]:
    """``(kind, token)`` for every credential-shaped string in ``text``."""
    return {(kind, token) for kind, token, _, _ in _scan(text)}


def redact_new_credentials(candidate: str, baseline: str) -> str:
    """``candidate`` with each credential the baseline lacks replaced by
    ``[REDACTED:<kind>]``, for writing a rejected candidate to disk."""
    known = {token for _, token in find_credentials(baseline)}
    out = candidate
    for kind, token, start, end in sorted(_scan(candidate), key=lambda hit: hit[2], reverse=True):
        if token not in known:
            out = out[:start] + f"[REDACTED:{kind}]" + out[end:]
    return out
