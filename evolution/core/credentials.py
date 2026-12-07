"""Credential-shaped strings, matched by exact key formats only.

Deliberately stricter than the import-path scrubber in ``external_importers``
(which also flags env-var names and ``password=`` assignments): this one gates
evolved skill and tool text, where docs legitimately show placeholders, so it
matches real key shapes and nothing looser. Keys split across lines or encoded
(e.g. base64) are not detected.
"""

from __future__ import annotations

import re

_LEFT = r"(?<![A-Za-z0-9_-])"
_RIGHT = r"(?![A-Za-z0-9_-])"

# Order matters: provider-specific shapes run first and mask what they match,
# so one key is counted once under its most specific kind.
CREDENTIAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("anthropic", re.compile(_LEFT + r"sk-ant-(?:api|admin)\d{2}-[A-Za-z0-9_-]{80,}" + _RIGHT)),
    ("openrouter", re.compile(_LEFT + r"sk-or-v1-[0-9a-f]{64}" + _RIGHT)),
    ("openai_project", re.compile(_LEFT + r"sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,}" + _RIGHT)),
    ("openai_legacy", re.compile(_LEFT + r"sk-[A-Za-z0-9]{48}" + _RIGHT)),
    ("github", re.compile(_LEFT + r"(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{82})" + _RIGHT)),
    ("slack", re.compile(
        _LEFT + r"(?:xox[bp]-\d{6,}-\d{6,}-[A-Za-z0-9]{20,}|xapp-\d-[A-Z0-9]{8,}-\d{6,}-[a-f0-9]{32,})" + _RIGHT)),
    ("aws_access_key", re.compile(_LEFT + r"AKIA[0-9A-Z]{16}" + _RIGHT)),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----")),
]


def find_credentials(text: str) -> set[tuple[str, str]]:
    """``(kind, token)`` for every credential-shaped string in ``text``."""
    found: set[tuple[str, str]] = set()
    work = text
    for kind, pattern in CREDENTIAL_PATTERNS:
        for match in pattern.finditer(work):
            found.add((kind, match.group(0)))
        work = pattern.sub(lambda m: " " * len(m.group(0)), work)
    return found
