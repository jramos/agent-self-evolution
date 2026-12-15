"""JSON decoding that refuses an object with a repeated key."""

from __future__ import annotations

import json
from typing import Any


class DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(f"duplicate key {key!r}")
        self.key = key


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DuplicateKeyError(key)
        out[key] = value
    return out


def loads_unique(text: str) -> Any:
    """``json.loads`` that raises ``DuplicateKeyError`` instead of keeping the last of two equal keys."""
    return json.loads(text, object_pairs_hook=_reject_duplicates)
