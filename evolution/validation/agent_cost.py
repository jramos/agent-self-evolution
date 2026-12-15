"""Validate an agent run's reported usage counters and price them via litellm.

Counters and reported dollar values enter a runner's state only through
``read_count`` / ``read_usd``: a string, boolean, negative or non-finite value
is ``INVALID`` rather than coerced, so no garbage reaches a sum, a comparison
or the cost ledger. ``price_agent_tokens`` prices a validated reading with its
cache reads and writes included.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Final

import litellm

logger = logging.getLogger(__name__)

_COUNTERS = (
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "reasoning_tokens",
)

_WARNED: set[str] = set()


class _Invalid:
    __slots__ = ()

    def __repr__(self) -> str:
        return "INVALID"


INVALID: Final = _Invalid()


def read_count(value: object) -> int | None | _Invalid:
    """A non-negative ``int`` (never a ``bool``), ``None`` when unreported, else ``INVALID``."""
    if value is None:
        return None
    if type(value) is int and value >= 0:
        return value
    return INVALID


def read_usd(value: object) -> float | None | _Invalid:
    """A finite, non-negative dollar value, ``None`` when unreported, else ``INVALID``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return INVALID
    try:
        usd = float(value)
    except OverflowError:
        return INVALID
    return usd if math.isfinite(usd) and usd >= 0 else INVALID


def _warn_once(field: str, message: str, value: object) -> None:
    if field in _WARNED:
        return
    _WARNED.add(field)
    logger.warning(message, field, value)


def _warn_unpriced(model: str) -> None:
    key = f"model:{model}"
    if key in _WARNED:
        return
    _WARNED.add(key)
    logger.warning("could not price agent usage for model %r; that usage is left unpriced", model)


def warn_invalid_usd(field: str, value: object) -> None:
    """Log, once per process per field, a reported dollar value treated as unreported."""
    _warn_once(field, "invalid agent reported cost %s=%r; ignored", value)


@dataclass(frozen=True)
class UsageReading:
    """One priced unit's validated counters.

    ``reasoning_tokens`` is a subset of ``output_tokens``, so it is carried but
    never priced or totalled. ``reported`` names the counters whose raw value
    was present (``0`` included), which tells a reported zero from a missing one.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    invalid: bool = False
    reported: frozenset[str] = frozenset()

    @classmethod
    def from_counts(cls, **raw: object) -> UsageReading:
        unknown = set(raw) - set(_COUNTERS)
        if unknown:
            raise TypeError(f"unknown usage counters: {sorted(unknown)}")
        counts: dict[str, int] = {}
        reported: set[str] = set()
        invalid = False
        for name, value in raw.items():
            count = read_count(value)
            if count is None:
                continue
            reported.add(name)
            if isinstance(count, _Invalid):
                invalid = True
                _warn_once(
                    name, "invalid agent usage counter %s=%r; that usage is left unpriced", value,
                )
                continue
            counts[name] = count
        return cls(**counts, invalid=invalid, reported=frozenset(reported))

    def total(self) -> int:
        return (self.input_tokens + self.output_tokens
                + self.cache_read_tokens + self.cache_write_tokens)

    def as_tokens(self, *, reported_only: bool = False) -> dict[str, int]:
        if reported_only:
            keys = [k for k in _COUNTERS if k in self.reported]
        else:
            keys = [k for k in _COUNTERS
                    if k != "reasoning_tokens" or k in self.reported]
        return {k: getattr(self, k) for k in keys}

    def __add__(self, other: UsageReading) -> UsageReading:
        if not isinstance(other, UsageReading):
            return NotImplemented
        return UsageReading(
            **{k: getattr(self, k) + getattr(other, k) for k in _COUNTERS},
            invalid=self.invalid or other.invalid,
            reported=self.reported | other.reported,
        )


def price_agent_tokens(model: str | None, reading: UsageReading) -> float | None:
    """Price a validated reading via litellm, or ``None`` when it can't be priced.

    litellm expects ``prompt_tokens`` to include cache tokens and subtracts each
    cache bucket it is given, pricing that bucket at its own rate. A bucket is
    passed only when the model has a price for it: litellm prices an unpriced
    bucket at $0, while leaving it inside ``prompt_tokens`` prices it at the
    input rate. A $0, negative or non-finite result is a pricing gap, not a free
    run, so it returns ``None``, with one warning per model per process.
    """
    if reading.invalid or not model or reading.total() == 0:
        return None
    try:
        info = litellm.get_model_info(model) or {}
    except Exception:  # noqa: BLE001 — litellm raises widely for unknown models
        info = {}
    buckets: dict[str, int] = {}
    if reading.cache_read_tokens and info.get("cache_read_input_token_cost") is not None:
        buckets["cache_read_input_tokens"] = reading.cache_read_tokens
    if reading.cache_write_tokens and info.get("cache_creation_input_token_cost") is not None:
        buckets["cache_creation_input_tokens"] = reading.cache_write_tokens
    try:
        prompt_usd, completion_usd = litellm.cost_per_token(
            model=model,
            prompt_tokens=(reading.input_tokens + reading.cache_read_tokens
                           + reading.cache_write_tokens),
            completion_tokens=reading.output_tokens,
            **buckets,
        )
        total = prompt_usd + completion_usd
        priced = (all(math.isfinite(v) for v in (prompt_usd, completion_usd, total))
                  and prompt_usd >= 0 and completion_usd >= 0 and total > 0)
    except Exception:  # noqa: BLE001 — litellm raises widely for unknown models
        priced = False
    if not priced:
        _warn_unpriced(model)
        return None
    return float(total)
