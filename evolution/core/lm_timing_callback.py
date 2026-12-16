"""LM-call observability: timing + heartbeat warnings + per-attempt failures
plus cache-aware token + cost accounting.

Surfaces LM-call latency, mid-call heartbeats on stalls, and per-attempt
failures (which DSPy's BaseCallback hides behind tenacity retries).
Required for diagnosing OpenAI capacity degradation, GEPA reflection-LM
stalls, and silent retry behavior — without this, hung calls are
indistinguishable from "still optimizing" until hours pass.

Three surfaces:

1. `LMTimingCallback` — DSPy `BaseCallback` registered globally via
   `dspy.configure(callbacks=[...])`. Logs every LM call's start/end
   with model + duration. Heartbeat warnings fire at 60s/180s/300s/600s
   for any call that hasn't returned (60s = DEBUG since cold-cache calls
   commonly cross it; 180s+ = WARNING).
2. `register_litellm_failure_callback()` — installs `_log_litellm_failure`
   into `litellm.failure_callback` so each retry attempt is logged
   (BaseCallback only fires once per logical call, hiding retries).
   Idempotent + lock-guarded against TOCTOU on concurrent imports.
3. `CostLedger` + `register_litellm_cost_callback()` — aggregates per-model
   token + cost totals, including
   `usage.prompt_tokens_details.cached_tokens`. Cost dollars come from
   `litellm.completion_cost(completion_response=...)`, which honors
   OpenAI's cache_read_input_token_cost. A dspy LM call is recorded by the
   `BaseLM` guard from the raw response, in the calling thread, before the
   call returns (the DSPy `on_lm_end` callback only sees parsed text). The
   litellm success callback covers direct litellm calls made outside dspy.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import ipaddress
import logging
import math
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Optional

import litellm
from dspy.utils.callback import BaseCallback

from evolution.core.lm_integrity import (
    ARMS,
    COST_STATUSES,
    JUDGE_NAMES,
    ROLE_CONSEQUENCES,
    SCORE_CLASSES,
    UNREPORTED,
    UNSCOPED,
    CostStatus,
    ResponseFacts,
    active_scope,
    mark_guard_installed,
    response_facts,
    same_model,
)

logger = logging.getLogger(__name__)

# 60s tier intentionally DEBUG: cold-cache calls (e.g., gpt-5-mini reasoning
# on first call of a run) commonly cross 60s legitimately. WARNING here
# would train the user to ignore heartbeats. 180s+ are real-stall territory.
_HEARTBEAT_TIERS: tuple[tuple[int, int], ...] = (
    (60, logging.DEBUG),
    (180, logging.WARNING),
    (300, logging.WARNING),
    (600, logging.WARNING),
)


class CostCeilingExceeded(BaseException):
    """Cumulative LM cost exceeded the ceiling set by ``--max-total-cost-usd``
    / ``--max-cost-usd``, or (with ``reason="unpriced_model"``) the armed
    ceiling met a remote model it cannot price.

    Inherits from ``BaseException`` so routine ``except Exception:`` in
    litellm callbacks, DSPy callbacks, and ``dspy.Evaluate``'s per-call
    error swallower can't absorb the abort.
    """

    def __init__(
        self,
        total_usd: float,
        ceiling_usd: float,
        *,
        reason: str = "cost_ceiling_exceeded",
        model: str | None = None,
    ):
        self.total_usd = total_usd
        self.ceiling_usd = ceiling_usd
        self.reason = reason
        self.model = model
        if reason == "unpriced_model":
            message = (
                f"model '{model}' has no litellm price, so the ${ceiling_usd:.4f} "
                "cost ceiling cannot meter it — aborting (pass "
                "--allow-unpriced-models to run it unmetered)"
            )
        else:
            message = f"cost ${total_usd:.4f} exceeded ceiling ${ceiling_usd:.4f} — aborting"
        super().__init__(message)


class UnpricedModelRefused(Exception):
    """A cost ceiling is armed but litellm cannot price some remote models
    the run would call, so the ceiling could not meter them."""

    def __init__(self, models: list[str], ceiling_usd: float):
        self.models = models
        self.ceiling_usd = ceiling_usd
        super().__init__(
            f"A ${ceiling_usd:.4f} cost ceiling is set, but litellm has no price "
            f"for: {', '.join(models)}. Their calls would not count toward the "
            "ceiling. Use a priced model, or pass --allow-unpriced-models to run "
            "them unmetered."
        )


def is_local_endpoint(api_base: str | None) -> bool:
    """Whether ``api_base`` points at this machine or a private network:
    ``localhost``, or a loopback, private or link-local IP literal.

    Nothing is resolved, so any hostname other than ``localhost`` (including
    private DNS names such as ``gpu.internal``) is treated as remote.
    Unspecified addresses (``0.0.0.0``, ``::``) are bind addresses, not
    endpoints, so they are remote too.
    """
    if not api_base:
        return False
    try:
        host = urllib.parse.urlsplit(api_base if "//" in api_base else "//" + api_base).hostname
    except ValueError:
        return False
    if host is None:
        return False
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(urllib.parse.unquote(host))
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_unspecified:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


class LMTimingCallback(BaseCallback):
    """Log every dspy.LM call with timing + tiered heartbeat warnings."""

    def __init__(
        self,
        timer_factory: Callable[..., threading.Timer] = threading.Timer,
    ) -> None:
        # Injectable so tests can use a FakeTimer.advance(seconds) double
        # instead of monkeypatching intervals + time.sleep (flaky on slow CI).
        self._timer_factory = timer_factory
        self._inflight: dict[str, tuple[float, str, list[Any]]] = {}
        self._lock = threading.Lock()
        self._call_seq = 0

    def on_lm_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        model = getattr(instance, "model", "<unknown>")
        with self._lock:
            self._call_seq += 1
            seq = self._call_seq
        prompt_chars = sum(
            len(str(m.get("content", ""))) for m in (inputs.get("messages") or [])
        )
        logger.info(
            "[LM #%d start] model=%s call_id=%s prompt_chars=%d",
            seq, model, call_id[:8], prompt_chars,
        )
        timers: list[Any] = []
        for interval, level in _HEARTBEAT_TIERS:
            t = self._timer_factory(
                interval,
                self._emit_heartbeat,
                args=(call_id, seq, model, interval, level),
            )
            t.daemon = True
            t.start()
            timers.append(t)
        with self._lock:
            self._inflight[call_id] = (time.time(), model, timers)

    def on_lm_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: Exception | None = None,
    ) -> None:
        with self._lock:
            entry = self._inflight.pop(call_id, None)
        if entry is None:
            return
        start, model, timers = entry
        for t in timers:
            t.cancel()
        duration = time.time() - start
        if exception is not None:
            logger.warning(
                "[LM end EXC] model=%s call_id=%s duration=%.1fs exception=%s",
                model, call_id[:8], duration, type(exception).__name__,
            )
        else:
            level = logging.WARNING if duration > 30 else logging.INFO
            logger.log(
                level,
                "[LM end] model=%s call_id=%s duration=%.1fs",
                model, call_id[:8], duration,
            )

    def _emit_heartbeat(
        self,
        call_id: str,
        seq: int,
        model: str,
        elapsed: int,
        level: int,
    ) -> None:
        with self._lock:
            still_inflight = call_id in self._inflight
        if still_inflight:
            logger.log(
                level,
                "[LM #%d HEARTBEAT] model=%s call_id=%s still running after %ds",
                seq, model, call_id[:8], elapsed,
            )


def _log_litellm_failure(kwargs, exception, start_time, end_time) -> None:
    """litellm failure_callback fires once per failed *attempt* (not per
    logical call), exposing intermediate retries that BaseCallback hides
    behind a single `on_lm_end`. Without this, a 5×60s retry loop on a
    flaky API looks like a single 5-minute LM call.

    Also sets the mid-run auth-abort sentinel on the cost ledger when the
    exception is auth-shaped, so the next BaseLM.__call__ raises
    HermesProviderError. Defense-in-depth for credentials that go bad
    after preflight passed.
    """
    model = kwargs.get("model", "<unknown>")
    duration = (end_time - start_time).total_seconds() if end_time else -1.0
    logger.warning(
        "[litellm RETRY/FAIL] model=%s duration=%.1fs exception=%s: %s",
        model, duration, type(exception).__name__, str(exception)[:200],
    )

    # Local import — auth_check pulls in litellm + hermes_provider which
    # are heavy; only worth the cost when we actually hit a failure.
    from evolution.core.auth_check import is_auth_error

    if is_auth_error(exception):
        COST_LEDGER._set_auth_abort(
            f"Authentication failed mid-run for model '{model}': "
            f"{type(exception).__name__}: {str(exception)[:200]}\n"
            "The credential may have expired during the run. Run "
            "`hermes auth` (or set the appropriate provider env var) and "
            "re-run."
        )


_register_lock = threading.Lock()


def register_litellm_failure_callback() -> None:
    """Install `_log_litellm_failure` into `litellm.failure_callback`,
    idempotently. Lock-guarded against TOCTOU on concurrent first-call
    (the dedup check + append must be atomic).

    Call this once per `evolve()` invocation rather than at import time
    so test isolation isn't compromised by module-level mutation of a
    third-party global.
    """
    with _register_lock:
        callbacks = litellm.failure_callback or []
        if _log_litellm_failure not in callbacks:
            litellm.failure_callback = callbacks + [_log_litellm_failure]


@dataclass
class _ModelCostRow:
    tokens_in_uncached: int = 0
    tokens_in_cached: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    cost_uncaptured_calls: int = 0
    malformed_usage_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        prompt_total = self.tokens_in_uncached + self.tokens_in_cached
        return {
            "tokens_in_uncached": self.tokens_in_uncached,
            "tokens_in_cached": self.tokens_in_cached,
            "tokens_out": self.tokens_out,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "calls": self.calls,
            "cost_uncaptured_calls": self.cost_uncaptured_calls,
            "malformed_usage_calls": self.malformed_usage_calls,
            "cache_hit_rate": (
                self.tokens_in_cached / prompt_total if prompt_total > 0 else 0.0
            ),
        }


def _log_incomplete(
    role_key: str, model: str, facts: ResponseFacts, max_output_tokens: int | None
) -> None:
    if role_key in ROLE_CONSEQUENCES and role_key != UNSCOPED:
        consequence = f"if this is the call's final response, {ROLE_CONSEQUENCES[role_key]}"
    else:
        consequence = f"outside a role scope it is {ROLE_CONSEQUENCES[UNSCOPED]}"
    logger.warning(
        "%s LM output %s (%s) from model '%s' (max_output_tokens=%s); %s",
        role_key, facts.state, facts.reason, model, max_output_tokens, consequence,
    )


@dataclass
class _IntegrityRow:
    responses: int = 0
    cache_hits: int = 0
    truncated: int = 0
    unknown_completion: int = 0
    unknown_reasons: dict[str, int] = field(default_factory=dict)
    max_output_tokens: set[int | None] = field(default_factory=set)
    served_models: dict[str, int] = field(default_factory=dict)
    served_model_mismatch: int = 0
    cost_status: dict[str, int] = field(
        default_factory=lambda: {"priced": 0, "unpriced": 0, "malformed_usage": 0}
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "responses": self.responses,
            "cache_hits": self.cache_hits,
            "truncated": self.truncated,
            "unknown_completion": self.unknown_completion,
            "unknown_reasons": dict(self.unknown_reasons),
            "max_output_tokens": sorted(
                self.max_output_tokens, key=lambda v: (v is not None, v or 0)
            ),
            "served_models": dict(self.served_models),
            "served_model_mismatch": self.served_model_mismatch,
            "cost_status": dict(self.cost_status),
        }


JUDGE_SCORE_WARN_CAP = 3


@dataclass
class _JudgeScoreRow:
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SCORE_CLASSES, 0))

    def to_dict(self) -> dict[str, int]:
        return {"n_scores": sum(self.counts.values()), **self.counts}


class CostLedger:
    """Per-model token + cost aggregator, fed by the ``BaseLM`` guard (dspy LM
    calls) and the litellm success callback (direct litellm calls).

    Cost dollars come from `litellm.completion_cost(...)` — that helper
    honors `cache_read_input_token_cost` for OpenAI, so we don't maintain
    a parallel price table that would drift with each litellm release.
    Token counts are captured separately so we can report cache-hit rate
    as a diagnostic; a hit-rate that drops near zero mid-campaign signals
    that a prompt change has busted the cache.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_model: dict[str, _ModelCostRow] = {}
        self._ceiling_usd: Optional[float] = None
        self._abort_requested: bool = False
        self._abort_reason: str = "cost_ceiling_exceeded"
        self._abort_model: Optional[str] = None
        self._allow_unpriced: bool = True
        # Mid-run auth-abort sentinel: when a litellm.failure_callback
        # observes an auth-shaped exception, it sets this. The patched
        # BaseLM.__call__ checks it and raises HermesProviderError so the
        # next worker abort propagates past dspy.Evaluate's `except
        # Exception` swallower (HermesProviderError is BaseException-derived).
        self._auth_abort_message: Optional[str] = None
        self._agent_cost_usd: float = 0.0
        self._n_agent_runs: int = 0
        self._n_cost_uncaptured: int = 0
        self._n_lm_cost_uncaptured: int = 0
        self._n_lm_malformed_usage: int = 0
        self._warned_unpriced: set[str] = set()
        self._warned_malformed: set[str] = set()
        self._generation: int = 0
        self._inflight: int = 0
        self._n_stale_records_dropped: int = 0
        self._integrity: dict[str, dict[str, _IntegrityRow]] = {}
        self._warned_incomplete: set[tuple[str, str, str]] = set()
        self._warned_mismatch: set[tuple[str, str]] = set()
        self._judge_scores: dict[str, dict[str, _JudgeScoreRow]] = {}
        self._warned_judge_scores: dict[tuple[str, str], int] = {}

    @property
    def generation(self) -> int:
        """The current run generation; ``reset()`` starts a new one."""
        with self._lock:
            return self._generation

    def _call_started(self) -> int:
        with self._lock:
            self._inflight += 1
            return self._generation

    def _call_finished(self) -> None:
        with self._lock:
            self._inflight -= 1

    def reset(self) -> None:
        # Must also clear the abort flags — the cost + failure callbacks
        # are registered process-globally, so a stale flag from a prior
        # run would abort the next run's first LM call.
        # _inflight is deliberately kept: calls still running belong to the
        # previous generation and decrement it when they finish.
        with self._lock:
            self._by_model.clear()
            self._ceiling_usd = None
            self._abort_requested = False
            self._abort_reason = "cost_ceiling_exceeded"
            self._abort_model = None
            self._allow_unpriced = True
            self._auth_abort_message = None
            self._agent_cost_usd = 0.0
            self._n_agent_runs = 0
            self._n_cost_uncaptured = 0
            self._n_lm_cost_uncaptured = 0
            self._n_lm_malformed_usage = 0
            self._warned_unpriced.clear()
            self._warned_malformed.clear()
            self._n_stale_records_dropped = 0
            self._integrity.clear()
            self._warned_incomplete.clear()
            self._warned_mismatch.clear()
            self._judge_scores.clear()
            self._warned_judge_scores.clear()
            self._generation += 1
            inflight = self._inflight
        if inflight > 0:
            logger.warning(
                "cost ledger reset with %d LM call(s) in flight; their cost will "
                "be dropped (overlapping runs in one process are unsupported)",
                inflight,
            )

    def _set_auth_abort(self, message: str) -> None:
        """Set the auth-abort sentinel. First message wins — the original
        failure is the actionable one; subsequent failures are usually
        downstream effects of the same bad credential.
        """
        with self._lock:
            if self._auth_abort_message is None:
                self._auth_abort_message = message

    def get_auth_abort_message(self) -> Optional[str]:
        """If a mid-run auth abort is pending, return its message;
        otherwise None. The flag is not cleared by reading — every LM
        call after the abort will keep raising until ``reset()``.
        """
        with self._lock:
            return self._auth_abort_message

    def set_ceiling(self, usd: Optional[float]) -> None:
        """Set the total-cost ceiling in USD. ``None`` disables. After the
        ceiling is exceeded, the next LM call raises ``CostCeilingExceeded``
        from the ``BaseLM`` guard.
        """
        with self._lock:
            self._ceiling_usd = usd

    def set_allow_unpriced(self, allow: bool) -> None:
        """Whether an armed ceiling tolerates calls to remote models litellm
        cannot price. When ``False``, the first such call trips the abort with
        reason ``"unpriced_model"``. Calls to a local endpoint never trip it.
        """
        with self._lock:
            self._allow_unpriced = allow

    def _combined_total(self) -> float:
        """In-process LM cost + agent-side cost. Must be called under _lock."""
        return sum(r.cost_usd for r in self._by_model.values()) + self._agent_cost_usd

    def record(
        self,
        *,
        model: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        cost_usd: float | None,
        cost_status: CostStatus | None = None,
        generation: int | None = None,
        local_endpoint: bool = False,
    ) -> None:
        """Record one in-process LM call.

        ``cost_status`` defaults to ``"priced"`` when ``cost_usd`` is set and
        ``"unpriced"`` otherwise; an explicit status must agree with
        ``cost_usd`` (set iff ``"priced"``) or ``ValueError`` is raised.

        ``"unpriced"`` means the call happened but litellm has no price for
        the model: tokens and the call still count, nothing is added to the
        total, and the call is tallied as uncaptured (the recorded total
        becomes a lower bound). The first such call per model logs a warning.
        With a ceiling armed and unpriced models disallowed, such a call trips
        the abort unless ``local_endpoint`` says it went to a local server.

        ``"malformed_usage"`` means the response's usage could not be trusted
        for pricing: the call counts, adds nothing to the total, is tallied as
        malformed (the recorded total becomes a lower bound) and warns once
        per model. It never trips the unpriced-model abort.

        ``generation`` is the run generation the call started in; a record
        from an earlier generation is dropped and counted as stale. ``None``
        records into the current generation.
        """
        if cost_status is None:
            cost_status = "priced" if cost_usd is not None else "unpriced"
        elif cost_status not in ("priced", "unpriced", "malformed_usage"):
            raise ValueError(f"unknown cost_status {cost_status!r}")
        elif (cost_usd is not None) != (cost_status == "priced"):
            raise ValueError("cost_usd must be set iff cost_status == 'priced'")
        # Single critical section over the generation check, the dict insert
        # and the ceiling check, so a concurrent reset() can't land between
        # them and concurrent dspy.Evaluate threads can't observe a
        # half-updated row or read a stale total when setting the abort flag.
        with self._lock:
            stale = generation is not None and generation != self._generation
            if stale:
                self._n_stale_records_dropped += 1
            else:
                row = self._by_model.setdefault(model, _ModelCostRow())
                row.tokens_in_uncached += max(0, prompt_tokens - cached_tokens)
                row.tokens_in_cached += cached_tokens
                row.tokens_out += completion_tokens
                row.reasoning_tokens += reasoning_tokens
                row.calls += 1
                if cost_status == "malformed_usage":
                    row.malformed_usage_calls += 1
                    self._n_lm_malformed_usage += 1
                elif cost_usd is None:
                    row.cost_uncaptured_calls += 1
                    self._n_lm_cost_uncaptured += 1
                    if (
                        not local_endpoint
                        and not self._allow_unpriced
                        and self._ceiling_usd is not None
                        and not self._abort_requested
                    ):
                        self._abort_requested = True
                        self._abort_reason = "unpriced_model"
                        self._abort_model = model
                else:
                    row.cost_usd += cost_usd
                if self._ceiling_usd is not None and not self._abort_requested:
                    if self._combined_total() > self._ceiling_usd:
                        self._abort_requested = True
            should_warn = (
                not stale
                and cost_status == "unpriced"
                and model not in self._warned_unpriced
            )
            if should_warn:
                self._warned_unpriced.add(model)
            warn_malformed = (
                not stale
                and cost_status == "malformed_usage"
                and model not in self._warned_malformed
            )
            if warn_malformed:
                self._warned_malformed.add(model)
            ceiling = self._ceiling_usd
        if stale:
            logger.debug("dropped a cost record from an earlier run (model=%s)", model)
            return
        if warn_malformed:
            logger.warning(
                "model '%s' returned malformed usage; such calls are not priced "
                "and add nothing to the cost total (recorded total is a lower bound)",
                model,
            )
        if should_warn:
            if local_endpoint:
                logger.warning(
                    "model '%s' at a local endpoint has no litellm price; its calls "
                    "count as uncaptured and are treated as free",
                    model,
                )
            elif ceiling is None:
                logger.warning(
                    "model '%s' has no litellm price; its calls are not counted "
                    "toward the cost total (recorded total is a lower bound)",
                    model,
                )
            else:
                logger.warning(
                    "model '%s' has no litellm price; its calls are not counted "
                    "toward the cost total (recorded total is a lower bound); "
                    "the $%.4f cost ceiling cannot meter it",
                    model, ceiling,
                )

    def record_response_facts(
        self,
        *,
        role: str | None,
        model: str,
        facts: ResponseFacts,
        max_output_tokens: int | None,
        cache_hit: bool,
        local_endpoint: bool,
        generation: int | None,
        cost_status: CostStatus | None,
    ) -> None:
        """Record one in-process LM response's completion state, served model
        and effective output cap under ``role`` (``None`` records under
        ``"unscoped"``) and the requested ``model``.

        ``cost_status`` is ``None`` for a cache hit, which is not metered.
        A served model is a mismatch only at a remote endpoint and only when
        it is not ``model`` up to provider prefix, case and snapshot suffix.
        A record from an earlier ``generation`` is dropped. An unknown
        ``cost_status`` raises ``ValueError``.
        """
        if cost_status is not None and cost_status not in COST_STATUSES:
            raise ValueError(f"unknown cost_status {cost_status!r}")
        role_key = role if role is not None else UNSCOPED
        served = facts.served_model
        reported = isinstance(served, str) and bool(served)
        mismatch = reported and not local_endpoint and not same_model(model, served)
        with self._lock:
            if generation is not None and generation != self._generation:
                stale = True
            else:
                stale = False
                row = self._integrity.setdefault(role_key, {}).setdefault(
                    model, _IntegrityRow()
                )
                row.responses += 1
                if cache_hit:
                    row.cache_hits += 1
                if cost_status is not None:
                    row.cost_status[cost_status] += 1
                if facts.state == "truncated":
                    row.truncated += 1
                elif facts.state == "unknown":
                    row.unknown_completion += 1
                    row.unknown_reasons[facts.reason] = (
                        row.unknown_reasons.get(facts.reason, 0) + 1
                    )
                row.max_output_tokens.add(max_output_tokens)
                served_key = served if reported else UNREPORTED
                row.served_models[served_key] = row.served_models.get(served_key, 0) + 1
                if mismatch:
                    row.served_model_mismatch += 1
            incomplete_key = (role_key, model, facts.state)
            warn_incomplete = (
                not stale
                and facts.state != "complete"
                and incomplete_key not in self._warned_incomplete
            )
            if warn_incomplete:
                self._warned_incomplete.add(incomplete_key)
            warn_mismatch = (
                not stale and mismatch and (model, served) not in self._warned_mismatch
            )
            if warn_mismatch:
                self._warned_mismatch.add((model, served))
        if stale:
            logger.debug(
                "dropped an LM integrity record from an earlier run (model=%s)", model
            )
            return
        if warn_incomplete:
            _log_incomplete(role_key, model, facts, max_output_tokens)
        if warn_mismatch:
            logger.warning(
                "model '%s' was requested but '%s' served the call; recorded in "
                "lm_integrity.by_role.%s",
                model, served, role_key,
            )

    def warn_incomplete(
        self,
        *,
        role: str | None,
        model: str,
        facts: ResponseFacts,
        max_output_tokens: int | None,
    ) -> None:
        """Warn once per role, model and state about an incomplete response
        without recording it, for calls made while cost recording is off.
        Shares its once-only state with ``record_response_facts``.
        """
        if facts.state == "complete":
            return
        role_key = role if role is not None else UNSCOPED
        key = (role_key, model, facts.state)
        with self._lock:
            if key in self._warned_incomplete:
                return
            self._warned_incomplete.add(key)
        _log_incomplete(role_key, model, facts, max_output_tokens)

    def integrity_summary(self) -> dict[str, Any]:
        """Completion and served-model counters of in-process LM responses,
        per role and requested model.
        """
        with self._lock:
            by_role = {
                role: {model: row.to_dict() for model, row in rows.items()}
                for role, rows in self._integrity.items()
            }
        rows = [row for models in by_role.values() for row in models.values()]
        return {
            "n_truncated": sum(row["truncated"] for row in rows),
            "n_unknown_completion": sum(row["unknown_completion"] for row in rows),
            "n_served_model_mismatch": sum(row["served_model_mismatch"] for row in rows),
            "by_role": by_role,
        }

    def record_judge_score(
        self,
        *,
        judge: str,
        arm: str,
        cls: str,
        length: int,
        generation: int | None,
    ) -> None:
        """Count one judge score string of class ``cls`` under ``judge`` and
        ``arm``. Only the string's ``length`` is passed, so the string itself
        can reach neither the summary nor a log line.

        The first ``JUDGE_SCORE_WARN_CAP`` off-format strings per judge and
        class log a warning. A record from an earlier ``generation`` is
        dropped. An unknown judge, arm or class, or a ``length`` that is not a
        non-negative int, raises ``ValueError``.
        """
        if judge not in JUDGE_NAMES:
            raise ValueError(f"unknown judge; expected one of {JUDGE_NAMES}")
        if arm not in ARMS:
            raise ValueError(f"unknown judge arm; expected one of {ARMS}")
        if cls not in SCORE_CLASSES:
            raise ValueError(f"unknown score class; expected one of {SCORE_CLASSES}")
        if type(length) is not int or length < 0:
            raise ValueError("judge score length must be a non-negative int")
        with self._lock:
            stale = generation is not None and generation != self._generation
            warn = False
            if not stale:
                row = self._judge_scores.setdefault(judge, {}).setdefault(
                    arm, _JudgeScoreRow()
                )
                self._bump_judge_score(row, cls)
                if cls != "clean":
                    warned = self._warned_judge_scores.get((judge, cls), 0)
                    warn = warned < JUDGE_SCORE_WARN_CAP
                    if warn:
                        self._warned_judge_scores[(judge, cls)] = warned + 1
        if stale:
            logger.debug("dropped a judge score record from an earlier run (judge=%s)", judge)
            return
        if warn:
            logger.warning(
                "judge score off-format: judge=%s class=%s arm=%s length=%d; "
                "counted in judge_scores",
                judge, cls, arm, length,
            )

    def _bump_judge_score(self, row: _JudgeScoreRow, cls: str) -> None:
        """Add one to ``row``'s ``cls`` count. The caller holds ``_lock``."""
        row.counts[cls] += 1

    def judge_score_summary(self) -> dict[str, Any]:
        """Judge score string counts per judge, arm and class, judges and
        arms sorted, with their totals."""
        with self._lock:
            by_judge = {
                judge: {arm: arms[arm].to_dict() for arm in sorted(arms)}
                for judge, arms in sorted(self._judge_scores.items())
            }
        rows = [row for arms in by_judge.values() for row in arms.values()]
        by_class = {cls: sum(row[cls] for row in rows) for cls in SCORE_CLASSES}
        n_scores = sum(row["n_scores"] for row in rows)
        return {
            "n_scores": n_scores,
            "n_off_format": n_scores - by_class["clean"],
            "by_class": by_class,
            "by_judge": by_judge,
        }

    def record_agent_cost(self, usd: Optional[float], *, partial: bool = False) -> None:
        """Record cost from an agent run captured out-of-process by an agent runner.

        ``usd is None`` means the run completed but its cost is uncaptured: the
        run is counted and the uncaptured counter is incremented, but $0 is added
        toward the ceiling (the recorded total becomes a lower bound). A non-None
        ``usd`` — including a genuine ``0.0`` — is added to the agent total.
        ``partial=True`` with a non-None ``usd`` means some of the run's usage
        could not be priced: the known dollars are a lower bound, still added
        toward the ceiling, and the run is also counted as uncaptured.

        The producer passes ``usd=None`` only when nothing could be priced; a
        partial run (``partial=True``) has a non-None ``usd`` and is also counted
        uncaptured. After recording, the combined ceiling (in-process LM cost +
        agent cost) is re-checked and the abort flag set if exceeded.
        """
        with self._lock:
            self._n_agent_runs += 1
            if usd is None:
                self._n_cost_uncaptured += 1
            else:
                self._agent_cost_usd += usd
                if partial:
                    self._n_cost_uncaptured += 1
            if self._ceiling_usd is not None and not self._abort_requested:
                if self._combined_total() > self._ceiling_usd:
                    self._abort_requested = True

    def get_abort_state(self) -> Optional[tuple[float, float]]:
        """If a cost-ceiling abort is pending, return ``(total_usd,
        ceiling_usd)`` for the exception payload. Returns ``None``
        otherwise, including when the ceiling was disarmed after the trip.
        The flag is not cleared by reading — every LM call after the ceiling
        trip will keep aborting until ``reset()``.
        """
        with self._lock:
            if not self._abort_requested or self._ceiling_usd is None:
                return None
            return self._combined_total(), float(self._ceiling_usd)

    def abort_exception(self) -> CostCeilingExceeded | None:
        """The ``CostCeilingExceeded`` a pending abort should raise, carrying
        the reason and (for ``"unpriced_model"``) the model of the first trip;
        ``None`` when no abort is pending or the ceiling was disarmed after
        the trip.
        """
        with self._lock:
            if not self._abort_requested or self._ceiling_usd is None:
                return None
            total = self._combined_total()
            ceiling = float(self._ceiling_usd)
            reason = self._abort_reason
            model = self._abort_model
        return CostCeilingExceeded(total, ceiling, reason=reason, model=model)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            by_model = {model: row.to_dict() for model, row in self._by_model.items()}
            agent_cost_usd = self._agent_cost_usd
            n_agent_runs = self._n_agent_runs
            n_cost_uncaptured = self._n_cost_uncaptured
            n_lm_cost_uncaptured = self._n_lm_cost_uncaptured
            n_lm_malformed_usage = self._n_lm_malformed_usage
            n_stale_records_dropped = self._n_stale_records_dropped
        inprocess_total = sum(row["cost_usd"] for row in by_model.values())
        total_usd = round(inprocess_total, 6)
        total_cost_usd = round(inprocess_total + agent_cost_usd, 6)
        return {
            "total_usd": total_usd,
            "by_model": by_model,
            "agent_cost_usd": round(agent_cost_usd, 6),
            "n_agent_runs": n_agent_runs,
            "n_cost_uncaptured": n_cost_uncaptured,
            "n_lm_cost_uncaptured": n_lm_cost_uncaptured,
            "n_lm_malformed_usage": n_lm_malformed_usage,
            "n_stale_records_dropped": n_stale_records_dropped,
            "total_cost_usd": total_cost_usd,
        }


def uncaptured_cost_note(summary: dict[str, Any]) -> str | None:
    """One-line lower-bound note for a ``CostLedger.summary()``, or ``None``
    when every agent run and in-process LM call was priced and had valid
    usage.
    """
    n_calls = sum(r["calls"] for r in summary.get("by_model", {}).values())
    n_runs_uncaptured = summary.get("n_cost_uncaptured", 0)
    n_lm_uncaptured = summary.get("n_lm_cost_uncaptured", 0)
    n_malformed = summary.get("n_lm_malformed_usage", 0)
    parts: list[str] = []
    if n_runs_uncaptured > 0:
        parts.append(f"{n_runs_uncaptured} of {summary.get('n_agent_runs', 0)} agent runs")
    if n_lm_uncaptured > 0:
        parts.append(f"{n_lm_uncaptured} of {n_calls} in-process LM calls")
    clauses = [f"{' and '.join(parts)} had uncaptured cost"] if parts else []
    if n_malformed > 0:
        clauses.append(f"{n_malformed} of {n_calls} in-process LM calls had malformed usage")
    if not clauses:
        return None
    return f"{'; '.join(clauses)}; the recorded total is a lower bound."


# Module-level singleton so the litellm success callback (a free function,
# not a method) and the BaseLM guard record into one shared ledger. `evolve()`
# calls reset() at the start of each run; tests can construct their own
# CostLedger and bypass this.
COST_LEDGER = CostLedger()


class _Invalid:
    """Type of ``_INVALID``, the marker for a usage counter that is present
    but not a count."""


_INVALID = _Invalid()
_ABSENT = object()


def _counter(v: Any) -> int | None | _Invalid:
    """A usage counter as a token count: ``None`` when unreported, the count
    for a non-bool int >= 0 or a finite integral float >= 0, else ``_INVALID``.
    """
    if v is None:
        return None
    if isinstance(v, bool):
        return _INVALID
    if isinstance(v, int):
        return v if v >= 0 else _INVALID
    if isinstance(v, float) and math.isfinite(v) and v.is_integer() and v >= 0:
        return int(v)
    return _INVALID


def _usage_field(usage: Any, name: str, responses_name: str) -> Any:
    """``usage.<name>``, or the Responses API's ``usage.<responses_name>`` when
    the usage object has no chat-completions field of that name."""
    value = getattr(usage, name, _ABSENT)
    if value is _ABSENT:
        value = getattr(usage, responses_name, None)
    return value


def _extract_usage_fields(
    completion_response: Any,
) -> tuple[int, int, int, int, bool]:
    """Extract ``(prompt, cached, completion, reasoning, valid)`` from a
    response's usage.

    ``valid`` is False when any counter is invalid (see ``_counter``), when
    the prompt or completion count is unreported or there is no usage at all,
    or when more tokens are cached than prompted. An absent cache or
    reasoning detail is a valid 0, since many providers don't report it.
    Each returned count is the counter's value when it is valid, else 0; a
    cached count above the prompt count is the inconsistent one and is 0.
    """
    usage = getattr(completion_response, "usage", None)
    if usage is None:
        return 0, 0, 0, 0, False
    prompt = _counter(_usage_field(usage, "prompt_tokens", "input_tokens"))
    completion = _counter(_usage_field(usage, "completion_tokens", "output_tokens"))
    pdt = _usage_field(usage, "prompt_tokens_details", "input_tokens_details")
    cached = _counter(getattr(pdt, "cached_tokens", None)) if pdt is not None else None
    cdt = _usage_field(usage, "completion_tokens_details", "output_tokens_details")
    reasoning = (
        _counter(getattr(cdt, "reasoning_tokens", None)) if cdt is not None else None
    )
    counters = (prompt, cached, completion, reasoning)
    valid = (
        all(c is not _INVALID for c in counters)
        and prompt is not None
        and completion is not None
        and (cached or 0) <= prompt
    )
    prompt_t, cached_t, completion_t, reasoning_t = (
        c if isinstance(c, int) else 0 for c in counters
    )
    if isinstance(prompt, int) and cached_t > prompt:
        cached_t = 0
    return prompt_t, cached_t, completion_t, reasoning_t, valid


@dataclass(frozen=True)
class _CallContext:
    generation: int
    local_endpoint: bool = False


# Set for the duration of a guarded dspy LM call. litellm runs its success
# callbacks under a copy of the calling context, so the callback can tell a
# guarded call (already recorded) from a direct litellm call.
_CALL_CONTEXT: contextvars.ContextVar[_CallContext | None] = contextvars.ContextVar(
    "cost_ledger_call", default=None
)

# Whether a direct litellm call made in this context goes to a local
# endpoint. Read by the success callback under the copied calling context.
_DIRECT_CALL_LOCAL: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cost_ledger_direct_call_local", default=False
)

_COST_RECORDING: bool = False


def _ledger_key(lm: Any) -> str:
    """The ledger row key for ``lm``: the provider-stripped model name, the
    same name litellm hands its success callback as ``kwargs["model"]``.
    """
    try:
        return litellm.get_llm_provider(
            model=lm.model,
            api_base=(getattr(lm, "kwargs", None) or {}).get("api_base"),
        )[0]
    except Exception:  # noqa: BLE001 — litellm raises a wide range
        return str(lm.model)


def _effective_cap(lm: Any) -> int | None:
    """The output-token cap ``lm`` sends: ``max_tokens``, else
    ``max_completion_tokens`` (what dspy stores for reasoning models).
    """
    kwargs = getattr(lm, "kwargs", None) or {}
    for name in ("max_tokens", "max_completion_tokens"):
        value = kwargs.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _record_response(
    ledger: CostLedger,
    *,
    model: str,
    response: Any,
    generation: int | None,
    local_endpoint: bool = False,
) -> CostStatus:
    """Record one LM response's usage + cost into ``ledger``, log it, and
    return the cost status it recorded.

    Malformed usage is never handed to ``litellm.completion_cost``; a price
    that comes back negative or non-finite is malformed too.
    """
    prompt_t, cached_t, completion_t, reasoning_t, valid = _extract_usage_fields(response)
    cost: float | None = None
    status: CostStatus
    if not valid:
        status = "malformed_usage"
    else:
        try:
            cost = float(litellm.completion_cost(completion_response=response))
        except Exception as exc:  # noqa: BLE001 — litellm raises a wide range
            logger.debug(
                "litellm.completion_cost failed for model=%s: %s — recording as uncaptured",
                model, exc,
            )
            status = "unpriced"
        else:
            if math.isfinite(cost) and cost >= 0:
                status = "priced"
            else:
                logger.debug(
                    "litellm.completion_cost returned %r for model=%s — recording "
                    "as malformed usage", cost, model,
                )
                cost = None
                status = "malformed_usage"
    ledger.record(
        model=model,
        prompt_tokens=prompt_t,
        cached_tokens=cached_t,
        completion_tokens=completion_t,
        reasoning_tokens=reasoning_t,
        cost_usd=cost,
        cost_status=status,
        generation=generation,
        local_endpoint=local_endpoint,
    )
    logger.info(
        "[LM cost] model=%s tokens=%d+%d(cached=%d)→%d cost=%s",
        model, max(0, prompt_t - cached_t), cached_t, cached_t, completion_t,
        f"${cost:.6f}" if cost is not None else (
            "uncaptured" if status == "unpriced" else "malformed_usage"
        ),
    )
    return status


def _log_litellm_cost(
    kwargs: dict[str, Any],
    completion_response: Any,
    start_time: Any,
    end_time: Any,
    ledger: Optional[CostLedger] = None,
) -> None:
    """litellm success_callback: record a direct litellm call's usage + cost.

    Calls made through a dspy LM are recorded by the ``BaseLM`` guard and
    skipped here.
    """
    if _CALL_CONTEXT.get() is not None:
        return
    target_ledger = ledger if ledger is not None else COST_LEDGER
    _record_response(
        target_ledger,
        model=kwargs.get("model") or getattr(completion_response, "model", "<unknown>"),
        response=completion_response,
        generation=None,
        local_endpoint=_DIRECT_CALL_LOCAL.get(),
    )


@contextlib.contextmanager
def direct_call_endpoint(api_base: str | None) -> Iterator[None]:
    """Declare the endpoint of direct litellm calls made inside the block, so
    the cost callback exempts a local one from the unpriced-model policy.
    Without it a direct call counts as remote.
    """
    token = _DIRECT_CALL_LOCAL.set(is_local_endpoint(api_base))
    try:
        yield
    finally:
        _DIRECT_CALL_LOCAL.reset(token)


def register_litellm_cost_callback() -> None:
    """Turn on LM cost recording: install `_log_litellm_cost` into
    `litellm.success_callback` and enable the ``BaseLM`` guard's recording,
    idempotently. Lock-guarded against TOCTOU on concurrent first-call.

    Call this once per `evolve()` invocation alongside
    `register_litellm_failure_callback`. Both are scoped via the same
    module-level lock since they mutate sibling globals on the same
    library.
    """
    global _COST_RECORDING
    with _register_lock:
        _COST_RECORDING = True
        callbacks = litellm.success_callback or []
        if _log_litellm_cost not in callbacks:
            litellm.success_callback = callbacks + [_log_litellm_cost]


def unpriced_remote_models(models: Iterable[tuple[str, str | None]]) -> list[str]:
    """The models in ``(model, api_base)`` pairs that litellm cannot price,
    de-duplicated in first-seen order. Models at a local endpoint are skipped.
    """
    seen: set[str] = set()
    unpriced: list[str] = []
    for model, api_base in models:
        if is_local_endpoint(api_base) or model in seen:
            continue
        seen.add(model)
        try:
            litellm.cost_per_token(model=model, prompt_tokens=1, completion_tokens=1)
        except Exception:  # noqa: BLE001 — litellm raises a wide range for unmapped models
            unpriced.append(model)
    return unpriced


def enforce_unpriced_model_policy(
    models: Iterable[tuple[str, str | None]],
    *,
    ceiling_usd: float | None,
    allow_unpriced: bool,
    ledger: CostLedger | None = None,
) -> None:
    """Set the ledger's unpriced-model policy, then refuse the run up front
    when a ceiling is armed, unpriced models are disallowed, and some remote
    model in ``(model, api_base)`` pairs has no litellm price.

    Raises ``UnpricedModelRefused`` naming those models.
    """
    (ledger or COST_LEDGER).set_allow_unpriced(allow_unpriced)
    if ceiling_usd is not None and not allow_unpriced:
        unpriced = unpriced_remote_models(models)
        if unpriced:
            raise UnpricedModelRefused(unpriced, ceiling_usd)


def _raise_if_aborted() -> None:
    """Raise ``CostCeilingExceeded`` if the ceiling has tripped, else
    ``HermesProviderError`` if a mid-run auth abort is pending."""
    exc = COST_LEDGER.abort_exception()
    if exc is not None:
        raise exc
    # Mid-run auth-abort: HermesProviderError is BaseException-derived
    # so dspy.Evaluate's `except Exception` cannot swallow it — the
    # abort propagates out of the worker pool to the top-level CLI
    # catch.
    auth_msg = COST_LEDGER.get_auth_abort_message()
    if auth_msg is not None:
        from evolution.core.hermes_provider import HermesProviderError
        raise HermesProviderError(auth_msg)


@contextlib.contextmanager
def _guarded_call(lm: Any) -> Iterator[None]:
    """Count ``lm``'s call in flight and publish its run generation and
    endpoint locality in ``_CALL_CONTEXT`` until the call ends, however it
    ends.
    """
    local = is_local_endpoint((getattr(lm, "kwargs", None) or {}).get("api_base"))
    generation = COST_LEDGER._call_started()
    try:
        token = _CALL_CONTEXT.set(_CallContext(generation, local_endpoint=local))
        try:
            yield
        finally:
            _CALL_CONTEXT.reset(token)
    finally:
        COST_LEDGER._call_finished()


_ORIGINAL_CHECK_PARAMS: list[str] | None = None


def _verify_dspy_truncation_seam(lm_cls: type | None = None) -> None:
    """Raise ``RuntimeError`` unless ``lm_cls._check_truncation(self, results)``
    exists and both ``forward`` and ``aforward`` call it as
    ``self._check_truncation(results)``. ``lm_cls`` defaults to dspy's ``LM``.
    """
    import dspy

    if lm_cls is None:
        from dspy.clients.lm import LM

        lm_cls = LM
    detail = _truncation_seam_problem(lm_cls)
    if detail is not None:
        raise RuntimeError(
            f"dspy {dspy.__version__}: LM._check_truncation seam changed ({detail}); "
            "see docs/dependencies.md (dspy section)"
        )


def _truncation_seam_problem(lm_cls: type) -> str | None:
    """Which seam check ``lm_cls`` fails, or ``None`` when it passes."""
    check = getattr(lm_cls, "_check_truncation", None)
    if check is None:
        return "no LM._check_truncation"
    try:
        params = list(inspect.signature(check).parameters)
    except (TypeError, ValueError):
        return "LM._check_truncation signature unreadable"
    if params != ["self", "results"]:
        return f"LM._check_truncation parameters are {params}"
    for name in ("forward", "aforward"):
        try:
            source = inspect.getsource(getattr(lm_cls, name))
        except (AttributeError, OSError, TypeError):
            return f"LM.{name} source unavailable"
        if "self._check_truncation(results)" not in source:
            return f"LM.{name} does not call self._check_truncation(results)"
    return None


def _no_dspy_truncation_check(self: Any, results: Any) -> None:
    return None


_no_dspy_truncation_check._lm_integrity_patched = True  # type: ignore[attr-defined]


def _neutralise_dspy_truncation_check() -> None:
    """Replace dspy's ``LM._check_truncation`` with a no-op after verifying
    its seam. Idempotent.
    """
    global _ORIGINAL_CHECK_PARAMS
    from dspy.clients.lm import LM

    if getattr(getattr(LM, "_check_truncation", None), "_lm_integrity_patched", False):
        return
    _verify_dspy_truncation_seam(LM)
    _ORIGINAL_CHECK_PARAMS = list(inspect.signature(LM._check_truncation).parameters)
    # dspy's check reads kwargs["max_tokens"], which it never stores for
    # OpenAI reasoning models, so a truncated reply raised KeyError before
    # process_with_cost saw it. The guard classifies every response instead.
    LM._check_truncation = _no_dspy_truncation_check


def _install_cost_ceiling_lm_guard() -> None:
    """Patch ``BaseLM.__call__`` and ``BaseLM.acall`` to raise
    ``CostCeilingExceeded`` when the ledger has flagged an abort, and
    ``BaseLM._process_lm_response`` to record each call's cost. Callbacks
    can't raise — DSPy and litellm both swallow callback exceptions — so the
    check has to live in the call path itself. Also neutralises dspy's own
    truncation check so every truncated response reaches the guard.
    Idempotent.
    """
    from dspy.clients.base_lm import BaseLM

    _neutralise_dspy_truncation_check()

    if not getattr(BaseLM.__call__, "_cost_ceiling_guarded", False):
        original_call = BaseLM.__call__

        @functools.wraps(original_call)
        def call_with_cost_ceiling_check(self, *args, **kwargs):
            _raise_if_aborted()
            with _guarded_call(self):
                return original_call(self, *args, **kwargs)

        call_with_cost_ceiling_check._cost_ceiling_guarded = True  # type: ignore[attr-defined]
        BaseLM.__call__ = call_with_cost_ceiling_check

    if not getattr(BaseLM.acall, "_cost_ceiling_guarded", False):
        original_acall = BaseLM.acall

        @functools.wraps(original_acall)
        async def acall_with_cost_ceiling_check(self, *args, **kwargs):
            _raise_if_aborted()
            with _guarded_call(self):
                return await original_acall(self, *args, **kwargs)

        acall_with_cost_ceiling_check._cost_ceiling_guarded = True  # type: ignore[attr-defined]
        BaseLM.acall = acall_with_cost_ceiling_check

    if not getattr(BaseLM._process_lm_response, "_cost_ceiling_guarded", False):
        original_process = BaseLM._process_lm_response

        @functools.wraps(original_process)
        def process_with_cost(self, response, prompt, messages, **kwargs):
            # Recorded before processing: the provider has already billed the
            # call even if parsing its output raises.
            model = _ledger_key(self)
            cap = _effective_cap(self)
            try:
                facts = response_facts(response)
            except Exception:  # noqa: BLE001 — classifying must never break the call
                logger.warning(
                    "could not classify an LM response from model '%s'; its "
                    "completion is unknown", model, exc_info=True,
                )
                facts = ResponseFacts(state="unknown", reason="facts_error", served_model=None)
            scope = active_scope()
            role = scope.role if scope is not None else None
            if scope is not None:
                scope.add(model, cap, facts)
            if not _COST_RECORDING:
                COST_LEDGER.warn_incomplete(
                    role=role,
                    model=model,
                    facts=facts,
                    max_output_tokens=cap,
                )
            else:
                ctx = _CALL_CONTEXT.get()
                generation = ctx.generation if ctx else None
                local_endpoint = ctx.local_endpoint if ctx else False
                cache_hit = bool(getattr(response, "cache_hit", False))
                status: CostStatus | None = None
                if not cache_hit:
                    status = _record_response(
                        COST_LEDGER,
                        model=model,
                        response=response,
                        generation=generation,
                        local_endpoint=local_endpoint,
                    )
                try:
                    COST_LEDGER.record_response_facts(
                        role=role,
                        model=model,
                        facts=facts,
                        max_output_tokens=cap,
                        cache_hit=cache_hit,
                        local_endpoint=local_endpoint,
                        generation=generation,
                        cost_status=status,
                    )
                except Exception:  # noqa: BLE001 — recording must never break the call
                    logger.warning(
                        "could not record LM integrity facts for model '%s'", model,
                        exc_info=True,
                    )
            return original_process(self, response, prompt, messages, **kwargs)

        process_with_cost._cost_ceiling_guarded = True  # type: ignore[attr-defined]
        BaseLM._process_lm_response = process_with_cost

    mark_guard_installed()


_install_cost_ceiling_lm_guard()

