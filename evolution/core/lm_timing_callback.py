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

import contextvars
import functools
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import litellm
from dspy.utils.callback import BaseCallback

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
    """Cumulative LM cost exceeded ``--max-total-cost-usd``.

    Inherits from ``BaseException`` so routine ``except Exception:`` in
    litellm callbacks, DSPy callbacks, and ``dspy.Evaluate``'s per-call
    error swallower can't absorb the abort.
    """

    def __init__(self, total_usd: float, ceiling_usd: float):
        self.total_usd = total_usd
        self.ceiling_usd = ceiling_usd
        super().__init__(
            f"cost ${total_usd:.4f} exceeded ceiling ${ceiling_usd:.4f} — aborting"
        )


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
            "cache_hit_rate": (
                self.tokens_in_cached / prompt_total if prompt_total > 0 else 0.0
            ),
        }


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
        self._warned_unpriced: set[str] = set()
        self._generation: int = 0
        self._inflight: int = 0
        self._n_stale_records_dropped: int = 0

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
            self._auth_abort_message = None
            self._agent_cost_usd = 0.0
            self._n_agent_runs = 0
            self._n_cost_uncaptured = 0
            self._n_lm_cost_uncaptured = 0
            self._warned_unpriced.clear()
            self._n_stale_records_dropped = 0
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
        generation: int | None = None,
    ) -> None:
        """Record one in-process LM call.

        ``cost_usd is None`` means the call happened but litellm has no price
        for the model: tokens and the call still count, nothing is added to
        the total, and the call is tallied as uncaptured (the recorded total
        becomes a lower bound). The first such call per model logs a warning.

        ``generation`` is the run generation the call started in; a record
        from an earlier generation is dropped and counted as stale. ``None``
        records into the current generation.
        """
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
                if cost_usd is None:
                    row.cost_uncaptured_calls += 1
                    self._n_lm_cost_uncaptured += 1
                else:
                    row.cost_usd += cost_usd
                if self._ceiling_usd is not None and not self._abort_requested:
                    if self._combined_total() > self._ceiling_usd:
                        self._abort_requested = True
            should_warn = (
                not stale and cost_usd is None and model not in self._warned_unpriced
            )
            if should_warn:
                self._warned_unpriced.add(model)
            ceiling = self._ceiling_usd
        if stale:
            logger.debug("dropped a cost record from an earlier run (model=%s)", model)
            return
        if should_warn:
            if ceiling is None:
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

    def record_agent_cost(self, usd: Optional[float]) -> None:
        """Record cost from an agent run captured out-of-process (state.db).

        ``usd is None`` means the run completed but its cost is uncaptured: the
        run is counted and the uncaptured counter is incremented, but $0 is added
        toward the ceiling (the recorded total becomes a lower bound). A non-None
        ``usd`` — including a genuine ``0.0`` — is added to the agent total.

        The producer guarantees ``usd is None`` ⟺ the cost is uncaptured, so the
        sentinel never appears in control flow. After recording, the combined
        ceiling (in-process LM cost + agent cost) is re-checked and the abort flag
        set if exceeded.
        """
        with self._lock:
            self._n_agent_runs += 1
            if usd is None:
                self._n_cost_uncaptured += 1
            else:
                self._agent_cost_usd += usd
            if self._ceiling_usd is not None and not self._abort_requested:
                if self._combined_total() > self._ceiling_usd:
                    self._abort_requested = True

    def get_abort_state(self) -> Optional[tuple[float, float]]:
        """If a cost-ceiling abort is pending, return ``(total_usd,
        ceiling_usd)`` for the exception payload. Returns ``None``
        otherwise. The flag is not cleared by reading — every LM call
        after the ceiling trip will keep aborting until ``reset()``.
        """
        with self._lock:
            if not self._abort_requested:
                return None
            # _ceiling_usd is non-None when _abort_requested is True (set
            # together inside the lock in record()), so the cast is safe.
            return self._combined_total(), float(self._ceiling_usd)  # type: ignore[arg-type]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            by_model = {model: row.to_dict() for model, row in self._by_model.items()}
            agent_cost_usd = self._agent_cost_usd
            n_agent_runs = self._n_agent_runs
            n_cost_uncaptured = self._n_cost_uncaptured
            n_lm_cost_uncaptured = self._n_lm_cost_uncaptured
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
            "n_stale_records_dropped": n_stale_records_dropped,
            "total_cost_usd": total_cost_usd,
        }


def uncaptured_cost_note(summary: dict[str, Any]) -> str | None:
    """One-line lower-bound note for a ``CostLedger.summary()``, or ``None``
    when every agent run and in-process LM call was priced.
    """
    parts: list[str] = []
    if summary["n_cost_uncaptured"] > 0:
        parts.append(
            f"{summary['n_cost_uncaptured']} of {summary['n_agent_runs']} agent runs"
        )
    if summary["n_lm_cost_uncaptured"] > 0:
        n_calls = sum(r["calls"] for r in summary["by_model"].values())
        parts.append(
            f"{summary['n_lm_cost_uncaptured']} of {n_calls} in-process LM calls"
        )
    if not parts:
        return None
    return (
        f"{' and '.join(parts)} had uncaptured cost; "
        "the recorded total is a lower bound."
    )


# Module-level singleton so the litellm success callback (a free function,
# not a method) and the BaseLM guard record into one shared ledger. `evolve()`
# calls reset() at the start of each run; tests can construct their own
# CostLedger and bypass this.
COST_LEDGER = CostLedger()


def _extract_usage_fields(
    completion_response: Any,
) -> tuple[int, int, int, int]:
    """Extract (prompt, cached, completion, reasoning) tokens defensively.

    litellm normalizes `usage` to a Pydantic-ish object but fields are
    `None` on streaming aggregates and on non-supporting providers.
    Returns zeros for any missing field so the caller never sees None.
    """
    usage = getattr(completion_response, "usage", None)
    if usage is None:
        return 0, 0, 0, 0
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    pdt = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = (getattr(pdt, "cached_tokens", 0) or 0) if pdt else 0
    cdt = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = (getattr(cdt, "reasoning_tokens", 0) or 0) if cdt else 0
    return int(prompt_tokens), int(cached_tokens), int(completion_tokens), int(reasoning_tokens)


@dataclass(frozen=True)
class _CallContext:
    generation: int


# Set for the duration of a guarded dspy LM call. litellm runs its success
# callbacks under a copy of the calling context, so the callback can tell a
# guarded call (already recorded) from a direct litellm call.
_CALL_CONTEXT: contextvars.ContextVar[_CallContext | None] = contextvars.ContextVar(
    "cost_ledger_call", default=None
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


def _record_response(
    ledger: CostLedger,
    *,
    model: str,
    response: Any,
    generation: int | None,
) -> None:
    """Record one LM response's usage + cost into ``ledger`` and log it."""
    prompt_t, cached_t, completion_t, reasoning_t = _extract_usage_fields(response)
    cost: float | None
    try:
        cost = float(litellm.completion_cost(completion_response=response))
    except Exception as exc:  # noqa: BLE001 — litellm raises a wide range
        logger.debug(
            "litellm.completion_cost failed for model=%s: %s — recording as uncaptured",
            model, exc,
        )
        cost = None
    ledger.record(
        model=model,
        prompt_tokens=prompt_t,
        cached_tokens=cached_t,
        completion_tokens=completion_t,
        reasoning_tokens=reasoning_t,
        cost_usd=cost,
        generation=generation,
    )
    logger.info(
        "[LM cost] model=%s tokens=%d+%d(cached=%d)→%d cost=%s",
        model, prompt_t - cached_t, cached_t, cached_t, completion_t,
        "uncaptured" if cost is None else f"${cost:.6f}",
    )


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
    )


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


def _raise_if_aborted() -> None:
    """Raise ``CostCeilingExceeded`` if the ceiling has tripped, else
    ``HermesProviderError`` if a mid-run auth abort is pending."""
    state = COST_LEDGER.get_abort_state()
    if state is not None:
        raise CostCeilingExceeded(*state)
    # Mid-run auth-abort: HermesProviderError is BaseException-derived
    # so dspy.Evaluate's `except Exception` cannot swallow it — the
    # abort propagates out of the worker pool to the top-level CLI
    # catch.
    auth_msg = COST_LEDGER.get_auth_abort_message()
    if auth_msg is not None:
        from evolution.core.hermes_provider import HermesProviderError
        raise HermesProviderError(auth_msg)


def _install_cost_ceiling_lm_guard() -> None:
    """Patch ``BaseLM.__call__`` and ``BaseLM.acall`` to raise
    ``CostCeilingExceeded`` when the ledger has flagged an abort, and
    ``BaseLM._process_lm_response`` to record each call's cost. Callbacks
    can't raise — DSPy and litellm both swallow callback exceptions — so the
    check has to live in the call path itself. Idempotent.
    """
    from dspy.clients.base_lm import BaseLM

    if not getattr(BaseLM.__call__, "_cost_ceiling_guarded", False):
        original_call = BaseLM.__call__

        @functools.wraps(original_call)
        def call_with_cost_ceiling_check(self, *args, **kwargs):
            _raise_if_aborted()
            generation = COST_LEDGER._call_started()
            token = _CALL_CONTEXT.set(_CallContext(generation))
            try:
                return original_call(self, *args, **kwargs)
            finally:
                _CALL_CONTEXT.reset(token)
                COST_LEDGER._call_finished()

        call_with_cost_ceiling_check._cost_ceiling_guarded = True  # type: ignore[attr-defined]
        BaseLM.__call__ = call_with_cost_ceiling_check

    if not getattr(BaseLM.acall, "_cost_ceiling_guarded", False):
        original_acall = BaseLM.acall

        @functools.wraps(original_acall)
        async def acall_with_cost_ceiling_check(self, *args, **kwargs):
            _raise_if_aborted()
            generation = COST_LEDGER._call_started()
            token = _CALL_CONTEXT.set(_CallContext(generation))
            try:
                return await original_acall(self, *args, **kwargs)
            finally:
                _CALL_CONTEXT.reset(token)
                COST_LEDGER._call_finished()

        acall_with_cost_ceiling_check._cost_ceiling_guarded = True  # type: ignore[attr-defined]
        BaseLM.acall = acall_with_cost_ceiling_check

    if not getattr(BaseLM._process_lm_response, "_cost_ceiling_guarded", False):
        original_process = BaseLM._process_lm_response

        @functools.wraps(original_process)
        def process_with_cost(self, response, prompt, messages, **kwargs):
            # Recorded before processing: the provider has already billed the
            # call even if parsing its output raises.
            if _COST_RECORDING and not getattr(response, "cache_hit", False):
                ctx = _CALL_CONTEXT.get()
                _record_response(
                    COST_LEDGER,
                    model=_ledger_key(self),
                    response=response,
                    generation=ctx.generation if ctx else None,
                )
            return original_process(self, response, prompt, messages, **kwargs)

        process_with_cost._cost_ceiling_guarded = True  # type: ignore[attr-defined]
        BaseLM._process_lm_response = process_with_cost


_install_cost_ceiling_lm_guard()

