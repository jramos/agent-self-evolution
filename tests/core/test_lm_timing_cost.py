"""Tests for cache-aware token + cost accounting.

`_log_litellm_cost` hooks litellm directly (DSPy's `on_lm_end` only sees
parsed text, not the raw `ModelResponse` with `.usage`). The DSPy-level
callback can never see cached_tokens, which is why this lives in
litellm.success_callback instead.

Tests stub `litellm.completion_cost` to return injected dollar values so
they survive litellm version bumps that change the price table.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import dspy
import litellm
import pytest
from dspy.clients.base_lm import BaseLM
from litellm import ModelResponse, Usage
from litellm.types.llms.openai import ResponsesAPIResponse

import evolution.core.lm_timing_callback as ltc
from evolution.core.lm_integrity import SCORE_CLASSES, lm_role
from evolution.core.lm_timing_callback import (
    _CALL_CONTEXT,
    COST_LEDGER,
    CostCeilingExceeded,
    CostLedger,
    UnpricedModelRefused,
    _CallContext,
    _log_litellm_cost,
    _record_response,
    enforce_unpriced_model_policy,
    is_local_endpoint,
    uncaptured_cost_note,
    unpriced_remote_models,
)
from tests.core.test_lm_integrity_roles import lm_seam  # noqa: F401 — fixture
from tests.core.test_lm_integrity_seam import _body


def _make_response(
    *,
    model: str = "openai/gpt-4.1-mini",
    prompt_tokens: int | None = 0,
    cached_tokens: int | None = 0,
    completion_tokens: int | None = 0,
    reasoning_tokens: int | None = 0,
    has_usage: bool = True,
):
    """Build a ModelResponse-shaped namespace.

    has_usage=False simulates a streaming-aggregate or non-supporting
    provider where `usage` is absent — the callback must not crash.
    """
    if not has_usage:
        return SimpleNamespace(model=model)
    pdt = (
        SimpleNamespace(cached_tokens=cached_tokens)
        if cached_tokens is not None
        else None
    )
    cdt = (
        SimpleNamespace(reasoning_tokens=reasoning_tokens)
        if reasoning_tokens is not None
        else None
    )
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=pdt,
        completion_tokens_details=cdt,
    )
    return SimpleNamespace(model=model, usage=usage)


class TestCostLedgerAccounting:
    """Cache-aware aggregation: cached tokens land in their own bucket so
    the cache-hit-rate diagnostic doesn't get washed out by the absolute
    token volume."""

    def test_cache_miss_records_all_tokens_uncached(self):
        ledger = CostLedger()
        response = _make_response(
            prompt_tokens=1000, cached_tokens=0, completion_tokens=200,
        )
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.0042,
        ):
            _log_litellm_cost({}, response, None, None, ledger=ledger)
        summary = ledger.summary()
        assert summary["total_usd"] == 0.0042
        row = summary["by_model"]["openai/gpt-4.1-mini"]
        assert row["tokens_in_uncached"] == 1000
        assert row["tokens_in_cached"] == 0
        assert row["tokens_out"] == 200
        assert row["cache_hit_rate"] == 0.0

    def test_partial_cache_hit_splits_correctly(self):
        ledger = CostLedger()
        response = _make_response(
            prompt_tokens=1000, cached_tokens=600, completion_tokens=200,
        )
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.0021,
        ):
            _log_litellm_cost({}, response, None, None, ledger=ledger)
        row = ledger.summary()["by_model"]["openai/gpt-4.1-mini"]
        assert row["tokens_in_uncached"] == 400
        assert row["tokens_in_cached"] == 600
        assert row["cache_hit_rate"] == 0.6

    def test_full_cache_hit_records_zero_uncached(self):
        ledger = CostLedger()
        response = _make_response(
            prompt_tokens=500, cached_tokens=500, completion_tokens=100,
        )
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.0001,
        ):
            _log_litellm_cost({}, response, None, None, ledger=ledger)
        row = ledger.summary()["by_model"]["openai/gpt-4.1-mini"]
        assert row["tokens_in_uncached"] == 0
        assert row["tokens_in_cached"] == 500
        assert row["cache_hit_rate"] == 1.0

    def test_multi_model_aggregates_separately(self):
        ledger = CostLedger()
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            side_effect=[0.001, 0.002, 0.003],
        ):
            _log_litellm_cost(
                {}, _make_response(model="openai/gpt-4.1", prompt_tokens=100, completion_tokens=50),
                None, None, ledger=ledger,
            )
            _log_litellm_cost(
                {}, _make_response(model="openai/gpt-4.1-mini", prompt_tokens=200, completion_tokens=80),
                None, None, ledger=ledger,
            )
            _log_litellm_cost(
                {}, _make_response(model="openai/gpt-4.1", prompt_tokens=150, completion_tokens=60),
                None, None, ledger=ledger,
            )
        summary = ledger.summary()
        assert summary["total_usd"] == 0.006
        assert set(summary["by_model"].keys()) == {"openai/gpt-4.1", "openai/gpt-4.1-mini"}
        gpt41 = summary["by_model"]["openai/gpt-4.1"]
        gpt41mini = summary["by_model"]["openai/gpt-4.1-mini"]
        assert gpt41["calls"] == 2
        assert gpt41mini["calls"] == 1
        assert gpt41["tokens_in_uncached"] == 250
        assert gpt41mini["tokens_in_uncached"] == 200

    def test_missing_usage_is_recorded_as_zeros(self):
        """Streaming aggregates and non-supporting providers can omit
        `usage` entirely. The callback must record the call (so call
        count stays accurate) but credit zero tokens — never crash."""
        ledger = CostLedger()
        response = _make_response(has_usage=False)
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.0,
        ):
            _log_litellm_cost({}, response, None, None, ledger=ledger)
        summary = ledger.summary()
        row = summary["by_model"]["openai/gpt-4.1-mini"]
        assert row["calls"] == 1
        assert row["tokens_in_uncached"] == 0
        assert row["tokens_in_cached"] == 0
        assert row["tokens_out"] == 0
        assert row["cache_hit_rate"] == 0.0

    def test_completion_cost_failure_records_tokens_as_uncaptured(self):
        """If litellm.completion_cost raises (unknown model, bad price
        table, etc.), the ledger must still record token counts for
        diagnostic value, add nothing to the total, and count the call as
        uncaptured so a failed price-lookup neither crashes the run nor
        passes for a free call."""
        ledger = CostLedger()
        response = _make_response(prompt_tokens=100, completion_tokens=50)
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            side_effect=RuntimeError("no price table for this model"),
        ):
            _log_litellm_cost({}, response, None, None, ledger=ledger)
        summary = ledger.summary()
        assert summary["total_usd"] == 0.0
        assert summary["n_lm_cost_uncaptured"] == 1
        row = summary["by_model"]["openai/gpt-4.1-mini"]
        assert row["calls"] == 1
        assert row["tokens_in_uncached"] == 100


class TestCostLedgerThreadSafety:
    """`dspy.Evaluate(num_threads=4)` drives concurrent LM calls. The
    ledger must hold per-model totals deterministically under load —
    otherwise cache_hit_rate (a ratio of two raced counters) becomes
    non-deterministic and worthless as a diagnostic."""

    def test_concurrent_record_calls_sum_correctly(self):
        ledger = CostLedger()
        n_threads = 8
        calls_per_thread = 50
        # Each call: 100 uncached input tokens, 20 output, $0.001
        barrier = threading.Barrier(n_threads)

        def worker():
            barrier.wait()  # maximize contention
            for _ in range(calls_per_thread):
                ledger.record(
                    model="openai/gpt-4.1-mini",
                    prompt_tokens=100,
                    cached_tokens=0,
                    completion_tokens=20,
                    reasoning_tokens=0,
                    cost_usd=0.001,
                )

        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        summary = ledger.summary()
        row = summary["by_model"]["openai/gpt-4.1-mini"]
        expected_calls = n_threads * calls_per_thread
        assert row["calls"] == expected_calls
        assert row["tokens_in_uncached"] == 100 * expected_calls
        assert row["tokens_out"] == 20 * expected_calls
        assert summary["total_usd"] == pytest.approx(0.001 * expected_calls, abs=1e-9)


class TestCostLedgerReset:
    """`evolve()` calls reset() at the start of each run so metrics.json
    only contains that run's cost, not residual from previous runs in
    the same Python process."""

    def test_reset_clears_all_models(self):
        ledger = CostLedger()
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.001,
        ):
            _log_litellm_cost(
                {}, _make_response(prompt_tokens=100, completion_tokens=10),
                None, None, ledger=ledger,
            )
        assert ledger.summary()["total_usd"] > 0
        ledger.reset()
        summary = ledger.summary()
        assert summary["total_usd"] == 0.0
        assert summary["by_model"] == {}

    def test_reset_clears_pending_abort_flag(self):
        """The cost callback persists process-globally, so a stale flag
        would abort the next run's first LM call."""
        ledger = CostLedger()
        ledger.set_ceiling(0.0)
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.5,
        ):
            _log_litellm_cost(
                {}, _make_response(prompt_tokens=100, completion_tokens=10),
                None, None, ledger=ledger,
            )
        assert ledger.get_abort_state() is not None  # abort is queued
        ledger.reset()
        assert ledger.get_abort_state() is None  # cleared


class TestCostCeiling:
    """The cost-ceiling kill switch."""

    def test_set_ceiling_persists_until_reset(self):
        ledger = CostLedger()
        ledger.set_ceiling(2.50)
        # Setting None disables (no exception, no aborts queued).
        ledger.set_ceiling(None)
        assert ledger.get_abort_state() is None

    def test_record_below_ceiling_does_not_set_flag(self):
        ledger = CostLedger()
        ledger.set_ceiling(1.00)
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.50,  # under the ceiling
        ):
            _log_litellm_cost(
                {}, _make_response(prompt_tokens=10, completion_tokens=5),
                None, None, ledger=ledger,
            )
        assert ledger.get_abort_state() is None

    def test_record_over_ceiling_sets_flag(self):
        ledger = CostLedger()
        ledger.set_ceiling(0.10)
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.25,  # one call past the ceiling
        ):
            _log_litellm_cost(
                {}, _make_response(prompt_tokens=10, completion_tokens=5),
                None, None, ledger=ledger,
            )
        state = ledger.get_abort_state()
        assert state is not None
        total, ceiling = state
        assert ceiling == 0.10
        assert total == pytest.approx(0.25)

    def test_record_does_not_raise_when_over_ceiling(self):
        """The cost callback only sets the flag — it never raises (litellm
        would swallow callback exceptions anyway).
        """
        ledger = CostLedger()
        ledger.set_ceiling(0.0)
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=1.00,
        ):
            # Must complete without exception even though total >> ceiling.
            _log_litellm_cost(
                {}, _make_response(prompt_tokens=10, completion_tokens=5),
                None, None, ledger=ledger,
            )

    def test_baselm_call_raises_when_abort_pending(self):
        """The monkey-patched BaseLM.__call__ is the load-bearing seam —
        callbacks get their exceptions swallowed, the call path doesn't.
        """
        from dspy.clients.base_lm import BaseLM

        COST_LEDGER.reset()
        try:
            COST_LEDGER.set_ceiling(0.0)
            with patch(
                "evolution.core.lm_timing_callback.litellm.completion_cost",
                return_value=1.00,
            ):
                _log_litellm_cost(
                    {}, _make_response(prompt_tokens=10, completion_tokens=5),
                    None, None,
                )
            # Build a minimal BaseLM-like subclass; we don't want to spawn a
            # real LM. Calling __call__ directly through the class exercises
            # the patched method.
            class _StubLM(BaseLM):
                model = "stub"

                def forward(self, *args, **kwargs):  # pragma: no cover — should not reach this
                    raise AssertionError("forward should not be called when abort is pending")

            stub = _StubLM(model="stub")
            with pytest.raises(CostCeilingExceeded) as exc_info:
                stub(prompt="hello")
            assert exc_info.value.ceiling_usd == 0.0
            assert exc_info.value.total_usd == pytest.approx(1.00)
        finally:
            COST_LEDGER.reset()

    def test_baselm_call_does_not_raise_when_no_abort(self):
        """Sanity: with no ceiling set, the patched __call__ delegates
        to the original BaseLM behavior with no extra exception.
        """
        from dspy.clients.base_lm import BaseLM
        COST_LEDGER.reset()

        called = {"forward": False}

        class _StubLM(BaseLM):
            model = "stub"

            def forward(self, *args, **kwargs):
                called["forward"] = True
                return ModelResponse(
                    model="stub",
                    choices=[{"message": {"role": "assistant", "content": "ok"}}],
                    usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                )

        assert _StubLM(model="stub")(prompt="hello") == ["ok"]
        assert called["forward"] is True

    def test_baselm_acall_raises_when_abort_pending(self):
        COST_LEDGER.reset()
        try:
            COST_LEDGER.set_ceiling(0.0)
            with patch(
                "evolution.core.lm_timing_callback.litellm.completion_cost",
                return_value=1.00,
            ):
                _log_litellm_cost(
                    {}, _make_response(prompt_tokens=10, completion_tokens=5),
                    None, None,
                )
            stub = _UnreachableLM(model="stub")
            with pytest.raises(CostCeilingExceeded) as exc_info:
                asyncio.run(stub.acall(prompt="x"))
            assert exc_info.value.ceiling_usd == 0.0
            assert exc_info.value.total_usd == pytest.approx(1.00)
        finally:
            COST_LEDGER.reset()

    def test_baselm_acall_raises_auth_abort(self):
        from evolution.core.hermes_provider import HermesProviderError

        COST_LEDGER.reset()
        try:
            COST_LEDGER._set_auth_abort("token expired")
            stub = _UnreachableLM(model="stub")
            with pytest.raises(HermesProviderError, match="expired"):
                asyncio.run(stub.acall(prompt="x"))
        finally:
            COST_LEDGER.reset()

    def test_guard_install_is_idempotent_for_acall(self):
        ltc._install_cost_ceiling_lm_guard()
        guarded = BaseLM.acall
        ltc._install_cost_ceiling_lm_guard()
        assert BaseLM.acall is guarded
        assert BaseLM.acall._cost_ceiling_guarded is True

    def test_acall_sets_and_clears_call_context(self):
        seen: list[int] = []

        class _CapturingLM(_UnreachableLM):
            async def aforward(self, *args, **kwargs):
                seen.append(_CALL_CONTEXT.get().generation)
                raise RuntimeError("stop after capture")

        async def outer():
            with pytest.raises(RuntimeError, match="stop after capture"):
                await _CapturingLM(model="stub").acall(prompt="x")
            return _CALL_CONTEXT.get()

        COST_LEDGER.reset()
        try:
            assert asyncio.run(outer()) is None
            assert seen == [COST_LEDGER.generation]
            assert COST_LEDGER._inflight == 0
        finally:
            COST_LEDGER.reset()


class _UnreachableLM(BaseLM):
    def forward(self, *args, **kwargs):
        raise AssertionError("must not be reached")

    async def aforward(self, *args, **kwargs):
        raise AssertionError("must not be reached")


class TestAgentCostCapture:
    """Agent-side cost (from state.db) is added to the same CostLedger so
    the ceiling reflects end-to-end spend, not just in-process LM calls."""

    def test_record_agent_cost_actual_updates_summary(self):
        ledger = CostLedger()
        ledger.record_agent_cost(0.02)
        summary = ledger.summary()
        assert summary["agent_cost_usd"] == 0.02
        assert summary["n_agent_runs"] == 1
        assert summary["n_cost_uncaptured"] == 0
        assert summary["total_cost_usd"] == pytest.approx(0.02)

    def test_record_agent_cost_uncaptured_increments_counter_only(self):
        ledger = CostLedger()
        ledger.record_agent_cost(None)
        summary = ledger.summary()
        assert summary["n_agent_runs"] == 1
        assert summary["n_cost_uncaptured"] == 1
        assert summary["agent_cost_usd"] == 0.0
        assert summary["total_cost_usd"] == 0.0

    def test_partial_adds_dollars_and_counts_uncaptured(self):
        ledger = CostLedger()
        ledger.record_agent_cost(0.02, partial=True)
        summary = ledger.summary()
        assert summary["agent_cost_usd"] == 0.02
        assert summary["n_cost_uncaptured"] == 1
        assert summary["n_agent_runs"] == 1

    def test_partial_trips_ceiling(self):
        ledger = CostLedger()
        ledger.set_ceiling(0.01)
        ledger.record_agent_cost(0.02, partial=True)
        assert ledger.get_abort_state() is not None

    def test_partial_none_counts_once(self):
        ledger = CostLedger()
        ledger.record_agent_cost(None, partial=True)
        assert ledger.summary()["n_cost_uncaptured"] == 1

    def test_agent_cost_alone_trips_ceiling(self):
        ledger = CostLedger()
        ledger.set_ceiling(0.05)
        ledger.record_agent_cost(0.06)
        state = ledger.get_abort_state()
        assert state is not None
        total, ceiling = state
        assert ceiling == pytest.approx(0.05)
        assert total == pytest.approx(0.06)

    def test_agent_cost_tips_near_ceiling_over(self):
        ledger = CostLedger()
        ledger.set_ceiling(0.05)
        ledger.record(
            model="openai/gpt-4.1-mini",
            prompt_tokens=10,
            cached_tokens=0,
            completion_tokens=5,
            reasoning_tokens=0,
            cost_usd=0.04,
        )
        assert ledger.get_abort_state() is None  # below ceiling
        ledger.record_agent_cost(0.02)
        state = ledger.get_abort_state()
        assert state is not None
        total, ceiling = state
        assert ceiling == pytest.approx(0.05)
        assert total == pytest.approx(0.06)

    def test_record_in_process_tips_combined_over_ceiling(self):
        ledger = CostLedger()
        ledger.set_ceiling(0.05)
        ledger.record_agent_cost(0.04)
        assert ledger.get_abort_state() is None  # agent cost below ceiling
        ledger.record(
            model="openai/gpt-4.1-mini",
            prompt_tokens=10,
            cached_tokens=0,
            completion_tokens=5,
            reasoning_tokens=0,
            cost_usd=0.02,
        )
        state = ledger.get_abort_state()
        assert state is not None
        total, ceiling = state
        assert ceiling == pytest.approx(0.05)
        assert total == pytest.approx(0.06)

    def test_reset_zeroes_agent_fields(self):
        ledger = CostLedger()
        ledger.record_agent_cost(0.03)
        ledger.record_agent_cost(None)
        ledger.reset()
        summary = ledger.summary()
        assert summary["agent_cost_usd"] == 0.0
        assert summary["n_agent_runs"] == 0
        assert summary["n_cost_uncaptured"] == 0

    def test_total_cost_usd_is_combined(self):
        ledger = CostLedger()
        ledger.record(
            model="openai/gpt-4.1-mini",
            prompt_tokens=10,
            cached_tokens=0,
            completion_tokens=5,
            reasoning_tokens=0,
            cost_usd=0.01,
        )
        ledger.record_agent_cost(0.02)
        summary = ledger.summary()
        assert summary["total_cost_usd"] == pytest.approx(0.03)
        # Existing key must still be present for back-compat.
        assert summary["total_usd"] == pytest.approx(0.01)


def _record_unpriced(ledger: CostLedger, model: str) -> None:
    ledger.record(
        model=model,
        prompt_tokens=10,
        cached_tokens=0,
        completion_tokens=5,
        reasoning_tokens=0,
        cost_usd=None,
    )


def _unpriced_warnings(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "has no litellm price" in r.getMessage()
    ]


class _SlowSet(set):
    """Widens the check-then-add window so a non-atomic warn-once claim
    lets every racing thread through."""

    def __contains__(self, item):
        result = super().__contains__(item)
        time.sleep(0.01)
        return result


class TestUnpricedCalls:
    """A model litellm cannot price is not a free model: its calls still
    count tokens, but the cost is tallied as uncaptured so the recorded
    total is reported as a lower bound."""

    def test_unpriced_call_counts_as_uncaptured(self):
        ledger = CostLedger()
        response = _make_response(prompt_tokens=100, completion_tokens=50)
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            side_effect=Exception("This model isn't mapped yet"),
        ):
            _log_litellm_cost({}, response, None, None, ledger=ledger)
        s = ledger.summary()
        row = s["by_model"]["openai/gpt-4.1-mini"]
        assert s["total_usd"] == 0.0
        assert s["n_lm_cost_uncaptured"] == 1
        assert row["calls"] == 1
        assert row["cost_uncaptured_calls"] == 1
        assert row["tokens_in_uncached"] == 100

    def test_free_model_is_priced_not_uncaptured(self):
        ledger = CostLedger()
        response = _make_response(prompt_tokens=100, completion_tokens=50)
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.0,
        ):
            _log_litellm_cost({}, response, None, None, ledger=ledger)
        s = ledger.summary()
        row = s["by_model"]["openai/gpt-4.1-mini"]
        assert s["n_lm_cost_uncaptured"] == 0
        assert row["cost_uncaptured_calls"] == 0
        assert row["calls"] == 1

    def test_unpriced_model_warns_once_per_model(self, caplog):
        caplog.set_level(logging.WARNING, logger="evolution.core.lm_timing_callback")
        ledger = CostLedger()
        for _ in range(3):
            _record_unpriced(ledger, "a")
        _record_unpriced(ledger, "b")
        warnings = _unpriced_warnings(caplog)
        assert len(warnings) == 2
        assert "'a'" in warnings[0].getMessage()
        assert "'b'" in warnings[1].getMessage()
        assert all("cost ceiling" not in w.getMessage() for w in warnings)

        caplog.clear()
        ledger.reset()
        ledger.set_ceiling(2.0)
        _record_unpriced(ledger, "a")
        warnings = _unpriced_warnings(caplog)
        assert len(warnings) == 1
        assert warnings[0].getMessage().endswith(
            "; the $2.0000 cost ceiling cannot meter it"
        )

    def test_reset_rearms_unpriced_warning(self, caplog):
        caplog.set_level(logging.WARNING, logger="evolution.core.lm_timing_callback")
        ledger = CostLedger()
        _record_unpriced(ledger, "a")
        _record_unpriced(ledger, "a")
        assert len(_unpriced_warnings(caplog)) == 1
        ledger.reset()
        _record_unpriced(ledger, "a")
        assert len(_unpriced_warnings(caplog)) == 2

    def test_unpriced_warning_is_atomic_under_concurrency(self, caplog):
        caplog.set_level(logging.WARNING, logger="evolution.core.lm_timing_callback")
        n_threads = 32
        for _ in range(5):
            caplog.clear()
            ledger = CostLedger()
            ledger._warned_unpriced = _SlowSet()
            barrier = threading.Barrier(n_threads)

            def worker():
                barrier.wait()
                _record_unpriced(ledger, "qwen3-8b")

            threads = [threading.Thread(target=worker) for _ in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert len(_unpriced_warnings(caplog)) == 1
            assert ledger.summary()["n_lm_cost_uncaptured"] == n_threads

    def test_unpriced_calls_never_trip_ceiling(self):
        ledger = CostLedger()
        ledger.set_ceiling(0.0)
        for _ in range(3):
            _record_unpriced(ledger, "qwen3-8b")
        assert ledger.get_abort_state() is None


def _note_summary(
    *, n_cost_uncaptured: int, n_agent_runs: int,
    n_lm_cost_uncaptured: int, calls: list[int],
) -> dict:
    return {
        "n_cost_uncaptured": n_cost_uncaptured,
        "n_agent_runs": n_agent_runs,
        "n_lm_cost_uncaptured": n_lm_cost_uncaptured,
        "by_model": {f"m{i}": {"calls": c} for i, c in enumerate(calls)},
    }


class TestUncapturedNote:
    @pytest.mark.parametrize(
        ("summary", "expected"),
        [
            (
                _note_summary(
                    n_cost_uncaptured=0, n_agent_runs=0,
                    n_lm_cost_uncaptured=0, calls=[],
                ),
                None,
            ),
            (
                _note_summary(
                    n_cost_uncaptured=2, n_agent_runs=9,
                    n_lm_cost_uncaptured=0, calls=[],
                ),
                "2 of 9 agent runs had uncaptured cost; "
                "the recorded total is a lower bound.",
            ),
            (
                _note_summary(
                    n_cost_uncaptured=0, n_agent_runs=0,
                    n_lm_cost_uncaptured=14, calls=[30, 10],
                ),
                "14 of 40 in-process LM calls had uncaptured cost; "
                "the recorded total is a lower bound.",
            ),
            (
                _note_summary(
                    n_cost_uncaptured=2, n_agent_runs=9,
                    n_lm_cost_uncaptured=14, calls=[30, 10],
                ),
                "2 of 9 agent runs and 14 of 40 in-process LM calls had "
                "uncaptured cost; the recorded total is a lower bound.",
            ),
        ],
        ids=["none", "agent-only", "in-process-only", "both"],
    )
    def test_note(self, summary, expected):
        assert uncaptured_cost_note(summary) == expected


def _model_response() -> ModelResponse:
    return ModelResponse(
        model="gpt-4o-mini",
        choices=[{"message": {"role": "assistant", "content": "hi"}}],
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


class _StubLM(BaseLM):
    def __init__(
        self, response_factory=_model_response, *, model="openai/gpt-4o-mini", **kwargs,
    ):
        super().__init__(model=model, cache=False, **kwargs)
        self._response_factory = response_factory

    def forward(self, prompt=None, messages=None, **kwargs):
        return self._response_factory()


@pytest.fixture
def guarded_ledger(monkeypatch):
    monkeypatch.setattr(ltc, "_COST_RECORDING", True)
    COST_LEDGER.reset()
    with patch(
        "evolution.core.lm_timing_callback.litellm.completion_cost",
        return_value=0.25,
    ):
        yield COST_LEDGER
    COST_LEDGER.reset()


class TestGuardRecording:
    """The BaseLM guard records each call's cost from the raw response, in
    the calling thread, before the call returns."""

    def test_cache_hit_records_nothing(self, guarded_ledger):
        def cached():
            response = _model_response()
            response.cache_hit = True
            return response

        assert _StubLM(cached)("p") == ["hi"]
        assert guarded_ledger.summary()["by_model"] == {}

    def test_priced_cost_equals_completion_cost(self, guarded_ledger):
        assert _StubLM()("p") == ["hi"]
        s = guarded_ledger.summary()
        assert s["total_usd"] == 0.25
        assert s["by_model"]["gpt-4o-mini"]["calls"] == 1
        assert s["by_model"]["gpt-4o-mini"]["tokens_out"] == 5

    def test_cost_recorded_even_if_processing_raises(self, guarded_ledger):
        class _UnparseableLM(_StubLM):
            def _process_completion(self, response, merged_kwargs):
                raise ValueError("unparseable output")

        with pytest.raises(ValueError, match="unparseable output"):
            _UnparseableLM()("p")
        assert guarded_ledger.summary()["total_usd"] == 0.25

    def test_recording_off_until_registered(self, guarded_ledger, monkeypatch):
        monkeypatch.setattr(ltc, "_COST_RECORDING", False)
        _StubLM()("p")
        assert guarded_ledger.summary()["by_model"] == {}

    def test_register_turns_recording_on(self, guarded_ledger, monkeypatch):
        monkeypatch.setattr(ltc, "_COST_RECORDING", False)
        monkeypatch.setattr(litellm, "success_callback", [])
        ltc.register_litellm_cost_callback()
        assert ltc._COST_RECORDING is True
        assert _log_litellm_cost in litellm.success_callback
        _StubLM()("p")
        assert guarded_ledger.summary()["by_model"]["gpt-4o-mini"]["calls"] == 1

    def test_guard_cleans_up_when_call_raises(self, guarded_ledger):
        def boom():
            raise RuntimeError("provider down")

        with pytest.raises(RuntimeError, match="provider down"):
            _StubLM(boom)("p")
        assert _CALL_CONTEXT.get() is None
        assert guarded_ledger._inflight == 0


class TestRunGeneration:
    """A cost record carries the run generation its call started in, so a
    straggler cannot land in the next run's ledger."""

    def test_late_record_from_previous_generation_is_dropped(self, guarded_ledger):
        g = guarded_ledger.generation
        guarded_ledger.reset()
        guarded_ledger.set_ceiling(0.0)
        token = _CALL_CONTEXT.set(_CallContext(generation=g))
        try:
            with patch(
                "evolution.core.lm_timing_callback.litellm.completion_cost",
                return_value=1.0,
            ):
                _record_response(
                    guarded_ledger, model="gpt-4o-mini",
                    response=_model_response(), generation=g,
                )
        finally:
            _CALL_CONTEXT.reset(token)
        s = guarded_ledger.summary()
        assert s["by_model"] == {}
        assert s["n_stale_records_dropped"] == 1
        assert guarded_ledger.get_abort_state() is None

    def test_overlapping_reset_warns_and_drops_in_flight_cost(
        self, guarded_ledger, caplog,
    ):
        caplog.set_level(logging.WARNING, logger="evolution.core.lm_timing_callback")
        release = threading.Event()

        def blocked():
            assert release.wait(timeout=5.0)
            return _model_response()

        worker = threading.Thread(target=_StubLM(blocked), args=("p",))
        worker.start()
        try:
            deadline = time.monotonic() + 5.0
            while guarded_ledger._inflight != 1:
                assert time.monotonic() < deadline, "stub call never started"
                time.sleep(0.005)
            guarded_ledger.reset()
        finally:
            release.set()
            worker.join(timeout=5.0)

        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            "1 LM call(s) in flight" in m
            and "overlapping runs in one process are unsupported" in m
            for m in warnings
        )
        s = guarded_ledger.summary()
        assert s["by_model"] == {}
        assert s["n_stale_records_dropped"] == 1
        assert guarded_ledger._inflight == 0

    def test_record_without_generation_counts_as_current(self):
        ledger = CostLedger()
        ledger.reset()
        ledger.record(
            model="m", prompt_tokens=1, cached_tokens=0,
            completion_tokens=1, reasoning_tokens=0, cost_usd=0.5,
        )
        assert ledger.summary()["by_model"]["m"]["calls"] == 1
        assert ledger.summary()["total_usd"] == 0.5


class TestLocalEndpoint:
    @pytest.mark.parametrize(
        ("api_base", "local"),
        [
            ("http://localhost:11434/v1", True),
            ("http://LocalHost:8000", True),
            ("http://127.0.0.1:8000/v1", True),
            ("http://[::1]:8000/v1", True),
            ("http://10.0.0.5/v1", True),
            ("http://192.168.1.2:8080", True),
            ("http://169.254.1.1", True),
            ("http://[fe80::1]:8000", True),
            ("http://[fe80::1%25en0]:8000", True),
            ("http://[::ffff:127.0.0.1]:8000", True),
            ("http://[::ffff:10.0.0.1]", True),
            ("127.0.0.1:11434/v1", True),
            ("http://user:pw@127.0.0.1:8000", True),
            (None, False),
            ("", False),
            ("http://0.0.0.0:8000", False),
            ("http://[::]:8000", False),
            ("https://api.together.xyz/v1", False),
            ("https://api.openai.com/v1", False),
            ("http://8.8.8.8", False),
            ("http://my-gpu-box:8000", False),
            ("http://gpu.internal:8000", False),
            ("http://ollama.local:11434", False),
            ("http://127.0.0.1.evil.com", False),
            ("http://[::1", False),
            ("http://[", False),
        ],
    )
    def test_classification(self, api_base, local):
        assert is_local_endpoint(api_base) is local


def _record_unpriced_at(ledger: CostLedger, model: str, *, local_endpoint: bool) -> None:
    ledger.record(
        model=model, prompt_tokens=10, cached_tokens=0, completion_tokens=5,
        reasoning_tokens=0, cost_usd=None, local_endpoint=local_endpoint,
    )


def _record_priced(ledger: CostLedger, model: str, usd: float) -> None:
    ledger.record(
        model=model, prompt_tokens=10, cached_tokens=0, completion_tokens=5,
        reasoning_tokens=0, cost_usd=usd,
    )


class TestUnpricedRefusal:
    """With a ceiling armed and unpriced models disallowed, the first remote
    call litellm cannot price trips the same abort as an overrun."""

    @staticmethod
    def _armed() -> CostLedger:
        ledger = CostLedger()
        ledger.set_ceiling(5.0)
        ledger.set_allow_unpriced(False)
        return ledger

    def test_remote_unpriced_trips_when_disallowed(self):
        ledger = self._armed()
        _record_unpriced_at(ledger, "qwen3-8b", local_endpoint=False)
        exc = ledger.abort_exception()
        assert isinstance(exc, CostCeilingExceeded)
        assert exc.reason == "unpriced_model"
        assert exc.model == "qwen3-8b"
        assert exc.total_usd == 0.0
        assert exc.ceiling_usd == 5.0
        assert "--allow-unpriced-models" in str(exc)
        assert str(exc) == (
            "model 'qwen3-8b' has no litellm price, so the $5.0000 cost ceiling "
            "cannot meter it — aborting (pass --allow-unpriced-models to run it "
            "unmetered)"
        )

    def test_local_unpriced_never_trips(self, caplog):
        caplog.set_level(logging.WARNING, logger="evolution.core.lm_timing_callback")
        ledger = self._armed()
        _record_unpriced_at(ledger, "qwen3-8b", local_endpoint=True)
        assert ledger.abort_exception() is None
        assert ledger.summary()["n_lm_cost_uncaptured"] == 1
        assert [w.getMessage() for w in _unpriced_warnings(caplog)] == [
            "model 'qwen3-8b' at a local endpoint has no litellm price; its calls "
            "count as uncaptured and are treated as free"
        ]

    def test_allowed_unpriced_only_warns(self, caplog):
        caplog.set_level(logging.WARNING, logger="evolution.core.lm_timing_callback")
        ledger = CostLedger()
        ledger.set_ceiling(5.0)
        ledger.set_allow_unpriced(True)
        _record_unpriced_at(ledger, "qwen3-8b", local_endpoint=False)
        assert ledger.abort_exception() is None
        assert ledger.get_abort_state() is None
        warnings = _unpriced_warnings(caplog)
        assert len(warnings) == 1
        assert "the $5.0000 cost ceiling cannot meter it" in warnings[0].getMessage()

    def test_no_ceiling_never_trips(self):
        ledger = CostLedger()
        ledger.set_allow_unpriced(False)
        _record_unpriced_at(ledger, "qwen3-8b", local_endpoint=False)
        assert ledger.get_abort_state() is None
        assert ledger.abort_exception() is None

    def test_default_policy_is_allow(self):
        ledger = CostLedger()
        assert ledger._allow_unpriced is True
        ledger.set_ceiling(5.0)
        _record_unpriced_at(ledger, "qwen3-8b", local_endpoint=False)
        assert ledger.abort_exception() is None

    def test_first_trip_reason_wins(self):
        overrun_first = self._armed()
        _record_priced(overrun_first, "gpt-4o-mini", 6.0)
        _record_unpriced_at(overrun_first, "qwen3-8b", local_endpoint=False)
        exc = overrun_first.abort_exception()
        assert exc.reason == "cost_ceiling_exceeded"
        assert exc.model is None

        unpriced_first = self._armed()
        _record_unpriced_at(unpriced_first, "qwen3-8b", local_endpoint=False)
        _record_unpriced_at(unpriced_first, "llama3", local_endpoint=False)
        _record_priced(unpriced_first, "gpt-4o-mini", 6.0)
        exc = unpriced_first.abort_exception()
        assert exc.reason == "unpriced_model"
        assert exc.model == "qwen3-8b"
        assert exc.total_usd == 6.0

    def test_reset_restores_policy_and_clears_abort_reason(self):
        ledger = self._armed()
        _record_unpriced_at(ledger, "qwen3-8b", local_endpoint=False)
        assert ledger.abort_exception().reason == "unpriced_model"
        ledger.reset()
        assert ledger.abort_exception() is None
        ledger.set_ceiling(0.0)
        _record_priced(ledger, "gpt-4o-mini", 1.0)
        exc = ledger.abort_exception()
        assert exc.reason == "cost_ceiling_exceeded"
        assert exc.model is None
        assert ledger._allow_unpriced is True

    def test_disarmed_ceiling_drops_pending_abort(self):
        ledger = CostLedger()
        ledger.set_ceiling(0.0)
        _record_priced(ledger, "gpt-4o-mini", 1.0)
        ledger.set_ceiling(None)
        assert ledger.abort_exception() is None
        assert ledger.get_abort_state() is None

    def test_overrun_exception_unchanged(self):
        exc = CostCeilingExceeded(1.5, 1.0)
        assert str(exc) == "cost $1.5000 exceeded ceiling $1.0000 — aborting"
        assert exc.reason == "cost_ceiling_exceeded"
        assert exc.model is None

    def test_guard_raises_the_unpriced_abort(self, monkeypatch):
        monkeypatch.setattr(ltc, "_COST_RECORDING", True)
        COST_LEDGER.reset()
        try:
            COST_LEDGER.set_ceiling(5.0)
            COST_LEDGER.set_allow_unpriced(False)
            _record_unpriced_at(COST_LEDGER, "qwen3-8b", local_endpoint=False)
            with pytest.raises(CostCeilingExceeded) as exc_info:
                _UnreachableLM(model="stub")("p")
            assert exc_info.value.reason == "unpriced_model"
            assert exc_info.value.model == "qwen3-8b"
        finally:
            COST_LEDGER.reset()

    @pytest.mark.parametrize(
        ("bases", "tripped"),
        [
            (("http://127.0.0.1:8000/v1", "https://gw.example.com/v1"), True),
            (("http://127.0.0.1:8000/v1", "http://10.0.0.5:8000/v1"), False),
        ],
        ids=["local-and-remote", "both-local"],
    )
    def test_locality_is_per_call_across_threads(self, monkeypatch, bases, tripped):
        monkeypatch.setattr(ltc, "_COST_RECORDING", True)
        barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def synced():
            barrier.wait(timeout=5.0)
            return _model_response()

        def run(lm):
            try:
                lm("p")
            except BaseException as exc:  # noqa: BLE001 — surfaced via `errors`
                errors.append(exc)

        COST_LEDGER.reset()
        try:
            COST_LEDGER.set_ceiling(5.0)
            COST_LEDGER.set_allow_unpriced(False)
            with patch(
                "evolution.core.lm_timing_callback.litellm.completion_cost",
                side_effect=Exception("This model isn't mapped yet"),
            ):
                threads = [
                    threading.Thread(
                        target=run,
                        args=(_StubLM(synced, model="openai/qwen3-8b", api_base=base),),
                    )
                    for base in bases
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)
            assert errors == []
            exc = COST_LEDGER.abort_exception()
            if tripped:
                assert exc is not None
                assert exc.model == "qwen3-8b"
            else:
                assert exc is None
            assert COST_LEDGER.summary()["n_lm_cost_uncaptured"] == 2
        finally:
            COST_LEDGER.reset()

    def test_acall_context_carries_endpoint_locality(self):
        seen: list[bool] = []

        class _CapturingLM(_UnreachableLM):
            async def aforward(self, *args, **kwargs):
                seen.append(_CALL_CONTEXT.get().local_endpoint)
                raise RuntimeError("stop after capture")

        COST_LEDGER.reset()
        try:
            for base in ("http://localhost:11434/v1", "https://gw.example.com/v1"):
                with pytest.raises(RuntimeError, match="stop after capture"):
                    asyncio.run(_CapturingLM(model="stub", api_base=base).acall(prompt="x"))
            assert seen == [True, False]
        finally:
            COST_LEDGER.reset()


class TestPreflight:
    def test_unpriced_remote_models(self):
        models = [
            ("openai/gpt-4o-mini", None),
            ("openai/qwen3-8b", None),
            ("openai/llama3", "http://127.0.0.1:11434/v1"),
            ("openai/qwen3-8b", None),
            ("ollama/llama3", None),
            ("openai/Hermes-4-405B", "https://inference-api.nousresearch.com/v1"),
        ]
        assert unpriced_remote_models(models) == ["openai/qwen3-8b", "openai/Hermes-4-405B"]

    @pytest.mark.parametrize(
        ("ceiling", "allow", "raises"),
        [(5.0, False, True), (None, False, False), (5.0, True, False)],
    )
    def test_enforce_raises_only_with_ceiling_and_no_opt_out(self, ceiling, allow, raises):
        ledger = CostLedger()
        ledger._allow_unpriced = not allow
        models = [("openai/gpt-4o-mini", None), ("openai/qwen3-8b", None)]
        if raises:
            with pytest.raises(UnpricedModelRefused) as exc_info:
                enforce_unpriced_model_policy(
                    models, ceiling_usd=ceiling, allow_unpriced=allow, ledger=ledger,
                )
            assert exc_info.value.models == ["openai/qwen3-8b"]
            assert exc_info.value.ceiling_usd == 5.0
            assert str(exc_info.value) == (
                "A $5.0000 cost ceiling is set, but litellm has no price for: "
                "openai/qwen3-8b. Their calls would not count toward the ceiling. "
                "Use a priced model, or pass --allow-unpriced-models to run them "
                "unmetered."
            )
        else:
            enforce_unpriced_model_policy(
                models, ceiling_usd=ceiling, allow_unpriced=allow, ledger=ledger,
            )
        assert ledger._allow_unpriced is allow


def _usage_response(usage: dict | None, *, model: str = "openai/gpt-4.1-mini"):
    """A response whose ``usage`` carries exactly ``usage`` (nested dicts become
    detail objects); ``None`` means no usage object at all."""
    if usage is None:
        return SimpleNamespace(model=model)
    fields = {
        k: SimpleNamespace(**v) if isinstance(v, dict) else v for k, v in usage.items()
    }
    return SimpleNamespace(model=model, usage=SimpleNamespace(**fields))


def _record_with_cost(
    ledger: CostLedger, usage: dict | None, *, model: str = "openai/gpt-4.1-mini",
    cost=0.01, local_endpoint: bool = False,
):
    """Record one response through ``_record_response`` with ``completion_cost``
    spied; ``cost`` is its return value, or an exception it raises."""
    kwargs = (
        {"side_effect": cost} if isinstance(cost, BaseException) else {"return_value": cost}
    )
    with patch(
        "evolution.core.lm_timing_callback.litellm.completion_cost", **kwargs,
    ) as spy:
        status = _record_response(
            ledger, model=model, response=_usage_response(usage, model=model),
            generation=None, local_endpoint=local_endpoint,
        )
    return status, spy


_VALID = {"prompt_tokens": 10, "completion_tokens": 5}


def _malformed_warnings(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "malformed usage" in r.getMessage()
    ]


class TestCostStatus:
    """Usage counters are validated, not coerced: a call whose usage is
    malformed is never priced, adds nothing to the total, and is reported as
    a lower bound without tripping the unpriced-model abort."""

    @pytest.mark.parametrize(
        "usage",
        [
            {"prompt_tokens": True, "completion_tokens": 5},
            {"prompt_tokens": 5.5, "completion_tokens": 5},
            {"prompt_tokens": -1, "completion_tokens": 5},
            None,
            {"prompt_tokens": None, "completion_tokens": 5},
            {"prompt_tokens": 10, "completion_tokens": None},
            {**_VALID, "prompt_tokens_details": {"cached_tokens": 50}},
            {"prompt_tokens": float("nan"), "completion_tokens": 5},
            {"prompt_tokens": float("inf"), "completion_tokens": 5},
            {"prompt_tokens": float("-inf"), "completion_tokens": 5},
            {"prompt_tokens": "7", "completion_tokens": 5},
            {**_VALID, "completion_tokens_details": {"reasoning_tokens": -3}},
            {**_VALID, "prompt_tokens_details": {"cached_tokens": 2.5}},
        ],
        ids=[
            "bool", "fractional", "negative", "no-usage", "prompt-none",
            "completion-none", "cached-gt-prompt", "nan", "inf", "-inf", "str",
            "negative-reasoning", "fractional-cached",
        ],
    )
    def test_malformed_usage_not_priced(self, usage):
        ledger = CostLedger()
        status, spy = _record_with_cost(ledger, usage)
        s = ledger.summary()
        assert status == "malformed_usage"
        assert s["n_lm_malformed_usage"] == 1
        assert s["n_lm_cost_uncaptured"] == 0
        assert spy.call_count == 0
        assert s["total_usd"] == 0.0
        row = s["by_model"]["openai/gpt-4.1-mini"]
        assert (row["calls"], row["malformed_usage_calls"]) == (1, 1)

    @pytest.mark.parametrize("prompt_tokens", [5.0, 0, 5], ids=["integral-float", "zero", "int"])
    def test_valid_counters(self, prompt_tokens):
        ledger = CostLedger()
        status, spy = _record_with_cost(
            ledger, {"prompt_tokens": prompt_tokens, "completion_tokens": 3},
        )
        s = ledger.summary()
        assert status == "priced"
        assert spy.call_count == 1
        assert s["n_lm_malformed_usage"] == 0
        assert s["total_usd"] == 0.01
        row = s["by_model"]["openai/gpt-4.1-mini"]
        assert row["tokens_in_uncached"] == int(prompt_tokens)
        assert type(row["tokens_in_uncached"]) is int

    @pytest.mark.parametrize(
        ("cost_usd", "total_usd", "n_uncaptured"),
        [(0.01, 0.01, 0), (None, 0.0, 1)],
        ids=["priced", "unpriced"],
    )
    def test_record_derives_status_when_omitted(self, cost_usd, total_usd, n_uncaptured):
        ledger = CostLedger()
        ledger.record(
            model="m", prompt_tokens=10, cached_tokens=0, completion_tokens=5,
            reasoning_tokens=0, cost_usd=cost_usd,
        )
        s = ledger.summary()
        assert s["total_usd"] == total_usd
        assert s["n_lm_cost_uncaptured"] == n_uncaptured
        assert s["n_lm_malformed_usage"] == 0

    def test_cached_above_prompt_adds_no_cached_tokens(self):
        """More cached than prompted: the cached counter is the inconsistent
        one, so it adds 0; the valid prompt and completion counts still add."""
        ledger = CostLedger()
        status, _ = _record_with_cost(
            ledger, {**_VALID, "prompt_tokens_details": {"cached_tokens": 50}},
        )
        row = ledger.summary()["by_model"]["openai/gpt-4.1-mini"]
        assert status == "malformed_usage"
        assert row["tokens_in_cached"] == 0
        assert row["tokens_in_uncached"] == 10
        assert row["tokens_out"] == 5

    def test_absent_detail_objects_are_valid_zero(self):
        ledger = CostLedger()
        status, spy = _record_with_cost(
            ledger, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )
        s = ledger.summary()
        row = s["by_model"]["openai/gpt-4.1-mini"]
        assert status == "priced"
        assert spy.call_count == 1
        assert row["tokens_in_cached"] == 0
        assert row["reasoning_tokens"] == 0
        assert s["n_lm_malformed_usage"] == 0

    def test_absent_detail_counters_are_valid_zero(self):
        ledger = CostLedger()
        status, _ = _record_with_cost(
            ledger,
            {**_VALID, "prompt_tokens_details": {}, "completion_tokens_details": {}},
        )
        assert status == "priced"
        assert ledger.summary()["n_lm_malformed_usage"] == 0

    def test_only_valid_counters_summed(self):
        ledger = CostLedger()
        status, _ = _record_with_cost(
            ledger,
            {
                "prompt_tokens": 10,
                "completion_tokens": -1,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        )
        row = ledger.summary()["by_model"]["openai/gpt-4.1-mini"]
        assert status == "malformed_usage"
        assert row["tokens_in_uncached"] + row["tokens_in_cached"] == 10
        assert row["tokens_in_cached"] == 4
        assert row["tokens_out"] == 0

    def test_responses_api_usage_is_priced(self):
        response = ResponsesAPIResponse(
            id="r", object="response", created_at=1, model="gpt-5-codex",
            status="completed", output=[], parallel_tool_calls=False,
            tool_choice="auto", tools=[],
            usage={
                "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        )
        ledger = CostLedger()
        with patch(
            "evolution.core.lm_timing_callback.litellm.completion_cost",
            return_value=0.02,
        ) as spy:
            status = _record_response(
                ledger, model="gpt-5-codex", response=response, generation=None,
            )
        row = ledger.summary()["by_model"]["gpt-5-codex"]
        assert status == "priced"
        assert spy.call_count == 1
        assert (row["tokens_in_uncached"], row["tokens_in_cached"]) == (6, 4)
        assert (row["tokens_out"], row["reasoning_tokens"]) == (5, 2)

    def test_malformed_warns_once_per_model(self, caplog):
        caplog.set_level(logging.WARNING, logger="evolution.core.lm_timing_callback")
        ledger = CostLedger()
        bad = {"prompt_tokens": -1, "completion_tokens": 5}
        for _ in range(3):
            _record_with_cost(ledger, bad, model="model-a")
        _record_with_cost(ledger, bad, model="model-b")
        warnings = _malformed_warnings(caplog)
        assert len(warnings) == 2
        assert "'model-a'" in warnings[0].getMessage()
        assert "'model-b'" in warnings[1].getMessage()

        caplog.clear()
        ledger.reset()
        _record_with_cost(ledger, bad, model="model-a")
        assert len(_malformed_warnings(caplog)) == 1

    @pytest.mark.usefixtures("lm_seam")
    def test_cost_status_per_role_all_three(self):
        def lm(model: str, body: dict) -> dspy.LM:
            return dspy.LM(model, api_key="sk-fake", cache=False, mock_response=body)

        priced = _body("gpt-4.1-2025-04-14", "stop", "ok")
        malformed = _body("gpt-4.1-2025-04-14", "stop", "ok")
        malformed["usage"] = {"prompt_tokens": 3, "completion_tokens": -1, "total_tokens": 2}
        COST_LEDGER.set_allow_unpriced(True)
        with lm_role("judge"):
            lm("openai/gpt-4.1", priced)("x")
            lm("openai/gpt-4.1", malformed)("x")
            lm("openai/not-a-real-model", _body("not-a-real-model", "stop", "ok"))("x")
        by_role = COST_LEDGER.integrity_summary()["by_role"]
        assert by_role["judge"]["gpt-4.1"]["cost_status"] == {
            "priced": 1, "unpriced": 0, "malformed_usage": 1,
        }
        assert by_role["judge"]["not-a-real-model"]["cost_status"] == {
            "priced": 0, "unpriced": 1, "malformed_usage": 0,
        }
        assert COST_LEDGER.summary()["n_lm_malformed_usage"] == 1

    @pytest.mark.parametrize(
        "cost", [-0.01, float("nan"), float("inf")], ids=["negative", "nan", "inf"],
    )
    def test_non_finite_or_negative_cost_is_malformed(self, cost):
        ledger = CostLedger()
        status, spy = _record_with_cost(ledger, _VALID, cost=cost)
        s = ledger.summary()
        assert status == "malformed_usage"
        assert spy.call_count == 1
        assert s["n_lm_malformed_usage"] == 1
        assert s["n_lm_cost_uncaptured"] == 0
        assert s["total_usd"] == 0.0

    def test_unpriced_unchanged(self):
        ledger = CostLedger()
        status, _ = _record_with_cost(ledger, _VALID, cost=RuntimeError("unmapped"))
        s = ledger.summary()
        assert status == "unpriced"
        assert s["n_lm_cost_uncaptured"] == 1
        assert s["n_lm_malformed_usage"] == 0

    def test_malformed_does_not_trip_unpriced_abort(self):
        ledger = CostLedger()
        ledger.set_ceiling(1.0)
        ledger.set_allow_unpriced(False)
        _record_with_cost(ledger, {"prompt_tokens": -1, "completion_tokens": 5})
        _record_with_cost(ledger, _VALID, cost=float("nan"))
        assert ledger.abort_exception() is None

        _record_with_cost(ledger, _VALID, model="openai/qwen3-8b", cost=RuntimeError("x"))
        exc = ledger.abort_exception()
        assert exc is not None
        assert exc.reason == "unpriced_model"

    @pytest.mark.parametrize(
        ("cost_status", "cost_usd"),
        [("priced", None), ("unpriced", 0.1), ("malformed_usage", 0.1)],
    )
    def test_record_status_invariant(self, cost_status, cost_usd):
        ledger = CostLedger()
        with pytest.raises(
            ValueError, match="cost_usd must be set iff cost_status == 'priced'",
        ):
            ledger.record(
                model="m", prompt_tokens=1, cached_tokens=0, completion_tokens=1,
                reasoning_tokens=0, cost_usd=cost_usd, cost_status=cost_status,
            )
        assert ledger.summary()["by_model"] == {}

    def test_note_mentions_malformed(self):
        ledger = CostLedger()
        _record_with_cost(ledger, _VALID)
        _record_with_cost(ledger, {"prompt_tokens": -1, "completion_tokens": 5})
        note = uncaptured_cost_note(ledger.summary())
        assert note is not None
        assert "had malformed usage" in note
        assert note == (
            "1 of 2 in-process LM calls had malformed usage; "
            "the recorded total is a lower bound."
        )

    def test_note_combines_uncaptured_and_malformed(self):
        ledger = CostLedger()
        _record_with_cost(ledger, _VALID, cost=RuntimeError("unmapped"))
        _record_with_cost(ledger, {"prompt_tokens": -1, "completion_tokens": 5})
        assert uncaptured_cost_note(ledger.summary()) == (
            "1 of 2 in-process LM calls had uncaptured cost; "
            "1 of 2 in-process LM calls had malformed usage; "
            "the recorded total is a lower bound."
        )


_JUDGE_LOGGER = "evolution.core.lm_timing_callback"


def _empty_judge_scores() -> dict:
    return {
        "n_scores": 0,
        "n_off_format": 0,
        "by_class": dict.fromkeys(SCORE_CLASSES, 0),
        "by_judge": {},
    }


def _judge_score(ledger: CostLedger, **overrides) -> None:
    kwargs = dict(judge="skill_judge", arm="search", cls="clean", length=3, generation=None)
    kwargs.update(overrides)
    ledger.record_judge_score(**kwargs)


def _off_format_warnings(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if r.name == _JUDGE_LOGGER and r.levelno == logging.WARNING
        and "judge score off-format" in r.getMessage()
    ]


class TestJudgeScoreLedger:
    def test_empty_summary_is_the_all_zero_block(self):
        assert CostLedger().judge_score_summary() == _empty_judge_scores()

    def test_counts_per_class_judge_and_arm(self):
        ledger = CostLedger()
        _judge_score(ledger)
        _judge_score(ledger)
        _judge_score(ledger, cls="suspected_scale")
        _judge_score(ledger, arm="holdout/evolved", cls="unparseable")
        _judge_score(ledger, judge="tool_judge", arm="holdout/baseline", cls="clamped")
        _judge_score(ledger, judge="save_call_judge", cls="non_finite")
        summary = ledger.judge_score_summary()
        zero = dict.fromkeys(SCORE_CLASSES, 0)
        assert summary["by_judge"] == {
            "save_call_judge": {"search": {"n_scores": 1, **zero, "non_finite": 1}},
            "skill_judge": {
                "holdout/evolved": {"n_scores": 1, **zero, "unparseable": 1},
                "search": {"n_scores": 3, **zero, "clean": 2, "suspected_scale": 1},
            },
            "tool_judge": {"holdout/baseline": {"n_scores": 1, **zero, "clamped": 1}},
        }
        assert summary["by_class"] == {
            "clean": 2, "clamped": 1, "suspected_scale": 1, "non_finite": 1, "unparseable": 1,
        }
        assert summary["n_scores"] == 6
        assert summary["n_off_format"] == 4
        rows = [row for arms in summary["by_judge"].values() for row in arms.values()]
        assert summary["n_scores"] == sum(row["n_scores"] for row in rows)
        for cls in SCORE_CLASSES:
            assert summary["by_class"][cls] == sum(row[cls] for row in rows)
        assert summary["n_off_format"] == summary["n_scores"] - summary["by_class"]["clean"]

    def test_summary_orders_judges_and_arms(self):
        ledger = CostLedger()
        _judge_score(ledger, judge="tool_judge", arm="search")
        _judge_score(ledger, judge="skill_judge", arm="search")
        _judge_score(ledger, judge="skill_judge", arm="holdout/band")
        by_judge = ledger.judge_score_summary()["by_judge"]
        assert list(by_judge) == ["skill_judge", "tool_judge"]
        assert list(by_judge["skill_judge"]) == ["holdout/band", "search"]

    def test_reset_zeroes_counts(self):
        ledger = CostLedger()
        _judge_score(ledger, cls="unparseable")
        ledger.reset()
        assert ledger.judge_score_summary() == _empty_judge_scores()

    def test_stale_generation_is_dropped(self, caplog):
        caplog.set_level(logging.DEBUG, logger=_JUDGE_LOGGER)
        ledger = CostLedger()
        gen = ledger.generation
        ledger.reset()
        _judge_score(ledger, cls="unparseable", generation=gen)
        assert ledger.judge_score_summary() == _empty_judge_scores()
        debug = [
            r for r in caplog.records
            if r.name == _JUDGE_LOGGER and r.levelno == logging.DEBUG
            and "earlier run" in r.getMessage()
        ]
        assert len(debug) == 1
        assert _off_format_warnings(caplog) == []

    def test_current_generation_and_none_record(self):
        ledger = CostLedger()
        ledger.reset()
        _judge_score(ledger, generation=ledger.generation)
        _judge_score(ledger, generation=None)
        assert ledger.judge_score_summary()["n_scores"] == 2

    def test_warning_cap_per_judge_and_class(self, caplog):
        caplog.set_level(logging.WARNING, logger=_JUDGE_LOGGER)
        ledger = CostLedger()
        for arm in ("search", "search", "holdout/baseline", "holdout/baseline",
                    "holdout/evolved"):
            _judge_score(ledger, arm=arm, cls="unparseable", length=9)
        warnings = _off_format_warnings(caplog)
        assert len(warnings) == 3
        for record, arm in zip(warnings, ("search", "search", "holdout/baseline")):
            message = record.getMessage()
            assert "skill_judge" in message
            assert "unparseable" in message
            assert f"arm={arm}" in message
            assert "length=9" in message
        _judge_score(ledger, cls="suspected_scale")
        assert len(_off_format_warnings(caplog)) == 4
        assert "suspected_scale" in _off_format_warnings(caplog)[-1].getMessage()
        assert ledger.judge_score_summary()["by_class"]["unparseable"] == 5

    def test_clean_never_warns(self, caplog):
        caplog.set_level(logging.WARNING, logger=_JUDGE_LOGGER)
        ledger = CostLedger()
        for _ in range(5):
            _judge_score(ledger, cls="clean")
        assert _off_format_warnings(caplog) == []

    def test_another_judge_has_its_own_cap(self, caplog):
        caplog.set_level(logging.WARNING, logger=_JUDGE_LOGGER)
        ledger = CostLedger()
        for _ in range(4):
            _judge_score(ledger, cls="unparseable")
        _judge_score(ledger, judge="tool_judge", cls="unparseable")
        assert len(_off_format_warnings(caplog)) == 4

    def test_reset_rearms_the_warning_cap(self, caplog):
        caplog.set_level(logging.WARNING, logger=_JUDGE_LOGGER)
        ledger = CostLedger()
        for _ in range(4):
            _judge_score(ledger, cls="unparseable")
        assert len(_off_format_warnings(caplog)) == 3
        ledger.reset()
        _judge_score(ledger, cls="unparseable")
        assert len(_off_format_warnings(caplog)) == 4

    def test_warn_cap_constant(self):
        assert ltc.JUDGE_SCORE_WARN_CAP == 3

    def test_no_raw_text_reaches_summary_or_logs(self, caplog):
        caplog.set_level(logging.DEBUG, logger=_JUDGE_LOGGER)
        ledger = CostLedger()
        _judge_score(ledger, cls="unparseable", length=len("sk-SECRET-123"))
        gen = ledger.generation
        ledger.reset()
        _judge_score(ledger, cls="unparseable", length=len("sk-SECRET-123"), generation=gen)
        _judge_score(ledger, cls="unparseable", length=len("sk-SECRET-123"))
        text = json.dumps(ledger.judge_score_summary()) + "\n".join(
            r.getMessage() for r in caplog.records
        )
        assert "SECRET" not in text
        assert "sk-" not in text

    def test_ledger_record_takes_no_raw_text(self):
        params = list(inspect.signature(CostLedger.record_judge_score).parameters.values())[1:]
        assert [p.name for p in params] == ["judge", "arm", "cls", "length", "generation"]
        assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params)

    @pytest.mark.parametrize(
        "override", [{"judge": "other"}, {"arm": "holdout"}, {"cls": "weird"}],
    )
    def test_unknown_names_are_rejected(self, override):
        ledger = CostLedger()
        with pytest.raises(ValueError):
            _judge_score(ledger, **override)
        assert ledger.judge_score_summary() == _empty_judge_scores()

    @pytest.mark.parametrize("length", ["sk-SECRET-123", -1, 3.0, True])
    def test_length_must_be_a_non_negative_int(self, length):
        ledger = CostLedger()
        with pytest.raises(ValueError) as info:
            _judge_score(ledger, cls="unparseable", length=length)
        assert "SECRET" not in str(info.value)
        assert ledger.judge_score_summary() == _empty_judge_scores()

    def test_unknown_name_is_not_echoed(self):
        ledger = CostLedger()
        with pytest.raises(ValueError) as info:
            _judge_score(ledger, judge="sk-SECRET-judge")
        assert "SECRET" not in str(info.value)

    def test_bump_runs_under_the_lock(self, monkeypatch):
        ledger = CostLedger()
        real_bump = ledger._bump_judge_score
        calls = []

        def spy(row, cls):
            assert ledger._lock.locked()
            calls.append(cls)
            real_bump(row, cls)

        monkeypatch.setattr(ledger, "_bump_judge_score", spy)
        _judge_score(ledger, cls="clamped")
        assert calls == ["clamped"]
        assert ledger.judge_score_summary()["by_class"]["clamped"] == 1

    def test_two_concurrent_bumps_both_count(self, monkeypatch):
        ledger = CostLedger()
        barrier = threading.Barrier(2)

        def racy(row, cls):
            seen = row.counts[cls]
            try:
                barrier.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass
            row.counts[cls] = seen + 1

        monkeypatch.setattr(ledger, "_bump_judge_score", racy)
        args = dict(judge="skill_judge", arm="search", cls="clean", length=3, generation=None)
        threads = [
            threading.Thread(target=ledger.record_judge_score, kwargs=args) for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert ledger.judge_score_summary()["n_scores"] == 2

    def test_concurrent_records_sum_correctly(self):
        ledger = CostLedger()
        n_threads = 8
        per_thread = 500
        barrier = threading.Barrier(n_threads)

        def worker():
            barrier.wait()
            for _ in range(per_thread):
                _judge_score(ledger, cls="clean")

        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert ledger.judge_score_summary()["n_scores"] == n_threads * per_thread
