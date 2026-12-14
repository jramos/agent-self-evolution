"""Pins the dspy seam the LM cost guard records through, end to end.

Calls go through a real ``dspy.LM`` and litellm's ``mock_response`` path:
``litellm.completion``/``acompletion`` are restored to the originals only for
calls that carry ``mock_response``, so nothing reaches the network.
"""

from __future__ import annotations

import asyncio
import inspect
import time

import dspy
import litellm
import pytest
from dspy.clients.base_lm import BaseLM

import evolution.core.lm_timing_callback as ltc
from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    _ledger_key,
    register_litellm_cost_callback,
)
from tests.conftest import _ORIGINAL_LM_APIS


def _mock_only(**kw):
    assert "mock_response" in kw, "only mock_response calls may reach litellm"
    return _ORIGINAL_LM_APIS["completion"](**kw)


async def _amock_only(**kw):
    assert "mock_response" in kw, "only mock_response calls may reach litellm"
    return await _ORIGINAL_LM_APIS["acompletion"](**kw)


def _acall(lm: dspy.LM, prompt: str):
    """Run ``lm.acall``, then let the success-logging tasks litellm spawned on
    this loop finish before it closes, so no queued handler is left unawaited.
    """
    async def go():
        out = await lm.acall(prompt)
        me = asyncio.current_task()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            await asyncio.sleep(0.005)
            spawned = [
                t for t in asyncio.all_tasks()
                if t is not me
                and t.get_coro().__qualname__ != "LoggingWorker._worker_loop"
            ]
            if not spawned:
                break
        return out

    return asyncio.run(go())


def _total_calls() -> int:
    return sum(r["calls"] for r in COST_LEDGER.summary()["by_model"].values())


def _poll_calls(expected: int, timeout_s: float) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _total_calls() == expected:
            return expected
        time.sleep(0.02)
    return _total_calls()


@pytest.fixture(autouse=True)
def _seam_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "completion", _mock_only)
    monkeypatch.setattr(litellm, "acompletion", _amock_only)
    monkeypatch.setattr(ltc, "_COST_RECORDING", True)
    monkeypatch.setattr(litellm, "success_callback", list(litellm.success_callback or []))
    COST_LEDGER.reset()
    yield
    COST_LEDGER.reset()


@pytest.fixture
def lm() -> dspy.LM:
    return dspy.LM("openai/gpt-4o-mini", mock_response="ok", api_key="sk-fake", cache=False)


class TestDspyResponseSeam:
    def test_raw_response_passes_through_process_lm_response(self, monkeypatch, lm):
        seen: list[str] = []
        current = BaseLM._process_lm_response

        def spy(self, response, prompt, messages, **kwargs):
            seen.append(type(response).__name__)
            return current(self, response, prompt, messages, **kwargs)

        monkeypatch.setattr(BaseLM, "_process_lm_response", spy)
        lm("s")
        _acall(lm, "a")

        assert seen == ["ModelResponse", "ModelResponse"], (
            "dspy no longer routes the raw provider response through "
            "BaseLM._process_lm_response for __call__ and acall; the cost guard "
            "records nothing and the ceiling is blind. Re-pin the seam "
            "(docs/dependencies.md, dspy section)."
        )
        params = list(inspect.signature(BaseLM._process_lm_response).parameters)
        assert params[:4] == ["self", "response", "prompt", "messages"]

    def test_cost_lands_before_call_returns(self, lm):
        for i in range(1, 6):
            lm(f"c{i}")
            assert _total_calls() == i

    def test_async_call_is_recorded(self, lm):
        _acall(lm, "a")
        assert _total_calls() == 1

    def test_guarded_call_is_recorded_once(self, lm):
        register_litellm_cost_callback()
        lm("s")
        _acall(lm, "a")
        assert _total_calls() == 2

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            assert _total_calls() == 2, (
                "a guarded LM call was recorded twice: the litellm success callback "
                "no longer sees the guard's context var. It relies on litellm running "
                "callbacks under copy_context() of the calling thread."
            )
            time.sleep(0.02)

        litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "direct"}],
            mock_response="ok",
            api_key="sk-fake",
        )
        assert _poll_calls(3, timeout_s=2.0) == 3, (
            "a direct litellm.completion call was not recorded: the success "
            "callback must still cover calls made outside the dspy guard"
        )


class TestLedgerKey:
    @pytest.mark.parametrize(
        ("model", "kwargs", "expected"),
        [
            ("openai/gpt-4o-mini", {}, "gpt-4o-mini"),
            ("openrouter/google/gemini-2.5-flash", {}, "google/gemini-2.5-flash"),
            ("anthropic/claude-sonnet-4-5", {}, "claude-sonnet-4-5"),
            ("gemini/gemini-2.5-flash", {}, "gemini-2.5-flash"),
            ("openai/qwen3-8b", {"api_base": "http://localhost:11434/v1"}, "qwen3-8b"),
            ("ollama_chat/llama3", {}, "llama3"),
            (
                "bedrock/us.anthropic.claude-sonnet-4-6", {},
                "us.anthropic.claude-sonnet-4-6",
            ),
            (
                "openai/Hermes-4-405B",
                {"api_base": "https://inference-api.nousresearch.com/v1"},
                "Hermes-4-405B",
            ),
        ],
    )
    def test_ledger_key_matches_litellm_normalisation(self, model, kwargs, expected):
        assert _ledger_key(dspy.LM(model, cache=False, **kwargs)) == expected

    def test_ledger_key_falls_back_to_model_name(self):
        assert _ledger_key(dspy.LM("not-a-provider-model", cache=False)) == (
            "not-a-provider-model"
        )
