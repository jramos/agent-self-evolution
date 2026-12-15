"""End to end through the patched ``BaseLM``: every response a real
``dspy.LM``/``CodexLM`` processes reaches the active role scope and the
ledger's integrity counters, sync and async, chat and Responses, cache hits
included. Calls use litellm ``mock_response`` dicts or a patched
``litellm.responses``/``aresponses``, so nothing reaches the network.
"""

from __future__ import annotations

import logging
import time

import dspy
import litellm
import pytest
from dspy.clients.cache import Cache
from litellm.types.llms.openai import ResponsesAPIResponse

import evolution.core.lm_timing_callback as ltc
from evolution.core.codex_lm import CodexLM, _reset_state_for_tests
from evolution.core.lm_integrity import LMOutputTruncated, active_scope, lm_role
from evolution.core.lm_timing_callback import COST_LEDGER
from tests.core.test_codex_lm import _jwt_with_account
from tests.core.test_lm_cost_seam import _acall, _amock_only, _mock_only


@pytest.fixture(autouse=True)
def _seam_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "completion", _mock_only)
    monkeypatch.setattr(litellm, "acompletion", _amock_only)
    monkeypatch.setattr(ltc, "_COST_RECORDING", True)
    monkeypatch.setattr(litellm, "success_callback", list(litellm.success_callback or []))
    COST_LEDGER.reset()
    yield
    COST_LEDGER.reset()


def _body(model: str, finish_reason: str, content: str = "[[ ## answer ## ]]\ncut") -> dict:
    return {
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 7, "total_tokens": 10},
    }


def _truncated_lm(**kwargs) -> dspy.LM:
    kwargs.setdefault("cache", False)
    return dspy.LM(
        "openai/gpt-4.1",
        max_tokens=50,
        api_key="sk-fake",
        mock_response=_body("gpt-4.1-2025-04-14", "length"),
        **kwargs,
    )


def _row(role: str, model: str) -> dict:
    return COST_LEDGER.integrity_summary()["by_role"][role][model]


def test_sync_chat_truncation_recorded_under_role():
    lm = _truncated_lm()
    with lm_role("judge") as scope:
        lm("x")
    assert _row("judge", "gpt-4.1") == {
        "responses": 1,
        "cache_hits": 0,
        "truncated": 1,
        "unknown_completion": 0,
        "unknown_reasons": {},
        "max_output_tokens": [50],
        "served_models": {"gpt-4.1-2025-04-14": 1},
        "served_model_mismatch": 0,
        "cost_status": {"priced": 1, "unpriced": 0, "malformed_usage": 0},
    }
    assert [(m, cap, f.state) for m, cap, f in scope.facts] == [("gpt-4.1", 50, "truncated")]
    with pytest.raises(LMOutputTruncated):
        scope.raise_if_incomplete()


def test_unpriced_model_counted_unpriced():
    COST_LEDGER.set_allow_unpriced(True)
    lm = dspy.LM(
        "openai/not-a-real-model",
        api_key="sk-fake",
        cache=False,
        mock_response=_body("not-a-real-model", "stop", "ok"),
    )
    lm("x")
    assert _row("unscoped", "not-a-real-model")["cost_status"] == {
        "priced": 0, "unpriced": 1, "malformed_usage": 0,
    }


def test_async_chat_truncation_recorded():
    lm = _truncated_lm()
    _acall(lm, "x")
    row = _row("unscoped", "gpt-4.1")
    assert (row["responses"], row["truncated"]) == (1, 1)


def test_responses_sync_and_async_via_codexlm(monkeypatch):
    body = {
        "id": "r",
        "object": "response",
        "created_at": 1,
        "model": "gpt-5-codex",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [
            {
                "type": "message",
                "id": "m",
                "role": "assistant",
                "status": "incomplete",
                "content": [{"type": "output_text", "text": "cut", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }

    def fake_responses(**kwargs):
        return ResponsesAPIResponse(**body)

    async def fake_aresponses(**kwargs):
        return ResponsesAPIResponse(**body)

    monkeypatch.setattr(litellm, "responses", fake_responses)
    monkeypatch.setattr(litellm, "aresponses", fake_aresponses)
    _reset_state_for_tests()
    try:
        lm = CodexLM(
            model="gpt-5-codex",
            access_token=_jwt_with_account("acct-1"),
            refresh_token="rt",
            expires_at=time.time() + 3600,
            cache=False,
        )
        lm("x")
        _acall(lm, "y")
    finally:
        _reset_state_for_tests()
    row = _row("unscoped", "gpt-5-codex")
    assert row["truncated"] == 2
    assert row["max_output_tokens"] == [16000]


def test_cache_hit_replays_truncation(monkeypatch):
    monkeypatch.setattr(
        dspy,
        "cache",
        Cache(
            enable_disk_cache=False,
            enable_memory_cache=True,
            disk_cache_dir="",
            disk_size_limit_bytes=0,
            memory_max_entries=100,
        ),
    )
    lm = _truncated_lm(cache=True)
    lm("same")
    lm("same")
    row = _row("unscoped", "gpt-4.1")
    assert (row["responses"], row["cache_hits"], row["truncated"]) == (2, 1, 2)
    assert row["cost_status"] == {"priced": 1, "unpriced": 0, "malformed_usage": 0}
    assert COST_LEDGER.summary()["by_model"]["gpt-4.1"]["calls"] == 1


def _complete_lm() -> dspy.LM:
    return dspy.LM(
        "openai/gpt-4.1",
        max_tokens=50,
        api_key="sk-fake",
        cache=False,
        mock_response=_body("gpt-4.1-2025-04-14", "stop", "ok"),
    )


class _ChoicesRaise:
    model = "gpt-4.1"

    @property
    def choices(self):
        raise RuntimeError("provider response object is broken")


def test_facts_error_degrades_to_unknown_and_the_call_returns(monkeypatch):
    real_response_facts = ltc.response_facts
    monkeypatch.setattr(
        ltc, "response_facts", lambda response: real_response_facts(_ChoicesRaise())
    )
    lm = _complete_lm()
    with lm_role("judge") as scope:
        assert lm("x") == ["ok"]
    assert [(f.state, f.reason) for _, _, f in scope.facts] == [("unknown", "facts_error")]
    assert _row("judge", "gpt-4.1")["unknown_reasons"] == {"facts_error": 1}


def test_integrity_record_failure_never_breaks_the_call(monkeypatch, caplog):
    def broken(**kwargs):
        raise KeyError("boom")

    monkeypatch.setattr(COST_LEDGER, "record_response_facts", broken)
    lm = _complete_lm()
    with caplog.at_level(logging.WARNING, logger="evolution.core.lm_timing_callback"):
        with lm_role("judge") as scope:
            assert lm("x") == ["ok"]
    assert [f.state for _, _, f in scope.facts] == ["complete"]
    assert any("integrity" in r.getMessage() for r in caplog.records)


def test_incomplete_warned_once_with_cost_recording_off(monkeypatch, caplog):
    monkeypatch.setattr(ltc, "_COST_RECORDING", False)
    lm = _truncated_lm()
    with caplog.at_level(logging.WARNING, logger="evolution.core.lm_timing_callback"):
        with lm_role("judge"):
            lm("x")
            lm("y")
        COST_LEDGER.reset()
        with lm_role("judge"):
            lm("z")
    warnings = [r.getMessage() for r in caplog.records if "truncated" in r.getMessage()]
    assert len(warnings) == 2
    assert "judge LM output truncated (length) from model 'gpt-4.1'" in warnings[0]
    assert COST_LEDGER.integrity_summary()["by_role"] == {}


def test_unscoped_call_records_under_unscoped():
    lm = _truncated_lm()
    with pytest.raises(RuntimeError):
        with lm_role("judge"):
            raise RuntimeError("boom")
    assert active_scope() is None
    lm("x")
    assert list(COST_LEDGER.integrity_summary()["by_role"]) == ["unscoped"]


def test_reset_mid_call_drops_record_but_scope_still_raises(monkeypatch):
    original_started = COST_LEDGER._call_started

    def started_then_reset() -> int:
        generation = original_started()
        COST_LEDGER.reset()
        return generation

    monkeypatch.setattr(COST_LEDGER, "_call_started", started_then_reset)
    lm = _truncated_lm()
    with lm_role("judge") as scope:
        lm("x")
    assert COST_LEDGER.integrity_summary() == {
        "n_truncated": 0,
        "n_unknown_completion": 0,
        "n_served_model_mismatch": 0,
        "by_role": {},
    }
    assert len(scope.facts) == 1
    with pytest.raises(LMOutputTruncated):
        scope.raise_if_incomplete()


@pytest.fixture
def litellm_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"completion": 0, "acompletion": 0}

    def counting(**kw):
        calls["completion"] += 1
        return _mock_only(**kw)

    async def acounting(**kw):
        calls["acompletion"] += 1
        return await _amock_only(**kw)

    monkeypatch.setattr(litellm, "completion", counting)
    monkeypatch.setattr(litellm, "acompletion", acounting)
    return calls


def _gpt5_truncated_lm() -> dspy.LM:
    return dspy.LM(
        "openai/gpt-5-mini",
        temperature=1.0,
        max_tokens=16000,
        api_key="sk-fake",
        cache=False,
        mock_response=_body("gpt-5-mini-2025-08-07", "length"),
    )


def _assert_one_truncated_reflection_call(scope) -> None:
    assert COST_LEDGER.summary()["by_model"]["gpt-5-mini"]["calls"] == 1
    assert _row("reflection", "gpt-5-mini")["truncated"] == 1
    with pytest.raises(LMOutputTruncated):
        scope.raise_if_incomplete()


def test_gpt5_truncation_sync_reaches_guard(litellm_calls):
    lm = _gpt5_truncated_lm()
    with dspy.context(lm=lm), lm_role("reflection") as scope:
        dspy.Predict("question -> answer")(question="q")
    assert litellm_calls["completion"] == 1
    _assert_one_truncated_reflection_call(scope)


def test_gpt5_truncation_async_reaches_guard(litellm_calls):
    lm = _gpt5_truncated_lm()
    with lm_role("reflection") as scope:
        _acall(lm, "x")
    assert litellm_calls["acompletion"] == 1
    _assert_one_truncated_reflection_call(scope)


def test_seam_pins():
    from dspy.clients.lm import LM

    assert getattr(LM._check_truncation, "_lm_integrity_patched", False) is True
    assert ltc._ORIGINAL_CHECK_PARAMS == ["self", "results"]


class _NoCheck:
    def forward(self, results):
        self._check_truncation(results)

    async def aforward(self, results):
        self._check_truncation(results)


class _ExtraParam(_NoCheck):
    def _check_truncation(self, results, extra):
        pass


class _ForwardLacksCall:
    def _check_truncation(self, results):
        pass

    def forward(self, results):
        return results

    async def aforward(self, results):
        self._check_truncation(results)


class _AforwardLacksCall:
    def _check_truncation(self, results):
        pass

    def forward(self, results):
        self._check_truncation(results)

    async def aforward(self, results):
        return results


@pytest.mark.parametrize(
    ("lm_cls", "detail"),
    [
        (_NoCheck, "no LM._check_truncation"),
        (_ExtraParam, "parameters are ['self', 'results', 'extra']"),
        (_ForwardLacksCall, "LM.forward does not call"),
        (_AforwardLacksCall, "LM.aforward does not call"),
    ],
)
def test_seam_fail_fast(lm_cls, detail):
    with pytest.raises(RuntimeError, match="LM._check_truncation seam changed") as excinfo:
        ltc._verify_dspy_truncation_seam(lm_cls)
    message = str(excinfo.value)
    assert message.startswith(f"dspy {dspy.__version__}: LM._check_truncation seam changed")
    assert detail in message
    assert "docs/dependencies.md" in message


def test_seam_fail_fast_when_source_unreadable(monkeypatch):
    from dspy.clients.lm import LM

    def unreadable(obj):
        raise OSError("could not get source code")

    monkeypatch.setattr(ltc.inspect, "getsource", unreadable)
    with pytest.raises(RuntimeError, match="LM._check_truncation seam changed") as excinfo:
        ltc._verify_dspy_truncation_seam(LM)
    assert "source unavailable" in str(excinfo.value)


def test_install_idempotent():
    from dspy.clients.base_lm import BaseLM
    from dspy.clients.lm import LM

    ltc._install_cost_ceiling_lm_guard()
    check, call = LM._check_truncation, BaseLM.__call__
    ltc._install_cost_ceiling_lm_guard()
    assert LM._check_truncation is check
    assert BaseLM.__call__ is call


def test_install_fails_fast_when_check_missing(monkeypatch):
    import dspy.clients.lm

    monkeypatch.setattr(dspy.clients.lm, "LM", _NoCheck)
    with pytest.raises(RuntimeError, match="LM._check_truncation seam changed"):
        ltc._neutralise_dspy_truncation_check()
