"""Agent usage-counter validation and cache-aware pricing (litellm's local price map only)."""
import logging

import litellm
import pytest

from evolution.validation import agent_cost
from evolution.validation.agent_cost import (
    INVALID,
    UsageReading,
    price_agent_tokens,
    read_count,
    read_usd,
)


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    monkeypatch.setattr(agent_cost, "_WARNED", set())


def _recorder(monkeypatch, result):
    calls: list[dict] = []

    def fake_cost_per_token(**kwargs):
        calls.append(kwargs)
        return result

    monkeypatch.setattr(litellm, "cost_per_token", fake_cost_per_token)
    return calls


def test_sonnet_cache_aware_hand_sum():
    reading = UsageReading(input_tokens=50, output_tokens=800,
                           cache_read_tokens=30000, cache_write_tokens=18000)
    priced = price_agent_tokens("claude-sonnet-4-5", reading)
    assert priced == pytest.approx(0.08865)
    info = litellm.get_model_info("claude-sonnet-4-5")
    hand_sum = (50 * info["input_cost_per_token"]
                + 800 * info["output_cost_per_token"]
                + 30000 * info["cache_read_input_token_cost"]
                + 18000 * info["cache_creation_input_token_cost"])
    assert priced == pytest.approx(hand_sum)


def test_write_tokens_at_input_rate_without_write_price():
    priced = price_agent_tokens("gpt-4o-mini", UsageReading(cache_write_tokens=18000))
    assert priced == pytest.approx(0.0027)


def test_read_tokens_at_input_rate_without_read_price():
    priced = price_agent_tokens("gpt-3.5-turbo", UsageReading(cache_read_tokens=10000))
    assert priced == pytest.approx(0.005)


def test_unknown_model_still_priced_without_bucket_kwargs(monkeypatch):
    calls = _recorder(monkeypatch, (0.001, 0.002))
    reading = UsageReading(input_tokens=100, output_tokens=50, cache_read_tokens=7)
    assert price_agent_tokens("some-model", reading) == pytest.approx(0.003)
    assert len(calls) == 1
    assert calls[0]["prompt_tokens"] == 107
    assert "cache_read_input_tokens" not in calls[0]


@pytest.mark.parametrize("value, expected", [
    ("5", INVALID), (True, INVALID), (False, INVALID), (-1, INVALID), (1.0, INVALID),
    (float("nan"), INVALID), (float("inf"), INVALID), (float("-inf"), INVALID), ([1], INVALID),
    (None, None), (0, 0), (7, 7),
])
def test_read_count(value, expected):
    got = read_count(value)
    if expected is INVALID or expected is None:
        assert got is expected
    else:
        assert got == expected and type(got) is int


@pytest.mark.parametrize("value, expected", [
    (float("nan"), INVALID), (float("inf"), INVALID), (-0.01, INVALID), (True, INVALID),
    ("0.1", INVALID),
    (None, None), (0.0, 0.0), (0.02, 0.02), (3, 3.0),
])
def test_read_usd(value, expected):
    got = read_usd(value)
    if expected is INVALID or expected is None:
        assert got is expected
    else:
        assert got == expected and type(got) is float


def test_invalid_sentinel_repr():
    assert repr(INVALID) == "INVALID"


@pytest.mark.parametrize("components", [
    (float("inf"), 0.0), (float("nan"), 0.0), (0.0, float("inf")), (1e308, 1e308),
])
def test_non_finite_components_return_none(monkeypatch, components):
    _recorder(monkeypatch, components)
    assert price_agent_tokens("some-model", UsageReading(input_tokens=10, output_tokens=5)) is None


def test_negative_component_returns_none(monkeypatch):
    _recorder(monkeypatch, (-0.01, 0.02))
    assert price_agent_tokens("some-model", UsageReading(input_tokens=10, output_tokens=5)) is None


def test_invalid_reading_never_priced(monkeypatch):
    calls = _recorder(monkeypatch, (0.001, 0.002))
    reading = UsageReading.from_counts(input_tokens="5", output_tokens=10)
    assert reading.invalid is True
    assert price_agent_tokens("claude-sonnet-4-5", reading) is None
    assert calls == []


def test_missing_vs_reported_zero():
    r = UsageReading.from_counts(input_tokens=10, output_tokens=0, cache_read_tokens=None)
    assert r.reported == {"input_tokens", "output_tokens"}
    assert r.as_tokens(reported_only=True) == {"input_tokens": 10, "output_tokens": 0}
    assert r.as_tokens() == {"input_tokens": 10, "output_tokens": 0,
                             "cache_read_tokens": 0, "cache_write_tokens": 0}


def test_reported_reasoning_appears_in_default_tokens():
    r = UsageReading.from_counts(input_tokens=1, reasoning_tokens=4)
    assert r.as_tokens()["reasoning_tokens"] == 4


def test_invalid_counter_warns_once_per_field(caplog):
    with caplog.at_level(logging.WARNING):
        UsageReading.from_counts(input_tokens="x")
        UsageReading.from_counts(input_tokens="x")
        UsageReading.from_counts(output_tokens=-1)
    records = [r.getMessage() for r in caplog.records
               if "invalid agent usage counter" in r.getMessage()]
    assert len(records) == 2
    assert any("input_tokens" in m for m in records)
    assert any("output_tokens" in m for m in records)


def test_reasoning_not_priced():
    without = price_agent_tokens("gpt-4o-mini", UsageReading(input_tokens=100, output_tokens=50))
    with_reasoning = price_agent_tokens(
        "gpt-4o-mini", UsageReading(input_tokens=100, output_tokens=50, reasoning_tokens=40),
    )
    assert without is not None
    assert with_reasoning == without


def test_all_zero_returns_none(monkeypatch):
    calls = _recorder(monkeypatch, (0.001, 0.002))
    assert price_agent_tokens("gpt-4o-mini", UsageReading()) is None
    assert price_agent_tokens("gpt-4o-mini", UsageReading(reasoning_tokens=40)) is None
    assert calls == []


def test_no_model_returns_none():
    assert price_agent_tokens(None, UsageReading(input_tokens=5, output_tokens=5)) is None
    assert price_agent_tokens("", UsageReading(input_tokens=5, output_tokens=5)) is None


def test_readings_add():
    a = UsageReading.from_counts(input_tokens=1, output_tokens=2)
    b = UsageReading.from_counts(input_tokens=3, cache_read_tokens=4, output_tokens="x")
    total = a + b
    assert (total.input_tokens, total.output_tokens, total.cache_read_tokens) == (4, 2, 4)
    assert total.invalid is True
    assert total.reported == {"input_tokens", "output_tokens", "cache_read_tokens"}


def _price_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if "could not price agent usage" in r.getMessage()]


def test_unpriceable_model_with_tokens_warns_once(caplog):
    reading = UsageReading(input_tokens=10, output_tokens=5)
    with caplog.at_level(logging.WARNING):
        assert price_agent_tokens("zz-unknown-model", reading) is None
        assert price_agent_tokens("zz-unknown-model", reading) is None
    messages = _price_warnings(caplog)
    assert messages == ["could not price agent usage for model 'zz-unknown-model'; "
                        "that usage is left unpriced"]


@pytest.mark.parametrize("components", [(0.0, 0.0), (-0.01, 0.02), (float("inf"), 0.0)])
def test_unpriced_result_warns(monkeypatch, caplog, components):
    _recorder(monkeypatch, components)
    with caplog.at_level(logging.WARNING):
        price_agent_tokens("some-model", UsageReading(input_tokens=10, output_tokens=5))
    assert len(_price_warnings(caplog)) == 1


def test_zero_token_reading_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING):
        price_agent_tokens("zz-unknown-model", UsageReading())
    assert _price_warnings(caplog) == []


def test_counter_warning_says_usage_left_unpriced(caplog):
    with caplog.at_level(logging.WARNING):
        UsageReading.from_counts(input_tokens="x")
    assert "invalid agent usage counter input_tokens='x'; that usage is left unpriced" \
        in caplog.messages
