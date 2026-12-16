"""Unit tests for ``evolution.core.lm_integrity`` and the ledger's integrity
counters: completion classification, served-model comparison, role scopes and
the per-role summary.
"""

from __future__ import annotations

import logging
import pickle
from types import SimpleNamespace

import pytest
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    convert_to_model_response_object,
)
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import Choices, ModelResponse

import evolution.core.lm_integrity as lm_integrity
from evolution.core.lm_integrity import (
    UNREPORTED,
    LMOutputIncomplete,
    LMOutputTruncated,
    LMOutputUnverified,
    SCORE_CLASSES,
    ResponseFacts,
    active_scope,
    classify_score_string,
    lm_role,
    normalize_model_id,
    response_facts,
    same_model,
)
from evolution.core.lm_timing_callback import CostLedger


def _choice(finish_reason: str | None) -> Choices:
    return Choices(
        finish_reason=finish_reason,
        index=0,
        message={"role": "assistant", "content": "x"},
    )


def _chat(*finish_reasons: str | None, model: str = "gpt-4.1-2025-04-14") -> ModelResponse:
    return ModelResponse(model=model, choices=[_choice(fr) for fr in finish_reasons])


def _responses(status: str | None, reason: str | None = None) -> ResponsesAPIResponse:
    body: dict = {
        "id": "r",
        "object": "response",
        "created_at": 1,
        "model": "gpt-5-codex",
        "status": status,
        "output": [],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    if reason is not None:
        body["incomplete_details"] = {"reason": reason}
    return ResponsesAPIResponse(**body)


TRUNCATED = ResponseFacts(state="truncated", reason="length", served_model="gpt-4.1")
COMPLETE = ResponseFacts(state="complete", reason="stop", served_model="gpt-4.1")
UNKNOWN = ResponseFacts(state="unknown", reason="content_filter", served_model="gpt-4.1")


class TestResponseFactsChat:
    @pytest.mark.parametrize(
        ("finish_reason", "state", "reason"),
        [
            ("length", "truncated", "length"),
            ("stop", "complete", "stop"),
            ("tool_calls", "complete", "tool_calls"),
            ("function_call", "complete", "function_call"),
            ("content_filter", "unknown", "content_filter"),
            ("foo", "unknown", "native:foo"),
            ("end_turn", "complete", "stop"),
        ],
    )
    def test_single_choice(self, finish_reason, state, reason):
        facts = response_facts(_chat(finish_reason))
        assert (facts.state, facts.reason) == (state, reason)

    def test_served_model_is_the_response_model(self):
        assert response_facts(_chat("stop")).served_model == "gpt-4.1-2025-04-14"

    @pytest.mark.parametrize(
        ("native", "finish_reason", "state", "reason"),
        [
            ("stop", "stop", "complete", "stop"),
            ("tool_calls", "tool_calls", "complete", "tool_calls"),
            ("foo", "stop", "unknown", "native:foo"),
        ],
    )
    def test_native_finish_reason_from_the_wire(self, native, finish_reason, state, reason):
        """Gateways such as OpenRouter send ``native_finish_reason`` on every
        reply; litellm keeps it in ``provider_specific_fields``."""
        wire = {
            "id": "r",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "native_finish_reason": native,
                    "message": {"role": "assistant", "content": "x"},
                }
            ],
        }
        response = convert_to_model_response_object(
            response_object=wire, model_response_object=ModelResponse()
        )
        assert response.choices[0].provider_specific_fields == {"native_finish_reason": native}
        facts = response_facts(response)
        assert (facts.state, facts.reason) == (state, reason)

    def test_no_choices_is_unknown(self):
        facts = response_facts(ModelResponse(model="m", choices=[]))
        assert (facts.state, facts.reason) == ("unknown", "no_choices")

    @pytest.mark.parametrize(
        ("finish_reasons", "state", "reason"),
        [
            (("stop", "length"), "truncated", "length"),
            (("stop", "content_filter"), "unknown", "content_filter"),
            (("length", "content_filter"), "truncated", "length"),
        ],
    )
    def test_multi_choice_takes_the_worst(self, finish_reasons, state, reason):
        facts = response_facts(_chat(*finish_reasons))
        assert (facts.state, facts.reason) == (state, reason)

    def test_choice_without_finish_reason_attribute_is_unknown(self):
        response = SimpleNamespace(
            model="m", choices=[SimpleNamespace(message={"content": "x"})]
        )
        facts = response_facts(response)
        assert (facts.state, facts.reason) == ("unknown", "no_finish_reason")

    def test_choice_with_none_finish_reason_is_unknown(self):
        response = SimpleNamespace(
            model="m",
            choices=[SimpleNamespace(finish_reason=None, message={"content": "x"})],
        )
        facts = response_facts(response)
        assert (facts.state, facts.reason) == ("unknown", "no_finish_reason")


class TestResponseFactsResponses:
    def test_completed_is_complete(self):
        facts = response_facts(_responses("completed"))
        assert (facts.state, facts.reason) == ("complete", "status:completed")
        assert facts.served_model == "gpt-5-codex"

    def test_incomplete_on_output_cap_is_truncated(self):
        facts = response_facts(_responses("incomplete", "max_output_tokens"))
        assert (facts.state, facts.reason) == ("truncated", "incomplete:max_output_tokens")

    def test_incomplete_on_content_filter_is_unknown(self):
        facts = response_facts(_responses("incomplete", "content_filter"))
        assert (facts.state, facts.reason) == ("unknown", "incomplete:content_filter")

    def test_missing_status_is_unknown(self):
        facts = response_facts(_responses(None))
        assert (facts.state, facts.reason) == ("unknown", "status:None")


class TestLitellmNormalisationPins:
    """litellm rewrites the finish reason before the guard sees it; these pin
    the rewrites ``response_facts`` is written against.
    """

    def test_missing_reason_defaults_to_stop(self):
        assert Choices().finish_reason == "stop"

    def test_max_tokens_maps_to_length(self):
        assert Choices(finish_reason="max_tokens").finish_reason == "length"

    def test_unmapped_reason_is_kept_as_native(self):
        choice = Choices(finish_reason="foo")
        assert choice.finish_reason == "stop"
        assert choice.provider_specific_fields == {"native_finish_reason": "foo"}


class TestSameModel:
    @pytest.mark.parametrize(
        ("requested", "served"),
        [
            ("gpt-4.1", "gpt-4.1-2025-04-14"),
            ("claude-sonnet-4-5", "claude-sonnet-4-5-20250929"),
            ("qwen3-8b", "Qwen/Qwen3-8B"),
        ],
    )
    def test_alias_and_snapshot_match(self, requested, served):
        assert same_model(requested, served)

    @pytest.mark.parametrize(
        ("requested", "served"),
        [
            ("gpt-4.1", "gpt-4.1-mini-2025-04-14"),
            ("gpt-5-mini", "gpt-5-nano-2025-08-07"),
            ("gpt-4o", "gpt-4o-mini"),
        ],
    )
    def test_different_models_do_not_match(self, requested, served):
        assert not same_model(requested, served)

    def test_normalize_strips_prefix_case_and_snapshot(self):
        assert normalize_model_id("openai/GPT-4.1-2025-04-14") == "gpt-4.1"
        assert normalize_model_id("claude-sonnet-4-5-20250929") == "claude-sonnet-4-5"


class TestScope:
    def test_no_scope_outside_lm_role(self):
        assert active_scope() is None

    def test_inner_scope_receives_events_and_outer_none(self):
        with lm_role("judge") as outer:
            with lm_role("task") as inner:
                assert active_scope() is inner
                inner.add("gpt-4.1", 100, COMPLETE)
            assert active_scope() is outer
        assert active_scope() is None
        assert outer.facts == []
        assert inner.facts == [("gpt-4.1", 100, COMPLETE)]
        assert (outer.role, inner.role) == ("judge", "task")

    def test_no_entries_does_not_raise(self):
        with lm_role("task") as scope:
            pass
        scope.raise_if_incomplete()

    def test_last_response_complete_does_not_raise(self):
        with lm_role("judge") as scope:
            scope.add("gpt-4.1", 4000, TRUNCATED)
            scope.add("gpt-4.1", 4000, COMPLETE)
        scope.raise_if_incomplete()

    def test_last_response_truncated_raises(self):
        with lm_role("judge") as scope:
            scope.add("gpt-4.1", 4000, COMPLETE)
            scope.add("gpt-4.1", 4000, TRUNCATED)
        with pytest.raises(LMOutputTruncated) as excinfo:
            scope.raise_if_incomplete()
        exc = excinfo.value
        assert (exc.role, exc.model, exc.state, exc.reason, exc.max_output_tokens) == (
            "judge", "gpt-4.1", "truncated", "length", 4000,
        )
        assert str(exc) == (
            "judge LM output truncated (length) from gpt-4.1; max_output_tokens=4000"
        )

    def test_unknown_raises_unverified(self):
        with lm_role("reflection") as scope:
            scope.add("gpt-5", None, UNKNOWN)
        with pytest.raises(LMOutputUnverified) as excinfo:
            scope.raise_if_incomplete()
        assert str(excinfo.value) == (
            "reflection LM output unknown (content_filter) from gpt-5; "
            "max_output_tokens=None"
        )

    def test_unknown_role_rejected(self):
        with pytest.raises(ValueError):
            with lm_role("unscoped"):
                pass

    def test_exception_hierarchy(self):
        assert issubclass(LMOutputIncomplete, Exception)
        assert issubclass(LMOutputTruncated, LMOutputIncomplete)
        assert issubclass(LMOutputUnverified, LMOutputIncomplete)

    def test_exception_inside_scope_resets_active_scope(self):
        with pytest.raises(RuntimeError):
            with lm_role("judge"):
                raise RuntimeError("boom")
        assert active_scope() is None

    @pytest.mark.parametrize(
        ("facts", "exc_type"),
        [(TRUNCATED, LMOutputTruncated), (UNKNOWN, LMOutputUnverified)],
    )
    def test_error_after_incomplete_response_becomes_incomplete(self, facts, exc_type):
        parse_error = ValueError("cannot parse the reply")
        with pytest.raises(exc_type) as excinfo:
            with lm_role("judge") as scope:
                scope.add("gpt-4.1", 4000, COMPLETE)
                scope.add("gpt-4.1", 4000, facts)
                raise parse_error
        exc = excinfo.value
        assert exc.__cause__ is parse_error
        assert (exc.role, exc.model, exc.state, exc.reason, exc.max_output_tokens) == (
            "judge", "gpt-4.1", facts.state, facts.reason, 4000,
        )
        assert active_scope() is None

    def test_error_after_complete_response_propagates_unchanged(self):
        parse_error = ValueError("cannot parse the reply")
        with pytest.raises(ValueError) as excinfo:
            with lm_role("task") as scope:
                scope.add("gpt-4.1", 4000, TRUNCATED)
                scope.add("gpt-4.1", 4000, COMPLETE)
                raise parse_error
        assert excinfo.value is parse_error

    def test_error_without_responses_propagates_unchanged(self):
        error = ValueError("no LM call made")
        with pytest.raises(ValueError) as excinfo:
            with lm_role("task"):
                raise error
        assert excinfo.value is error

    def test_incomplete_error_inside_scope_propagates_unchanged(self):
        with lm_role("task") as inner:
            inner.add("gpt-5", None, UNKNOWN)
        with pytest.raises(LMOutputUnverified) as excinfo:
            with lm_role("judge") as outer:
                outer.add("gpt-4.1", 4000, TRUNCATED)
                inner.raise_if_incomplete()
        assert excinfo.value.role == "task"
        assert excinfo.value.__cause__ is None

    def test_base_exception_is_not_converted(self):
        class Abort(BaseException):
            pass

        with pytest.raises(Abort):
            with lm_role("judge") as scope:
                scope.add("gpt-4.1", 4000, TRUNCATED)
                raise Abort()

    def test_scope_refused_when_guard_not_installed(self, monkeypatch):
        monkeypatch.setattr(lm_integrity, "_GUARD_INSTALLED", False)
        with pytest.raises(RuntimeError, match="LM integrity guard not installed"):
            with lm_role("judge"):
                pass
        assert active_scope() is None

    def test_guard_installed_on_import(self):
        assert lm_integrity._GUARD_INSTALLED is True

    @pytest.mark.parametrize("exc_type", [LMOutputTruncated, LMOutputUnverified])
    def test_incomplete_errors_pickle(self, exc_type):
        exc = exc_type(
            role="judge", model="gpt-4.1", state="truncated", reason="length",
            max_output_tokens=4000,
        )
        clone = pickle.loads(pickle.dumps(exc))
        assert type(clone) is exc_type
        assert (clone.role, clone.model, clone.state, clone.reason, clone.max_output_tokens) == (
            "judge", "gpt-4.1", "truncated", "length", 4000,
        )
        assert str(clone) == str(exc)


def _record(
    ledger: CostLedger,
    facts: ResponseFacts,
    *,
    role: str | None = "judge",
    model: str = "gpt-4.1",
    cap: int | None = 4000,
    cache_hit: bool = False,
    local_endpoint: bool = False,
    generation: int | None = None,
) -> None:
    ledger.record_response_facts(
        role=role,
        model=model,
        facts=facts,
        max_output_tokens=cap,
        cache_hit=cache_hit,
        local_endpoint=local_endpoint,
        generation=generation,
        cost_status=None if cache_hit else "priced",
    )


class TestLedgerIntegrity:
    def test_empty_summary(self):
        assert CostLedger().integrity_summary() == {
            "n_truncated": 0,
            "n_unknown_completion": 0,
            "n_served_model_mismatch": 0,
            "by_role": {},
        }

    def test_row_shape_and_counts(self):
        ledger = CostLedger()
        _record(ledger, TRUNCATED)
        _record(ledger, UNKNOWN, cache_hit=True)
        _record(ledger, COMPLETE, role=None)
        summary = ledger.integrity_summary()
        assert summary["n_truncated"] == 1
        assert summary["n_unknown_completion"] == 1
        assert summary["n_served_model_mismatch"] == 0
        assert summary["by_role"]["judge"]["gpt-4.1"] == {
            "responses": 2,
            "cache_hits": 1,
            "truncated": 1,
            "unknown_completion": 1,
            "unknown_reasons": {"content_filter": 1},
            "max_output_tokens": [4000],
            "served_models": {"gpt-4.1": 2},
            "served_model_mismatch": 0,
            "cost_status": {"priced": 1, "unpriced": 0, "malformed_usage": 0},
        }
        assert list(summary["by_role"]) == ["judge", "unscoped"]

    def test_max_output_tokens_sorted_null_first(self):
        ledger = CostLedger()
        for cap in (32000, None, 4000, 32000):
            _record(ledger, COMPLETE, cap=cap)
        row = ledger.integrity_summary()["by_role"]["judge"]["gpt-4.1"]
        assert row["max_output_tokens"] == [None, 4000, 32000]

    def test_stale_generation_dropped(self):
        ledger = CostLedger()
        old = ledger.generation
        ledger.reset()
        _record(ledger, TRUNCATED, generation=old)
        assert ledger.integrity_summary()["by_role"] == {}
        _record(ledger, TRUNCATED, generation=ledger.generation)
        assert ledger.integrity_summary()["n_truncated"] == 1

    def test_remote_mismatch_counted_and_warned_once(self, caplog):
        ledger = CostLedger()
        other = ResponseFacts(state="complete", reason="stop", served_model="gpt-4.1-mini")
        with caplog.at_level(logging.WARNING, logger="evolution.core.lm_timing_callback"):
            _record(ledger, other)
            _record(ledger, other)
        summary = ledger.integrity_summary()
        assert summary["n_served_model_mismatch"] == 2
        assert summary["by_role"]["judge"]["gpt-4.1"]["served_model_mismatch"] == 2
        mismatch_logs = [r for r in caplog.records if "gpt-4.1-mini" in r.getMessage()]
        assert len(mismatch_logs) == 1

    def test_alias_snapshot_is_not_a_mismatch(self):
        ledger = CostLedger()
        snap = ResponseFacts(state="complete", reason="stop", served_model="gpt-4.1-2025-04-14")
        _record(ledger, snap)
        assert ledger.integrity_summary()["n_served_model_mismatch"] == 0

    def test_local_endpoint_counts_no_mismatch(self, caplog):
        ledger = CostLedger()
        served = ResponseFacts(state="complete", reason="stop", served_model="llama-3-70b")
        with caplog.at_level(logging.WARNING, logger="evolution.core.lm_timing_callback"):
            _record(ledger, served, model="qwen3-8b", local_endpoint=True)
        summary = ledger.integrity_summary()
        assert summary["n_served_model_mismatch"] == 0
        assert summary["by_role"]["judge"]["qwen3-8b"]["served_models"] == {"llama-3-70b": 1}
        assert not [r for r in caplog.records if "llama-3-70b" in r.getMessage()]

    def test_warns_once_per_role_model_state(self, caplog):
        ledger = CostLedger()
        with caplog.at_level(logging.WARNING, logger="evolution.core.lm_timing_callback"):
            for _ in range(3):
                _record(ledger, TRUNCATED)
            _record(ledger, TRUNCATED, role="task")
            _record(ledger, UNKNOWN)
        truncation_logs = [r for r in caplog.records if "truncated" in r.getMessage()]
        assert len(truncation_logs) == 2
        judge_log = truncation_logs[0].getMessage()
        assert "judge" in judge_log and "gpt-4.1" in judge_log and "4000" in judge_log
        assert "if this is the call's final response, the judgement is not used" in judge_log
        assert len([r for r in caplog.records if "unknown" in r.getMessage()]) == 1
        assert ledger.integrity_summary()["n_truncated"] == 4

    def test_reset_clears_counters_and_warn_state(self, caplog):
        ledger = CostLedger()
        _record(ledger, TRUNCATED)
        ledger.reset()
        assert ledger.integrity_summary()["by_role"] == {}
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="evolution.core.lm_timing_callback"):
            _record(ledger, TRUNCATED)
        assert len([r for r in caplog.records if "truncated" in r.getMessage()]) == 1

    def test_unscoped_warning_is_record_only(self, caplog):
        ledger = CostLedger()
        with caplog.at_level(logging.WARNING, logger="evolution.core.lm_timing_callback"):
            _record(ledger, TRUNCATED, role=None)
        (message,) = [r.getMessage() for r in caplog.records]
        assert "unscoped" in message and "recorded only" in message
        assert "final response" not in message

    def test_unknown_cost_status_rejected_without_recording(self):
        ledger = CostLedger()
        with pytest.raises(ValueError, match="cost_status"):
            ledger.record_response_facts(
                role="judge", model="gpt-4.1", facts=COMPLETE, max_output_tokens=None,
                cache_hit=False, local_endpoint=False, generation=None,
                cost_status="bogus",  # type: ignore[arg-type]
            )
        assert ledger.integrity_summary()["by_role"] == {}

    @pytest.mark.parametrize("served", [None, "", object()])
    def test_unreported_served_model(self, served):
        ledger = CostLedger()
        facts = ResponseFacts(state="complete", reason="stop", served_model=served)
        _record(ledger, facts)
        summary = ledger.integrity_summary()
        assert summary["by_role"]["judge"]["gpt-4.1"]["served_models"] == {UNREPORTED: 1}
        assert summary["n_served_model_mismatch"] == 0

    @pytest.mark.parametrize("served", [None, "", 42])
    def test_response_facts_unreported_served_model(self, served):
        response = SimpleNamespace(model=served, choices=[_choice("stop")])
        assert response_facts(response).served_model is None


_REFERENCE_FALLBACK = 0.5


def _main_clamp(value):  # frozen copy of the shipped parser, for parity checks
    try:
        return min(1.0, max(0.0, float(str(value).strip())))
    except (ValueError, TypeError):
        return _REFERENCE_FALLBACK


CLASS_CASES = [
    ("0.8", "clean"), (" 0.8\n", "clean"), ("1e-1", "clean"), ("0", "clean"), ("1", "clean"),
    ("1.0", "clean"), ("0.5 ", "clean"),
    ("-1", "clamped"), ("-0.2", "clamped"), ("150", "clamped"), ("100.0001", "clamped"),
    ("1.0000001", "suspected_scale"), ("1.5", "suspected_scale"), ("3", "suspected_scale"),
    ("8", "suspected_scale"), ("80", "suspected_scale"), ("100", "suspected_scale"),
    ("0_8", "suspected_scale"),
    ("8/10", "suspected_scale"), ("80%", "suspected_scale"), ("8 out of 10", "suspected_scale"),
    ("nan", "non_finite"), ("inf", "non_finite"), ("-inf", "non_finite"),
    ("Infinity", "non_finite"), ("1e400", "non_finite"),
    ("", "unparseable"), ("High", "unparseable"), ("0.8 (good)", "unparseable"),
    ("None", "unparseable"), (None, "unparseable"), (True, "unparseable"),
    ([0.8], "unparseable"),
]


class TestClassifyScoreString:
    @pytest.mark.parametrize(("raw", "expected"), CLASS_CASES)
    def test_class_of_each_string(self, raw, expected):
        assert classify_score_string(raw) == expected

    def test_class_names_are_the_closed_set(self):
        assert SCORE_CLASSES == ("clean", "clamped", "suspected_scale", "non_finite", "unparseable")

    def test_unparseable_strings_are_exactly_those_the_parser_makes_neutral(self):
        for raw, expected in CLASS_CASES:
            if expected == "unparseable":
                assert _main_clamp(raw) == _REFERENCE_FALLBACK

    def test_non_string_inputs_follow_clamp_semantics(self):
        assert classify_score_string(0.8) == "clean"
        assert classify_score_string(8) == "suspected_scale"
        assert classify_score_string(float("nan")) == "non_finite"
