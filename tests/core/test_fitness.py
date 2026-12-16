"""Tests for the skill fitness metric."""

import inspect
import logging
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import dspy
import litellm
import pytest

import evolution.core.lm_timing_callback as ltc
from evolution.core.config import EvolutionConfig
from evolution.core.fitness import (
    FitnessScore,
    JudgeScoreReader,
    LLMJudge,
    _augment_feedback_with_pred_trace,
    _clamp_to_unit,
    make_skill_fitness_metric,
)
from evolution.core.hermes_provider import ResolvedLM
from evolution.core.lm_integrity import (
    SCORE_CLASSES,
    LMOutputTruncated,
    LMOutputUnverified,
    judge_arm,
)
from evolution.core.lm_timing_callback import COST_LEDGER
from tests.core.test_lm_cost_seam import _amock_only, _mock_only
from tests.core.test_lm_integrity import CLASS_CASES, _main_clamp
from tests.core.test_lm_integrity_roles import mock_config, reply
from tests.core.test_lm_integrity_seam import _body


def _stub_judge(score: float = 0.7, feedback: str = "explanatory feedback") -> Mock:
    """Build a Mock LLMJudge whose .score() returns a deterministic FitnessScore."""
    judge = Mock(spec=LLMJudge)
    judge.score.return_value = FitnessScore(
        correctness=score,
        procedure_following=score,
        conciseness=score,
        feedback=feedback,
    )
    return judge


class TestMetricArity:
    """Lock the metric signature against DSPy GEPA's runtime arity check.

    DSPy 3.2.0's dspy.GEPA.__init__ runs:
        inspect.signature(metric).bind(None, None, None, None, None)
    and raises TypeError if the metric can't accept five positional args.
    Required signature: (gold, pred, trace=None, pred_name=None, pred_trace=None).
    """

    def test_factory_metric_accepts_five_positional_args(self):
        metric = make_skill_fitness_metric(_stub_judge())
        inspect.signature(metric).bind(None, None, None, None, None)

    def test_factory_metric_accepts_two_positional_args(self):
        metric = make_skill_fitness_metric(_stub_judge())
        inspect.signature(metric).bind(None, None)


class TestFactoryMetricBehavior:
    def test_returns_prediction_with_score_and_feedback(self):
        judge = _stub_judge(score=0.6, feedback="agent missed step 3")
        metric = make_skill_fitness_metric(judge)

        example = SimpleNamespace(task_input="t", expected_behavior="b")
        prediction = SimpleNamespace(output="some non-empty agent response")

        result = metric(example, prediction)

        assert isinstance(result, dspy.Prediction)
        # FitnessScore.composite for all-0.6 inputs: 0.5*0.6 + 0.3*0.6 + 0.2*0.6 = 0.6
        assert result.score == 0.6
        assert result.feedback == "agent missed step 3"
        # Judge was actually invoked with the right inputs (no skill_text).
        judge.score.assert_called_once_with(
            task_input="t",
            expected_behavior="b",
            agent_output="some non-empty agent response",
        )

    def test_empty_output_returns_zero_without_calling_judge(self, caplog):
        judge = _stub_judge()
        metric = make_skill_fitness_metric(judge)

        example = SimpleNamespace(task_input="t", expected_behavior="b")
        prediction = SimpleNamespace(output="   ")  # whitespace-only

        with caplog.at_level("WARNING", logger="evolution.core.fitness"):
            result = metric(example, prediction)

        assert isinstance(result, dspy.Prediction)
        assert result.score == 0.0
        assert "empty" in result.feedback.lower()
        judge.score.assert_not_called()
        assert any("empty agent output" in rec.message for rec in caplog.records)


class TestJudgeSignatureFieldTypes:
    """LLM scores arrive as strings; declaring float OutputFields used to
    trigger typeguard warnings on every call. Lock the declared types as
    str so the warning suppression isn't load-bearing for this surface."""

    def test_score_outputs_are_str(self):
        sig = LLMJudge.JudgeSignature
        assert sig.output_fields["correctness"].annotation is str
        assert sig.output_fields["procedure_following"].annotation is str
        assert sig.output_fields["conciseness"].annotation is str

    def test_feedback_output_is_str(self):
        sig = LLMJudge.JudgeSignature
        assert sig.output_fields["feedback"].annotation is str

    def test_skill_text_input_was_dropped(self):
        # The judge no longer reads the skill body — that risked rewarding
        # outputs that quote the skill back instead of solving the task.
        sig = LLMJudge.JudgeSignature
        assert "skill_text" not in sig.input_fields


class TestPredTraceFeedback:
    """Lock the contract that the metric uses pred_trace to enrich feedback
    for GEPA's reflective loop, while keeping `score` byte-identical across
    the two GEPA call sites (predictor-level vs Evaluate-over-valset).
    """

    def _stub_pred_trace(self, instructions: str, reasoning: str = "step 1; step 2"):
        signature = SimpleNamespace(instructions=instructions)
        predictor = SimpleNamespace(signature=signature)
        output = SimpleNamespace(reasoning=reasoning, output="agent answer")
        return [(predictor, {"task_input": "t"}, output)]

    def test_budget_line_appears_when_pred_trace_set(self):
        judge = _stub_judge(score=0.6, feedback="judge says X")
        # Baseline 100 chars; +20% budget → target 120; current 250 → +150%.
        metric = make_skill_fitness_metric(
            judge, baseline_skill_text="x" * 100, max_growth=0.2
        )

        example = SimpleNamespace(task_input="t", expected_behavior="b")
        prediction = SimpleNamespace(output="agent answer")
        pred_trace = self._stub_pred_trace(instructions="y" * 250)

        result = metric(example, prediction, pred_trace=pred_trace)

        assert "[BUDGET]" in result.feedback
        assert "250 chars" in result.feedback
        assert "100 chars" in result.feedback
        assert "+150.0%" in result.feedback
        assert "120 chars" in result.feedback  # target
        # Original judge feedback preserved.
        assert "judge says X" in result.feedback

    def test_reasoning_line_appears_when_pred_trace_set(self):
        judge = _stub_judge(feedback="judge says X")
        metric = make_skill_fitness_metric(
            judge, baseline_skill_text="x" * 100, max_growth=0.2
        )

        prediction = SimpleNamespace(output="agent answer")
        pred_trace = self._stub_pred_trace(
            instructions="y" * 110,
            reasoning="thought process: I considered A, then B, then C.",
        )

        result = metric(
            SimpleNamespace(task_input="t", expected_behavior="b"),
            prediction,
            pred_trace=pred_trace,
        )

        assert "[REASONING]" in result.feedback
        assert "I considered A, then B, then C." in result.feedback

    def test_reasoning_truncated_at_500_chars(self):
        judge = _stub_judge()
        metric = make_skill_fitness_metric(judge, baseline_skill_text="x")
        long_reasoning = "Z" * 1000
        pred_trace = self._stub_pred_trace(instructions="y", reasoning=long_reasoning)

        result = metric(
            SimpleNamespace(task_input="t", expected_behavior="b"),
            SimpleNamespace(output="answer"),
            pred_trace=pred_trace,
        )

        assert "Z" * 500 in result.feedback
        assert "Z" * 501 not in result.feedback
        assert "…" in result.feedback

    def test_no_pred_trace_means_plain_judge_feedback(self):
        judge = _stub_judge(feedback="plain feedback")
        metric = make_skill_fitness_metric(judge, baseline_skill_text="x" * 100)

        result = metric(
            SimpleNamespace(task_input="t", expected_behavior="b"),
            SimpleNamespace(output="answer"),
            # pred_trace omitted → defaults to None (Evaluate-over-valset path).
        )

        assert result.feedback == "plain feedback"
        assert "[BUDGET]" not in result.feedback
        assert "[REASONING]" not in result.feedback

    def test_score_identical_across_pred_trace_call_sites(self):
        """GEPA warns and overrides if score differs between the predictor-level
        call (pred_trace set) and Evaluate-over-valset call (pred_trace None).
        Lock the contract."""
        judge = _stub_judge(score=0.42, feedback="judge")
        metric = make_skill_fitness_metric(judge, baseline_skill_text="x" * 100)

        example = SimpleNamespace(task_input="t", expected_behavior="b")
        prediction = SimpleNamespace(output="answer")

        # Module-level call (no pred_trace).
        score_no_trace = metric(example, prediction).score
        # Predictor-level call (pred_trace set).
        score_with_trace = metric(
            example,
            prediction,
            pred_trace=self._stub_pred_trace(instructions="y" * 200),
        ).score

        assert score_no_trace == score_with_trace

    def test_empty_baseline_skips_budget_line(self):
        # If the caller didn't pass a baseline, we can't compute growth %;
        # skip the BUDGET line rather than emit nonsense.
        judge = _stub_judge(feedback="judge")
        metric = make_skill_fitness_metric(judge, baseline_skill_text="")
        pred_trace = self._stub_pred_trace(instructions="y" * 200, reasoning="")

        result = metric(
            SimpleNamespace(task_input="t", expected_behavior="b"),
            SimpleNamespace(output="answer"),
            pred_trace=pred_trace,
        )

        assert "[BUDGET]" not in result.feedback


class TestFitnessProfile:
    """Profile-driven composite weighting for the LLM judge's score.

    'balanced' preserves the legacy (0.5/0.3/0.2) split. 'compression'
    upweights conciseness; 'growth' drops it so the optimizer doesn't
    punish necessary additions.
    """

    def test_balanced_profile_matches_legacy_formula(self):
        score = FitnessScore(
            correctness=1.0,
            procedure_following=1.0,
            conciseness=1.0,
            profile="balanced",
        )
        assert score.composite == pytest.approx(0.5 + 0.3 + 0.2)

    def test_compression_profile_upweights_conciseness(self):
        # All-1.0 still sums to 1.0 (weights sum to 1).
        all_ones = FitnessScore(
            correctness=1.0,
            procedure_following=1.0,
            conciseness=1.0,
            profile="compression",
        )
        assert all_ones.composite == pytest.approx(0.4 + 0.2 + 0.4)
        # Per-dimension probe: correctness=1.0 alone returns the
        # compression weight (0.4), not the balanced weight (0.5).
        only_correctness = FitnessScore(
            correctness=1.0,
            procedure_following=0.0,
            conciseness=0.0,
            profile="compression",
        )
        assert only_correctness.composite == pytest.approx(0.4)

    def test_growth_profile_drops_conciseness(self):
        score = FitnessScore(
            correctness=0.0,
            procedure_following=0.0,
            conciseness=1.0,
            profile="growth",
        )
        assert score.composite == 0.0

    def test_invalid_profile_raises(self):
        config = EvolutionConfig(fitness_profile="bogus")
        with pytest.raises(ValueError):
            LLMJudge(config)

    def test_default_profile_is_balanced(self):
        assert FitnessScore().profile == "balanced"


class TestAugmentFeedbackWithPredTraceTextExtractor:
    """Optional text_extractor lets a caller measure the [BUDGET] line's
    `current_len` against a sub-field of the predictor (e.g. a tool
    description) instead of the full `signature.instructions` blob.
    """

    def _pred_trace(self, instructions: str, reasoning: str = ""):
        signature = SimpleNamespace(instructions=instructions)
        predictor = SimpleNamespace(signature=signature)
        output = SimpleNamespace(reasoning=reasoning, output="answer")
        return [(predictor, {"task_input": "t"}, output)]

    def test_default_extractor_uses_full_instructions(self):
        pred_trace = self._pred_trace(instructions="x" * 100)
        result = _augment_feedback_with_pred_trace(
            base_feedback="base feedback",
            pred_trace=pred_trace,
            baseline_len=50,
            target_len=60,
        )
        # [BUDGET] line should report current_len=100 (full instructions).
        assert "[BUDGET]" in result
        budget_line = [line for line in result.split("\n") if "[BUDGET]" in line][0]
        assert "100 chars" in budget_line

    def test_custom_text_extractor_overrides_default(self):
        pred_trace = self._pred_trace(instructions="x" * 100)
        result = _augment_feedback_with_pred_trace(
            base_feedback="base feedback",
            pred_trace=pred_trace,
            baseline_len=50,
            target_len=60,
            text_extractor=lambda p: "y" * 25,
        )
        # [BUDGET] should report 25 (extracted), not 100 (full instructions).
        assert "[BUDGET]" in result
        budget_line = [line for line in result.split("\n") if "[BUDGET]" in line][0]
        assert "25 chars" in budget_line
        assert "100 chars" not in budget_line


class TestClampToUnit:
    def test_parses_valid_floats(self):
        assert _clamp_to_unit("0.7") == 0.7
        assert _clamp_to_unit("0.0") == 0.0
        assert _clamp_to_unit("1.0") == 1.0

    def test_clamps_above_one(self):
        assert _clamp_to_unit("1.5") == 1.0
        assert _clamp_to_unit("99") == 1.0

    def test_clamps_below_zero(self):
        assert _clamp_to_unit("-0.3") == 0.0

    def test_handles_whitespace(self):
        assert _clamp_to_unit("  0.42  ") == 0.42

    def test_neutral_fallback_on_garbage(self):
        # LLMs occasionally emit explanations instead of bare floats.
        assert _clamp_to_unit("not a number") == 0.5
        assert _clamp_to_unit("") == 0.5
        assert _clamp_to_unit(None) == 0.5


@pytest.fixture
def lm_seam(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "completion", _mock_only)
    monkeypatch.setattr(litellm, "acompletion", _amock_only)
    monkeypatch.setattr(ltc, "_COST_RECORDING", True)
    monkeypatch.setattr(litellm, "success_callback", list(litellm.success_callback or []))
    COST_LEDGER.reset()
    yield
    COST_LEDGER.reset()


JUDGE_CONTENT = (
    "[[ ## reasoning ## ]]\nr\n\n[[ ## correctness ## ]]\n0.9\n\n"
    "[[ ## procedure_following ## ]]\n0.8\n\n[[ ## conciseness ## ]]\n0.7\n\n"
    "[[ ## feedback ## ]]\nok"
)


def _judge_config(finish_reason: str):
    config = EvolutionConfig()
    config.get_lm = lambda role: ResolvedLM(
        model="openai/gpt-4.1",
        source="test",
        lm_kwargs={
            "api_key": "sk-fake",
            "cache": False,
            "mock_response": _body("gpt-4.1-2025-04-14", finish_reason, JUDGE_CONTENT),
        },
    )
    return config


@pytest.mark.usefixtures("lm_seam")
class TestLLMJudgeIntegrity:
    def test_truncated_judge_raises(self):
        judge = LLMJudge(_judge_config("length"))
        with pytest.raises(LMOutputTruncated) as excinfo:
            judge.score("t", "e", "a")
        assert excinfo.value.role == "judge"

    def test_content_filter_judge_raises_unverified(self):
        judge = LLMJudge(_judge_config("content_filter"))
        with pytest.raises(LMOutputUnverified):
            judge.score("t", "e", "a")

    def test_complete_judge_scores(self):
        score = LLMJudge(_judge_config("stop")).score("t", "e", "a")
        assert score.correctness == 0.9
        assert COST_LEDGER.integrity_summary()["by_role"]["judge"]["gpt-4.1"]["responses"] == 1


EMPTY_JUDGE_SCORES = {
    "n_scores": 0,
    "n_off_format": 0,
    "by_class": dict.fromkeys(SCORE_CLASSES, 0),
    "by_judge": {},
}

ALL_HIGH = SimpleNamespace(
    correctness="High", procedure_following="High", conciseness="High",
    quality="High", feedback="f",
)


def judge_counts(judge: str, arm: str = "search") -> dict[str, int]:
    return COST_LEDGER.judge_score_summary()["by_judge"][judge][arm]


def resetting_judge(**_kwargs):
    COST_LEDGER.reset()
    return ALL_HIGH


def assert_reset_dropped_the_record(caplog) -> None:
    assert COST_LEDGER.judge_score_summary() == EMPTY_JUDGE_SCORES
    assert any(
        r.levelno == logging.DEBUG and "earlier run" in r.getMessage() for r in caplog.records
    )


def _leaks(record: logging.LogRecord, needle: str) -> bool:
    parts = (record.getMessage(), record.exc_text, record.exc_info, record.args)
    return any(needle in str(part) for part in parts if part is not None)


class TestJudgeScoreReader:
    CORPUS = [raw for raw, _cls in CLASS_CASES] + ["0.7", "  0.42  ", "99", "-0.3"]

    def test_scores_are_bit_identical_to_the_frozen_parser(self):
        for raw in self.CORPUS:
            got = JudgeScoreReader("skill_judge").read(raw)
            assert struct.pack("<d", got) == struct.pack("<d", _main_clamp(raw)), raw

    def test_reader_read_takes_only_the_raw_string(self):
        assert list(inspect.signature(JudgeScoreReader.read).parameters)[1:] == ["raw"]

    def test_one_class_per_call_under_the_search_arm(self):
        reader = JudgeScoreReader("skill_judge")
        reader.read("0.8")
        reader.read("High")
        counts = judge_counts("skill_judge")
        assert counts["n_scores"] == 2
        assert counts["clean"] == 1 and counts["unparseable"] == 1

    def test_counts_under_the_active_holdout_arm(self):
        reader = JudgeScoreReader("tool_judge")
        with judge_arm("holdout/evolved"):
            reader.read("-0.2")
        assert COST_LEDGER.judge_score_summary()["by_judge"] == {
            "tool_judge": {"holdout/evolved": {**dict.fromkeys(SCORE_CLASSES, 0),
                                               "n_scores": 1, "clamped": 1}},
        }

    def test_unknown_judge_name_is_refused(self):
        with pytest.raises(ValueError):
            JudgeScoreReader("relevance_judge")

    def test_recording_failure_keeps_the_score_and_logs_no_raw_text(self, monkeypatch, caplog):
        def boom(**_kwargs):
            raise RuntimeError("bad sk-SECRET-123")

        monkeypatch.setattr(COST_LEDGER, "record_judge_score", boom)
        caplog.set_level(logging.DEBUG)
        reader = JudgeScoreReader("skill_judge")
        assert reader.read("sk-SECRET-123") == 0.5
        assert reader.read("0.8") == 0.8

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2
        for record, cls, length in zip(warnings, ("unparseable", "clean"), (13, 3)):
            message = record.getMessage()
            assert "RuntimeError" in message
            assert "skill_judge" in message and cls in message and "search" in message
            assert f"length={length}" in message
            assert record.exc_info is None
        for record in caplog.records:
            assert not _leaks(record, "SECRET")
            assert not _leaks(record, "sk-")

    def test_classifier_failure_keeps_the_score_and_logs_no_raw_text(self, monkeypatch, caplog):
        import evolution.core.fitness as fitness

        def boom(_raw):
            raise RuntimeError("bad sk-SECRET-123")

        monkeypatch.setattr(fitness, "classify_score_string", boom)
        caplog.set_level(logging.DEBUG)
        assert JudgeScoreReader("skill_judge").read("sk-SECRET-123") == 0.5
        assert COST_LEDGER.judge_score_summary() == EMPTY_JUDGE_SCORES
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "RuntimeError" in warnings[0].getMessage()
        assert "length=13" in warnings[0].getMessage()
        for record in caplog.records:
            assert not _leaks(record, "SECRET")

    def test_same_example_scored_twice_counts_twice(self):
        reader = JudgeScoreReader("skill_judge")
        reader.read("3")
        reader.read("3")
        counts = judge_counts("skill_judge")
        assert counts["n_scores"] == 2
        assert counts["suspected_scale"] == 2


def _skill_judge_content(correctness: str, procedure: str, conciseness: str) -> str:
    return (
        f"[[ ## reasoning ## ]]\nr\n\n[[ ## correctness ## ]]\n{correctness}\n\n"
        f"[[ ## procedure_following ## ]]\n{procedure}\n\n"
        f"[[ ## conciseness ## ]]\n{conciseness}\n\n[[ ## feedback ## ]]\nok"
    )


@pytest.mark.usefixtures("lm_seam")
class TestLLMJudgeScoreCounts:
    def test_each_field_is_counted_by_class(self):
        content = _skill_judge_content("0.8", "3", "High")
        score = LLMJudge(mock_config(reply("stop", content))).score("t", "e", "a")
        assert (score.correctness, score.procedure_following, score.conciseness) == (
            0.8, 1.0, 0.5,
        )
        assert judge_counts("skill_judge") == {
            **dict.fromkeys(SCORE_CLASSES, 0),
            "n_scores": 3, "clean": 1, "suspected_scale": 1, "unparseable": 1,
        }

    def test_a_reset_during_the_judge_call_drops_the_record(self, caplog):
        caplog.set_level(logging.DEBUG)
        judge = LLMJudge(mock_config(reply("stop", "")))
        judge.judge = resetting_judge
        judge.score("t", "e", "a")
        assert_reset_dropped_the_record(caplog)

    def test_without_a_reset_the_judge_call_is_counted(self):
        judge = LLMJudge(mock_config(reply("stop", "")))
        judge.judge = lambda **_kwargs: ALL_HIGH
        judge.score("t", "e", "a")
        assert judge_counts("skill_judge")["unparseable"] == 3
