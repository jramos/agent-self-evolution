import functools
import logging
import math
import random
import threading
import time
import typing
from types import SimpleNamespace
from typing import Callable

import dspy
import litellm
import pytest
from dspy.utils.exceptions import AdapterParseError
from dspy.utils.parallelizer import ParallelExecutor

import evolution.core.lm_timing_callback as ltc
from evolution.core import holdout_eval
from evolution.core.holdout_eval import HoldoutIncomplete, score_holdout, score_holdout_rows
from evolution.core.lm_integrity import arm_for_label, current_judge_arm
from evolution.skills.skill_module import SkillModule
from tests.core.test_lm_cost_seam import _mock_only
from tests.core.test_lm_integrity_seam import _body


def examples(n: int) -> list:
    return [dspy.Example(q=str(i)).with_inputs("q") for i in range(n)]


class Echo:
    def __call__(self, **kw) -> dspy.Prediction:
        return dspy.Prediction(a=kw["q"])


class RaiseOnRow(Echo):
    def __init__(self, row: int, exc: BaseException = RuntimeError("down")):
        self.row = row
        self.exc = exc

    def __call__(self, **kw) -> dspy.Prediction:
        if kw["q"] == str(self.row):
            raise self.exc
        return super().__call__(**kw)


def half(example, prediction) -> float:
    return 0.5


class _Kill(BaseException):
    pass


class LastRowFirst(Echo):
    """Row 0 finishes only after the last row, so completion order is not devset order."""

    def __init__(self, n: int, raise_on: frozenset[int] = frozenset()):
        self.last = n - 1
        self.raise_on = raise_on
        self.last_done = threading.Event()

    def __call__(self, **kw):
        i = int(kw["q"])
        try:
            if i == 0:
                assert self.last_done.wait(10), "last row never finished"
            if i in self.raise_on:
                raise RuntimeError("down")
            return super().__call__(**kw)
        finally:
            if i == self.last:
                self.last_done.set()


def failing_scorer(
    fails: Callable[[str], bool],
    calls: list[str],
    error: Callable[[], BaseException] = lambda: RuntimeError("judge outage"),
):
    """A stand-in for score_holdout whose row 0 raises `error()` for artifacts `fails` selects.

    Records each scored artifact's text in `calls`, then runs the real
    score_holdout so the on_unscored contract is the production one.
    """

    def fake(module, examples, metric, lm, *, on_unscored, num_threads=4, label=None):
        text = getattr(module, "skill_text", None) or module.description_text
        calls.append(text)

        def scripted(example, prediction) -> float:
            if example is examples[0] and fails(text):
                raise error()
            return 0.5

        return score_holdout(
            lambda **_: dspy.Prediction(), examples, scripted, None,
            on_unscored=on_unscored, num_threads=num_threads, label=label,
        )

    return fake


def failing_rows_scorer(
    fails: Callable[[str], bool],
    calls: list[str],
    error: Callable[[], BaseException] = lambda: RuntimeError("judge outage"),
):
    """`failing_scorer` for callers of score_holdout_rows: row 0 raises `error()` for selected descriptions.

    Runs the real score_holdout_rows, so the on_unscored contract and the
    caller's `detail` are the production ones.
    """

    def fake(module, examples, metric, lm, *, on_unscored, detail=None, num_threads=4, label=None):
        text = module.description_text
        calls.append(text)

        def scripted(example, prediction) -> float:
            if example is examples[0] and fails(text):
                raise error()
            return 0.5

        return score_holdout_rows(
            lambda **_: dspy.Prediction(), examples, scripted, None,
            on_unscored=on_unscored, detail=detail, num_threads=num_threads, label=label,
        )

    return fake


class TestMatchesEvaluate:
    def test_same_mean_and_rows_as_dspy_evaluate(self):
        module = RaiseOnRow(3)
        exs = examples(7)
        scores = [None, 0.33333, 0.7, None, 0.9, 1.0, 0.25]

        def metric(example, prediction):
            i = int(example.q)
            if i == 0:
                return dspy.Prediction(score=0.1)
            return scores[i]

        def two_arg(example, prediction, *_args, **_kwargs):
            result = metric(example, prediction)
            return float(getattr(result, "score", result))

        expected = dspy.Evaluate(
            devset=exs, metric=two_arg, num_threads=4, max_errors=700,
        )(module)

        got = score_holdout(module, exs, metric, None, on_unscored="score_zero")

        assert got == (expected.score / 100.0, [float(s) for *_, s in expected.results])
        assert got == (0.469, [0.1, 0.33333, 0.7, 0.0, 0.9, 1.0, 0.25])


@pytest.mark.parametrize("num_threads", [1, 4])
def test_lm_override_reaches_every_row(num_threads):
    sentinel = object()
    seen = []

    class Recorder(Echo):
        def __call__(self, **kw):
            seen.append(dspy.settings.lm is sentinel)
            return super().__call__(**kw)

    score_holdout(
        Recorder(), examples(9), lambda ex, pred: 1.0, sentinel,
        on_unscored="score_zero", num_threads=num_threads,
    )

    assert seen == [True] * 9


def test_rows_keep_devset_order_at_four_threads():
    _, per = score_holdout(
        LastRowFirst(20), examples(20), lambda ex, pred: int(ex.q) / 100, None,
        on_unscored="score_zero", num_threads=4,
    )

    assert per == [i / 100 for i in range(20)]


def test_mean_uses_dspy_rounding():
    row_scores = [0.5, 0.0, 0.0]

    mean, per = score_holdout(
        Echo(), examples(3), lambda ex, pred: row_scores[int(ex.q)], None,
        on_unscored="score_zero",
    )

    # dspy.Evaluate reports 16.67 (a percentage at two places), not 16.6667.
    assert mean == 16.67 / 100
    assert per == row_scores


def test_empty_examples_raise():
    with pytest.raises(ValueError, match="at least one example"):
        score_holdout(Echo(), [], lambda ex, pred: 1.0, None, on_unscored="score_zero")


def incomplete(module, exs, metric, **kwargs) -> HoldoutIncomplete:
    with pytest.raises(HoldoutIncomplete) as info:
        score_holdout(module, exs, metric, None, on_unscored="raise", **kwargs)
    return info.value


THIRD = 33.33 / 100


class TestUnscoredRows:
    def test_raising_forward_scores_zero(self):
        got = score_holdout(RaiseOnRow(1), examples(3), half, None, on_unscored="score_zero")

        assert got == (THIRD, [0.5, 0.0, 0.5])

    def test_raising_forward_raises_incomplete(self):
        err = incomplete(RaiseOnRow(1), examples(3), half)

        assert err.as_record() == {
            "n_failed": 1,
            "n_total": 3,
            "failed_indices": [1],
            "exception_types": {"RuntimeError": 1},
        }

    def test_raising_metric(self):
        def metric(example, prediction):
            if example.q == "2":
                raise ValueError("bad judge reply")
            return 0.5

        err = incomplete(Echo(), examples(3), metric)

        assert err.failed_indices == (2,)
        assert err.exception_types == {"ValueError": 1}

    def test_adapter_parse_error_is_unscored(self):
        exc = AdapterParseError(
            adapter_name="JSONAdapter", signature=dspy.Signature("q -> a"), lm_response="nope",
        )

        err = incomplete(RaiseOnRow(0, exc), examples(3), half)

        assert err.exception_types == {"AdapterParseError": 1}

    def test_real_zero_is_kept(self):
        def metric(example, prediction):
            return 0.0 if example.q == "1" else 0.5

        got = score_holdout(Echo(), examples(3), metric, None, on_unscored="raise")

        assert got == (THIRD, [0.5, 0.0, 0.5])

    def test_order_at_four_threads_with_failures(self):
        err = incomplete(LastRowFirst(20, frozenset({3, 17})), examples(20), half, num_threads=4)

        assert err.failed_indices == (3, 17)
        assert err.exception_types == {"RuntimeError": 2}

    @staticmethod
    def _straggler(monkeypatch, *, first_raises: bool):
        """Row 0's first attempt blocks until the test releases it, so the executor
        resubmits it; the resubmission always finishes first."""
        monkeypatch.setattr(
            holdout_eval, "ParallelExecutor", functools.partial(ParallelExecutor, timeout=0.05),
        )
        lock = threading.Lock()
        attempts: list[int] = []
        gate = SimpleNamespace(
            release=threading.Event(), resubmission_done=threading.Event(),
            first_done=threading.Event(),
        )

        class Straggler(Echo):
            def __call__(self, **kw):
                if kw["q"] != "0":
                    return super().__call__(**kw)
                with lock:
                    attempts.append(1)
                    first = len(attempts) == 1
                if first:
                    try:
                        assert gate.release.wait(30), "first attempt never released"
                        if first_raises:
                            raise RuntimeError("blocked attempt failed")
                        return super().__call__(**kw)
                    finally:
                        gate.first_done.set()
                try:
                    if first_raises:
                        return super().__call__(**kw)
                    raise RuntimeError("resubmitted attempt failed")
                finally:
                    gate.resubmission_done.set()

        return Straggler(), gate

    def test_straggler_stores_the_failed_resubmission(self, monkeypatch):
        module, gate = self._straggler(monkeypatch, first_raises=False)

        try:
            err = incomplete(module, examples(2), lambda ex, pred: 0.9)
        finally:
            gate.release.set()

        assert gate.resubmission_done.is_set()
        assert err.failed_indices == (0,)
        assert err.n_failed == 1
        assert gate.first_done.wait(30)

    def test_straggler_stores_the_scored_resubmission(self, monkeypatch):
        module, gate = self._straggler(monkeypatch, first_raises=True)

        try:
            got = score_holdout(module, examples(2), lambda ex, pred: 0.9, None, on_unscored="raise")
        finally:
            gate.release.set()

        assert gate.resubmission_done.is_set()
        assert got == (0.9, [0.9, 0.9])
        # The blocked attempt raising after the executor returned changes nothing.
        assert gate.first_done.wait(30)
        assert got == (0.9, [0.9, 0.9])

    @pytest.mark.parametrize("num_threads", [1, 4])
    def test_base_exception_passes_through(self, num_threads):
        with pytest.raises(_Kill):
            score_holdout(
                RaiseOnRow(1, _Kill()), examples(3), half, None,
                on_unscored="raise", num_threads=num_threads,
            )

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_score_is_unscored(self, value):
        def metric(example, prediction):
            return value if example.q == "0" else 0.5

        err = incomplete(Echo(), examples(3), metric)
        mean, per = score_holdout(Echo(), examples(3), metric, None, on_unscored="score_zero")

        assert err.exception_types == {"NonFiniteScore": 1}
        assert per == [0.0, 0.5, 0.5]
        assert math.isfinite(mean)
        assert mean == THIRD

    @pytest.mark.parametrize(
        ("value", "exception_type"),
        [(None, "TypeError"), ("abc", "ValueError"), (SimpleNamespace(score=None), "TypeError")],
    )
    def test_unconvertible_metric_value_is_unscored(self, value, exception_type):
        def metric(example, prediction):
            return value if example.q == "0" else 0.5

        err = incomplete(Echo(), examples(3), metric)

        assert err.exception_types == {exception_type: 1}

    def test_every_row_unscored(self):
        def metric(example, prediction):
            raise RuntimeError("judge down")

        err = incomplete(Echo(), examples(3), metric)
        got = score_holdout(Echo(), examples(3), metric, None, on_unscored="score_zero")

        assert err.failed_indices == (0, 1, 2)
        assert got == (0.0, [0.0, 0.0, 0.0])

    def test_base_exception_wins_over_unscored_rows(self):
        class TwoFailures(Echo):
            def __call__(self, **kw):
                if kw["q"] == "0":
                    raise RuntimeError("down")
                if kw["q"] == "4":
                    raise _Kill()
                return super().__call__(**kw)

        with pytest.raises(_Kill):
            score_holdout(TwoFailures(), examples(6), half, None, on_unscored="raise", num_threads=4)

    def test_exception_types_sorted_by_name_and_str_format(self):
        def metric(example, prediction):
            if example.q == "0":
                raise ValueError("x")
            if example.q in ("1", "3"):
                raise AttributeError("y")
            return 0.5

        err = incomplete(Echo(), examples(4), metric)

        assert list(err.exception_types) == ["AttributeError", "ValueError"]
        assert list(err.as_record()) == ["n_failed", "n_total", "failed_indices", "exception_types"]
        assert str(err) == "3 of 4 holdout rows could not be scored: AttributeError=2, ValueError=1"

    def test_unknown_policy_is_rejected(self):
        with pytest.raises(ValueError, match="on_unscored"):
            score_holdout(RaiseOnRow(1), examples(3), half, None, on_unscored="raises")


class _ShortExecutor:
    """Returns fewer slots than examples, as a misbehaving executor might."""

    def __init__(self, **_kwargs):
        pass

    def execute(self, function, data):
        return [None, holdout_eval._Scored(0.5)]


class TestShortExecutorResult:
    def test_missing_and_empty_slots_are_unscored(self, monkeypatch):
        monkeypatch.setattr(holdout_eval, "ParallelExecutor", _ShortExecutor)

        err = incomplete(Echo(), examples(3), half)

        assert err.n_total == 3
        assert err.failed_indices == (0, 2)
        assert err.exception_types == {"NotExecuted": 2}

    def test_missing_and_empty_slots_score_zero(self, monkeypatch):
        monkeypatch.setattr(holdout_eval, "ParallelExecutor", _ShortExecutor)

        _, per = score_holdout(Echo(), examples(3), half, None, on_unscored="score_zero")

        assert per == [0.0, 0.5, 0.0]


class TestRowLog:
    def test_raised_row_logs_label_and_traceback(self, caplog):
        with caplog.at_level(logging.WARNING, logger=holdout_eval.__name__):
            incomplete(RaiseOnRow(1), examples(3), half, label="evolved")

        (record,) = caplog.records
        assert record.getMessage().startswith("Holdout row 1 (evolved) could not be scored")
        assert record.exc_info is not None
        assert isinstance(record.exc_info[1], RuntimeError)

    def test_non_finite_row_logs_without_traceback(self, caplog):
        def metric(example, prediction):
            return float("nan") if example.q == "0" else 0.5

        with caplog.at_level(logging.WARNING, logger=holdout_eval.__name__):
            incomplete(Echo(), examples(2), metric, label="band[3]")

        (record,) = caplog.records
        assert record.getMessage().startswith("Holdout row 0 (band[3]) could not be scored")
        assert record.exc_info is None

    def test_unlabelled_row_log(self, caplog):
        with caplog.at_level(logging.WARNING, logger=holdout_eval.__name__):
            incomplete(RaiseOnRow(0), examples(2), half)

        assert caplog.records[0].getMessage().startswith("Holdout row 0 could not be scored")


class TestHoldoutIncompleteInvariants:
    def test_fields_are_read_only(self):
        err = HoldoutIncomplete(n_total=5, failed_indices=[1, 3], exception_types={"E": 2})

        assert err.failed_indices == (1, 3)
        with pytest.raises(TypeError):
            err.exception_types["F"] = 1
        record = err.as_record()
        assert record["failed_indices"] == [1, 3]
        assert type(record["failed_indices"]) is list
        assert type(record["exception_types"]) is dict

    @pytest.mark.parametrize(
        ("failed_indices", "exception_types"),
        [
            ([], {}),
            ([3, 1], {"E": 2}),
            ([1, 1], {"E": 2}),
            ([-1], {"E": 1}),
            ([5], {"E": 1}),
            ([1, 3], {"E": 1}),
            ([1], {"E": 1, "F": 1}),
        ],
        ids=["empty", "unsorted", "duplicate", "negative", "out_of_range", "undercount", "overcount"],
    )
    def test_inconsistent_record_is_rejected(self, failed_indices, exception_types):
        with pytest.raises(ValueError):
            HoldoutIncomplete(
                n_total=5, failed_indices=failed_indices, exception_types=exception_types,
            )


class TestRowDetails:
    def test_details_index_aligned_threads4(self):
        class Jitter(Echo):
            def __call__(self, **kw):
                time.sleep(random.Random(int(kw["q"])).uniform(0, 0.02))
                return super().__call__(**kw)

        rows = score_holdout_rows(
            Jitter(), examples(20), lambda ex, p: int(ex.q) / 100, None,
            num_threads=4, on_unscored="raise", detail=lambda ex, p: ex.q,
        )

        assert rows.details == [str(i) for i in range(20)]
        assert rows.per_example == [i / 100 for i in range(20)]

    def test_detail_sees_the_prediction(self):
        rows = score_holdout_rows(
            Echo(), examples(3), half, None, on_unscored="raise", detail=lambda ex, p: p.a,
        )

        assert rows.details == ["0", "1", "2"]

    def test_no_detail_gives_none(self):
        assert score_holdout_rows(
            Echo(), examples(2), half, None, on_unscored="raise",
        ).details is None

    def test_detail_from_same_attempt_as_score_on_straggler(self, monkeypatch):
        monkeypatch.setattr(
            holdout_eval, "ParallelExecutor", functools.partial(ParallelExecutor, timeout=0.05),
        )
        lock = threading.Lock()
        attempts: list[int] = []
        release = threading.Event()
        first_done = threading.Event()

        class Straggler(Echo):
            def __call__(self, **kw):
                if kw["q"] != "0":
                    return super().__call__(**kw)
                with lock:
                    attempts.append(1)
                    first = len(attempts) == 1
                if first:
                    try:
                        assert release.wait(30), "first attempt never released"
                        return dspy.Prediction(a="first")
                    finally:
                        first_done.set()
                return dspy.Prediction(a="second")

        def metric(ex, p):
            return 0.1 if p.a == "first" else 0.9

        try:
            rows = score_holdout_rows(
                Straggler(), examples(2), metric, None,
                on_unscored="raise", detail=lambda ex, p: p.a,
            )
            assert (rows.per_example[0], rows.details[0]) == (0.9, "second")
        finally:
            release.set()

        assert len(attempts) == 2
        assert first_done.wait(30)
        assert (rows.per_example[0], rows.details[0]) == (0.9, "second")

    def test_raising_detail_marks_row_unscored(self):
        def detail(ex, p):
            if ex.q == "1":
                raise KeyError("x")
            return ex.q

        with pytest.raises(HoldoutIncomplete) as err:
            score_holdout_rows(
                Echo(), examples(3), half, None, on_unscored="raise", detail=detail,
            )
        assert err.value.failed_indices == (1,)
        assert dict(err.value.exception_types) == {"KeyError": 1}

        rows = score_holdout_rows(
            Echo(), examples(3), half, None, on_unscored="score_zero", detail=detail,
        )
        assert rows.per_example == [0.5, 0.0, 0.5]
        assert rows.details == ["0", None, "2"]

    def test_score_holdout_is_rows_without_details(self):
        got = score_holdout(RaiseOnRow(1), examples(3), half, None, on_unscored="score_zero")
        rows = score_holdout_rows(
            RaiseOnRow(1), examples(3), half, None, on_unscored="score_zero",
        )

        assert got == (0.3333, [0.5, 0.0, 0.5])
        assert got == (rows.mean, rows.per_example)

    @pytest.mark.parametrize("num_threads", [1, 4])
    def test_base_exception_in_detail_propagates(self, num_threads):
        def detail(ex, p):
            if ex.q == "1":
                raise _Kill()
            return ex.q

        with pytest.raises(_Kill):
            score_holdout_rows(
                Echo(), examples(3), half, None,
                on_unscored="score_zero", num_threads=num_threads, detail=detail,
            )


_SKILL_REPLY = "[[ ## reasoning ## ]]\nr\n\n[[ ## output ## ]]\nanswer"


class TestTruncationIsUnscored:
    """A real SkillModule over a mock LM that truncates on chosen rows."""

    @pytest.fixture(autouse=True)
    def _passthrough(self, monkeypatch):
        monkeypatch.setattr(litellm, "completion", _mock_only)
        monkeypatch.setattr(ltc, "_COST_RECORDING", True)

    @staticmethod
    def _run(
        monkeypatch: pytest.MonkeyPatch,
        n: int,
        truncate_rows: set[int],
        num_threads: int = 4,
        truncated_content: str = _SKILL_REPLY,
    ):
        real = litellm.completion

        def completion(*args, **kwargs):
            text = str(kwargs.get("messages"))
            row = next((i for i in range(n) if f"row-{i}-end" in text), None)
            if row in truncate_rows:
                body = _body("gpt-4.1-2025-04-14", "length", truncated_content)
            else:
                body = _body("gpt-4.1-2025-04-14", "stop", _SKILL_REPLY)
            return real(*args, **{**kwargs, "mock_response": body})

        monkeypatch.setattr(litellm, "completion", completion)
        lm = dspy.LM("openai/gpt-4.1", max_tokens=50, api_key="sk-fake", cache=False)
        exs = [
            dspy.Example(task_input=f"row-{i}-end").with_inputs("task_input")
            for i in range(n)
        ]
        return score_holdout(
            SkillModule("Do it."), exs, lambda e, p: 1.0, lm,
            on_unscored="raise", num_threads=num_threads,
        )

    def test_truncated_row_is_unscored(self, monkeypatch):
        with pytest.raises(HoldoutIncomplete) as excinfo:
            self._run(monkeypatch, 3, {1})
        record = excinfo.value.as_record()
        assert record["exception_types"] == {"LMOutputTruncated": 1}
        assert record["failed_indices"] == [1]

    def test_unparseable_truncated_row_is_unscored_as_truncated(self, monkeypatch):
        with pytest.raises(HoldoutIncomplete) as excinfo:
            self._run(monkeypatch, 3, {1}, truncated_content="[[ ## reasoning ## ]]\ncut")
        record = excinfo.value.as_record()
        assert record["exception_types"] == {"LMOutputTruncated": 1}
        assert record["failed_indices"] == [1]

    def test_scopes_isolated_across_threads(self, monkeypatch):
        with pytest.raises(HoldoutIncomplete) as excinfo:
            self._run(monkeypatch, 8, {5}, num_threads=4)
        assert excinfo.value.as_record()["failed_indices"] == [5]

    def test_complete_rows_score(self, monkeypatch):
        mean, per_example = self._run(monkeypatch, 4, set())
        assert per_example == [1.0] * 4


class TestJudgeArmTagging:
    @pytest.mark.parametrize(("label", "arm"), [
        (None, "holdout/unlabelled"), ("baseline", "holdout/baseline"),
        ("band[3]", "holdout/band"),
    ])
    def test_every_row_of_a_pass_sees_the_pass_arm(self, label, arm):
        seen = []

        def metric(example, prediction):
            seen.append(current_judge_arm())
            return 1.0

        score_holdout_rows(Echo(), examples(40), metric, lm=None,
                           on_unscored="raise", num_threads=4, label=label)
        assert seen == [arm] * 40
        assert current_judge_arm() == "search"

    def test_every_pass_label_maps_to_a_named_arm(self):
        for member in typing.get_args(holdout_eval.HoldoutArm):
            assert arm_for_label(member) == f"holdout/{member}"
        assert arm_for_label("preflight baseline") == "holdout/preflight baseline"
        assert arm_for_label("band[0]") == "holdout/band"

    def test_arm_resets_in_the_worker_after_a_row_raised(self):
        arms = []

        class Module:
            def __call__(self, **kw):
                arms.append((kw["q"], current_judge_arm()))
                return dspy.Prediction(a=kw["q"])

        def metric(example, prediction):
            if example.q == "0":
                raise RuntimeError("judge down")
            return 1.0

        score_holdout_rows(Module(), examples(3), metric, lm=None,
                           on_unscored="score_zero", num_threads=1, label="evolved")
        assert arms == [("0", "holdout/evolved"), ("1", "holdout/evolved"), ("2", "holdout/evolved")]
        assert current_judge_arm() == "search"

    def test_score_row_callable_resets_its_context_directly(self):
        row = holdout_eval._score_row(Echo(), lambda e, p: 1 / 0, "evolved")
        row((0, examples(1)[0]))
        assert current_judge_arm() == "search"

    def test_parse_before_a_raise_keeps_its_arm(self):
        ltc.COST_LEDGER.reset()

        def metric(example, prediction):
            ltc.COST_LEDGER.record_judge_score(
                judge="skill_judge", arm=current_judge_arm(), cls="clean",
                length=3, generation=None,
            )
            raise RuntimeError("after parse")

        score_holdout_rows(Echo(), examples(1), metric, lm=None,
                           on_unscored="score_zero", num_threads=1, label="evolved")
        arms = ltc.COST_LEDGER.judge_score_summary()["by_judge"]["skill_judge"]
        assert arms["holdout/evolved"]["n_scores"] == 1
        assert "search" not in arms
        ltc.COST_LEDGER.reset()
