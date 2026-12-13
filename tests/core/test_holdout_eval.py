import random
import time

import dspy
import pytest

from evolution.core.holdout_eval import score_holdout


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

        got = score_holdout(module, exs, metric, None)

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

    score_holdout(Recorder(), examples(9), lambda ex, pred: 1.0, sentinel, num_threads=num_threads)

    assert seen == [True] * 9


def test_rows_keep_devset_order_at_four_threads():
    class Jitter(Echo):
        def __call__(self, **kw):
            time.sleep(random.Random(int(kw["q"])).uniform(0, 0.02))
            return super().__call__(**kw)

    _, per = score_holdout(
        Jitter(), examples(20), lambda ex, pred: int(ex.q) / 100, None, num_threads=4,
    )

    assert per == [i / 100 for i in range(20)]


def test_mean_uses_dspy_rounding():
    row_scores = [0.5, 0.0, 0.0]

    mean, per = score_holdout(Echo(), examples(3), lambda ex, pred: row_scores[int(ex.q)], None)

    # dspy.Evaluate reports 16.67 (a percentage at two places), not 16.6667.
    assert mean == 16.67 / 100
    assert per == row_scores


def test_empty_examples_raise():
    with pytest.raises(ValueError, match="at least one example"):
        score_holdout(Echo(), [], lambda ex, pred: 1.0, None)
