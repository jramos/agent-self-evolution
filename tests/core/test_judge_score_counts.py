"""End-to-end judge score counts: real judges answer scripted provider bodies,
through a threaded holdout pass and unlabelled main-thread calls, and the
counts land in ``gate_decision.json`` with the scores unchanged."""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path
from typing import Callable

import dspy
import pytest

from evolution.core.fitness import FitnessScore, LLMJudge, make_skill_fitness_metric
from evolution.core.holdout_eval import score_holdout_rows
from evolution.core.lm_timing_callback import COST_LEDGER
from evolution.core.quality_gate import write_gate_decision
from evolution.prompts.prompt_judge import SaveCallJudge
from evolution.tools.tool_judge import ToolJudge
from tests.core.test_fitness import _leaks, _skill_judge_content
from tests.core.test_lm_integrity import _main_clamp
from tests.core.test_lm_integrity_roles import (  # noqa: F401
    ScriptedReplies,
    lm_seam,
    mock_config,
    reply,
)

pytestmark = pytest.mark.usefixtures("lm_seam")

CLASSES = ("clean", "clamped", "suspected_scale", "non_finite", "unparseable")
EMPTY_JUDGE_SCORES = {
    "n_scores": 0,
    "n_off_format": 0,
    "by_class": dict.fromkeys(CLASSES, 0),
    "by_judge": {},
}

STRINGS_A = ("0.8", "-1", "3")
STRINGS_B = ("8/10", "nan", "High")
PAIR_ROW = {
    "n_scores": 12, "clean": 2, "clamped": 2, "suspected_scale": 4,
    "non_finite": 2, "unparseable": 2,
}


def _row(**counts: int) -> dict[str, int]:
    return {"n_scores": sum(counts.values()), **dict.fromkeys(CLASSES, 0), **counts}


def _three_field_body(strings: tuple[str, str, str]) -> dict:
    return reply("stop", _skill_judge_content(*strings))


def _quality_body(raw: str) -> dict:
    return reply(
        "stop", f"[[ ## reasoning ## ]]\nr\n\n[[ ## quality ## ]]\n{raw}\n\n[[ ## feedback ## ]]\nok"
    )


def _composite(strings: tuple[str, str, str], profile: str = "balanced") -> float:
    correctness, procedure, conciseness = (_main_clamp(raw) for raw in strings)
    return FitnessScore(
        correctness=correctness, procedure_following=procedure,
        conciseness=conciseness, profile=profile,
    ).composite


def _bits(values) -> list[bytes]:
    return [struct.pack("<d", value) for value in values]


class _Output:
    def __call__(self, **_inputs) -> dspy.Prediction:
        return dspy.Prediction(output="x")


def _examples(n: int = 4) -> list[dspy.Example]:
    return [
        dspy.Example(task_input=f"task {i}", expected_behavior="do it").with_inputs("task_input")
        for i in range(n)
    ]


def _holdout(metric: Callable, label: str = "evolved") -> list[float]:
    return score_holdout_rows(
        _Output(), _examples(), metric, None,
        on_unscored="raise", label=label, num_threads=4,
    ).per_example


def _written_block(tmp_path: Path) -> dict:
    path = write_gate_decision(tmp_path, {"decision": "reject"})
    loaded = json.loads(path.read_text())
    assert list(loaded)[-2:] == ["judge_scores", "lm_integrity"]
    _assert_aggregate_invariants(loaded["judge_scores"])
    return loaded["judge_scores"]


def _assert_aggregate_invariants(block: dict) -> None:
    rows = [row for arms in block["by_judge"].values() for row in arms.values()]
    assert block["n_scores"] == sum(row["n_scores"] for row in rows)
    for cls in CLASSES:
        assert block["by_class"][cls] == sum(row[cls] for row in rows)
    assert block["n_off_format"] == block["n_scores"] - block["by_class"]["clean"]
    for row in rows:
        assert row["n_scores"] == sum(row[cls] for cls in CLASSES)


class TestCountsThroughEachJudge:
    def test_each_class_through_the_skill_metric(self, tmp_path: Path):
        a, b = _three_field_body(STRINGS_A), _three_field_body(STRINGS_B)
        metric = make_skill_fitness_metric(
            LLMJudge(mock_config(ScriptedReplies(a, b, a, b, a, b, a, b)))
        )

        holdout_scores = _holdout(metric)
        example, prediction = _examples(1)[0], dspy.Prediction(output="x")
        search_scores = [float(metric(example, prediction).score) for _ in range(4)]

        ref_a, ref_b = _composite(STRINGS_A), _composite(STRINGS_B)
        assert sorted(_bits(holdout_scores)) == sorted(_bits([ref_a, ref_b, ref_a, ref_b]))
        assert _bits(search_scores) == _bits([ref_a, ref_b, ref_a, ref_b])
        block = _written_block(tmp_path)
        assert block["by_judge"] == {
            "skill_judge": {"holdout/evolved": PAIR_ROW, "search": PAIR_ROW},
        }
        assert block["n_scores"] == 24
        assert block["n_off_format"] == 20
        assert block["by_class"] == {
            "clean": 4, "clamped": 4, "suspected_scale": 8, "non_finite": 4, "unparseable": 4,
        }

    def test_each_class_through_the_tool_judge(self, tmp_path: Path):
        a, b = _three_field_body(STRINGS_A), _three_field_body(STRINGS_B)
        judge = ToolJudge(mock_config(ScriptedReplies(a, b, a, b, a, b, a, b)))

        def score_one() -> float:
            return judge.score("t", "search_files", "search_files", "r").composite

        holdout_scores = _holdout(lambda _example, _prediction: score_one(), label="baseline")
        search_scores = [score_one() for _ in range(4)]

        ref_a = _composite(STRINGS_A, judge.profile)
        ref_b = _composite(STRINGS_B, judge.profile)
        assert sorted(_bits(holdout_scores)) == sorted(_bits([ref_a, ref_b, ref_a, ref_b]))
        assert _bits(search_scores) == _bits([ref_a, ref_b, ref_a, ref_b])
        assert _written_block(tmp_path)["by_judge"] == {
            "tool_judge": {"holdout/baseline": PAIR_ROW, "search": PAIR_ROW},
        }

    def test_each_class_through_the_save_call_judge(self, tmp_path: Path):
        holdout_strings = ("0.8", "-1", "3", "nan")
        search_strings = ("0.8", "8/10", "High", "High")
        judge = SaveCallJudge(mock_config(ScriptedReplies(
            *(_quality_body(raw) for raw in holdout_strings + search_strings)
        )))

        def score_one() -> float:
            return judge.score_with_feedback(task="t", expected_content="e", saved_content="s").score

        holdout_scores = _holdout(lambda _example, _prediction: score_one(), label="band[3]")
        search_scores = [score_one() for _ in range(4)]

        assert sorted(_bits(holdout_scores)) == sorted(_bits(map(_main_clamp, holdout_strings)))
        assert _bits(search_scores) == _bits(map(_main_clamp, search_strings))
        assert _written_block(tmp_path)["by_judge"] == {
            "save_call_judge": {
                "holdout/band": _row(clean=1, clamped=1, suspected_scale=1, non_finite=1),
                "search": _row(clean=1, suspected_scale=1, unparseable=2),
            },
        }


def test_no_judge_calls_writes_the_zero_block(tmp_path: Path):
    metric = make_skill_fitness_metric(LLMJudge(mock_config(ScriptedReplies())))
    empty = dspy.Prediction(output="")

    assert float(metric(_examples(1)[0], empty).score) == 0.0
    assert _written_block(tmp_path) == EMPTY_JUDGE_SCORES


SECRET = "sk-SECRET-123"
LONG = "x" * 600


def _drive_skill_judge() -> None:
    body = reply("stop", _skill_judge_content(SECRET, LONG, SECRET))
    LLMJudge(mock_config(body)).score("t", "e", "a")


def _drive_tool_judge() -> None:
    body = reply("stop", _skill_judge_content(LONG, SECRET, LONG))
    ToolJudge(mock_config(body)).score("t", "search_files", "search_files", "r")


def _drive_save_call_judge() -> None:
    for raw in (SECRET, LONG):
        SaveCallJudge(mock_config(_quality_body(raw))).score_with_feedback(
            task="t", expected_content="e", saved_content="s"
        )


@pytest.mark.parametrize(
    ("drive", "judge", "n_scores"),
    [
        (_drive_skill_judge, "skill_judge", 3),
        (_drive_tool_judge, "tool_judge", 3),
        (_drive_save_call_judge, "save_call_judge", 2),
    ],
)
def test_no_raw_text_through_each_real_judge(tmp_path: Path, caplog, drive, judge, n_scores):
    caplog.set_level(logging.DEBUG)

    drive()

    summary = COST_LEDGER.judge_score_summary()
    assert summary["by_judge"][judge]["search"]["n_scores"] == n_scores
    gate_text = write_gate_decision(tmp_path, {"decision": "reject"}).read_text()
    for needle in ("SECRET", LONG):
        assert not any(_leaks(record, needle) for record in caplog.records)
        assert needle not in json.dumps(summary)
        assert needle not in gate_text
