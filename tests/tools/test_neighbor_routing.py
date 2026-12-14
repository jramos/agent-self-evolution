"""Unit tests for the neighbor-routing report: which holdout rows a candidate takes from other tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence
from unittest.mock import MagicMock

import dspy
import pytest

from evolution.core.holdout_eval import score_holdout_rows
from evolution.tools.neighbor_routing import (
    MIN_NEIGHBOR_SUPPORT,
    NeighborRowsMisaligned,
    RowChoice,
    chosen_tool_reader,
    format_neighbor_line,
    neighbor_routing_report,
    row_hash,
    unavailable_block,
)
from evolution.tools.tool_judge import make_tool_fitness_metric
from evolution.tools.tool_source import ToolEntry, ToolManifest

FIXTURES = Path(__file__).parent.parent / "fixtures"
M = ToolManifest.from_json_file(FIXTURES / "tool_manifests" / "multiple_tools.json")
TARGET = "search_files"

BLOCK_KEYS = [
    "available", "enforced", "target_tool", "label_source", "n_rows", "n_neighbor_rows",
    "n_baseline_correct_neighbors", "n_neighbor_tools", "n_unmatched_gold", "min_support",
    "veto_eligible", "neighbor_accuracy", "target_accuracy", "lost", "lost_to_target",
    "recovered", "captured", "target_gained", "target_lost", "mcnemar_p", "per_neighbor",
    "lost_rows", "captured_rows",
]


def rc(ids: Sequence[str], tools: Sequence[str]) -> list[RowChoice]:
    return [RowChoice(i, t) for i, t in zip(ids, tools)]


def _ids(golds: Sequence[str], *, tasks: Sequence[str] | None = None, source: str = "synthetic") -> list[str]:
    tasks = tasks if tasks is not None else [f"t{i}" for i in range(len(golds))]
    return [row_hash(t, g, source) for t, g in zip(tasks, golds)]


def _report(golds: Sequence[str], baseline: Sequence[str], evolved: Sequence[str], **kwargs) -> dict:
    ids = _ids(golds)
    return neighbor_routing_report(
        golds, ids, rc(ids, baseline), rc(ids, evolved),
        manifest=M, target=TARGET, label_source="synthetic", **kwargs,
    )


def test_loss_to_third_tool_counts():
    block = _report(["list_directory"], ["list_directory"], ["read_file"])

    assert block["lost"] == 1
    assert block["lost_to_target"] == 0


def test_recovered_does_not_offset():
    golds = ["list_directory"] * 4
    block = _report(
        golds,
        ["list_directory", "list_directory", "read_file", "read_file"],
        ["read_file", "search_files", "list_directory", "list_directory"],
    )

    assert block["lost"] == 2
    assert block["recovered"] == 2
    assert block["mcnemar_p"] == 0.6875


def test_captured_from_wrong_not_lost():
    block = _report(["list_directory"], ["read_file"], ["search_files"])

    assert block["captured"] == 1
    assert block["lost"] == 0


def test_gold_casing_normalised():
    block = _report(["List-Directory"], ["list_directory"], ["list_directory"])

    assert block["n_neighbor_rows"] == 1
    assert block["per_neighbor"] == {
        "list_directory": {"rows": 1, "baseline_correct": 1, "lost": 0, "recovered": 0, "captured": 0},
    }


def test_unmatched_gold_excluded():
    block = _report(["made_up_tool"], ["made_up_tool"], ["search_files"])

    assert block["n_unmatched_gold"] == 1
    assert block["n_neighbor_rows"] == 0
    assert (block["lost"], block["captured"]) == (0, 0)


def test_unparseable_choice_counts_as_lost():
    block = _report(["list_directory"], ["list_directory"], [""])

    assert block["lost"] == 1
    assert block["lost_to_target"] == 0


def test_baseline_correct_support_counted():
    golds = ["list_directory"] * 9
    block = _report(golds, ["list_directory"] * 7 + ["read_file"] * 2, ["list_directory"] * 9)

    assert block["n_neighbor_rows"] == 9
    assert block["n_baseline_correct_neighbors"] == 7


def test_veto_eligible_boundary():
    assert MIN_NEIGHBOR_SUPPORT == 10
    at = _report(["read_file"] * 10, ["read_file"] * 10, ["read_file"] * 10)
    below = _report(["read_file"] * 10, ["read_file"] * 9 + ["list_directory"], ["read_file"] * 10)

    assert (at["n_baseline_correct_neighbors"], at["veto_eligible"]) == (10, True)
    assert (below["n_baseline_correct_neighbors"], below["veto_eligible"]) == (9, False)


def test_misaligned_lengths_raise():
    ids = _ids(["read_file", "read_file"])
    with pytest.raises(ValueError):
        neighbor_routing_report(
            ["read_file", "read_file"], ids, rc(ids, ["read_file"] * 2), rc(ids[:1], ["read_file"]),
            manifest=M, target=TARGET, label_source="synthetic",
        )


def test_misaligned_ids_raise():
    golds = ["read_file", "list_directory"]
    ids = _ids(golds)
    with pytest.raises(ValueError):
        neighbor_routing_report(
            golds, ids, rc(ids, golds), rc(list(reversed(ids)), golds),
            manifest=M, target=TARGET, label_source="synthetic",
        )


def test_id_not_matching_gold_task_raises():
    golds = ["read_file"]
    arm_ids = _ids(golds, tasks=["another task"])
    with pytest.raises(ValueError):
        neighbor_routing_report(
            golds, _ids(golds), rc(arm_ids, golds), rc(arm_ids, golds),
            manifest=M, target=TARGET, label_source="synthetic",
        )


def test_changed_gold_same_inputs_refused():
    arm_ids = [row_hash("t0", "list_directory", "synthetic")]
    with pytest.raises(ValueError, match="row 0 ids differ"):
        neighbor_routing_report(
            ["search_files"], [row_hash("t0", "search_files", "synthetic")],
            rc(arm_ids, ["list_directory"]), rc(arm_ids, ["search_files"]),
            manifest=M, target=TARGET, label_source="synthetic",
        )


def test_changed_source_refused():
    arm_ids = [row_hash("t0", "list_directory", "synthetic")]
    with pytest.raises(ValueError, match="row 0 ids differ"):
        neighbor_routing_report(
            ["list_directory"], [row_hash("t0", "list_directory", "sessiondb")],
            rc(arm_ids, ["list_directory"]), rc(arm_ids, ["search_files"]),
            manifest=M, target=TARGET, label_source="sessiondb",
        )


def test_non_rowchoice_raises():
    ids = _ids(["read_file"])
    with pytest.raises(ValueError):
        neighbor_routing_report(
            ["read_file"], ids, [(ids[0], "read_file")], rc(ids, ["read_file"]),
            manifest=M, target=TARGET, label_source="synthetic",
        )


def test_mcnemar_exact_one_sided():
    block = _report(["read_file"] * 7, ["read_file"] * 7, ["search_files"] * 7)

    assert (block["lost"], block["recovered"]) == (7, 0)
    assert block["mcnemar_p"] == pytest.approx(0.0078125)


def test_block_is_json_and_key_ordered():
    block = _report(
        ["read_file", "search_files", "made_up_tool"],
        ["read_file", "compute_sha256", "read_file"],
        ["search_files", "search_files", "search_files"],
    )

    json.dumps(block)
    assert list(block) == BLOCK_KEYS


def test_recorded_anti_fix():
    recorded = json.loads((FIXTURES / "neighbor_routing" / "vellum_set_recorded.json").read_text())
    manifest = ToolManifest(tools=tuple(ToolEntry.from_dict(t) for t in recorded["manifest"]["tools"]))
    ids = recorded["row_ids"]

    block = neighbor_routing_report(
        recorded["gold"], ids, rc(ids, recorded["baseline"]), rc(ids, recorded["evolved"]),
        manifest=manifest, target=recorded["target_tool"], label_source=recorded["source"],
    )

    assert (
        block["lost"], block["lost_to_target"], block["captured"], block["recovered"],
        block["n_baseline_correct_neighbors"], block["n_neighbor_rows"], block["target_gained"],
        block["target_lost"], block["n_neighbor_tools"],
    ) == (7, 7, 7, 0, 7, 9, 38, 0, 1)
    assert block["neighbor_accuracy"] == {"baseline": 0.7778, "evolved": 0.0}
    assert block["target_accuracy"] == {"baseline": 0.1556, "evolved": 1.0}
    assert block["veto_eligible"] is False


def test_target_rows_gained_and_lost():
    block = _report(
        [TARGET, TARGET],
        [TARGET, "read_file"],
        ["read_file", TARGET],
    )

    assert (block["target_lost"], block["target_gained"]) == (1, 1)
    assert (block["n_neighbor_rows"], block["lost"], block["captured"]) == (0, 0, 0)


def test_per_neighbor_keys_sorted_and_captured_rows_in_row_order():
    golds = ["read_file", "list_directory", "read_file"]
    block = _report(golds, golds, [TARGET, "list_directory", TARGET])
    ids = _ids(golds)

    assert list(block["per_neighbor"]) == ["list_directory", "read_file"]
    assert block["captured_rows"] == [ids[0], ids[2]]
    assert block["lost_rows"] == [ids[0], ids[2]]


def test_misalignment_error_is_a_value_error_subclass():
    ids = _ids(["read_file"])
    with pytest.raises(NeighborRowsMisaligned):
        neighbor_routing_report(
            ["read_file"], ids, rc(ids, ["read_file"]), rc(["other"], ["read_file"]),
            manifest=M, target=TARGET, label_source="synthetic",
        )
    assert issubclass(NeighborRowsMisaligned, ValueError)


def test_reader_records_parsed_choice():
    choice = chosen_tool_reader(M)(
        dspy.Example(task_input="t", expected_behavior="search_files", source="synthetic"),
        dspy.Prediction(chosen_tool="Search-Files"),
    )

    assert choice == RowChoice(row_hash("t", "search_files", "synthetic"), "search_files")


def test_format_line():
    available = _report(["list_directory"], ["list_directory"], ["read_file"])

    assert format_neighbor_line(available) == (
        "neighbor routing (report only): lost 1 of 1 baseline-correct neighbor rows "
        "(0 to search_files), captured 0, recovered 0"
    )
    assert format_neighbor_line(unavailable_block("misaligned_rows", target=TARGET)) == (
        "neighbor routing: unavailable (misaligned_rows)"
    )


def test_duplicate_task_text_rows():
    golds = ["list_directory", "list_directory"]
    ids = _ids(golds, tasks=["same task", "same task"])
    block = neighbor_routing_report(
        golds, ids, rc(ids, golds), rc(ids, ["search_files"] * 2),
        manifest=M, target=TARGET, label_source="synthetic",
    )

    assert ids[0] == ids[1]
    assert block["lost"] == 2
    assert block["lost_rows"] == [ids[0], ids[0]]


def test_degenerate_holdouts():
    no_neighbors = _report(["search_files"] * 2, ["read_file", "search_files"], ["search_files"] * 2)
    assert no_neighbors["neighbor_accuracy"] == {"baseline": None, "evolved": None}
    assert no_neighbors["lost"] == 0
    assert no_neighbors["veto_eligible"] is False

    no_targets = _report(["read_file"] * 2, ["read_file"] * 2, ["search_files"] * 2)
    assert no_targets["target_accuracy"] == {"baseline": None, "evolved": None}

    unmatched = _report(["made_up_tool", "rubric 0"], ["read_file"] * 2, ["search_files"] * 2)
    assert unmatched["n_unmatched_gold"] == unmatched["n_rows"] == 2
    assert unmatched["neighbor_accuracy"] == {"baseline": None, "evolved": None}
    assert unmatched["target_accuracy"] == {"baseline": None, "evolved": None}


def test_metric_short_circuit_still_records_choice():
    judge = MagicMock()
    metric = make_tool_fitness_metric(judge, "Find things.", M, "search_files", 0.2)
    example = dspy.Example(
        task="t", task_input="t", expected_behavior="search_files", source="synthetic",
    ).with_inputs("task")

    rows = score_holdout_rows(
        lambda **_: dspy.Prediction(chosen_tool="I would search", reasoning="r"),
        [example], metric, None,
        detail=chosen_tool_reader(M), on_unscored="raise",
    )

    assert rows.per_example == [0.0]
    assert rows.details == [RowChoice(row_hash("t", "search_files", "synthetic"), "")]
    judge.score.assert_not_called()
