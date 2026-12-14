"""Holdout rows a tool-description candidate takes from, or gives back to, the other tools.

The tool deploy gate pools every holdout row, so a candidate that pulls other
tools' rows onto the target can still deploy when it wins as many target rows.
This module reports that trade row by row from the tool each arm chose.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import comb
from typing import Any, Callable, Sequence

from evolution.tools.tool_judge import _parse_chosen_tool
from evolution.tools.tool_source import ToolManifest

MIN_NEIGHBOR_SUPPORT: int = 10


class NeighborRowsMisaligned(ValueError):
    """The recorded choices do not line up with the holdout rows."""


@dataclass(frozen=True)
class RowChoice:
    """The tool one arm chose on one holdout row; `chosen` is "" when unparseable."""

    row_id: str
    chosen: str


def row_hash(task_input: str, gold: str, source: str) -> str:
    """Identify a holdout row by its task, gold label and source; choices recorded against a different or reordered row set fail the alignment check. Rows with identical text share an id."""
    return hashlib.sha256(json.dumps([task_input, gold, source]).encode("utf-8")).hexdigest()[:16]


def chosen_tool_reader(manifest: ToolManifest) -> Callable[[Any, Any], RowChoice]:
    """A holdout `detail` that records the row's id and the tool the metric parsed from the prediction."""

    def read(example: Any, prediction: Any) -> RowChoice:
        return RowChoice(
            row_hash(example.task_input, example.expected_behavior, example.source),
            _parse_chosen_tool(getattr(prediction, "chosen_tool", "") or "", manifest),
        )

    return read


def _rate(hits: int, n: int) -> float | None:
    return round(hits / n, 4) if n else None


def _mcnemar_one_sided(lost: int, recovered: int) -> float:
    """Exact one-sided binomial p that losses outnumber recoveries by chance; 1.0 with no discordant rows."""
    n = lost + recovered
    if n == 0:
        return 1.0
    return sum(comb(n, i) for i in range(lost, n + 1)) / 2**n


def _check_aligned(
    golds: Sequence[str],
    row_ids: Sequence[str],
    baseline: Sequence[RowChoice],
    evolved: Sequence[RowChoice],
) -> None:
    if not len(golds) == len(row_ids) == len(baseline) == len(evolved):
        raise NeighborRowsMisaligned(
            f"row counts differ: golds={len(golds)} row_ids={len(row_ids)} "
            f"baseline={len(baseline)} evolved={len(evolved)}"
        )
    for i, (row_id, b, e) in enumerate(zip(row_ids, baseline, evolved)):
        if not (isinstance(b, RowChoice) and isinstance(e, RowChoice)):
            raise NeighborRowsMisaligned(f"row {i} has no recorded choice")
        if not b.row_id == e.row_id == row_id:
            raise NeighborRowsMisaligned(
                f"row {i} ids differ: holdout={row_id} baseline={b.row_id} evolved={e.row_id}"
            )


def neighbor_routing_report(
    golds: Sequence[str],
    row_ids: Sequence[str],
    baseline: Sequence[RowChoice],
    evolved: Sequence[RowChoice],
    *,
    manifest: ToolManifest,
    target: str,
    label_source: str,
    min_support: int = MIN_NEIGHBOR_SUPPORT,
) -> dict[str, Any]:
    """Count the neighbor rows the evolved arm lost, captured and recovered against the baseline.

    A neighbor row's gold is a manifest tool other than `target`; gold
    outside the manifest is counted in `n_unmatched_gold` and `n_rows` only.
    Target rows feed only the `target_*` fields and are never counted as
    neighbors (`n_rows` counts every row). Recovered rows are reported
    beside lost ones, never netted against them.

    Raises NeighborRowsMisaligned (a ValueError) when the four sequences differ in length, a choice is
    not a RowChoice, or a row's baseline id, evolved id and `row_ids` entry
    disagree.
    """
    _check_aligned(golds, row_ids, baseline, evolved)
    names = {t.name for t in manifest.tools}
    gold = [_parse_chosen_tool(g, manifest) for g in golds]
    b = [c.chosen for c in baseline]
    e = [c.chosen for c in evolved]

    neighbor_rows = [i for i, g in enumerate(gold) if g in names and g != target]
    target_rows = [i for i, g in enumerate(gold) if g == target]
    baseline_correct = [i for i in neighbor_rows if b[i] == gold[i]]
    lost = [i for i in baseline_correct if e[i] != gold[i]]
    recovered = [i for i in neighbor_rows if b[i] != gold[i] and e[i] == gold[i]]
    captured = [i for i in neighbor_rows if b[i] != target and e[i] == target]

    lost_set, recovered_set, captured_set = set(lost), set(recovered), set(captured)
    per_neighbor: dict[str, dict[str, int]] = {}
    for i in neighbor_rows:
        counts = per_neighbor.setdefault(
            gold[i], {"rows": 0, "baseline_correct": 0, "lost": 0, "recovered": 0, "captured": 0},
        )
        counts["rows"] += 1
        counts["baseline_correct"] += b[i] == gold[i]
        counts["lost"] += i in lost_set
        counts["recovered"] += i in recovered_set
        counts["captured"] += i in captured_set

    n_neighbors = len(neighbor_rows)
    n_targets = len(target_rows)
    return {
        "available": True,
        "enforced": False,
        "target_tool": target,
        "label_source": label_source,
        "n_rows": len(gold),
        "n_neighbor_rows": n_neighbors,
        "n_baseline_correct_neighbors": len(baseline_correct),
        "n_neighbor_tools": len(per_neighbor),
        "n_unmatched_gold": sum(1 for g in gold if g not in names),
        "min_support": min_support,
        "veto_eligible": len(baseline_correct) >= min_support,
        "neighbor_accuracy": {
            "baseline": _rate(len(baseline_correct), n_neighbors),
            "evolved": _rate(sum(1 for i in neighbor_rows if e[i] == gold[i]), n_neighbors),
        },
        "target_accuracy": {
            "baseline": _rate(sum(1 for i in target_rows if b[i] == target), n_targets),
            "evolved": _rate(sum(1 for i in target_rows if e[i] == target), n_targets),
        },
        "lost": len(lost),
        "lost_to_target": sum(1 for i in lost if e[i] == target),
        "recovered": len(recovered),
        "captured": len(captured),
        "target_gained": sum(1 for i in target_rows if b[i] != target and e[i] == target),
        "target_lost": sum(1 for i in target_rows if b[i] == target and e[i] != target),
        "mcnemar_p": _mcnemar_one_sided(len(lost), len(recovered)),
        "per_neighbor": dict(sorted(per_neighbor.items())),
        "lost_rows": [row_ids[i] for i in lost],
        "captured_rows": [row_ids[i] for i in captured],
    }


def unavailable_block(reason: str, *, target: str) -> dict[str, Any]:
    return {"available": False, "enforced": False, "reason": reason, "target_tool": target}


def format_neighbor_line(block: dict[str, Any]) -> str:
    if not block.get("available"):
        return f"neighbor routing: unavailable ({block['reason']})"
    return (
        f"neighbor routing (report only): lost {block['lost']} of "
        f"{block['n_baseline_correct_neighbors']} baseline-correct neighbor rows "
        f"({block['lost_to_target']} to {block['target_tool']}), "
        f"captured {block['captured']}, recovered {block['recovered']}"
    )
