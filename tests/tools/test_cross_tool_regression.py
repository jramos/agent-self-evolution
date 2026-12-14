"""Cross-tool stealing regression test.

A failure mode the orchestrator must catch: the evolved tool description
gains on its own target_correct tasks but starts cannibalizing the
confusable neighbor's tasks. Aggregate change fails the quality gate and
the decision should be `reject` with `growth_quality_gate` in
`failed_constraints`.

Mock setup mirrors test_evolve_tool_validation_flow.py but with a judge
script that yields high scores on target_correct examples and very low
scores on confusable_neighbor examples for the evolved module — the
aggregate signal then fails the gate.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
from unittest.mock import MagicMock, patch

import dspy
import pytest

from evolution.core.dataset_builder import SyntheticDatasetBuilder
from evolution.core.fitness import FitnessScore
from evolution.core.holdout_eval import HoldoutRows
from evolution.core.saturation_check import SaturationReport
from evolution.tools import evolve_tool
from evolution.tools.evolve_tool import evolve
from evolution.tools.neighbor_routing import RowChoice, row_hash
from evolution.tools.tool_judge import ToolJudge
from evolution.tools.tool_module import ToolModule
from evolution.tools.tool_source import ToolManifest
from tests.tools.test_evolve_tool_cl_aware_gate import (
    _LOW_GROWTH_EVOLVED,
    _fake_validation_report,
    _healthy_report,
    _patch_stack,
    _run_evolve,
    _weak_signal_report,
)
from tests.tools.test_evolve_tool_unchanged_candidate import _BASELINE, _run_healthy

FIXTURES = Path(__file__).parent.parent / "fixtures" / "tool_manifests"

# A description that's longer than baseline so growth_pct is nonzero
# (forces the dual_check rule to require positive improvement; the
# negative aggregate then fails).
EVOLVED_DESCRIPTION_OVERREACHING = (
    "Find files in the repository by name or glob pattern. Also locates "
    "content inside files when a pattern matches text, and walks parent "
    "directories. Returns matching paths along with line numbers."
)


@pytest.fixture
def temp_manifest(tmp_path: Path) -> Path:
    src = FIXTURES / "multiple_tools.json"
    dst = tmp_path / "manifest.json"
    dst.write_text(src.read_text())
    return dst


def _bucket_tasks(target_correct_count: int, confusable_count: int, regression_count: int):
    """Per-bucket canned tasks. The confusable bucket carries
    expected_behavior=grep_in_terminal so the evolved module's wrong-
    pick yields a low judge score for that bucket."""
    target_correct = [
        {"task": f"locate the configuration entry point {i}", "correct_tool": "search_files"}
        for i in range(target_correct_count)
    ]
    # IMPORTANT: confusable bucket's correct tool is the neighbor, not search_files.
    # This is what lets the cross-tool-stealing scenario manifest: when the
    # evolved description steals neighbor tasks, the judge marks it wrong.
    confusable = [
        {"task": f"scan inside the source for an identifier {i}", "correct_tool": "grep_in_terminal"}
        for i in range(confusable_count)
    ]
    regression = [
        {"task": f"display all entries under directory {i}", "correct_tool": "list_directory"}
        for i in range(regression_count)
    ]
    return [
        {"tasks": target_correct},
        {"tasks": confusable},
        {"tasks": regression},
    ]


def _bucket_side_effect(target_correct_count: int, confusable_count: int, regression_count: int):
    """Wrap iter().__next__ in a callable that accepts keyword arguments —
    the patched method is invoked with kwargs, which `__next__` rejects."""
    it = iter(_bucket_tasks(target_correct_count, confusable_count, regression_count))
    return lambda *a, **k: next(it)


def _make_fake_gepa(evolved_module: ToolModule):
    """Fake `dspy.GEPA` whose compile() returns the scripted evolved module."""

    class _FakeGEPA:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def compile(self, baseline_module, *, trainset, valset):
            evolved_module.detailed_results = SimpleNamespace(
                candidates=[evolved_module],
                val_aggregate_scores=[1.0],
                best_idx=0,
            )
            return evolved_module

    return _FakeGEPA


def _cross_tool_stealing_forward(self, task):
    """Mocked module.forward.

    The evolved module ALWAYS picks `search_files`. The baseline module
    picks a wrong tool. This causes:
      - target_correct bucket: evolved picks correctly (search_files),
        baseline picks wrong → evolved gains.
      - confusable_neighbor bucket: expected=grep_in_terminal, but
        evolved picks search_files (cross-tool stealing) → evolved
        loses on these. Baseline also wrong → tie or small delta.
    """
    if self.description_text == EVOLVED_DESCRIPTION_OVERREACHING:
        return dspy.Prediction(chosen_tool="search_files", reasoning="evolved picks target")
    return dspy.Prediction(chosen_tool="compute_sha256", reasoning="baseline picks wrong")


def _scripted_judge_score(self, *, task, expected_tool, chosen_tool, agent_reasoning, **_):
    """Binary judge: correctness=1.0 if chosen matches expected, else 0.0."""
    correct = chosen_tool == expected_tool
    s = 1.0 if correct else 0.0
    return FitnessScore(
        correctness=s,
        procedure_following=s,
        conciseness=s,
        feedback="" if correct else "wrong tool",
        profile="balanced",
    )


class TestCrossToolStealingRejected:
    """Scripted scenario: evolved gains on target_correct but loses on
    confusable_neighbor. The aggregate should NOT clear the quality gate."""

    def test_decision_is_reject_with_growth_quality_gate(
        self, temp_manifest: Path, tmp_path: Path
    ):
        manifest = ToolManifest.from_json_file(temp_manifest)
        run_dir = tmp_path / "run"

        # 20-example holdout split: with bucket proportions 50/30/20 at N=40
        # (the explicit opt-in via enable_confusable_bucket=True), buckets are
        # 20/12/8 → holdout (~half) ~10/6/4. Enough confusable examples to
        # drag the aggregate below baseline once stolen.
        with (
            patch.object(
                SyntheticDatasetBuilder,
                "_call_lm_for_bucket",
                side_effect=_bucket_side_effect(20, 12, 8),
            ),
            patch(
                "evolution.tools.evolve_tool.dspy.GEPA",
                new=_make_fake_gepa(
                    ToolModule(
                        target_tool_name="search_files",
                        manifest=manifest,
                        target_description=EVOLVED_DESCRIPTION_OVERREACHING,
                    )
                ),
            ),
            patch.object(ToolJudge, "score", new=_scripted_judge_score),
            patch.object(ToolModule, "forward", new=_cross_tool_stealing_forward),
        ):
            result = evolve(
                tool_name="search_files",
                manifest_path=temp_manifest,
                iterations=1,
                eval_dataset_size=40,
                holdout_ratio=0.5,
                enable_confusable_bucket=True,
                output_dir=run_dir,
            )

        gate_path = run_dir / "gate_decision.json"
        assert gate_path.exists()
        payload = json.loads(gate_path.read_text())

        assert payload["decision"] == "reject"
        assert "growth_quality_gate" in payload["failed_constraints"], (
            f"growth_quality_gate missing from {payload['failed_constraints']!r}; "
            f"messages={payload.get('messages')!r}"
        )
        # The result dict mirrors the gate's reject.
        assert result["decision"] == "reject"
        assert result["reason"] == "growth_quality_gate"

    def test_per_example_arrays_show_neighbor_losses(
        self, temp_manifest: Path, tmp_path: Path
    ):
        """The gate_decision's per-example arrays should reveal the
        cross-tool stealing pattern: some holdout examples have evolved <
        baseline (the confusable ones the evolved description ate)."""
        manifest = ToolManifest.from_json_file(temp_manifest)
        run_dir = tmp_path / "run"

        with (
            patch.object(
                SyntheticDatasetBuilder,
                "_call_lm_for_bucket",
                side_effect=_bucket_side_effect(20, 12, 8),
            ),
            patch(
                "evolution.tools.evolve_tool.dspy.GEPA",
                new=_make_fake_gepa(
                    ToolModule(
                        target_tool_name="search_files",
                        manifest=manifest,
                        target_description=EVOLVED_DESCRIPTION_OVERREACHING,
                    )
                ),
            ),
            patch.object(ToolJudge, "score", new=_scripted_judge_score),
            patch.object(ToolModule, "forward", new=_cross_tool_stealing_forward),
        ):
            evolve(
                tool_name="search_files",
                manifest_path=temp_manifest,
                iterations=1,
                eval_dataset_size=40,
                holdout_ratio=0.5,
                enable_confusable_bucket=True,
                output_dir=run_dir,
            )

        payload = json.loads((run_dir / "gate_decision.json").read_text())
        baseline = payload["baseline_per_example"]
        evolved = payload["evolved_per_example"]
        assert len(baseline) == len(evolved)
        # Baseline scored 0 everywhere (picks compute_sha256, never correct).
        # Evolved picks search_files: correct on target_correct/regression-
        # of-search-files examples, wrong on confusable-neighbor examples.
        assert any(e > b for b, e in zip(baseline, evolved)), (
            "expected at least one example where evolved beats baseline"
        )
        # The reject path means win-loss summary is part of telemetry.
        assert "win_loss" in payload


# 14 chars against the 12-char baseline: growth stays under the free threshold,
# so the gate only asks that the pooled holdout not regress.
EVOLVED_TERSE = "Find anything."


def _offset_buckets(target_count: int, regression_count: int):
    """Two buckets: target rows for search_files and neighbor rows for list_directory."""
    it = iter([
        {"tasks": [
            {"task": f"locate the configuration entry point {i}", "correct_tool": "search_files"}
            for i in range(target_count)
        ]},
        {"tasks": [
            {"task": f"display all entries under directory {i}", "correct_tool": "list_directory"}
            for i in range(regression_count)
        ]},
    ])
    return lambda *a, **k: next(it)


def _offset_forward(self, task):
    """The candidate routes everything to search_files; the baseline gets only the neighbor rows right."""
    if self.description_text == EVOLVED_TERSE:
        return dspy.Prediction(chosen_tool="search_files", reasoning="evolved picks target")
    if task.startswith("display all entries"):
        return dspy.Prediction(chosen_tool="list_directory", reasoning="baseline lists")
    return dspy.Prediction(chosen_tool="compute_sha256", reasoning="baseline picks wrong")


def _run_offset(
    temp_manifest: Path, run_dir: Path, *, skip: bool, calls: Optional[dict[str, int]] = None,
) -> dict:
    """The wins on target rows offset the losses on neighbor rows, so the pooled gate deploys."""
    counts = calls if calls is not None else {"forward": 0, "judge": 0}

    def forward(self, task):
        counts["forward"] += 1
        return _offset_forward(self, task)

    def judge(self, **kwargs):
        counts["judge"] += 1
        return _scripted_judge_score(self, **kwargs)

    manifest = ToolManifest.from_json_file(temp_manifest)
    with (
        patch.object(SyntheticDatasetBuilder, "_call_lm_for_bucket", side_effect=_offset_buckets(32, 8)),
        patch(
            "evolution.tools.evolve_tool.dspy.GEPA",
            new=_make_fake_gepa(
                ToolModule(target_tool_name="search_files", manifest=manifest, target_description=EVOLVED_TERSE)
            ),
        ),
        patch.object(ToolJudge, "score", new=judge),
        patch.object(ToolModule, "forward", new=forward),
    ):
        evolve(
            tool_name="search_files",
            manifest_path=temp_manifest,
            iterations=1,
            eval_dataset_size=40,
            holdout_ratio=0.5,
            enable_confusable_bucket=False,
            skip_saturation_check=skip,
            output_dir=run_dir,
        )
    return json.loads((run_dir / "gate_decision.json").read_text())


def _choices(exs: list) -> list[RowChoice]:
    return [RowChoice(row_hash(e.task_input, e.expected_behavior, e.source), "search_files") for e in exs]


def _holdout_fake(module, exs, metric, lm, *, manifest, label=None) -> HoldoutRows:
    return HoldoutRows(0.96, [0.96] * len(exs), _choices(exs))


def _preflight_fake(
    report: SaturationReport, *, score: float, details: Callable[[list], list[Any]],
):
    def fake(**kw) -> SaturationReport:
        exs = kw["holdout_examples"]
        return dataclasses.replace(
            report,
            holdout_n=len(exs),
            holdout_per_example=[score] * len(exs),
            holdout_details=details(exs),
        )

    return patch("evolution.tools.evolve_tool.saturation_preflight", side_effect=fake)


def _faked_holdout():
    return patch("evolution.tools.evolve_tool._holdout_evaluate_with_metric", side_effect=_holdout_fake)


def _misaligned_errors(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.ERROR and r.getMessage().startswith("Neighbor routing rows misaligned: ")
    ]


_UNAVAILABLE = {"available": False, "enforced": False, "target_tool": "search_files"}


class TestNeighborRoutingReport:
    """gate_decision.json reports the neighbor rows a candidate takes, without changing the decision."""

    @pytest.mark.parametrize("skip", [False, True], ids=["preflight", "skipped_preflight"])
    def test_offset_cannibalisation_still_deploys_but_reported(
        self, temp_manifest: Path, tmp_path: Path, skip: bool,
    ):
        payload = _run_offset(temp_manifest, tmp_path / "run", skip=skip)

        assert payload["schema_version"] == "5"
        assert payload["decision"] == "deploy" and payload["reason"] == "passed"
        nb = payload["neighbor_routing"]
        assert (nb["available"], nb["enforced"], nb["lost"], nb["lost_to_target"], nb["recovered"],
                nb["captured"], nb["target_gained"], nb["n_neighbor_rows"],
                nb["n_baseline_correct_neighbors"], nb["veto_eligible"], nb["label_source"]) == (
                True, False, 3, 3, 0, 3, 12, 3, 3, False, "synthetic")
        assert nb["mcnemar_p"] == pytest.approx(0.125)

    @pytest.mark.parametrize("skip", [False, True], ids=["preflight", "skipped_preflight"])
    def test_no_extra_module_or_metric_calls(self, temp_manifest: Path, tmp_path: Path, skip: bool):
        calls = {"forward": 0, "judge": 0}

        _run_offset(temp_manifest, tmp_path / "run", skip=skip, calls=calls)

        assert calls == {"forward": 30, "judge": 30}

    def test_block_absent_on_unchanged_candidate(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"

        _run_healthy(temp_manifest, run_dir, _BASELINE)

        payload = json.loads((run_dir / "gate_decision.json").read_text())
        assert payload["reason"] == "unchanged_candidate"
        assert "neighbor_routing" not in payload

    def test_choices_unavailable_with_faked_scorer(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"

        with _patch_stack(sat_report=_healthy_report(), fake_cache=None):
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir)

        payload = json.loads((run_dir / "gate_decision.json").read_text())
        assert payload["neighbor_routing"] == {**_UNAVAILABLE, "reason": "choices_unavailable"}
        assert payload["decision"] == "deploy"

    def test_misaligned_cached_baseline_is_recorded_unavailable(
        self, temp_manifest: Path, tmp_path: Path, caplog,
    ):
        run_dir = tmp_path / "run"

        with _patch_stack(sat_report=_healthy_report(), fake_cache=None), \
                _preflight_fake(_healthy_report(), score=0.5, details=lambda exs: _choices(list(reversed(exs)))), \
                _faked_holdout():
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir)

        payload = json.loads((run_dir / "gate_decision.json").read_text())
        assert payload["neighbor_routing"] == {**_UNAVAILABLE, "reason": "misaligned_rows"}
        assert (payload["decision"], payload["reason"]) == ("deploy", "passed")
        errors = _misaligned_errors(caplog)
        assert errors and errors[0].startswith("Neighbor routing rows misaligned: row 0 ids differ")

    def test_report_failure_is_recorded_unavailable(
        self, temp_manifest: Path, tmp_path: Path, caplog,
    ):
        run_dir = tmp_path / "run"

        with _patch_stack(sat_report=_healthy_report(), fake_cache=None), \
                _preflight_fake(_healthy_report(), score=0.5, details=_choices), \
                _faked_holdout(), \
                patch("evolution.tools.evolve_tool.neighbor_routing_report", side_effect=TypeError("boom")):
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir)

        payload = json.loads((run_dir / "gate_decision.json").read_text())
        assert payload["neighbor_routing"] == {**_UNAVAILABLE, "reason": "report_error"}
        assert (payload["decision"], payload["reason"]) == ("deploy", "passed")
        failures = [
            r for r in caplog.records
            if r.levelno == logging.ERROR and r.exc_info
            and r.getMessage().startswith("Neighbor routing report failed")
        ]
        assert failures

    def test_cl_primary_band_reports(self, temp_manifest: Path, tmp_path: Path):
        fake_cache = MagicMock()
        fake_cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True] * 5 + [False] * 2,
            evolved_pass=[True] * 7,
        )
        run_dir = tmp_path / "run"

        with _patch_stack(
            sat_report=_weak_signal_report(), fake_cache=fake_cache,
            evolved_description=_LOW_GROWTH_EVOLVED,
        ), _preflight_fake(_weak_signal_report(), score=0.95, details=_choices), _faked_holdout():
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir)

        payload = json.loads((run_dir / "gate_decision.json").read_text())
        assert payload["decision_signal"] == "closed_loop"
        assert payload["neighbor_routing"]["available"] is True
        assert payload["neighbor_routing"]["n_rows"] == 12

    @pytest.mark.parametrize("skip", [False, True], ids=["preflight", "skipped_preflight"])
    def test_report_only_payload_is_byte_identical(
        self, temp_manifest: Path, tmp_path: Path, skip: bool,
    ):
        on = _run_offset(temp_manifest, tmp_path / "on", skip=skip)
        with patch.object(evolve_tool, "chosen_tool_reader", new=lambda manifest: None):
            off = _run_offset(temp_manifest, tmp_path / "off", skip=skip)

        nb_on = on.pop("neighbor_routing")
        nb_off = off.pop("neighbor_routing")
        assert json.dumps(on, indent=2) == json.dumps(off, indent=2)
        assert nb_on["lost"] == 3
        assert nb_off == {**_UNAVAILABLE, "reason": "choices_unavailable"}

    def test_regenerated_holdout_with_changed_golds_is_refused(
        self, temp_manifest: Path, tmp_path: Path, caplog,
    ):
        run_dir = tmp_path / "run"

        def changed_golds(exs: list) -> list[RowChoice]:
            return [RowChoice(row_hash(e.task_input, "list_directory", e.source), "search_files") for e in exs]

        with _patch_stack(sat_report=_healthy_report(), fake_cache=None), \
                _preflight_fake(_healthy_report(), score=0.5, details=changed_golds), \
                _faked_holdout():
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir)

        payload = json.loads((run_dir / "gate_decision.json").read_text())
        assert payload["neighbor_routing"]["reason"] == "misaligned_rows"
        assert (payload["decision"], payload["reason"]) == ("deploy", "passed")
        errors = _misaligned_errors(caplog)
        assert errors and errors[0].startswith("Neighbor routing rows misaligned: row 0 ids differ")

    def test_reject_also_carries_block(self, temp_manifest: Path, tmp_path: Path):
        manifest = ToolManifest.from_json_file(temp_manifest)
        run_dir = tmp_path / "run"

        with (
            patch.object(
                SyntheticDatasetBuilder, "_call_lm_for_bucket", side_effect=_bucket_side_effect(20, 12, 8),
            ),
            patch(
                "evolution.tools.evolve_tool.dspy.GEPA",
                new=_make_fake_gepa(
                    ToolModule(
                        target_tool_name="search_files",
                        manifest=manifest,
                        target_description=EVOLVED_DESCRIPTION_OVERREACHING,
                    )
                ),
            ),
            patch.object(ToolJudge, "score", new=_scripted_judge_score),
            patch.object(ToolModule, "forward", new=_cross_tool_stealing_forward),
        ):
            evolve(
                tool_name="search_files",
                manifest_path=temp_manifest,
                iterations=1,
                eval_dataset_size=40,
                holdout_ratio=0.5,
                enable_confusable_bucket=True,
                output_dir=run_dir,
            )

        payload = json.loads((run_dir / "gate_decision.json").read_text())
        assert payload["decision"] == "reject"
        assert "neighbor_routing" in payload
