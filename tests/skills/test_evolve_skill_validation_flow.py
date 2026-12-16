"""Tests for the post-optimization validation+holdout flow in evolve_skill.

The flow is: validate_static → holdout → validate_growth_with_quality →
results table. These tests assert the wiring (right calls in the right
order, right outputs persisted) without exercising the LM-heavy parts.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import dspy
import pytest

from click.testing import CliRunner

from evolution.skills.evolve_skill import (
    _apply_in_place,
    _compute_win_loss,
    _dataset_payload,
    _emit_patch,
    _evaluate_band_on_holdout,
    _holdout_evaluate_with_metric,
    _knee_point_payload,
    _resolve_bap_max_growth,
    _resolve_bap_safety_margin,
    _resolve_proposer_mode,
    _write_gate_decision,
    evolve as evolve_skill,
    main as evolve_skill_cli,
)
from evolution.core.dataset_builder import EvalDataset, EvalExample, SyntheticDatasetBuilder
from evolution.core.deploy_target import text_sha256
from evolution.core.holdout_eval import HoldoutIncomplete
from evolution.core.split_snapshot import RecordedSplit, SplitDriftError, split_drift
from evolution.core.deletion_report import build_deletion_report
from evolution.core.lm_timing_callback import CostCeilingExceeded
from evolution.core.hermes_provider import HermesProviderError
from evolution.core.quality_gate import (
    write_cl_baseline_incomplete_abort,
    write_cost_ceiling_abort,
    write_provider_abort,
)
from evolution.core.regression_guard import evaluate_regression_guard
from evolution.skills.knee_point import CandidatePick
from tests.core.test_holdout_eval import RaiseOnRow, examples as holdout_rows


@pytest.fixture(autouse=True, scope="session")
def _skill_source_env(tmp_path_factory):
    """Same env-var workaround as test_constraints.py."""
    fake_repo = tmp_path_factory.mktemp("fake_skill_repo")
    (fake_repo / "skills").mkdir()
    os.environ["SKILL_SOURCES_HERMES_REPO"] = str(fake_repo)
    yield


class TestWriteGateDecision:
    def test_writes_json_with_payload(self, tmp_path: Path):
        payload = {"decision": "deploy", "growth_pct": 0.24, "improvement": 0.07}
        path = _write_gate_decision(tmp_path, payload)

        assert path.name == "gate_decision.json"
        loaded = json.loads(path.read_text())
        assert loaded.pop("lm_integrity")["n_truncated"] == 0
        assert loaded.pop("judge_scores")["n_scores"] == 0
        assert loaded == payload

    def test_creates_parent_directories(self, tmp_path: Path):
        nested = tmp_path / "a" / "b" / "c"
        path = _write_gate_decision(nested, {"decision": "reject"})
        assert path.exists()
        assert path.parent == nested


class TestHoldoutEvaluate:
    """The metric returns dspy.Prediction(score, feedback); _holdout_evaluate
    must unwrap the .score on return."""

    def test_unwraps_prediction_score(self):
        prediction = SimpleNamespace(output="answer")
        examples = [
            dspy.Example(task_input=f"task {i}", expected_behavior="b").with_inputs("task_input")
            for i in range(3)
        ]
        module = MagicMock()
        module.return_value = prediction
        metric = MagicMock(return_value=SimpleNamespace(score=0.7))

        avg, per_example = _holdout_evaluate_with_metric(
            module, examples, metric, lm=MagicMock(),
        )

        assert avg == pytest.approx(0.7)
        assert per_example == [0.7, 0.7, 0.7]
        # Metric called once per example; each call passed (example, prediction).
        assert metric.call_count == 3

    def test_unscored_row_raises(self):
        with pytest.raises(HoldoutIncomplete) as info:
            _holdout_evaluate_with_metric(
                RaiseOnRow(1), holdout_rows(3), lambda e, p: 0.5, lm=None,
            )

        assert list(info.value.failed_indices) == [1]


class TestStaticValidationShortCircuitsBeforeHoldout:
    """If validate_static returns any failures, the flow must save
    evolved_FAILED.md + gate_decision.json and return without invoking
    the holdout block (which would waste judge calls on a broken artifact).

    Exercising this end-to-end requires patching most of evolve(), so we
    instead test the mechanism: a failed-static gate_decision.json names
    the failed constraints and reason='static_constraint_failure'.
    """

    def test_static_failure_reason_in_decision(self, tmp_path: Path):
        # Manual reproduction of the static-failure branch's payload —
        # locks the schema so a future refactor can't silently drop fields.
        payload = {
            "schema_version": "5",
            "decision": "reject",
            "reason": "static_constraint_failure",
            "failed_constraints": ["non_empty"],
            "messages": ["Artifact is empty"],
            "knee_point": {"applied": False, "reason": "no_detailed_results"},
        }
        path = _write_gate_decision(tmp_path, payload)
        loaded = json.loads(path.read_text())
        assert loaded["schema_version"] == "5"
        assert loaded["reason"] == "static_constraint_failure"
        assert "non_empty" in loaded["failed_constraints"]
        assert "knee_point" in loaded


class TestGrowthGateDecisionSchema:
    """The growth-gate decision payload is the calibration substrate for
    future tier tuning. Lock the schema so a `jq -s` calibration script
    doesn't break when fields are renamed.
    """

    def test_required_fields_present(self, tmp_path: Path):
        payload = {
            "schema_version": "5",
            "decision": "reject",
            "reason": "growth_quality_gate",
            "decision_rule_used": "dual_check",
            "gate_mode": "no_regression",
            "inferiority_tolerance": 0.0,
            "growth_pct": 0.30,
            "required_improvement": 0.030,
            "baseline_chars": 1000,
            "evolved_chars": 1300,
            "absolute_char_ceiling": 5000,
            "effective_absolute_char_ceiling": 5000,
            "growth_free_threshold": 0.20,
            "fitness_profile": "balanced",
            "proposer_mode": "balanced",
            "growth_quality_slope": 0.30,
            "bap_max_growth": 0.20,
            "bap_safety_margin": 0.10,
            "baseline_per_example": [0.5, 0.6, 0.7],
            "evolved_per_example": [0.51, 0.61, 0.71],
            "avg_baseline": 0.6,
            "avg_evolved": 0.605,
            "bootstrap": {
                "mean": 0.005,
                "lower_bound": -0.020,
                "upper_bound": 0.030,
                "n_examples": 12,
                "n_resamples": 2000,
                "confidence": 0.90,
            },
            "failed_constraints": ["growth_quality_gate"],
            "messages": ["..."],
            "knee_point": {
                "applied": True,
                "fallback": "knee",
                "epsilon": 0.1666666,
                "band_size": 4,
                "picked_idx": 12,
                "picked_val_score": 0.95,
                "picked_val_rank_in_band": 3,
                "picked_body_chars": 412,
                "gepa_default_idx": 5,
                "gepa_default_body_chars": 1572,
                "band_roster": [
                    {"idx": 5, "val_score": 0.997, "body_chars": 1572},
                    {"idx": 12, "val_score": 0.95, "body_chars": 412},
                ],
            },
            "reflection_proposals": {"attempted": 9, "truncated": 1, "unverified": 0},
            "dataset": {
                "size_total": 150,
                "size_train": 54,
                "size_val": 43,
                "size_holdout": 53,
                "sources": {"synthetic": 150},
                "cross_split_duplicate_prompts": {"train_val": 0, "train_holdout": 0, "val_holdout": 0},
            },
            "run_inputs": {
                "seed": 42,
                "iterations": 10,
                "optimizer_model": "openai/gpt-4.1",
                "reflection_model": None,
                "eval_model": "openai/gpt-4.1-mini",
                "eval_dataset_size": 150,
                "holdout_ratio": 0.5,
                "quality_gate_preset": "default",
                "eval_source": "synthetic",
            },
            "win_loss": {
                "n_wins": 2,
                "n_losses": 1,
                "n_ties": 0,
                "worst_regression": -0.05,
                "worst_improvement": 0.10,
            },
            "holdout_looks": {
                "ledger_scope": "shared",
                "counter": "local_ledger",
                "surfaces": {
                    "synthetic": {"sha256": "ab" * 32, "n": 53, "prior_looks": 0},
                },
            },
        }
        path = _write_gate_decision(tmp_path, payload)
        loaded = json.loads(path.read_text())

        # Calibration script will rely on these keys.
        for required in (
            "schema_version", "decision", "decision_rule_used",
            "gate_mode", "inferiority_tolerance",
            "growth_pct", "required_improvement",
            "baseline_chars", "evolved_chars",
            "growth_free_threshold", "growth_quality_slope",
            "bootstrap", "knee_point", "dataset", "holdout_looks", "lm_integrity",
            "reflection_proposals",
        ):
            assert required in loaded, f"missing {required}"
        assert loaded["schema_version"] == "5"
        for required_in_bootstrap in (
            "mean", "lower_bound", "upper_bound", "n_examples",
            "n_resamples", "confidence",
        ):
            assert required_in_bootstrap in loaded["bootstrap"], (
                f"missing bootstrap.{required_in_bootstrap}"
            )
        for required_in_knee in (
            "applied", "fallback", "epsilon", "band_size",
            "picked_idx", "picked_val_score", "picked_val_rank_in_band",
            "picked_body_chars", "gepa_default_idx", "gepa_default_body_chars",
            "band_roster",
        ):
            assert required_in_knee in loaded["knee_point"], (
                f"missing knee_point.{required_in_knee}"
            )
        for required_in_dataset in (
            "size_total", "size_train", "size_val", "size_holdout", "sources",
            "cross_split_duplicate_prompts",
        ):
            assert required_in_dataset in loaded["dataset"], (
                f"missing dataset.{required_in_dataset}"
            )

    def test_judge_scores_block(self, tmp_path: Path):
        from evolution.core.lm_timing_callback import COST_LEDGER

        COST_LEDGER.record_judge_score(
            judge="skill_judge", arm="search", cls="clean", length=3, generation=None,
        )
        COST_LEDGER.record_judge_score(
            judge="tool_judge", arm="holdout/baseline", cls="unparseable", length=4,
            generation=None,
        )
        path = _write_gate_decision(tmp_path, {"schema_version": "5", "decision": "reject"})
        loaded = json.loads(path.read_text())

        classes = {"clean", "clamped", "suspected_scale", "non_finite", "unparseable"}
        block = loaded["judge_scores"]
        assert loaded["schema_version"] == "5"
        assert list(loaded)[-2:] == ["judge_scores", "lm_integrity"]
        assert set(block) == {"n_scores", "n_off_format", "by_class", "by_judge"}
        assert set(block["by_class"]) == classes
        assert block["by_judge"].keys() == {"skill_judge", "tool_judge"}
        assert block["by_judge"]["skill_judge"].keys() == {"search"}
        assert block["by_judge"]["tool_judge"].keys() == {"holdout/baseline"}
        for arms in block["by_judge"].values():
            for row in arms.values():
                assert set(row) == {"n_scores"} | classes
        assert (block["n_scores"], block["n_off_format"]) == (2, 1)

    def test_split_groups_round_trip_when_dataset_is_grouped(self, tmp_path: Path):
        payload = {
            "schema_version": "5",
            "decision": "reject",
            "dataset": {
                "size_total": 20, "size_train": 8, "size_val": 6, "size_holdout": 6,
                "sources": {"claude-code": 20},
                "split_groups": {"train": 3, "val": 2, "holdout": 2},
            },
        }
        loaded = json.loads(_write_gate_decision(tmp_path, payload).read_text())
        groups = loaded["dataset"]["split_groups"]
        assert set(groups) == {"train", "val", "holdout"}
        assert all(isinstance(v, int) for v in groups.values())

    def test_deletion_report_shape(self, tmp_path: Path):
        report = build_deletion_report("## Steps\n\n- Run `make check`.\n", "")
        payload = {"schema_version": "5", "decision": "deploy", "deletion_report": report}
        loaded = json.loads(_write_gate_decision(tmp_path, payload).read_text())
        assert loaded["schema_version"] == "5"
        block = loaded["deletion_report"]
        assert set(block) == {"headings", "prose", "code"}
        for kind in block.values():
            assert set(kind) == {"baseline_total", "not_found"}
            assert isinstance(kind["baseline_total"], int)
            assert all(isinstance(item, str) for item in kind["not_found"])

    def test_regression_guard_shape(self, tmp_path: Path):
        block = {
            "ran": True,
            **evaluate_regression_guard({"t1": (3, 3)}, {"t1": (0, 3)}, reps=3),
            "suite_sha256": "abc",
            "cost_usd": 1.5,
            "artifact": "evolved",
        }
        payload = {"schema_version": "5", "decision": "reject", "reason": "regression_guard",
                   "regression_guard": block}
        loaded = json.loads(_write_gate_decision(tmp_path, payload).read_text())
        assert loaded["schema_version"] == "5"
        assert set(loaded["regression_guard"]) == {
            "ran", "reps", "guards", "vetoing", "partial_drops", "undecided",
            "inconclusive", "per_task", "suite_sha256", "cost_usd", "artifact",
        }
        assert loaded["regression_guard"]["per_task"]["t1"] == {
            "baseline": [3, 3], "candidate": [0, 3],
        }

    @pytest.mark.parametrize("evolved_mean, has_block", [(0.5, True), (0.0, False)])
    def test_deploy_target_only_on_deploy_payloads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evolved_mean: float, has_block: bool,
    ):
        from tests.skills.test_evolve_skill_cl_aware_gate import _latest_gate_decision
        from tests.skills.test_evolve_skill_deletion_report import _GUTTED_BODY, _run_healthy

        skills_root = tmp_path / "skills"
        (skills_root / "demo-skill").mkdir(parents=True)
        (skills_root / "demo-skill" / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
        )
        monkeypatch.chdir(tmp_path)
        _run_healthy(skills_root, _GUTTED_BODY, evolved_mean=evolved_mean)

        loaded = _latest_gate_decision(tmp_path)
        assert loaded["schema_version"] == "5"
        assert ("deploy_target" in loaded) is has_block
        if has_block:
            assert set(loaded["deploy_target"]) == {
                "unit", "path", "read_sha256", "checks", "refused",
            }

    def test_cl_eval_incomplete_stage_keys(self, tmp_path: Path):
        sat_report = SimpleNamespace(
            band="weak_signal", holdout_score=0.95, closed_loop_score=5 / 7,
            closed_loop_abstained=["task_3"],
        )
        path = write_cl_baseline_incomplete_abort(
            sat_report, output_dir=tmp_path, run_inputs={"seed": 42},
            extra_fields={"dataset": {"size_total": 50}},
        )
        loaded = json.loads(path.read_text())
        assert loaded["schema_version"] == "5"
        assert set(loaded) >= {
            "schema_version", "decision", "reason", "decision_signal", "stage",
            "baseline_closed_loop_errored_tasks", "saturation_band",
            "band_trigger_score", "run_inputs", "cost_summary", "dataset",
        }

    @staticmethod
    def _cost_abort(tmp_path: Path, extra_fields: dict) -> dict:
        ledger = MagicMock()
        ledger.summary.return_value = {
            "total_usd": 0.25, "by_model": {}, "n_cost_uncaptured": 0,
            "n_agent_runs": 0, "n_lm_cost_uncaptured": 0,
        }
        ledger.integrity_summary.return_value = {
            "n_truncated": 0, "n_unknown_completion": 0,
            "n_served_model_mismatch": 0, "by_role": {},
        }
        ledger.judge_score_summary.return_value = {
            "n_scores": 0,
            "n_off_format": 0,
            "by_class": dict.fromkeys(
                ("clean", "clamped", "suspected_scale", "non_finite", "unparseable"), 0
            ),
            "by_judge": {},
        }
        with patch("evolution.core.quality_gate.COST_LEDGER", ledger):
            path = write_cost_ceiling_abort(
                CostCeilingExceeded(10.0, 5.0), output_dir=tmp_path, run_inputs={},
                extra_fields=extra_fields, schema_version="5",
            )
        return json.loads(path.read_text())

    def test_cost_ceiling_abort_payload_carries_candidate_fields(self, tmp_path: Path):
        loaded = self._cost_abort(
            tmp_path, {"candidate_preserved": True, "candidate_sha256": "ab" * 32},
        )
        assert {
            "schema_version", "decision", "reason", "cost_ceiling_usd",
            "cost_at_abort_usd", "cost_summary", "run_inputs",
            "candidate_preserved", "candidate_sha256", "lm_integrity",
        } <= set(loaded)
        assert loaded["candidate_preserved"] is True
        assert isinstance(loaded["candidate_sha256"], str) and len(loaded["candidate_sha256"]) == 64
        assert (loaded["decision"], loaded["reason"]) == ("aborted", "cost_ceiling_exceeded")

    def test_cost_ceiling_abort_without_a_candidate_has_no_hash(self, tmp_path: Path):
        loaded = self._cost_abort(tmp_path, {"candidate_preserved": False})
        assert loaded["candidate_preserved"] is False
        assert "candidate_sha256" not in loaded

    @staticmethod
    def _provider_abort(tmp_path: Path, extra_fields: dict) -> dict:
        path = write_provider_abort(
            HermesProviderError("x"), stage="post_optimization", output_dir=tmp_path,
            run_inputs={}, extra_fields=extra_fields,
        )
        return json.loads(path.read_text())

    def test_provider_abort_payload_keys(self, tmp_path: Path):
        keys = {
            "schema_version", "decision", "reason", "error_type", "stage",
            "cost_summary", "run_inputs", "judge_scores", "lm_integrity",
            "candidate_preserved",
        }
        assert set(self._provider_abort(tmp_path, {"candidate_preserved": False})) == keys
        preserved = self._provider_abort(
            tmp_path, {"candidate_preserved": True, "candidate_sha256": "ab" * 32},
        )
        assert set(preserved) == keys | {"candidate_sha256"}
        assert (preserved["schema_version"], preserved["reason"]) == ("5", "provider_abort")


class TestRunInputsBlock:
    """The `run_inputs` block records the inputs that produced the run so a
    third party with the gate_decision.json artifact alone can reproduce
    the result. Lock the shape so future refactors can't silently drop a key.
    """

    def test_run_inputs_present_in_decision(self, tmp_path: Path):
        payload = {
            "schema_version": "5",
            "decision": "deploy",
            "run_inputs": {
                "seed": 42,
                "iterations": 10,
                "optimizer_model": "openai/gpt-4.1",
                "reflection_model": "openai/gpt-4.1",
                "eval_model": "openai/gpt-4.1-mini",
                "eval_dataset_size": 150,
                "holdout_ratio": 0.5,
                "quality_gate_preset": "default",
                "eval_source": "synthetic",
            },
        }
        path = _write_gate_decision(tmp_path, payload)
        loaded = json.loads(path.read_text())

        assert "run_inputs" in loaded
        for required in (
            "seed",
            "iterations",
            "optimizer_model",
            "reflection_model",
            "eval_model",
            "eval_dataset_size",
            "holdout_ratio",
            "quality_gate_preset",
            "eval_source",
        ):
            assert required in loaded["run_inputs"], (
                f"missing run_inputs.{required}"
            )
        assert len(loaded["run_inputs"]) == 9


class TestWinLossDecomposition:
    """`_compute_win_loss` summarizes the per-example delta distribution
    behind the aggregate mean. The deploy/reject logic does NOT use it —
    it's purely an information lens for users.
    """

    def test_wins_losses_ties_count_correctly(self):
        baseline = [0.5, 0.7, 0.8, 0.4]
        evolved = [0.6, 0.7, 0.7, 0.5]
        result = _compute_win_loss(baseline, evolved)
        assert result["n_wins"] == 2
        assert result["n_losses"] == 1
        assert result["n_ties"] == 1

    def test_worst_regression_and_improvement(self):
        baseline = [0.5, 0.7, 0.8, 0.4]
        evolved = [0.6, 0.7, 0.7, 0.5]
        result = _compute_win_loss(baseline, evolved)
        # Deltas: +0.1, 0.0, -0.1, +0.1
        assert result["worst_regression"] == pytest.approx(-0.1)
        assert result["worst_improvement"] == pytest.approx(0.1)

    def test_handles_empty_arrays_gracefully(self):
        result = _compute_win_loss([], [])
        assert result == {
            "n_wins": 0,
            "n_losses": 0,
            "n_ties": 0,
            "worst_regression": 0.0,
            "worst_improvement": 0.0,
        }


class TestKneePointPayloadHelper:
    """`_knee_point_payload` is the single producer of the knee_point block
    that lands in gate_decision.json. Lock both shapes (applied/skipped).
    """

    def test_skipped_payload_when_no_detailed_results(self):
        # MIPROv2 fallback path: knee_pick is None.
        payload = _knee_point_payload(None)
        assert payload == {"applied": False, "reason": "no_detailed_results"}

    def test_applied_payload_carries_all_required_fields(self):
        pick = CandidatePick(
            module=SimpleNamespace(skill_text="x" * 412),
            skill_text="x" * 412,
            body_chars=412,
            val_score=0.95,
            val_rank_in_band=3,
            band_size=4,
            epsilon=1.0 / 6.0,
            fallback="knee",
            picked_idx=12,
            gepa_default_idx=5,
            gepa_default_body_chars=1572,
            band_roster=[
                {"idx": 5, "val_score": 0.997, "body_chars": 1572},
                {"idx": 12, "val_score": 0.95, "body_chars": 412},
            ],
        )
        payload = _knee_point_payload(pick)
        assert payload["applied"] is True
        assert payload["fallback"] == "knee"
        assert payload["picked_idx"] == 12
        assert payload["gepa_default_idx"] == 5
        assert payload["picked_val_rank_in_band"] == 3
        assert payload["band_size"] == 4
        assert payload["band_roster"][0]["idx"] == 5
        # Round-trips JSON cleanly (no non-serializable objects sneaked in).
        json.dumps(payload)


class TestDatasetPayloadHelper:
    """`_dataset_payload` is the single producer of the dataset block.

    The per-source counter is the calibration substrate for "is mined-source
    dominance correlated with deploy rate?" — keep it stable across PRs.
    """

    @staticmethod
    def _ex(source: str) -> EvalExample:
        return EvalExample(
            task_input="t", expected_behavior="b", source=source,
        )

    def test_rebuild_drift_recorded_unchanged_when_present(self):
        ds = EvalDataset(train=[self._ex("hermes")])
        drift = split_drift(RecordedSplit("none"), ds, seed=42, ratios=(0.5, 0.4, 0.5))
        ds.rebuild_drift = dict(drift)
        assert _dataset_payload(ds)["rebuild_drift"] == drift
        json.dumps(_dataset_payload(ds))

    def test_rebuild_drift_absent_when_none(self):
        assert "rebuild_drift" not in _dataset_payload(EvalDataset(train=[self._ex("hermes")]))

    def test_records_split_sizes(self):
        # Use realistic counts that match the current N=150 default split
        # (~54/43/53). This test isn't asserting on EvolutionConfig behavior
        # — it locks the payload helper's faithful reporting of arbitrary
        # input sizes. Numbers here track the documented defaults so future
        # readers don't have to triangulate against a stale fixture.
        ds = EvalDataset(
            train=[self._ex("synthetic")] * 54,
            val=[self._ex("synthetic")] * 43,
            holdout=[self._ex("synthetic")] * 53,
        )
        payload = _dataset_payload(ds)
        assert payload["size_total"] == 150
        assert payload["size_train"] == 54
        assert payload["size_val"] == 43
        assert payload["size_holdout"] == 53

    def test_buckets_per_source(self):
        ds = EvalDataset(
            train=[self._ex("synthetic")] * 10 + [self._ex("sessiondb_claude_code")] * 5,
            val=[self._ex("synthetic")] * 5,
            holdout=[self._ex("golden")] * 3,
        )
        payload = _dataset_payload(ds)
        assert payload["sources"] == {
            "synthetic": 15,
            "sessiondb_claude_code": 5,
            "golden": 3,
        }

    def test_unknown_source_bucketed_as_unknown(self):
        # Defensive: an EvalExample with empty/None source shouldn't crash
        # the calibration JSON.
        ex = EvalExample(task_input="t", expected_behavior="b", source="")
        ds = EvalDataset(train=[ex], val=[], holdout=[])
        payload = _dataset_payload(ds)
        assert payload["sources"] == {"unknown": 1}

    def test_payload_round_trips_json(self):
        ds = EvalDataset(
            train=[self._ex("synthetic")] * 2,
            val=[self._ex("synthetic")] * 1,
            holdout=[self._ex("synthetic")] * 1,
        )
        json.dumps(_dataset_payload(ds))


class TestEvaluateBandOnHoldout:
    """The band-holdout hook iterates `details.candidates[idx]` for each
    band entry and runs the holdout metric. Cannot be a post-run script —
    GEPA's candidate programs aren't persisted, so this has to capture
    them while `details` is still in scope inside `evolve()`."""

    def _make_pick(self, band_roster):
        return CandidatePick(
            module=SimpleNamespace(skill_text="picked"),
            skill_text="picked",
            body_chars=100,
            val_score=0.95,
            val_rank_in_band=1,
            band_size=len(band_roster),
            epsilon=0.0167,
            fallback="knee",
            picked_idx=band_roster[0]["idx"],
            gepa_default_idx=0,
            gepa_default_body_chars=200,
            band_roster=band_roster,
        )

    def test_writes_one_entry_per_band_candidate(self, tmp_path: Path):
        roster = [
            {"idx": 5, "val_score": 0.95, "body_chars": 412},
            {"idx": 12, "val_score": 0.93, "body_chars": 380},
        ]
        knee_pick = self._make_pick(roster)
        candidates = {
            5: SimpleNamespace(skill_text="cand-5"),
            12: SimpleNamespace(skill_text="cand-12"),
        }
        holdout = ["ex1", "ex2", "ex3"]

        scores_by_idx = {5: (0.80, [0.7, 0.9, 0.8]), 12: (0.65, [0.6, 0.7, 0.65])}

        def fake_eval(module, examples, metric, lm, *, label=None):
            for idx, cand in candidates.items():
                if cand is module:
                    return scores_by_idx[idx]
            raise AssertionError(f"unexpected module {module}")

        with patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            side_effect=fake_eval,
        ):
            path = _evaluate_band_on_holdout(
                knee_pick=knee_pick,
                candidates=candidates,
                holdout_examples=holdout,
                metric=MagicMock(),
                lm=MagicMock(),
                output_dir=tmp_path,
                seed=42,
            )

        payload = json.loads(path.read_text())
        assert path.name == "band_holdout.json"
        assert payload["epsilon"] == knee_pick.epsilon
        assert payload["holdout_subsample_size"] == len(holdout)
        assert len(payload["candidates"]) == 2
        cand5 = next(c for c in payload["candidates"] if c["idx"] == 5)
        assert cand5["val_score"] == 0.95
        assert cand5["body_chars"] == 412
        assert cand5["holdout_score"] == 0.80
        assert cand5["holdout_per_example"] == [0.7, 0.9, 0.8]

    def test_failed_candidate_is_recorded_and_others_scored(self, tmp_path: Path, capsys):
        roster = [
            {"idx": 5, "val_score": 0.95, "body_chars": 412},
            {"idx": 12, "val_score": 0.93, "body_chars": 380},
        ]
        knee_pick = self._make_pick(roster)
        candidates = {
            5: SimpleNamespace(skill_text="cand-5"),
            12: SimpleNamespace(skill_text="cand-12"),
        }

        labels = []

        def fake_eval(module, examples, metric, lm, *, label=None):
            labels.append(label)
            if module is candidates[12]:
                raise HoldoutIncomplete(
                    n_total=3, failed_indices=[1], exception_types={"RuntimeError": 1},
                )
            return (0.80, [0.7, 0.9, 0.8])

        with patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            side_effect=fake_eval,
        ):
            path = _evaluate_band_on_holdout(
                knee_pick=knee_pick,
                candidates=candidates,
                holdout_examples=["ex1", "ex2", "ex3"],
                metric=MagicMock(),
                lm=MagicMock(),
                output_dir=tmp_path,
                seed=42,
            )

        by_idx = {c["idx"]: c for c in json.loads(path.read_text())["candidates"]}
        assert labels == ["band[5]", "band[12]"]
        assert by_idx[5]["holdout_score"] == 0.80
        assert by_idx[12] == {
            "idx": 12,
            "val_score": 0.93,
            "body_chars": 380,
            "holdout_score": None,
            "holdout_per_example": None,
            "holdout_failure": {
                "n_failed": 1,
                "n_total": 3,
                "failed_indices": [1],
                "exception_types": {"RuntimeError": 1},
            },
        }
        assert (
            "⚠ 1 of 2 band candidates had unscored rows; see band_holdout.json"
            in capsys.readouterr().out
        )

    def test_no_warning_when_every_candidate_scores(self, tmp_path: Path, capsys):
        knee_pick = self._make_pick([{"idx": 0, "val_score": 0.9, "body_chars": 10}])

        with patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.5, [0.5]),
        ):
            _evaluate_band_on_holdout(
                knee_pick=knee_pick,
                candidates={0: SimpleNamespace(skill_text="cand-0")},
                holdout_examples=["ex0"],
                metric=MagicMock(),
                lm=MagicMock(),
                output_dir=tmp_path,
                seed=42,
            )

        assert "band candidates had unscored rows" not in capsys.readouterr().out

    def test_subsampled_failure_indices_are_holdout_positions(self, tmp_path: Path):
        knee_pick = self._make_pick([{"idx": 0, "val_score": 0.9, "body_chars": 10}])
        holdout = [f"ex{i}" for i in range(150)]
        expected = []

        def fake_eval(module, examples, metric, lm, *, label=None):
            assert len(examples) == 100
            expected.extend(sorted(int(examples[i][2:]) for i in (0, 57, 99)))
            raise HoldoutIncomplete(
                n_total=100, failed_indices=[0, 57, 99], exception_types={"RuntimeError": 3},
            )

        with patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            side_effect=fake_eval,
        ):
            path = _evaluate_band_on_holdout(
                knee_pick=knee_pick,
                candidates={0: SimpleNamespace(skill_text="cand-0")},
                holdout_examples=holdout,
                metric=MagicMock(),
                lm=MagicMock(),
                output_dir=tmp_path,
                seed=42,
            )

        failure = json.loads(path.read_text())["candidates"][0]["holdout_failure"]
        assert expected != [0, 57, 99]
        assert failure["failed_indices"] == expected
        assert failure["n_total"] == 100
        assert failure["n_failed"] == 3

    def test_subsamples_when_holdout_exceeds_cap(self, tmp_path: Path):
        roster = [{"idx": 0, "val_score": 0.95, "body_chars": 100}]
        knee_pick = self._make_pick(roster)
        candidates = {0: SimpleNamespace(skill_text="cand-0")}
        holdout = [f"ex{i}" for i in range(150)]
        seen_examples: list[list] = []

        def fake_eval(module, examples, metric, lm, *, label=None):
            seen_examples.append(list(examples))
            return (0.5, [0.5] * len(examples))

        with patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            side_effect=fake_eval,
        ):
            path = _evaluate_band_on_holdout(
                knee_pick=knee_pick,
                candidates=candidates,
                holdout_examples=holdout,
                metric=MagicMock(),
                lm=MagicMock(),
                output_dir=tmp_path,
                seed=42,
                subsample_cap=10,
            )

        payload = json.loads(path.read_text())
        assert payload["holdout_subsample_size"] == 10
        assert len(seen_examples[0]) == 10
        # Deterministic via the seed parameter — same seed must produce
        # the same subsample so each band candidate is scored on the same
        # examples.
        rng = __import__("random").Random(42)
        expected = rng.sample(holdout, 10)
        assert seen_examples[0] == expected


class TestResolveBapSafetyMargin:
    """`--bap-safety-margin 0.0` must reach BudgetAwareProposer as 0.0, not
    the constructor's own default of 0.10. The resolver is the one place
    that distinguishes 'user did not set the flag' (None) from 'user set
    it to zero' (0.0)."""

    def test_none_resolves_to_default(self):
        assert _resolve_bap_safety_margin(None) == 0.10

    def test_explicit_zero_is_preserved(self):
        assert _resolve_bap_safety_margin(0.0) == 0.0

    def test_explicit_nonzero_is_preserved(self):
        assert _resolve_bap_safety_margin(0.05) == 0.05


class TestResolveBapMaxGrowth:
    """`--bap-max-growth` decouples the proposer's growth target from the
    gate's `growth_free_threshold`. None falls back to the per-config
    fallback (`config.bap_max_growth`); 0.0 must be preserved as a
    legitimate user-supplied "no headroom" target."""

    def test_none_resolves_to_fallback(self):
        assert _resolve_bap_max_growth(None, 0.20) == 0.20

    def test_explicit_zero_is_preserved(self):
        # Critical: the resolver must use `is None`, not a truthiness
        # check. `0.0 or fallback` would silently collapse 0.0 to 0.20
        # and the user's "no headroom" intent would be lost.
        assert _resolve_bap_max_growth(0.0, 0.20) == 0.0

    def test_explicit_nonzero_is_preserved(self):
        assert _resolve_bap_max_growth(0.10, 0.20) == 0.10


class TestBapMaxGrowthConfigDecoupling:
    """The proposer's `max_growth` lives on EvolutionConfig as its own
    field, NOT derived from `growth_free_threshold`. Changing the gate
    parameter must not change the proposer's prompt target."""

    def test_default_is_independent_constant(self):
        from evolution.core.config import EvolutionConfig
        assert EvolutionConfig().bap_max_growth == 0.20

    def test_changing_growth_free_threshold_does_not_change_bap_max_growth(self):
        # The previous behavior coupled these — lowering the gate's
        # free threshold inadvertently tightened the proposer's prompt
        # target. After Stage 3, they're independent.
        from evolution.core.config import EvolutionConfig
        config = EvolutionConfig(growth_free_threshold=0.30)
        assert config.bap_max_growth == 0.20

    def test_explicit_bap_max_growth_overrides_default(self):
        from evolution.core.config import EvolutionConfig
        config = EvolutionConfig(bap_max_growth=0.10)
        assert config.bap_max_growth == 0.10
        assert config.growth_free_threshold == 0.20  # unchanged


class TestCliFlagPropagationToConfig:
    """The new `--eval-dataset-size` and `--holdout-ratio` flags must reach
    EvolutionConfig with the user-provided values. Uses --dry-run to short-
    circuit before any LM calls fire."""

    def _seed_skill(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "skills" / "test-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: test-skill\ndescription: a test skill for CLI propagation\n---\n"
            "Body content for evolution testing."
        )
        os.environ["SKILL_SOURCES_HERMES_REPO"] = str(tmp_path)

    def test_eval_dataset_size_lands_on_config(self, tmp_path: Path):
        self._seed_skill(tmp_path)
        captured = {}
        from evolution.skills import evolve_skill as module

        original_config_cls = module.EvolutionConfig

        def capturing_config(**kwargs):
            captured.update(kwargs)
            return original_config_cls(**kwargs)

        with patch.object(module, "EvolutionConfig", side_effect=capturing_config):
            runner = CliRunner()
            result = runner.invoke(
                evolve_skill_cli,
                ["--skill", "test-skill", "--dry-run", "--eval-dataset-size", "250"],
                catch_exceptions=False,
            )
        assert result.exit_code == 0, result.output
        assert captured.get("eval_dataset_size") == 250

    def test_holdout_ratio_lands_on_config(self, tmp_path: Path):
        self._seed_skill(tmp_path)
        captured = {}
        from evolution.skills import evolve_skill as module

        original_config_cls = module.EvolutionConfig

        def capturing_config(**kwargs):
            captured.update(kwargs)
            return original_config_cls(**kwargs)

        with patch.object(module, "EvolutionConfig", side_effect=capturing_config):
            runner = CliRunner()
            result = runner.invoke(
                evolve_skill_cli,
                ["--skill", "test-skill", "--dry-run", "--holdout-ratio", "0.4"],
                catch_exceptions=False,
            )
        assert result.exit_code == 0, result.output
        assert captured.get("holdout_ratio") == 0.4

    def test_unset_flags_do_not_appear_in_config_kwargs(self, tmp_path: Path):
        """When the user omits the flags, the keys must not be inserted —
        EvolutionConfig's own defaults apply. Guards against regressions
        that always-set the keys to None and trip the dataclass."""
        self._seed_skill(tmp_path)
        captured = {}
        from evolution.skills import evolve_skill as module

        original_config_cls = module.EvolutionConfig

        def capturing_config(**kwargs):
            captured.update(kwargs)
            return original_config_cls(**kwargs)

        with patch.object(module, "EvolutionConfig", side_effect=capturing_config):
            runner = CliRunner()
            result = runner.invoke(
                evolve_skill_cli,
                ["--skill", "test-skill", "--dry-run"],
                catch_exceptions=False,
            )
        assert result.exit_code == 0, result.output
        assert "eval_dataset_size" not in captured
        assert "holdout_ratio" not in captured


class TestFitnessProfilePropagation:
    """`--fitness-profile` must reach EvolutionConfig with the user value."""

    def _seed_skill(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "skills" / "test-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: test-skill\ndescription: a test skill for CLI propagation\n---\n"
            "Body content for evolution testing."
        )
        os.environ["SKILL_SOURCES_HERMES_REPO"] = str(tmp_path)

    def test_growth_profile_lands_on_config(self, tmp_path: Path):
        self._seed_skill(tmp_path)
        captured = {}
        from evolution.skills import evolve_skill as module

        original_config_cls = module.EvolutionConfig

        def capturing_config(**kwargs):
            captured.update(kwargs)
            return original_config_cls(**kwargs)

        with patch.object(module, "EvolutionConfig", side_effect=capturing_config):
            runner = CliRunner()
            result = runner.invoke(
                evolve_skill_cli,
                ["--skill", "test-skill", "--dry-run", "--fitness-profile", "growth"],
                catch_exceptions=False,
            )
        assert result.exit_code == 0, result.output
        assert captured.get("fitness_profile") == "growth"

    def test_default_is_balanced(self, tmp_path: Path):
        self._seed_skill(tmp_path)
        captured = {}
        from evolution.skills import evolve_skill as module

        original_config_cls = module.EvolutionConfig

        def capturing_config(**kwargs):
            captured.update(kwargs)
            return original_config_cls(**kwargs)

        with patch.object(module, "EvolutionConfig", side_effect=capturing_config):
            runner = CliRunner()
            result = runner.invoke(
                evolve_skill_cli,
                ["--skill", "test-skill", "--dry-run"],
                catch_exceptions=False,
            )
        assert result.exit_code == 0, result.output
        assert captured.get("fitness_profile") == "balanced"


class TestResolveProposerMode:
    """`--fitness-profile` selects which proposer template runs. Each profile
    maps to its own template — `growth` → growth-mode, `balanced` → balanced-mode,
    `compression` → compression-mode. The mapping lives in _resolve_proposer_mode
    so the contract is testable without driving the full evolve() pipeline."""

    def test_growth_profile_maps_to_growth_mode(self):
        assert _resolve_proposer_mode("growth") == "growth"

    def test_compression_profile_maps_to_compression_mode(self):
        assert _resolve_proposer_mode("compression") == "compression"

    def test_balanced_profile_maps_to_balanced_mode(self):
        # Default-path users get the balanced-mode proposer — a third
        # template that handles both directions without bias.
        assert _resolve_proposer_mode("balanced") == "balanced"

    def test_unknown_profile_falls_back_to_compression(self):
        # Defensive: an unrecognized profile should not produce growth-mode
        # by accident. The CLI already validates the choice via
        # click.Choice, but the resolver is the safe fallback.
        assert _resolve_proposer_mode("nonsense") == "compression"


class TestDeployAutomation:
    """`--patch` and `--apply` ship the evolved skill back to its source
    on a deploy decision. Tested via small helpers so the assertions don't
    have to drive the full evolve() pipeline."""

    def test_patch_emits_unified_diff(self):
        baseline = "line one\nshared\n"
        evolved = "line one\nchanged\n"
        diff = _emit_patch(baseline, evolved, Path("skills/foo/SKILL.md"))

        assert diff.startswith("--- a/skills/foo/SKILL.md")
        assert "+++ b/skills/foo/SKILL.md" in diff
        assert "@@" in diff
        assert "-shared" in diff
        assert "+changed" in diff

    def test_patch_helper_uses_source_path_label(self):
        path = Path("/abs/path/to/SKILL.md")
        diff = _emit_patch("a\n", "b\n", path)

        assert f"--- a/{path}" in diff
        assert f"+++ b/{path}" in diff

    def test_apply_writes_to_source_path_on_deploy(self, tmp_path: Path):
        source = tmp_path / "skills" / "demo" / "SKILL.md"
        source.parent.mkdir(parents=True)
        source.write_text("original body\n")

        assert _apply_in_place(
            source, "evolved body\n", expected_sha256=text_sha256("original body\n"),
        ) == "applied"
        assert source.read_text() == "evolved body\n"

    @pytest.mark.parametrize("want", [0o644, 0o755])
    def test_apply_keeps_mode(self, tmp_path: Path, want: int):
        source = tmp_path / "skills" / "demo" / "SKILL.md"
        source.parent.mkdir(parents=True)
        source.write_text("original body\n")
        source.chmod(want)

        assert _apply_in_place(
            source, "evolved body\n", expected_sha256=text_sha256("original body\n"),
        ) == "applied"
        assert oct(stat.S_IMODE(source.stat().st_mode)) == oct(want)

    def test_apply_keeps_setgid_bit(self, tmp_path: Path):
        source = tmp_path / "SKILL.md"
        source.write_text("original body\n")
        source.chmod(0o2755)
        if stat.S_IMODE(source.stat().st_mode) != 0o2755:
            pytest.skip("host does not keep the setgid bit")

        assert _apply_in_place(
            source, "evolved body\n", expected_sha256=text_sha256("original body\n"),
        ) == "applied"
        assert oct(stat.S_IMODE(source.stat().st_mode)) == oct(0o2755)

    def test_apply_through_a_symlinked_skill_md(self, tmp_path: Path):
        real = tmp_path / "store" / "SKILL.md"
        real.parent.mkdir()
        real.write_text("original body\n")
        link = tmp_path / "skills" / "demo" / "SKILL.md"
        link.parent.mkdir(parents=True)
        link.symlink_to(real)

        assert _apply_in_place(
            link, "evolved body\n", expected_sha256=text_sha256("original body\n"),
        ) == "applied"
        assert link.is_symlink()
        assert real.read_text() == "evolved body\n"

    def test_apply_skips_claude_code_cache(self, tmp_path: Path):
        cache_path = (
            tmp_path
            / ".claude"
            / "plugins"
            / "cache"
            / "vendor"
            / "plugin"
            / "v1"
            / "skills"
            / "x"
            / "SKILL.md"
        )
        cache_path.parent.mkdir(parents=True)
        cache_path.write_text("original")

        assert _apply_in_place(
            cache_path, "evolved", expected_sha256=text_sha256("original"),
        ) == "skipped_plugin_cache"
        assert cache_path.read_text() == "original"


class TestFileHandlerLifecycle:
    """The per-run FileHandler attached to the root logger must be removed
    on every exit path. Two evolve_skill.evolve() calls in one process used
    to leak two handlers; the try/finally wrap inside evolve() keeps the
    count stable across runs that exit via exception, return, or sys.exit.
    """

    def _seed_skill(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "skills" / "test-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: test-skill\ndescription: a test skill for handler-lifecycle\n---\n"
            "Body content."
        )
        os.environ["SKILL_SOURCES_HERMES_REPO"] = str(tmp_path)

    def test_evolve_does_not_leak_file_handlers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Drive evolve() through its exception-exit path to verify the
        try/finally cleanup runs even when the body raises.

        The skill side has no pre-existing end-to-end mocked test pattern to
        mirror, so this exercises the exception path rather than the deploy
        path. The exception-exit path is the more direct assertion for the
        try/finally contract — only try/finally guarantees cleanup on raise.
        """
        self._seed_skill(tmp_path)
        # Run evolve() from inside tmp_path so its "output/" dir doesn't
        # collide with the repo's checked-in `output/` directory.
        monkeypatch.chdir(tmp_path)

        before = len(logging.getLogger().handlers)

        def _raise_after_handler_attach(self, *args, **kwargs):
            # Triggered after the FileHandler is attached but before any
            # real LM work. The try/finally must still clean up.
            raise RuntimeError("synthetic failure for handler-leak test")

        for _ in range(2):
            with patch.object(
                SyntheticDatasetBuilder,
                "generate",
                _raise_after_handler_attach,
            ):
                with pytest.raises(RuntimeError, match="synthetic failure"):
                    evolve_skill(
                        skill_name="test-skill",
                        iterations=1,
                        eval_source="synthetic",
                    )

        after = len(logging.getLogger().handlers)
        assert after == before, (
            f"evolve_skill.evolve() leaked {after - before} root-logger "
            f"handler(s) across two calls"
        )


def _fake_skill_dataset(n: int = 50):
    """Real-shaped EvalDataset with n fake examples — no LM calls."""
    examples = [
        EvalExample(task_input=f"task {i}", expected_behavior=f"rubric {i}")
        for i in range(n)
    ]
    return EvalDataset(
        train=examples[:30], val=examples[30:40], holdout=examples[40:50],
    )


class TestGepaAcceptanceFlag:
    """--gepa-acceptance threads through to dspy.GEPA's gepa_kwargs,
    forwarded onward to gepa.optimize as acceptance_criterion."""

    @pytest.fixture
    def skill_dir(self, tmp_path):
        skills_root = tmp_path / "skills"
        skill_path = skills_root / "demo-skill"
        skill_path.mkdir(parents=True)
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
        )
        return skills_root

    @pytest.fixture(autouse=True)
    def _run_in_tmp_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

    def _run_with_capture(self, skill_dir: Path, extra_cli_args: list[str]):
        captured: dict = {}
        import dspy
        original_init = dspy.GEPA.__init__

        def recording_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            captured["gepa_kwargs"] = dict(self.gepa_kwargs)

        fake_candidate = MagicMock()
        fake_candidate.skill_text = "evolved skill text"
        fake_module = MagicMock()
        fake_module.skill_text = "evolved skill text"
        fake_module.detailed_results = SimpleNamespace(
            candidates=[fake_candidate],
            val_aggregate_scores=[1.0],
            best_idx=0,
        )
        fake_builder = MagicMock()
        fake_builder.generate.return_value = _fake_skill_dataset()
        with patch(
            "evolution.skills.evolve_skill.SyntheticDatasetBuilder", return_value=fake_builder
        ), patch(
            "evolution.skills.evolve_skill._preflight_lm_credentials"
        ), patch("evolution.skills.evolve_skill.dspy.GEPA.__init__", recording_init), patch(
            "evolution.skills.evolve_skill.dspy.GEPA.compile", return_value=fake_module
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.6, [0.6] * 10),
        ):
            runner = CliRunner()
            result = runner.invoke(
                evolve_skill_cli,
                ["--skill", "demo-skill", "--skill-source-dir", str(skill_dir),
                 "--iterations", "1", "--no-preflight",
                 "--no-saturation-check", *extra_cli_args],
            )
        return captured, result

    def test_gepa_acceptance_default_passes_improvement_or_equal(self, skill_dir):
        captured, result = self._run_with_capture(skill_dir, extra_cli_args=[])
        assert "gepa_kwargs" in captured, (
            f"dspy.GEPA was never constructed; CLI output: {result.output}"
        )
        assert captured["gepa_kwargs"].get("acceptance_criterion") == "improvement_or_equal", (
            f"Expected default acceptance_criterion=improvement_or_equal; "
            f"got {captured['gepa_kwargs']!r}. CLI output: {result.output}"
        )

    def test_gepa_acceptance_strict_passes_strict_improvement(self, skill_dir):
        captured, result = self._run_with_capture(
            skill_dir, extra_cli_args=["--gepa-acceptance", "strict-improvement"],
        )
        assert "gepa_kwargs" in captured, (
            f"dspy.GEPA was never constructed; CLI output: {result.output}"
        )
        assert captured["gepa_kwargs"].get("acceptance_criterion") == "strict_improvement", (
            f"Expected acceptance_criterion=strict_improvement; "
            f"got {captured['gepa_kwargs']!r}. CLI output: {result.output}"
        )


class TestPRAutomationWiring:
    """Wiring tests for the --create-pr flag's pr_created block. The flag
    is off by default; when on with no git-backed source, create_pr returns
    a skipped PRResult that should round-trip into gate_decision.json."""

    @pytest.fixture
    def skill_dir(self, tmp_path):
        skills_root = tmp_path / "skills"
        skill_path = skills_root / "demo-skill"
        skill_path.mkdir(parents=True)
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
        )
        return skills_root

    def _run(self, skill_dir: Path, extra_cli_args: list[str], monkeypatch, *, find_git_root_return=None):
        fake_candidate = MagicMock()
        fake_candidate.skill_text = "evolved skill text"
        fake_module = MagicMock()
        fake_module.skill_text = "evolved skill text"
        fake_module.detailed_results = SimpleNamespace(
            candidates=[fake_candidate],
            val_aggregate_scores=[1.0],
            best_idx=0,
        )
        fake_builder = MagicMock()
        fake_builder.generate.return_value = _fake_skill_dataset()
        # Pin cwd to a tmp dir so the orchestrator's "output/" parent
        # doesn't pile inside the repo's working tree.
        monkeypatch.chdir(skill_dir.parent)
        with patch(
            "evolution.skills.evolve_skill.SyntheticDatasetBuilder", return_value=fake_builder,
        ), patch(
            "evolution.skills.evolve_skill._preflight_lm_credentials",
        ), patch(
            "evolution.skills.evolve_skill.dspy.GEPA.compile", return_value=fake_module,
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.6, [0.6] * 10),
        ), patch(
            "evolution.skills.evolve_skill.find_git_root",
            return_value=find_git_root_return,
        ):
            runner = CliRunner()
            return runner.invoke(
                evolve_skill_cli,
                ["--skill", "demo-skill", "--skill-source-dir", str(skill_dir),
                 "--iterations", "1", "--no-preflight",
                 "--no-saturation-check", "--quality-gate", "non-inferiority",
                 *extra_cli_args],
                catch_exceptions=False,
            )

    def _read_latest_gate_decision(self, base_dir: Path) -> dict:
        # The orchestrator writes to output/<skill>/<ts>/gate_decision.json
        # under cwd; pull the only run under the demo-skill bucket.
        runs = sorted((base_dir / "output" / "demo-skill").iterdir())
        assert runs, "no run directory produced under output/demo-skill"
        path = runs[-1] / "gate_decision.json"
        assert path.exists(), f"gate_decision.json missing at {path}"
        return json.loads(path.read_text())

    def test_pr_created_block_disabled_when_create_pr_false(
        self, skill_dir, tmp_path, monkeypatch,
    ):
        # Default --no-create-pr → gate_decision.json carries pr_created with
        # status "disabled". The key is always present so calibration scripts
        # don't have to check for absence.
        result = self._run(skill_dir, extra_cli_args=[], monkeypatch=monkeypatch)
        assert result.exit_code == 0, result.output
        payload = self._read_latest_gate_decision(skill_dir.parent)
        # All 6 fields present even when disabled — keeps downstream
        # consumers free to use payload["pr_created"]["url"] without
        # special-casing the absence of the key.
        assert payload["pr_created"] == {
            "status": "disabled",
            "reason": None,
            "branch": None,
            "commit_sha": None,
            "url": None,
            "pushed": "no",
        }
        assert payload["run_inputs"]["create_pr"] is False

    def test_pr_created_block_records_skip_when_create_pr_true_and_no_repo(
        self, skill_dir, tmp_path, monkeypatch,
    ):
        # --create-pr on + find_git_root → None (no git-backed source) lands
        # a skipped PRResult in pr_created with the right reason string.
        result = self._run(
            skill_dir,
            extra_cli_args=["--create-pr"],
            monkeypatch=monkeypatch,
            find_git_root_return=None,
        )
        assert result.exit_code == 0, result.output
        payload = self._read_latest_gate_decision(skill_dir.parent)
        assert payload["pr_created"]["status"] == "skipped"
        assert "git-backed" in payload["pr_created"]["reason"]
        assert payload["run_inputs"]["create_pr"] is True


def _grouped_rows(spec: list[tuple[str, int]]) -> list[EvalExample]:
    return [
        EvalExample(task_input=f"{key} {i}", expected_behavior="e", split_group=key)
        for key, size in spec
        for i in range(size)
    ]


class TestDatasetPayloadSplitGroups:
    def test_absent_when_ungrouped(self):
        assert "split_groups" not in _dataset_payload(_fake_skill_dataset())

    def test_distinct_counts_when_grouped(self):
        from evolution.core.dataset_builder import split_group_counts

        ds = EvalDataset(
            train=_grouped_rows([("a", 3), ("b", 2)]),
            val=_grouped_rows([("c", 4)]),
            holdout=_grouped_rows([("d", 2)]) + [EvalExample(task_input="u", expected_behavior="e")],
        )
        payload = _dataset_payload(ds)
        assert payload["split_groups"] == split_group_counts(ds) == {
            "train": 2, "val": 1, "holdout": 2,
        }
        json.dumps(payload)

    def test_holdout_group_index_without_session_keys(self):
        ds = EvalDataset(
            train=_grouped_rows([("copilot:session:t-secret", 3)]),
            holdout=_grouped_rows([("copilot:session:h-secret", 2)])
            + [EvalExample(task_input="u", expected_behavior="e")],
        )
        payload = _dataset_payload(ds)
        assert payload["holdout_group_index"] == [0, 0, 1]
        assert "secret" not in json.dumps(payload)

    def test_no_holdout_group_index_when_ungrouped(self):
        assert "holdout_group_index" not in _dataset_payload(_fake_skill_dataset())


class TestDatasetPayloadCrossSplit:
    def test_reports_prompts_shared_between_splits(self):
        ds = _fake_skill_dataset()
        leaky = EvalDataset(train=ds.train, val=ds.val, holdout=ds.holdout + [ds.train[0]])
        assert _dataset_payload(leaky)["cross_split_duplicate_prompts"] == {
            "train_val": 0, "train_holdout": 1, "val_holdout": 0,
        }

    def test_present_with_zeros_when_clean(self):
        assert _dataset_payload(_fake_skill_dataset())["cross_split_duplicate_prompts"] == {
            "train_val": 0, "train_holdout": 0, "val_holdout": 0,
        }


class TestGroupedDatasetConsoleWiring:
    """The few-sessions warning and the exit hint must reach the operator,
    not just exist as helpers."""

    @pytest.fixture
    def skill_dir(self, tmp_path):
        skills_root = tmp_path / "skills"
        skill_path = skills_root / "demo-skill"
        skill_path.mkdir(parents=True)
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
        )
        return skills_root

    @staticmethod
    def _run(skill_dir: Path, dataset: EvalDataset, monkeypatch) -> tuple[int, str]:
        monkeypatch.chdir(skill_dir.parent)
        fake_builder = MagicMock()
        fake_builder.generate.return_value = dataset
        with patch(
            "evolution.skills.evolve_skill.SyntheticDatasetBuilder", return_value=fake_builder,
        ), patch("evolution.skills.evolve_skill._preflight_lm_credentials"), patch(
            "evolution.skills.evolve_skill.dspy.GEPA",
        ) as gepa:
            result = CliRunner().invoke(
                evolve_skill_cli,
                ["--skill", "demo-skill", "--skill-source-dir", str(skill_dir),
                 "--iterations", "1", "--no-preflight", "--no-saturation-check",
                 "--gepa-minibatch-size", "1000"],
            )
        gepa.assert_not_called()
        return result.exit_code, " ".join(result.output.split())

    def test_warns_when_holdout_has_few_sessions(self, skill_dir, monkeypatch):
        ds = EvalDataset(
            train=_grouped_rows([("a", 6), ("b", 6)]),
            val=_grouped_rows([("c", 6)]),
            holdout=_grouped_rows([("d", 4), ("e", 4), ("f", 4)]),
        )
        code, out = self._run(skill_dir, ds, monkeypatch)
        assert code == 1
        assert "Holdout has 12 rows from only 3 independent groups" in out

    def test_no_warning_for_ungrouped_dataset(self, skill_dir, monkeypatch):
        code, out = self._run(skill_dir, _fake_skill_dataset(), monkeypatch)
        assert code == 1
        assert "the bootstrap treats them as" not in out
        assert "shared between splits" not in out

    def test_warns_when_a_prompt_is_in_two_splits(self, skill_dir, monkeypatch):
        ds = _fake_skill_dataset()
        leaky = EvalDataset(train=ds.train, val=ds.val, holdout=ds.holdout + [ds.train[0]])
        _, out = self._run(skill_dir, leaky, monkeypatch)
        assert "shared between splits" in out

    def test_holdout_exit_has_no_session_hint_when_ungrouped(self, skill_dir, monkeypatch):
        ds = EvalDataset(
            train=_fake_skill_dataset().train,
            val=_fake_skill_dataset().val,
            holdout=_fake_skill_dataset().holdout[:4],
        )
        code, out = self._run(skill_dir, ds, monkeypatch)
        assert code == 1
        assert "Holdout has only 4 examples" in out
        assert "split by conversation" not in out

    def test_empty_val_from_grouping_exits_before_optimization(self, skill_dir, monkeypatch):
        ds = EvalDataset(
            train=_grouped_rows([("a", 20)]),
            val=[],
            holdout=_grouped_rows([(f"h{i}", 1) for i in range(12)]),
        )
        code, out = self._run(skill_dir, ds, monkeypatch)
        assert code == 1
        assert "Validation split is empty: mined rows are split by conversation and none landed in val." in out
        assert "exceeds trainset size" not in out

    def test_holdout_exit_names_sessions_when_grouped(self, skill_dir, monkeypatch):
        ds = EvalDataset(
            train=_grouped_rows([("a", 6)]),
            val=_grouped_rows([("b", 3)]),
            holdout=_grouped_rows([("c", 4)]),
        )
        code, out = self._run(skill_dir, ds, monkeypatch)
        assert code == 1
        assert "Holdout has only 4 examples" in out
        assert "Mined rows are split by conversation, so the holdout's size varies with which conversations were mined." in out


class TestScoreTieDeploys:
    """A candidate whose holdout composites tie the baseline's in decimal
    deploys on the default no-regression gate."""

    @pytest.fixture
    def skill_dir(self, tmp_path):
        skills_root = tmp_path / "skills"
        skill_path = skills_root / "demo-skill"
        skill_path.mkdir(parents=True)
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
        )
        return skills_root

    def test_shuffled_tie_deploys_on_default_gate(self, skill_dir, tmp_path, monkeypatch):
        import dataclasses

        from tests.core.test_constraints import (
            SHUFFLED_TIE_BASELINE,
            SHUFFLED_TIE_EVOLVED,
            _composites,
        )
        from tests.skills.test_evolve_skill_cl_aware_gate import (
            _healthy_report,
            _latest_gate_decision,
            _patch_stack,
            _run_evolve,
        )

        monkeypatch.chdir(tmp_path)
        comp_b = _composites(SHUFFLED_TIE_BASELINE)
        comp_e = _composites(SHUFFLED_TIE_EVOLVED)
        sat = dataclasses.replace(
            _healthy_report(), holdout_per_example=comp_b, holdout_score=sum(comp_b) / 10,
        )
        with _patch_stack(sat_report=sat, fake_cache=None), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(sum(comp_e) / 10, comp_e),
        ):
            _run_evolve(skill_dir=skill_dir, extra_kwargs={"quality_gate": "default"})

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        assert payload["decision_rule_used"] == "no_regression_only"
        assert payload["reason"] == "passed"
        assert "growth_quality_gate" not in payload["failed_constraints"]


class TestSplitDriftWiring:
    @pytest.fixture
    def skill_dir(self, tmp_path):
        skills_root = tmp_path / "skills"
        skill_path = skills_root / "demo-skill"
        skill_path.mkdir(parents=True)
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
        )
        return skills_root

    @staticmethod
    def _drift() -> dict:
        ds = EvalDataset(holdout=[EvalExample(task_input="a", expected_behavior="b")])
        return split_drift(RecordedSplit("bootstrap", prompts={}), ds, seed=42, ratios=(0.5, 0.4, 0.5))

    def _run(self, skill_dir: Path, monkeypatch, builder, extra=()):
        monkeypatch.chdir(skill_dir.parent)
        out = skill_dir.parent / "out"
        with patch(
            "evolution.skills.evolve_skill.build_dataset_from_external", builder,
        ), patch("evolution.skills.evolve_skill._preflight_lm_credentials"), patch(
            "evolution.skills.evolve_skill.dspy.GEPA",
        ) as gepa:
            result = CliRunner().invoke(
                evolve_skill_cli,
                ["--skill", "demo-skill", "--skill-source-dir", str(skill_dir),
                 "--eval-source", "sessiondb", "--output-dir", str(out),
                 "--iterations", "1", "--no-preflight", "--no-saturation-check", *extra],
            )
        gepa.assert_not_called()
        return result, out

    def test_blocking_drift_exits_before_optimization(self, skill_dir, monkeypatch, caplog):
        builder = MagicMock(side_effect=SplitDriftError(self._drift()))
        with caplog.at_level(logging.ERROR, logger="evolution.skills.evolve_skill"):
            result, out = self._run(skill_dir, monkeypatch, builder)
        assert result.exit_code == 1
        assert "Mined split drift:" in " ".join(result.output.split())
        assert not list(out.rglob("gate_decision.json"))
        assert [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR] == [
            f"Mined split drift stopped the run: {builder.side_effect}"
        ]

    def test_flag_reaches_the_builder(self, skill_dir, monkeypatch):
        builder = MagicMock(side_effect=SplitDriftError(self._drift()))
        self._run(skill_dir, monkeypatch, builder, extra=["--accept-split-drift"])
        assert builder.call_args.kwargs["accept_split_drift"] is True

    def test_flag_defaults_off(self, skill_dir, monkeypatch):
        builder = MagicMock(side_effect=SplitDriftError(self._drift()))
        self._run(skill_dir, monkeypatch, builder)
        assert builder.call_args.kwargs["accept_split_drift"] is False
