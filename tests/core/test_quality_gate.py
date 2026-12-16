"""Tests for the extracted quality_gate helpers.

These tests live alongside the new module rather than under tests/skills/
because the helpers are now artifact-agnostic. Skill-pipeline behavior is
still covered by tests/skills/test_evolve_skill_validation_flow.py.
"""

import copy
import hashlib
import io
import itertools
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console


from evolution.core.constraints import ConstraintResult
from evolution.core.holdout_eval import HoldoutIncomplete
from evolution.core.lm_integrity import (
    ARMS,
    JUDGE_NAMES,
    SCORE_CLASSES,
    validate_integrity_block,
    validate_judge_scores_block,
)
from evolution.core.lm_timing_callback import CostCeilingExceeded, CostLedger
from evolution.orchestrator.run import read_gate, reconcile
from evolution.core import quality_gate
from evolution.core.hermes_home import HermesHomeError
from evolution.core.hermes_provider import HermesProviderError
from evolution.core.auth_check import HermesProviderRateLimitError
from evolution.core.quality_gate import (
    run_benchmark_hook,
    try_write_provider_abort,
    write_provider_abort,
    QUALITY_GATE_PRESETS,
    _check_cl_primary_gate,
    cl_null_false_pass,
    resolve_floor_fallback,
    resolve_proposer_mode,
    write_artifact,
    write_cost_ceiling_abort,
    write_gate_decision,
    write_cl_baseline_incomplete_abort,
    write_holdout_incomplete_abort,
)


_EMPTY_INTEGRITY = {
    "n_truncated": 0,
    "n_unknown_completion": 0,
    "n_served_model_mismatch": 0,
    "by_role": {},
}

_EMPTY_JUDGE_SCORES = {
    "n_scores": 0,
    "n_off_format": 0,
    "by_class": dict.fromkeys(
        ("clean", "clamped", "suspected_scale", "non_finite", "unparseable"), 0
    ),
    "by_judge": {},
}


def _gate(passed: bool) -> ConstraintResult:
    return ConstraintResult(passed=passed, constraint_name="cl_primary_gate", message="")


class TestResolveFloorFallback:
    def test_improving_evolved_always_wins(self):
        # A strictly-improving evolved candidate is always preferred over the
        # floor, regardless of the other flags (the first arm short-circuits).
        for floor_clears in (True, False):
            for deployable in (True, False):
                assert resolve_floor_fallback(
                    evolved_improved=True, evolved_deployable=deployable,
                    floor_clears=floor_clears,
                ) == "evolved"

    def test_floor_preempts_non_improving_but_deployable_evolved(self):
        # The motivating case: GEPA produced a no-op (deployable via no-regression
        # but no net improvement) and the floor wins → deploy the floor.
        assert resolve_floor_fallback(
            evolved_improved=False, evolved_deployable=True, floor_clears=True
        ) == "floor"

    def test_non_improving_deployable_evolved_ships_when_no_winning_floor(self):
        # No winning floor → keep deploying the no-regression-passing evolved
        # (don't start rejecting runs that ship today).
        assert resolve_floor_fallback(
            evolved_improved=False, evolved_deployable=True, floor_clears=False
        ) == "evolved"

    def test_regressing_evolved_falls_back_to_floor(self):
        assert resolve_floor_fallback(
            evolved_improved=False, evolved_deployable=False, floor_clears=True
        ) == "floor"

    def test_regressing_evolved_no_floor_rejects(self):
        assert resolve_floor_fallback(
            evolved_improved=False, evolved_deployable=False, floor_clears=False
        ) == "reject"

    def test_cl_primary_gate_passes_improved_equal_to_deployable(self):
        # The skill CL-primary gate requires a strict gain, so callers pass
        # improved == deployable: a failing gate with no winning floor rejects,
        # with a winning floor deploys the floor.
        assert resolve_floor_fallback(
            evolved_improved=False, evolved_deployable=False, floor_clears=False
        ) == "reject"
        assert resolve_floor_fallback(
            evolved_improved=False, evolved_deployable=False, floor_clears=True
        ) == "floor"
        assert resolve_floor_fallback(
            evolved_improved=True, evolved_deployable=True, floor_clears=True
        ) == "evolved"


class TestFloorJudgedBySameRule:
    def test_floor_obeys_noise_aware_required_gain(self):
        # The floor is judged by the SAME _check_cl_primary_gate as evolved.
        # With an A/A noise floor of 1.5, required gain is floor(1.5)+1 = 2, so a
        # +1 floor win is rejected — proving the noise-aware rule applies
        # symmetrically to the floor challenger. The floor is zero-LM, so its
        # synth mean equals baseline's (synth Δ = 0, trivially within tolerance).
        gate = _check_cl_primary_gate(
            baseline_cl_passes=5,
            evolved_cl_passes=6,  # +1 (the "floor" arm)
            baseline_synth_mean=0.6,
            evolved_synth_mean=0.6,
            growth_pct=0.05,
            noise_floor_passes=1.5,
        )
        assert gate.passed is False
        # +2 clears the same gate.
        assert _check_cl_primary_gate(
            baseline_cl_passes=5, evolved_cl_passes=7,
            baseline_synth_mean=0.6, evolved_synth_mean=0.6,
            growth_pct=0.05, noise_floor_passes=1.5,
        ).passed is True


class TestResolveProposerMode:
    def test_compression_profile(self):
        assert resolve_proposer_mode("compression") == "compression"

    def test_balanced_profile(self):
        assert resolve_proposer_mode("balanced") == "balanced"

    def test_growth_profile(self):
        assert resolve_proposer_mode("growth") == "growth"

    def test_unknown_profile_falls_back_to_compression(self):
        assert resolve_proposer_mode("bogus") == "compression"


class TestQualityGatePresets:
    def test_default_preset_exists(self):
        assert "default" in QUALITY_GATE_PRESETS

    def test_each_preset_has_required_keys(self):
        for name, preset in QUALITY_GATE_PRESETS.items():
            assert "growth_free_threshold" in preset, f"{name} missing growth_free_threshold"
            assert "growth_quality_slope" in preset, f"{name} missing growth_quality_slope"
            assert "max_absolute_chars" in preset, f"{name} missing max_absolute_chars"


class TestWriteGateDecision:
    def test_writes_json_file(self, tmp_path: Path):
        payload = {"decision": "deploy", "reason": "test"}
        output_path = write_gate_decision(tmp_path, payload)

        assert output_path.exists()
        assert output_path.name == "gate_decision.json"
        loaded = json.loads(output_path.read_text())
        assert loaded["decision"] == "deploy"
        assert loaded["reason"] == "test"

    def test_preserves_all_payload_fields(self, tmp_path: Path):
        payload = {
            "decision": "reject",
            "reason": "growth_quality_gate",
            "growth_pct": 0.5,
            "baseline_chars": 100,
            "evolved_chars": 150,
        }
        write_gate_decision(tmp_path, payload)
        loaded = json.loads((tmp_path / "gate_decision.json").read_text())
        for key, value in payload.items():
            assert loaded[key] == value


class TestWriteCostCeilingAbort:
    @staticmethod
    def _write(tmp_path: Path, exc: CostCeilingExceeded) -> dict:
        ledger = MagicMock()
        ledger.summary.return_value = {
            "total_usd": 0.25, "by_model": {}, "n_cost_uncaptured": 0,
            "n_agent_runs": 0, "n_lm_cost_uncaptured": 0,
        }
        ledger.integrity_summary.return_value = _EMPTY_INTEGRITY
        ledger.judge_score_summary.return_value = _EMPTY_JUDGE_SCORES
        with patch("evolution.core.quality_gate.COST_LEDGER", ledger):
            path = write_cost_ceiling_abort(
                exc, output_dir=tmp_path, run_inputs={"seed": 42}, schema_version="5",
            )
        ledger.integrity_summary.assert_called_once_with()
        ledger.judge_score_summary.assert_called_once_with()
        return json.loads(path.read_text())

    def test_ceiling_payload_unchanged(self, tmp_path: Path, capsys):
        loaded = self._write(tmp_path, CostCeilingExceeded(5.5, 5.0))
        assert list(loaded) == [
            "schema_version", "decision", "reason", "cost_ceiling_usd",
            "cost_at_abort_usd", "cost_summary", "run_inputs", "judge_scores",
            "lm_integrity",
        ]
        assert loaded["reason"] == "cost_ceiling_exceeded"
        assert loaded["cost_ceiling_usd"] == 5.0
        assert loaded["cost_at_abort_usd"] == 5.5
        out = " ".join(capsys.readouterr().out.split())
        assert "Aborting: cost $5.5000 exceeded ceiling $5.0000" in out

    def test_unpriced_payload(self, tmp_path: Path, capsys):
        exc = CostCeilingExceeded(0.0, 5.0, reason="unpriced_model", model="qwen3-8b")
        loaded = self._write(tmp_path, exc)
        assert list(loaded) == [
            "schema_version", "decision", "reason", "cost_ceiling_usd",
            "cost_at_abort_usd", "unpriced_model", "cost_summary", "run_inputs",
            "judge_scores", "lm_integrity",
        ]
        assert loaded["decision"] == "aborted"
        assert loaded["reason"] == "unpriced_model"
        assert loaded["unpriced_model"] == "qwen3-8b"
        out = " ".join(capsys.readouterr().out.split())
        assert (
            "Aborting: model 'qwen3-8b' has no litellm price and the $5.0000 cost "
            "ceiling cannot meter it"
        ) in out
        assert "exceeded ceiling" not in out


class TestWriteHoldoutIncompleteAbort:
    @staticmethod
    def _write(tmp_path: Path, exc: HoldoutIncomplete) -> Path:
        ledger = MagicMock()
        ledger.summary.return_value = {"total_usd": 0.25}
        ledger.integrity_summary.return_value = _EMPTY_INTEGRITY
        ledger.judge_score_summary.return_value = _EMPTY_JUDGE_SCORES
        with patch("evolution.core.quality_gate.COST_LEDGER", ledger):
            path = write_holdout_incomplete_abort(
                exc,
                arm="evolved",
                output_dir=tmp_path,
                run_inputs={"seed": 42},
                extra_fields={"knee_point": {"applied": False}},
            )
        ledger.integrity_summary.assert_called_once_with()
        ledger.judge_score_summary.assert_called_once_with()
        return path

    def test_payload(self, tmp_path: Path, capsys):
        exc = HoldoutIncomplete(
            n_total=10,
            failed_indices=[0, 7],
            exception_types={"AdapterParseError": 1, "RuntimeError": 1},
        )

        path = self._write(tmp_path, exc)

        expected = {
            "schema_version": "5",
            "decision": "aborted",
            "reason": "holdout_incomplete",
            "decision_signal": "synthetic",
            "holdout_failure": {
                "arm": "evolved",
                "n_failed": 2,
                "n_total": 10,
                "failed_indices": [0, 7],
                "exception_types": {"AdapterParseError": 1, "RuntimeError": 1},
            },
            "run_inputs": {"seed": 42},
            "cost_summary": {"total_usd": 0.25},
            "knee_point": {"applied": False},
            "judge_scores": _EMPTY_JUDGE_SCORES,
            "lm_integrity": _EMPTY_INTEGRITY,
        }
        loaded = json.loads(path.read_text())
        assert path == tmp_path / "gate_decision.json"
        assert loaded == expected
        assert list(loaded) == list(expected)
        assert list(loaded["holdout_failure"]) == list(expected["holdout_failure"])
        out = capsys.readouterr().out
        assert "Aborting without a verdict (evolved arm)" in out
        assert "Per-row errors are in run.log; fix the cause and re-run." in out

    def test_logs_the_abort(self, tmp_path: Path, caplog):
        exc = HoldoutIncomplete(n_total=3, failed_indices=[1], exception_types={"RuntimeError": 1})

        with caplog.at_level(logging.ERROR, logger="evolution.core.quality_gate"):
            self._write(tmp_path, exc)

        assert [r.getMessage() for r in caplog.records] == [
            "Run aborted: holdout_incomplete (evolved arm): "
            "1 of 3 holdout rows could not be scored: RuntimeError=1",
        ]

    def test_arm_cannot_be_overridden_by_the_record(self, tmp_path: Path):
        class WithArm(HoldoutIncomplete):
            def as_record(self):
                return {"arm": "baseline", **super().as_record()}

        exc = WithArm(n_total=3, failed_indices=[1], exception_types={"RuntimeError": 1})

        failure = json.loads(self._write(tmp_path, exc).read_text())["holdout_failure"]

        assert failure["arm"] == "evolved"
        assert list(failure)[0] == "arm"


class TestWriteClBaselineIncompleteAbort:
    def test_payload(self, tmp_path: Path, capsys):
        sat = SimpleNamespace(
            band="weak_signal", holdout_score=0.96,
            closed_loop_score=6 / 7, closed_loop_abstained=["t3"],
        )

        ledger = MagicMock()
        ledger.summary.return_value = {"total_usd": 0.25}
        ledger.integrity_summary.return_value = _EMPTY_INTEGRITY
        ledger.judge_score_summary.return_value = _EMPTY_JUDGE_SCORES
        with patch("evolution.core.quality_gate.COST_LEDGER", ledger):
            path = write_cl_baseline_incomplete_abort(
                sat, output_dir=tmp_path, run_inputs={"seed": 42},
                extra_fields={"dataset": {"size_holdout": 10}},
            )
        ledger.integrity_summary.assert_called_once_with()
        ledger.judge_score_summary.assert_called_once_with()

        expected = {
            "schema_version": "5",
            "decision": "aborted",
            "reason": "cl_eval_incomplete",
            "decision_signal": "closed_loop",
            "stage": "preflight",
            "baseline_closed_loop_errored_tasks": ["t3"],
            "saturation_band": "weak_signal",
            "band_trigger_score": {"holdout": 0.96, "closed_loop": 6 / 7},
            "run_inputs": {"seed": 42},
            "cost_summary": {"total_usd": 0.25},
            "dataset": {"size_holdout": 10},
            "judge_scores": _EMPTY_JUDGE_SCORES,
            "lm_integrity": _EMPTY_INTEGRITY,
        }
        loaded = json.loads(path.read_text())
        assert path == tmp_path / "gate_decision.json"
        assert loaded == expected
        assert list(loaded) == list(expected)
        assert (
            "Aborting without a verdict: 1 baseline closed-loop task(s) abstained "
            "in the pre-flight (t3)"
        ) in " ".join(capsys.readouterr().out.split())


class TestWriteGateDecisionIntegrity:
    def test_adds_block_last_from_ledger(self, tmp_path: Path):
        from evolution.core.lm_timing_callback import COST_LEDGER

        COST_LEDGER.reset()
        loaded = json.loads(write_gate_decision(tmp_path, {"decision": "reject"}).read_text())
        assert list(loaded)[-1] == "lm_integrity"
        assert loaded["lm_integrity"] == _EMPTY_INTEGRITY

    def test_does_not_mutate_caller(self, tmp_path: Path):
        d = {"decision": "reject"}
        write_gate_decision(tmp_path, d)
        assert d == {"decision": "reject"}

    def test_supplied_block_skips_ledger(self, tmp_path: Path):
        ledger = MagicMock()
        ledger.judge_score_summary.return_value = _EMPTY_JUDGE_SCORES
        supplied = {**_EMPTY_INTEGRITY, "n_truncated": 2}
        with patch("evolution.core.quality_gate.COST_LEDGER", ledger):
            path = write_gate_decision(tmp_path, {"decision": "reject", "lm_integrity": supplied})
        ledger.integrity_summary.assert_not_called()
        ledger.judge_score_summary.assert_called_once_with()
        assert json.loads(path.read_text())["lm_integrity"] == supplied

    @pytest.mark.parametrize("bad", [None, [], {"n_truncated": 0}])
    def test_invalid_block_rejected(self, tmp_path: Path, bad):
        with pytest.raises(ValueError, match="lm_integrity must be a mapping"):
            write_gate_decision(tmp_path, {"decision": "reject", "lm_integrity": bad})


def _judge_block() -> dict:
    return {
        "n_scores": 3,
        "n_off_format": 1,
        "by_class": {
            "clean": 2, "clamped": 0, "suspected_scale": 1, "non_finite": 0, "unparseable": 0,
        },
        "by_judge": {
            "skill_judge": {
                "search": {
                    "n_scores": 3, "clean": 2, "clamped": 0, "suspected_scale": 1,
                    "non_finite": 0, "unparseable": 0,
                },
            },
        },
    }


def _search_row(block: dict) -> dict:
    return block["by_judge"]["skill_judge"]["search"]


def _malformed(edit):
    def build():
        block = _judge_block()
        edit(block)
        return block
    return build


_MALFORMED_JUDGE_BLOCKS = {
    "none": lambda: None,
    "not_a_mapping": lambda: [("n_scores", 0)],
    "extra_top_key": _malformed(lambda b: b.update(samples={})),
    "missing_top_key": _malformed(lambda b: b.pop("n_off_format")),
    "extra_row_key": _malformed(lambda b: _search_row(b).update(samples={})),
    "extra_class_key": _malformed(lambda b: b["by_class"].update(weird=0)),
    "missing_row_class": _malformed(lambda b: _search_row(b).pop("clamped")),
    "unknown_arm": _malformed(
        lambda b: b["by_judge"]["skill_judge"].update(holdout=_search_row(b))
    ),
    "unknown_judge": _malformed(
        lambda b: b["by_judge"].update(relevance_judge=b["by_judge"].pop("skill_judge"))
    ),
    "by_judge_a_list": _malformed(lambda b: b.update(by_judge=[b["by_judge"]])),
    "row_a_string": _malformed(
        lambda b: b["by_judge"]["skill_judge"].update(search="n_scores=3")
    ),
    "float_count": _malformed(lambda b: _search_row(b).update(clean=2.0)),
    "bool_count": _malformed(lambda b: b.update(n_off_format=True)),
    "negative_count": _malformed(lambda b: b["by_class"].update(clamped=-1)),
    "row_n_scores_off": _malformed(lambda b: _search_row(b).update(n_scores=4)),
    "n_scores_off": _malformed(lambda b: b.update(n_scores=4, n_off_format=2)),
    "by_class_off": _malformed(lambda b: b["by_class"].update(clean=1, clamped=1)),
    "n_off_format_off": _malformed(lambda b: b.update(n_off_format=0)),
}


def _ceiling_abort(tmp_path: Path) -> Path:
    return write_cost_ceiling_abort(
        CostCeilingExceeded(5.5, 5.0), output_dir=tmp_path, run_inputs={}, schema_version="5",
    )


def _unpriced_abort(tmp_path: Path) -> Path:
    return write_cost_ceiling_abort(
        CostCeilingExceeded(0.0, 5.0, reason="unpriced_model", model="m"),
        output_dir=tmp_path, run_inputs={}, schema_version="5",
    )


def _provider_abort(tmp_path: Path) -> Path:
    return write_provider_abort(
        HermesProviderError("x"), stage="preflight", output_dir=tmp_path, run_inputs={},
    )


def _holdout_abort(tmp_path: Path) -> Path:
    exc = HoldoutIncomplete(n_total=3, failed_indices=[1], exception_types={"RuntimeError": 1})
    return write_holdout_incomplete_abort(
        exc, arm="evolved", output_dir=tmp_path, run_inputs={},
    )


def _cl_baseline_abort(tmp_path: Path) -> Path:
    sat = SimpleNamespace(
        band="weak_signal", holdout_score=0.96,
        closed_loop_score=6 / 7, closed_loop_abstained=["t3"],
    )
    return write_cl_baseline_incomplete_abort(sat, output_dir=tmp_path, run_inputs={})


def _strings(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {s for v in value.values() for s in _strings(v)}
    if isinstance(value, list):
        return {s for v in value for s in _strings(v)}
    return {value} if isinstance(value, str) else set()


class TestWriteGateDecisionJudgeScores:
    def test_written_from_a_real_ledger(self, tmp_path: Path):
        ledger = CostLedger()
        ledger.record_judge_score(
            judge="skill_judge", arm="search", cls="clean", length=3, generation=None,
        )
        ledger.record_judge_score(
            judge="tool_judge", arm="holdout/evolved", cls="suspected_scale", length=4,
            generation=None,
        )
        with patch("evolution.core.quality_gate.COST_LEDGER", ledger):
            path = write_gate_decision(tmp_path, {"decision": "reject"})
        zero = dict.fromkeys(SCORE_CLASSES, 0)
        assert json.loads(path.read_text())["judge_scores"] == {
            "n_scores": 2,
            "n_off_format": 1,
            "by_class": {**zero, "clean": 1, "suspected_scale": 1},
            "by_judge": {
                "skill_judge": {"search": {"n_scores": 1, **zero, "clean": 1}},
                "tool_judge": {
                    "holdout/evolved": {"n_scores": 1, **zero, "suspected_scale": 1},
                },
            },
        }

    def test_supplied_block_is_used_without_the_ledger(self, tmp_path: Path):
        ledger = MagicMock()
        ledger.integrity_summary.return_value = _EMPTY_INTEGRITY
        block = _judge_block()
        with patch("evolution.core.quality_gate.COST_LEDGER", ledger):
            path = write_gate_decision(tmp_path, {"decision": "reject", "judge_scores": block})
        ledger.judge_score_summary.assert_not_called()
        ledger.integrity_summary.assert_called_once_with()
        assert json.loads(path.read_text())["judge_scores"] == _judge_block()

    @pytest.mark.parametrize(
        "build", _MALFORMED_JUDGE_BLOCKS.values(), ids=_MALFORMED_JUDGE_BLOCKS.keys()
    )
    def test_malformed_supplied_block_is_refused(self, tmp_path: Path, build):
        with pytest.raises(ValueError, match=r"^judge_scores"):
            write_gate_decision(tmp_path, {"decision": "reject", "judge_scores": build()})
        assert not (tmp_path / "gate_decision.json").exists()

    @pytest.mark.parametrize(
        "build",
        [
            lambda: {"judge_scores": _judge_block(), "decision": "reject"},
            lambda: {"decision": "reject", "judge_scores": _judge_block()},
            lambda: {"lm_integrity": dict(_EMPTY_INTEGRITY), "decision": "reject", "x": 1},
            lambda: {
                "lm_integrity": dict(_EMPTY_INTEGRITY), "judge_scores": _judge_block(),
                "decision": "reject",
            },
        ],
        ids=["judge_first", "judge_last", "integrity_first", "both_reversed"],
    )
    def test_blocks_are_the_last_two_keys(self, tmp_path: Path, build):
        payload = build()
        loaded = json.loads(write_gate_decision(tmp_path, payload).read_text())
        assert list(loaded)[-2:] == ["judge_scores", "lm_integrity"]
        assert {k: v for k, v in loaded.items() if k in payload} == payload

    def test_does_not_mutate_the_callers_dict(self, tmp_path: Path):
        payload = {
            "judge_scores": _judge_block(), "lm_integrity": dict(_EMPTY_INTEGRITY),
            "decision": "reject",
        }
        snapshot = copy.deepcopy(payload)
        write_gate_decision(tmp_path, payload)
        assert payload == snapshot
        assert list(payload) == list(snapshot)

    @pytest.mark.parametrize(
        "write",
        [
            _ceiling_abort, _unpriced_abort, _provider_abort, _holdout_abort,
            _cl_baseline_abort,
        ],
    )
    def test_every_writer_carries_the_block(self, tmp_path: Path, write):
        loaded = json.loads(write(tmp_path).read_text())
        assert loaded["judge_scores"] == _EMPTY_JUDGE_SCORES
        assert list(loaded)[-2:] == ["judge_scores", "lm_integrity"]
        assert loaded["schema_version"] == "5"

    def test_block_strings_are_only_judge_arm_and_class_names(self, tmp_path: Path):
        ledger = CostLedger()
        for judge, arm, cls in itertools.product(JUDGE_NAMES, ARMS, SCORE_CLASSES):
            ledger.record_judge_score(judge=judge, arm=arm, cls=cls, length=7, generation=None)
        with patch("evolution.core.quality_gate.COST_LEDGER", ledger):
            path = write_gate_decision(tmp_path, {"decision": "reject"})
        block = json.loads(path.read_text())["judge_scores"]
        structure = {"n_scores", "n_off_format", "by_class", "by_judge"}
        assert _strings(block) == structure | set(JUDGE_NAMES) | set(ARMS) | set(SCORE_CLASSES)

    def test_mixed_historical_and_new_artifacts_load(self, tmp_path: Path):
        holdout_looks = {"ledger_scope": "shared", "counter": "local_ledger", "surfaces": {}}
        old = tmp_path / "old"
        old.mkdir()
        (old / "gate_decision.json").write_text(json.dumps({
            "schema_version": "5",
            "decision": "reject",
            "holdout_looks": holdout_looks,
            "lm_integrity": _EMPTY_INTEGRITY,
        }, indent=2))
        write_gate_decision(
            tmp_path / "new",
            {"schema_version": "5", "decision": "reject", "holdout_looks": holdout_looks},
        )

        judge_scores = {}
        for name in ("old", "new"):
            run_dir = tmp_path / name
            loaded = json.loads((run_dir / "gate_decision.json").read_text())
            assert loaded["schema_version"] == "5"
            validate_integrity_block(loaded["lm_integrity"])
            judge_scores[name] = loaded.get("judge_scores")
            gate = read_gate(run_dir)
            assert gate == loaded
            assert reconcile(gate, 0) == ("passed", "reject")
        assert judge_scores["old"] is None
        validate_judge_scores_block(judge_scores["new"])
        assert judge_scores["new"] == _EMPTY_JUDGE_SCORES


class TestBackCompatAliases:
    def test_evolve_skill_reexports_underscored_names(self):
        from evolution.skills import evolve_skill
        assert evolve_skill._QUALITY_GATE_PRESETS is QUALITY_GATE_PRESETS
        assert evolve_skill._resolve_proposer_mode is resolve_proposer_mode
        assert evolve_skill._write_gate_decision is write_gate_decision


class TestTextUnchanged:
    @pytest.mark.parametrize(
        "baseline, evolved, expected",
        [
            ("Find things.", "Find things.", True),
            ("Find things.", "  Find things.\n", True),
            ("Find things.", "Find  things.", False),
            ("", "   ", True),
            ("Find things.\n", "Find things.", True),
            ("\n Find things.\n", "  Find things.  ", True),
            ("Find things.", "find things.", False),
        ],
    )
    def test_only_edge_whitespace_counts_as_unchanged(self, baseline, evolved, expected):
        from evolution.core.quality_gate import text_unchanged

        assert text_unchanged(baseline, evolved) is expected


class TestPrintSkippedOutputNotices:
    """Callers piping --patch output need to learn on stderr why nothing came."""

    def test_both_flags(self, capsys):
        from evolution.core.quality_gate import print_skipped_output_notices

        print_skipped_output_notices("x", apply_in_place=True, emit_patch=True)
        out = capsys.readouterr()
        assert out.out == ""
        assert out.err == (
            "--apply skipped: gate rejected (decision: reject, reason: x)\n"
            "--patch skipped: gate rejected (decision: reject, reason: x)\n"
        )

    def test_aborted_says_no_gate_verdict(self, capsys):
        from evolution.core.quality_gate import print_skipped_output_notices

        print_skipped_output_notices(
            "x", apply_in_place=True, emit_patch=True, decision="aborted",
        )
        assert capsys.readouterr().err == (
            "--apply skipped: no gate verdict (decision: aborted, reason: x)\n"
            "--patch skipped: no gate verdict (decision: aborted, reason: x)\n"
        )

    def test_apply_only(self, capsys):
        from evolution.core.quality_gate import print_skipped_output_notices

        print_skipped_output_notices("x", apply_in_place=True)
        assert capsys.readouterr().err == (
            "--apply skipped: gate rejected (decision: reject, reason: x)\n"
        )

    def test_patch_only(self, capsys):
        from evolution.core.quality_gate import print_skipped_output_notices

        print_skipped_output_notices("x", apply_in_place=False, emit_patch=True)
        assert capsys.readouterr().err == (
            "--patch skipped: gate rejected (decision: reject, reason: x)\n"
        )

    def test_neither_flag_prints_nothing(self, capsys):
        from evolution.core.quality_gate import print_skipped_output_notices

        print_skipped_output_notices("x", apply_in_place=False)
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""


class TestWriteArtifact:
    def test_write_artifact_writes_lf_bytes_and_the_hash_matches_the_file(self, tmp_path: Path):
        p = tmp_path / "a.md"
        digest = write_artifact(p, "a\nb\n")
        assert p.read_bytes() == b"a\nb\n"
        assert b"\r\n" not in p.read_bytes()
        assert digest == hashlib.sha256(p.read_bytes()).hexdigest()

    def test_write_artifact_hashes_the_written_utf8_bytes(self, tmp_path: Path):
        p = tmp_path / "a.md"
        digest = write_artifact(p, "café — x")
        assert p.read_bytes() == "café — x".encode("utf-8")
        assert digest == hashlib.sha256(p.read_bytes()).hexdigest()


class TestClNullFalsePass:
    @pytest.mark.parametrize("n,g,expected", [
        (1, 1, 1 / 4), (2, 1, 5 / 16), (3, 1, 11 / 32), (4, 1, 93 / 256),
        (6, 1, 793 / 2048), (2, 2, 1 / 16), (4, 2, 37 / 256), (2, 3, 0.0),
    ])
    def test_exact_tail(self, n, g, expected):
        assert cl_null_false_pass(n, g) == pytest.approx(expected, abs=1e-15)

    def test_p_half_is_the_worst_case(self):
        assert max(cl_null_false_pass(4, 1, k / 20) for k in range(1, 20)) == cl_null_false_pass(4, 1)

    @pytest.mark.parametrize("args", [(0, 1), (2, 0), (2, 1, 1.5)])
    def test_rejects_bad_inputs(self, args):
        with pytest.raises(ValueError):
            cl_null_false_pass(*args)


def _hook(cmd, tmp_path, **kw):
    return run_benchmark_hook(
        cmd,
        timeout_seconds=kw.get("timeout", 30),
        evolved_path=tmp_path,
        baseline_path=tmp_path,
        output_dir=tmp_path,
        target_name="t",
        artifact_type="code",
    )


class TestRunBenchmarkHook:
    def test_failing_stage_fails_the_pipeline(self, tmp_path):
        block = _hook("false | tee /dev/null", tmp_path)
        assert block["passed"] is False
        assert block["exit_code"] == 1
        assert block["shell"] == "bash -o pipefail"

    def test_passing_pipeline_passes(self, tmp_path):
        block = _hook("true | tee /dev/null", tmp_path)
        assert block["passed"] is True
        assert block["exit_code"] == 0

    def test_head_pipeline_fails_closed(self, tmp_path):
        block = _hook("yes | head -1 >/dev/null", tmp_path)
        assert block["exit_code"] == 141

    def test_falls_back_to_sh_without_bash(self, tmp_path, monkeypatch):
        buf = io.StringIO()
        monkeypatch.setattr(quality_gate.shutil, "which", lambda *_a, **_k: None)
        monkeypatch.setattr(quality_gate, "_console", Console(file=buf, width=200))
        block = _hook("false | tee /dev/null", tmp_path)
        assert block["passed"] is True
        assert block["shell"] == "/bin/sh"
        assert "last stage's status" in buf.getvalue()

    def test_env_vars_reach_the_command(self, tmp_path):
        block = _hook('test "$TARGET_NAME" = t && test "$ARTIFACT_TYPE" = code', tmp_path)
        assert block["passed"] is True

    def test_timeout_is_unchanged(self, tmp_path):
        block = _hook("sleep 5", tmp_path, timeout=1)
        assert block["reason"] == "timeout"
        assert block["exit_code"] is None
        assert block["shell"] == "bash -o pipefail"

    def test_a_spawn_failure_records_the_shell(self, tmp_path, monkeypatch):
        def refuse(*_a, **_k):
            raise PermissionError("bash: permission denied")

        monkeypatch.setattr(quality_gate.subprocess, "run", refuse)
        block = _hook("true", tmp_path)
        assert block["reason"] == "command_error"
        assert block["passed"] is False
        assert block["shell"] == "bash -o pipefail"


class TestWriteProviderAbort:
    def test_payload_keys_and_values(self, tmp_path):
        path = write_provider_abort(
            HermesProviderError("secret sk-ABC"),
            stage="post_optimization",
            output_dir=tmp_path,
            run_inputs={"a": 1},
        )
        rec = json.loads(path.read_text())
        assert set(rec) == {
            "schema_version", "decision", "reason", "error_type", "stage",
            "cost_summary", "run_inputs", "judge_scores", "lm_integrity",
        }
        assert (
            rec["schema_version"], rec["decision"], rec["reason"],
            rec["error_type"], rec["stage"],
        ) == ("5", "aborted", "provider_abort", "HermesProviderError", "post_optimization")
        assert "secret" not in path.read_text()
        assert "sk-ABC" not in path.read_text()

    @pytest.mark.parametrize(
        "exc, name",
        [
            (HermesHomeError("p"), "HermesHomeError"),
            (HermesProviderRateLimitError("r"), "HermesProviderRateLimitError"),
        ],
    )
    def test_error_type_is_the_class_name(self, tmp_path, exc, name):
        path = write_provider_abort(
            exc, stage="preflight", output_dir=tmp_path, run_inputs={}
        )
        assert json.loads(path.read_text())["error_type"] == name

    def test_cost_key_moves_the_ledger_summary(self, tmp_path):
        path = write_provider_abort(
            HermesProviderError("x"),
            stage="optimization",
            output_dir=tmp_path,
            run_inputs={},
            cost_key="cost",
        )
        rec = json.loads(path.read_text())
        assert "cost" in rec and "cost_summary" not in rec

    def test_extra_fields_merge(self, tmp_path):
        path = write_provider_abort(
            HermesProviderError("x"),
            stage="optimization",
            output_dir=tmp_path,
            run_inputs={},
            extra_fields={"candidate_preserved": False, "artifact_type": "x"},
        )
        rec = json.loads(path.read_text())
        assert rec["candidate_preserved"] is False
        assert rec["artifact_type"] == "x"

    def test_console_line_has_no_message(self, tmp_path, capsys):
        write_provider_abort(
            HermesProviderError("topsecretmessage"),
            stage="preflight",
            output_dir=tmp_path,
            run_inputs={},
        )
        out = capsys.readouterr().out
        assert "HermesProviderError" in out
        assert "topsecretmessage" not in out

    def test_try_variant_swallows_a_failed_write(self, tmp_path, monkeypatch, caplog):
        def raise_oserror(*a, **k):
            raise OSError("disk full")

        monkeypatch.setattr(quality_gate, "write_gate_decision", raise_oserror)
        with caplog.at_level("WARNING"):
            assert (
                try_write_provider_abort(
                    HermesProviderError("x"),
                    stage="preflight",
                    output_dir=tmp_path,
                    run_inputs={},
                )
                is None
            )
        assert any("gate_decision.json" in r.getMessage() for r in caplog.records)
