"""Unit tests for `append_cl_decision_fields`."""

from __future__ import annotations

import math

import pytest

from evolution.core.quality_gate import (
    CL_NULL_WORST_CASE_P,
    CL_PRIMARY_GROWTH_FREE_THRESHOLD,
    CL_PRIMARY_GROWTH_SLOPE,
    CL_PRIMARY_SYNTH_TOLERANCE,
    append_cl_decision_fields,
    cl_null_false_pass,
)


def _call(payload: dict, **overrides) -> None:
    kwargs = dict(
        baseline_cl_per_example=[1.0, 0.0, 1.0],
        evolved_cl_per_example=[1.0, 1.0, 1.0],
        avg_baseline=0.60,
        avg_evolved=0.65,
        growth_pct=0.25,
        cl_eval_cost_usd=0.0123,
        preflight_holdout_score=0.7,
        preflight_cl_score=0.4,
        closed_loop_agent_model="openai/gpt-4.1-mini",
    )
    kwargs.update(overrides)
    append_cl_decision_fields(payload, **kwargs)


class TestAppendClDecisionFields:
    def test_all_fields_added(self):
        payload: dict = {}
        _call(payload)
        assert set(payload.keys()) == {
            "baseline_closed_loop_per_example",
            "evolved_closed_loop_per_example",
            "evolved_closed_loop_errored_tasks",
            "cl_tasks_gained",
            "cl_required_gain",
            "cl_noise_floor_passes",
            "noise_aware_gate",
            "synthetic_sanity_check",
            "evolved_cl_eval_cost_usd",
            "band_trigger_score",
            "validator_agent_model",
            "evolved_cl_draw_provenance",
            "baseline_cl_pairing",
        }
        # Default call supplies no noise floor → legacy behavior recorded.
        assert payload["cl_noise_floor_passes"] == 0.0
        assert payload["noise_aware_gate"] is False
        assert payload["cl_tasks_gained"] == 3 - 2
        assert payload["evolved_cl_eval_cost_usd"] == 0.0123
        assert payload["band_trigger_score"] == {"holdout": 0.7, "closed_loop": 0.4}
        assert payload["validator_agent_model"] == "openai/gpt-4.1-mini"
        # Provenance defaults: caller didn't specify the draw source, baseline
        # is always the stale preflight draw on the current (legacy) path.
        assert payload["evolved_cl_draw_provenance"] == "unknown"
        assert payload["baseline_cl_pairing"] == "preflight_unpaired"
        sanity = payload["synthetic_sanity_check"]
        assert sanity["tolerance"] == CL_PRIMARY_SYNTH_TOLERANCE
        assert sanity["baseline_mean"] == 0.60
        assert sanity["evolved_mean"] == 0.65
        assert sanity["passed"] is True

    def test_draw_provenance_recorded_when_supplied(self):
        # The gate records whether the evolved verdict draw was a cache hit of
        # the search draw that selected the winner (winner's curse) or fresh.
        hit_payload: dict = {}
        _call(hit_payload, evolved_cl_draw_provenance="cache_hit_of_search_draw")
        assert hit_payload["evolved_cl_draw_provenance"] == "cache_hit_of_search_draw"

        fresh_payload: dict = {}
        _call(fresh_payload, evolved_cl_draw_provenance="fresh_gate_draw")
        assert fresh_payload["evolved_cl_draw_provenance"] == "fresh_gate_draw"

    def test_preflight_baseline_recorded_for_contrast(self):
        payload: dict = {}
        _call(payload, preflight_baseline_cl_per_example=[0.0, 0.0, 0.0])
        assert payload["preflight_baseline_closed_loop_per_example"] == [0.0, 0.0, 0.0]
        assert payload["baseline_closed_loop_per_example"] == [1.0, 0.0, 1.0]
        assert payload["cl_tasks_gained"] == 3 - 2

        omitted: dict = {}
        _call(omitted)
        assert "preflight_baseline_closed_loop_per_example" not in omitted

    @pytest.mark.parametrize("pairing", ["gate_paired", "preflight_unpaired"])
    def test_known_baseline_pairings_accepted(self, pairing):
        payload: dict = {}
        _call(payload, baseline_cl_pairing=pairing)
        assert payload["baseline_cl_pairing"] == pairing

    def test_unknown_baseline_pairing_raises(self):
        payload: dict = {}
        with pytest.raises(ValueError, match="baseline_cl_pairing"):
            _call(payload, baseline_cl_pairing="gate-paired")
        assert payload == {}

    def test_errored_tasks_is_empty_list(self):
        payload: dict = {}
        _call(payload)
        assert payload["evolved_closed_loop_errored_tasks"] == []

    def test_cl_required_gain_uses_constants_not_magic_numbers(self):
        # Pin the formula so silent constant→literal substitutions break this test.
        payload: dict = {}
        _call(payload, growth_pct=CL_PRIMARY_GROWTH_FREE_THRESHOLD + 0.5)
        expected = max(1, math.ceil(CL_PRIMARY_GROWTH_SLOPE * 0.5))
        assert payload["cl_required_gain"] == expected

    def test_synthetic_sanity_check_passed_reflects_tolerance(self):
        # Exactly at the boundary: passes.
        boundary_payload: dict = {}
        _call(
            boundary_payload,
            avg_baseline=0.50,
            avg_evolved=0.50 - CL_PRIMARY_SYNTH_TOLERANCE,
        )
        assert boundary_payload["synthetic_sanity_check"]["passed"] is True

        # Just past the boundary: fails.
        over_payload: dict = {}
        _call(
            over_payload,
            avg_baseline=0.50,
            avg_evolved=0.50 - CL_PRIMARY_SYNTH_TOLERANCE - 0.001,
        )
        assert over_payload["synthetic_sanity_check"]["passed"] is False

    def test_neutralized_sanity_matches_gate(self):
        payload: dict = {}
        _call(payload, avg_baseline=0.95, avg_evolved=0.70, synth_neutralized=True)
        assert payload["synthetic_sanity_check"] == {
            "tolerance": 0.05,
            "baseline_mean": 0.95,
            "evolved_mean": 0.70,
            "neutralized": True,
            "passed": True,
        }

    def test_unneutralized_sanity_checks_the_evolved_mean(self):
        payload: dict = {}
        _call(payload, avg_baseline=0.95, avg_evolved=0.70, synth_neutralized=False)
        sanity = payload["synthetic_sanity_check"]
        assert sanity["passed"] is False
        assert sanity["neutralized"] is False

    def test_sanity_boundary_uses_tolerance_policy(self):
        payload: dict = {}
        _call(payload, avg_baseline=0.14, avg_evolved=0.09)
        assert payload["synthetic_sanity_check"]["passed"] is True

    def test_null_false_pass_recorded(self):
        payload: dict = {}
        _call(
            payload, n_gate_tasks=4, growth_pct=0.25,
            baseline_cl_per_example=[1.0, 0.0, 1.0, 0.0],
            evolved_cl_per_example=[1.0, 1.0, 1.0, 0.0],
        )
        assert payload["cl_gate_null_false_pass"] == {
            "n_gate_tasks": 4,
            "reps": 1,
            "required_gain": payload["cl_required_gain"],
            "worst_case_p": CL_NULL_WORST_CASE_P,
            "rate": cl_null_false_pass(4, payload["cl_required_gain"]),
        }

    def test_worst_case_p_is_the_helper_default(self):
        assert CL_NULL_WORST_CASE_P == 0.5
        assert cl_null_false_pass(3, 1) == cl_null_false_pass(3, 1, p=CL_NULL_WORST_CASE_P)

    @pytest.mark.parametrize("vectors", [
        {"evolved_cl_per_example": [1.0, 1.0]},
        {"baseline_cl_per_example": [1.0, 0.0]},
    ])
    def test_gate_task_count_must_match_the_vectors(self, vectors):
        payload: dict = {}
        with pytest.raises(ValueError, match="n_gate_tasks"):
            _call(payload, n_gate_tasks=3, **vectors)
        assert payload == {}

    def test_null_false_pass_absent_without_gate_task_count(self):
        payload: dict = {}
        _call(payload)
        assert "cl_gate_null_false_pass" not in payload
