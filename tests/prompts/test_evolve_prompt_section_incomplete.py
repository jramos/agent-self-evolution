"""A closed-loop gate that abstained reps left undecided aborts the run
instead of reading as a closed-loop reject, and writes no lineage, dossier
or search-ledger row (the dossier only renders deploy/reject)."""

from __future__ import annotations

import contextlib
import logging
from unittest.mock import patch

import tests.prompts.test_evolve_prompt_section_unchanged as unchanged_harness
from evolution.core.search_telemetry import LEDGER_NAME, resolve_ledger_root
from evolution.validation.report import TaskResult
from tests.prompts.test_evolve_prompt_section_unchanged import (
    _BASELINE,
    _MOD,
    _report,
    _run_hermes,
)

_CHANGED = "Save durable facts about the user, always."
_abst = TaskResult("t1", False, True, [], 0.0, n_passed=0, n_scored=0, n_abstained=5)
_ok = TaskResult("t2", True, False, [], 0.0, pass_rate=1.0, n_passed=5, n_scored=5, n_abstained=0)


def _incomplete():
    return _report("incomplete", baseline_tasks=[_ok], evolved_tasks=[_abst, _ok])


@contextlib.contextmanager
def _gepa_with_parents():
    """GEPA details that carry ``parents``, so the real ``build_lineage`` returns a lineage."""
    base_factory = unchanged_harness._fake_gepa

    def factory(section, evolved):
        base = base_factory(section, evolved)

        class _GEPA(base):
            def compile(self, student, *, trainset, valset):
                compiled = super().compile(student, trainset=trainset, valset=valset)
                compiled.detailed_results.parents = [None]
                return compiled

        return _GEPA

    with patch.object(unchanged_harness, "_fake_gepa", new=factory):
        yield


class TestIncompleteGate:
    def test_incomplete_gate_aborts_without_applying(self, tmp_path, capsys):
        result, gate, builder, before = _run_hermes(
            tmp_path, _CHANGED, [_incomplete()], apply=True,
        )
        assert result == {"decision": "aborted", "reason": "cl_eval_incomplete"}
        assert (
            gate["schema_version"], gate["decision"], gate["reason"],
            gate["decision_signal"], gate["stage"],
        ) == ("5", "aborted", "cl_eval_incomplete", "closed_loop", "gate")
        assert gate["closed_loop"]["decision"] == "incomplete"
        assert gate["closed_loop"]["abstained_reps"] == {"baseline": 0, "evolved": 5}
        assert gate["closed_loop"]["abstained_tasks"] == {"baseline": [], "evolved": ["t1"]}
        assert "run_inputs" in gate
        assert builder.read_bytes() == before
        assert (
            "--apply skipped: no gate verdict (decision: aborted, reason: cl_eval_incomplete)"
            in capsys.readouterr().err
        )

    def test_incomplete_logs_why_and_warns_on_uncaptured_cost(self, tmp_path, capsys, caplog):
        summary = {
            "total_usd": 0.0, "by_model": {}, "agent_cost_usd": 0.0,
            "n_agent_runs": 4, "n_cost_uncaptured": 2, "n_lm_cost_uncaptured": 0,
            "total_cost_usd": 0.0,
        }
        with patch(f"{_MOD}.COST_LEDGER.summary", return_value=summary), \
                caplog.at_level(logging.ERROR, logger=_MOD):
            _, gate, _, _ = _run_hermes(tmp_path, _CHANGED, [_incomplete()])
        assert gate["decision"] == "aborted"
        assert [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR] == [
            "Run aborted: cl_eval_incomplete (gate): abstained reps leave the closed-loop "
            "verdict open; abstained tasks: baseline none; evolved t1"
        ]
        out = " ".join(capsys.readouterr().out.split())
        assert "2 of 4 agent runs had uncaptured cost; the recorded total is a lower bound." in out

    def test_reject_writes_lineage_dossier_and_ledger(self, tmp_path):
        with _gepa_with_parents():
            _, gate, _, _ = _run_hermes(tmp_path, _CHANGED, [_report("regression", losses=1)])
        out = tmp_path / "out"
        assert gate["decision"] == "reject"
        assert (out / "lineage.json").exists()
        assert (out / "dossier.md").exists()
        assert (resolve_ledger_root(out) / LEDGER_NAME).exists()

    def test_incomplete_writes_no_lineage_dossier_or_ledger(self, tmp_path):
        with _gepa_with_parents():
            _, gate, _, _ = _run_hermes(tmp_path, _CHANGED, [_incomplete()])
        out = tmp_path / "out"
        assert gate["decision"] == "aborted"
        assert not (out / "lineage.json").exists()
        assert not (out / "dossier.md").exists()
        assert not (resolve_ledger_root(out) / LEDGER_NAME).exists()

    def test_incomplete_records_no_holdout_look(self, tmp_path):
        out = tmp_path / "output" / "prompts" / "MEMORY_GUIDANCE" / "r1"
        _, gate, _, _ = _run_hermes(tmp_path, _CHANGED, [_incomplete()], out=out)
        assert gate["decision"] == "aborted"
        assert "holdout_looks" not in gate
        assert not (tmp_path / "output" / "holdout_looks.jsonl").exists()

    def test_incomplete_never_calls_lineage_dossier_or_telemetry(self, tmp_path):
        with patch(f"{_MOD}.build_lineage") as lineage, \
                patch(f"{_MOD}.write_dossier") as dossier, \
                patch(f"{_MOD}.append_search_telemetry") as telemetry:
            _, gate, _, _ = _run_hermes(tmp_path, _CHANGED, [_incomplete()])
        assert gate["decision"] == "aborted"
        lineage.assert_not_called()
        dossier.assert_not_called()
        telemetry.assert_not_called()

    def test_unchanged_candidate_outranks_incomplete(self, tmp_path):
        _, gate, _, _ = _run_hermes(
            tmp_path, _BASELINE,
            [_report("regression", losses=1), _report("incomplete")],
            floor_text="FLOOR",
        )
        assert (gate["decision"], gate["reason"]) == ("reject", "unchanged_candidate")

    def test_floor_deploys_when_evolved_incomplete(self, tmp_path):
        _, gate, _, _ = _run_hermes(
            tmp_path, _CHANGED,
            [_report("pass", wins=1), _report("incomplete")],
            floor_text="FLOOR",
        )
        assert gate["reason"] == "floor_fallback"
        assert gate["floor_fallback"]["evolved_decision"] == "incomplete"

    def test_incomplete_floor_probe_does_not_clear(self, tmp_path):
        _, gate, _, _ = _run_hermes(
            tmp_path, _CHANGED,
            [_report("incomplete"), _report("regression", losses=1)],
            floor_text="FLOOR",
        )
        assert (gate["decision"], gate["reason"]) == ("reject", "closed_loop_gate")

    def test_incomplete_payload_shape(self, tmp_path):
        _, gate, _, _ = _run_hermes(tmp_path, _CHANGED, [_incomplete()])
        assert set(gate) >= {
            "schema_version", "artifact_type", "target_section", "decision", "reason",
            "decision_signal", "stage", "closed_loop", "run_inputs", "pr_created", "cost",
        }
        assert set(gate["closed_loop"]) >= {
            "decision", "decision_reasons", "abstained_reps", "abstained_tasks",
        }
        (tmp_path / "r").mkdir()
        _, rejected, _, _ = _run_hermes(tmp_path / "r", _CHANGED, [_report("regression", losses=1)])
        assert rejected["decision"] == "reject"
        assert "stage" not in rejected

    def test_no_abstention_payload_gains_zeroed_counts(self, tmp_path):
        _, gate, _, _ = _run_hermes(tmp_path, _CHANGED, [_report("pass", wins=1)])
        assert gate["decision"] == "deploy"
        assert "stage" not in gate
        assert gate["closed_loop"]["abstained_reps"] == {"baseline": 0, "evolved": 0}
        assert gate["closed_loop"]["abstained_tasks"] == {"baseline": [], "evolved": []}
