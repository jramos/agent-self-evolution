"""Tests for the attempt pass (annotation via an injected runner; no LM)."""

from pathlib import Path

from evolution.code.campaign import Skip
from evolution.code.campaign_report import OrganismResult
from evolution.monitor.attempt import attempt_candidates
from evolution.monitor.queue import build_queue
from evolution.monitor.sentinel import RepairCandidate

_C1 = RepairCandidate("tools/a.py", "tests/tools/test_a.py", "sha1", "par1",
                      "dependency_regression", "2026-06-10T00:00:00+00:00")
_C2 = RepairCandidate("tools/b.py", "tests/tools/test_b.py", "sha2", "par2",
                      "bug_fix", "2026-06-12T00:00:00+00:00")


def _payload():
    return build_queue([_C1, _C2], repo="/r", since_days=90)


class TestAttempt:
    def test_annotates_rows_with_verdicts(self):
        payload = _payload()
        canned = {
            "sha1": OrganismResult("tools/a.py", "sha1", [True, True, True]),
            "sha2": Skip("not_valid"),
        }
        attempt_candidates(Path("/r"), [_C1, _C2], payload,
                           organism_runner=lambda repo, c: canned[c.fix_sha],
                           cost_summary=lambda: {"total_usd": 0.0})
        rows = {r["fix_sha"]: r for r in payload["candidates"]}
        assert rows["sha1"]["attempt"] == {
            "status": "attempted", "correct_seeds": 3, "seeds": 3, "deploy_reachable": True,
            "gate_schema_version": "2"}
        assert rows["sha2"]["attempt"]["status"] == "not_valid"
        assert payload["cost_summary"] == {"total_usd": 0.0}

    def test_attempt_rows_record_the_gate_schema(self):
        from evolution.core.lm_timing_callback import CostCeilingExceeded

        payload = _payload()
        canned = {"sha1": OrganismResult("tools/a.py", "sha1", [True]),
                  "sha2": Skip("not_valid")}
        attempt_candidates(Path("/r"), [_C1, _C2], payload,
                           organism_runner=lambda repo, c: canned[c.fix_sha],
                           cost_summary=lambda: {})
        for row in payload["candidates"]:
            assert row["attempt"]["gate_schema_version"] == "2"

        capped = _payload()

        def runner(repo, c):
            raise CostCeilingExceeded(99.0, 1.0)

        attempt_candidates(Path("/r"), [_C1], capped, organism_runner=runner,
                           cost_summary=lambda: {})
        assert capped["candidates"][0]["attempt"]["gate_schema_version"] == "2"

    def test_cost_ceiling_stops_and_marks(self):
        from evolution.core.lm_timing_callback import CostCeilingExceeded
        payload = _payload()

        def runner(repo, c):
            raise CostCeilingExceeded(99.0, 1.0)

        attempt_candidates(Path("/r"), [_C1, _C2], payload,
                           organism_runner=runner, cost_summary=lambda: {})
        rows = {r["fix_sha"]: r for r in payload["candidates"]}
        assert rows["sha1"]["attempt"] == {
            "status": "cost_ceiling", "abort_reason": "cost_ceiling_exceeded",
            "gate_schema_version": "2"}
        assert "attempt" not in rows["sha2"]  # broke before reaching the second

    def test_unpriced_abort_marks_reason_and_model(self):
        from evolution.core.lm_timing_callback import CostCeilingExceeded
        payload = _payload()

        def runner(repo, c):
            raise CostCeilingExceeded(0.0, 1.0, reason="unpriced_model", model="qwen3-8b")

        attempt_candidates(Path("/r"), [_C1, _C2], payload,
                           organism_runner=runner, cost_summary=lambda: {})
        rows = {r["fix_sha"]: r for r in payload["candidates"]}
        assert rows["sha1"]["attempt"] == {
            "status": "cost_ceiling", "abort_reason": "unpriced_model",
            "unpriced_model": "qwen3-8b", "gate_schema_version": "2"}


def _unpriced():
    from evolution.core.hermes_provider import ResolvedLM

    return ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="t")


class TestUnpricedModelPolicy:
    def test_build_runner_refuses_unpriced_model_under_ceiling(self):
        from unittest.mock import patch

        import pytest

        from evolution.core.lm_timing_callback import UnpricedModelRefused
        from evolution.monitor.attempt import _build_runner

        with patch("evolution.core.hermes_provider.resolve_default_lm", return_value=_unpriced()), \
             pytest.raises(UnpricedModelRefused):
            _build_runner(proposer_model=None, base_python=None, seeds=1, max_rounds=1,
                          max_cost_usd=1.0)

    def _build(self, probe, **kwargs):
        from unittest.mock import patch

        from evolution.monitor.attempt import _build_runner

        with patch("evolution.core.hermes_provider.resolve_default_lm",
                   side_effect=probe.resolve):
            return _build_runner(proposer_model="openai/gpt-4.1-mini", base_python=None,
                                 seeds=1, max_rounds=1, max_cost_usd=1.0, **kwargs)

    def test_refused_model_is_never_built(self, monkeypatch):
        import pytest

        from evolution.core.lm_timing_callback import UnpricedModelRefused
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe("openai/qwen3-8b").spy_raw_lm(monkeypatch)
        with pytest.raises(UnpricedModelRefused):
            self._build(probe)
        assert probe.built == [] and probe.raw_lms == []

    def test_builds_the_proposer_through_the_factory(self):
        from evolution.core.lm_timing_callback import COST_LEDGER
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe("openai/gpt-4.1-mini")
        self._build(probe)
        assert probe.resolve_calls == [
            {"role": "optimizer", "explicit_model": "openai/gpt-4.1-mini"}]
        assert [lm.copies for lm in probe.built] == [[dict(temperature=0.7, max_tokens=32000)]]
        assert COST_LEDGER._allow_unpriced is False

    def test_opt_out_builds_the_unpriced_proposer(self):
        from evolution.core.lm_timing_callback import COST_LEDGER
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe("openai/qwen3-8b")
        self._build(probe, allow_unpriced_models=True)
        assert len(probe.built) == 1
        assert COST_LEDGER._allow_unpriced is True

    def test_attempt_unpriced_model_exits_two(self, tmp_path):
        from unittest.mock import patch

        from click.testing import CliRunner

        from evolution.monitor.__main__ import main

        with patch("evolution.monitor.__main__.scan", return_value=[_C1]), \
             patch("evolution.code.worktree.prune_orphan_worktrees", return_value=0), \
             patch("evolution.core.hermes_provider.resolve_default_lm", return_value=_unpriced()), \
             patch("evolution.monitor.attempt.run_organism") as organism:
            res = CliRunner().invoke(main, [
                "--repo", str(tmp_path), "--attempt-top", "1", "--max-cost-usd", "1",
                "--output-dir", str(tmp_path / "out"),
            ], env={"COLUMNS": "200"})
        organism.assert_not_called()
        assert res.exit_code == 2, res.output
        assert "Unpriced model" in res.output
        assert not (tmp_path / "out" / "triage_queue.json").exists()
        assert "openai/qwen3-8b" in res.output
        assert isinstance(res.exception, SystemExit)
