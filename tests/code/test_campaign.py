"""Tests for the campaign orchestration (no LM, no worktrees).

Uses the ``organism_runner`` / ``candidates`` injection seams to exercise the
ledger, resume, stratification, and futility-stop logic deterministically.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from evolution.code import campaign as camp
from evolution.code.campaign import (
    LedgerSchemaMismatch,
    Skip,
    check_ledger_schema,
    main,
    run_campaign,
)
from evolution.code.campaign_report import OrganismResult
from evolution.code.harvest import Candidate, stratify
from tests.code.conftest import make_outcomes


def _cands(n, tool="tools/t.py"):
    return [Candidate(tool, "tests/tools/test_t.py", f"sha{i:03d}", f"par{i:03d}")
            for i in range(n)]


class TestStratify:
    def test_interleaves_and_caps_per_tool(self):
        cands = ([Candidate("tools/a.py", "t", f"a{i}", f"pa{i}") for i in range(5)]
                 + [Candidate("tools/b.py", "t", f"b{i}", f"pb{i}") for i in range(5)])
        out = stratify(cands, max_per_tool=2)
        assert len(out) == 4  # 2 per tool
        tools = [c.tool_path for c in out]
        assert tools.count("tools/a.py") == 2 and tools.count("tools/b.py") == 2
        # interleaved, not grouped
        assert tools[0] != tools[1]


class TestCampaignOrchestration:
    def test_ledger_written_and_report_built(self, tmp_path):
        cands = _cands(4)
        # 3 deploy-reachable, 1 not-valid (None).
        canned = {
            "sha000": OrganismResult("tools/t.py", "sha000", [True, True, True]),
            "sha001": OrganismResult("tools/t.py", "sha001", [True, True, False]),
            "sha002": None,
            "sha003": OrganismResult("tools/t.py", "sha003", [True, True, True]),
        }
        rep = run_campaign(
            Path("/unused"), output_dir=tmp_path, max_organisms=10, stages=(),
            candidates=cands, organism_runner=lambda c: canned[c.fix_sha])
        assert rep["n_organisms"] == 3
        assert rep["deploy_reachable"]["k"] == 3
        rows = [json.loads(l) for l in (tmp_path / "campaign_ledger.jsonl").read_text().splitlines()]
        assert any(r.get("status") == "not_valid" and r["fix_sha"] == "sha002" for r in rows)
        assert sum(1 for r in rows if r.get("status") == "organism") == 3

    def test_skip_reasons_recorded(self, tmp_path):
        cands = _cands(3)
        canned = {
            "sha000": OrganismResult("tools/t.py", "sha000", [True, True, True]),
            "sha001": Skip("too_large"),
            "sha002": Skip("not_valid"),
        }
        rep = run_campaign(Path("/u"), output_dir=tmp_path, max_organisms=10, stages=(),
                           candidates=cands, organism_runner=lambda c: canned[c.fix_sha])
        assert rep["n_organisms"] == 1
        rows = [json.loads(l) for l in (tmp_path / "campaign_ledger.jsonl").read_text().splitlines()]
        statuses = {r["fix_sha"]: r["status"] for r in rows}
        assert statuses["sha001"] == "too_large"
        assert statuses["sha002"] == "not_valid"

    def test_resume_skips_done(self, tmp_path):
        cands = _cands(4)
        canned = {c.fix_sha: OrganismResult("tools/t.py", c.fix_sha, [True, True, True])
                  for c in cands}
        seen: list[str] = []

        def runner(c):
            seen.append(c.fix_sha)
            return canned[c.fix_sha]

        run_campaign(Path("/u"), output_dir=tmp_path, max_organisms=10, stages=(),
                     candidates=cands[:2], organism_runner=runner)
        first = list(seen)
        run_campaign(Path("/u"), output_dir=tmp_path, max_organisms=10, stages=(),
                     candidates=cands, organism_runner=runner)
        # second run only processes the 2 new candidates, not the 2 already done.
        assert first == ["sha000", "sha001"]
        assert seen[2:] == ["sha002", "sha003"]

    def test_futility_stop_at_stage(self, tmp_path):
        cands = _cands(20)
        # every organism fails → deploy-reachable 0 → Wilson-lower 0 < 0.10.
        rep = run_campaign(
            Path("/u"), output_dir=tmp_path, max_organisms=20, stages=(4,),
            candidates=cands,
            organism_runner=lambda c: OrganismResult("tools/t.py", c.fix_sha, [False, False, False]))
        assert rep["n_organisms"] == 4  # stopped at the stage-4 futility boundary
        assert rep["verdict"] == "BELOW_KILL_LINE"

    def test_cost_abort_reports_its_reason(self, tmp_path):
        from evolution.core.lm_timing_callback import CostCeilingExceeded

        def overrun(c):
            raise CostCeilingExceeded(6.0, 5.0)

        rep = run_campaign(Path("/u"), output_dir=tmp_path / "a", max_organisms=10,
                           stages=(), candidates=_cands(2), organism_runner=overrun)
        assert rep["aborted_on_cost"] is True
        assert rep["abort_reason"] == "cost_ceiling_exceeded"
        assert "unpriced_model" not in rep

    def test_unpriced_abort_names_the_model(self, tmp_path, capsys):
        from evolution.core.lm_timing_callback import CostCeilingExceeded

        def unpriced(c):
            raise CostCeilingExceeded(0.0, 5.0, reason="unpriced_model", model="qwen3-8b")

        rep = run_campaign(Path("/u"), output_dir=tmp_path, max_organisms=10, stages=(),
                           candidates=_cands(2), organism_runner=unpriced)
        assert rep["aborted_on_cost"] is True
        assert rep["abort_reason"] == "unpriced_model"
        assert rep["unpriced_model"] == "qwen3-8b"
        saved = json.loads((tmp_path / "campaign_report.json").read_text())
        assert saved["abort_reason"] == "unpriced_model"
        assert saved["unpriced_model"] == "qwen3-8b"


class TestRunOrganism:
    """Organism setup and gating, with the worktree and git replaced."""

    _C = Candidate("tools/t.py", "tests/tools/test_t.py", "f" * 40, "p" * 40)

    def _run(self, monkeypatch, established, gate=None):
        class _Env:
            def assert_authoritative(self, *a, **k): ...
            def destroy(self): ...
            def write_tool(self, *a, **k): ...

        class _Engine:
            def repair(self, *a, **k):
                return object()

        monkeypatch.setattr(camp, "_git_show", lambda *a, **k: "def add(a, b): return a\n")
        monkeypatch.setattr(camp.WorktreeEnv, "create",
                            classmethod(lambda cls, *a, **k: _Env()))
        monkeypatch.setattr(camp, "establish_organism", lambda *a, **k: established)
        if gate is not None:
            monkeypatch.setattr(camp, "run_code_oracle_gate", gate)
        return camp.run_organism(Path("/repo"), self._C, _Engine(), seeds=1,
                                 base_python=None)

    def test_organism_whose_bug_tests_the_oracle_never_passes_is_not_valid(self, monkeypatch):
        oracle = make_outcomes(0, {"t::a": "skipped"})

        assert self._run(monkeypatch, ((), oracle)) == Skip("not_valid")

    def test_oracle_outcomes_reach_the_gate(self, monkeypatch):
        oracle = make_outcomes(0, {"t::a": "passed"})
        seen = []

        def gate(env, **kw):
            seen.append(kw)
            return SimpleNamespace(deploy=True)

        result = self._run(monkeypatch, (("t::a",), oracle), gate=gate)

        assert result.seeds == [True]
        assert seen[0]["oracle_outcomes"] is oracle
        assert seen[0]["bug_tests"] == ("t::a",)
        assert "oracle_failures" not in seen[0]


class TestLedgerSchema:
    def _legacy(self, out):
        out.mkdir(parents=True, exist_ok=True)
        (out / "campaign_ledger.jsonl").write_text(json.dumps(
            {"fix_sha": "sha000", "tool": "tools/t.py", "status": "not_valid"}) + "\n")

    def test_rows_carry_the_gate_schema_version(self, tmp_path):
        canned = {
            "sha000": OrganismResult("tools/t.py", "sha000", [True, True, True]),
            "sha001": Skip("not_valid"),
        }
        run_campaign(Path("/unused"), output_dir=tmp_path, stages=(),
                     candidates=_cands(2), organism_runner=lambda c: canned[c.fix_sha])
        rows = [json.loads(l) for l in
                (tmp_path / "campaign_ledger.jsonl").read_text().splitlines()]
        assert len(rows) == 2
        assert all(r["gate_schema_version"] == "2" for r in rows)

    def test_legacy_ledger_is_refused(self, tmp_path):
        import pytest

        self._legacy(tmp_path)
        calls = []
        with pytest.raises(LedgerSchemaMismatch, match="gate schema 1"):
            run_campaign(Path("/unused"), output_dir=tmp_path, stages=(),
                         candidates=_cands(2),
                         organism_runner=lambda c: calls.append(c))
        assert calls == []

    def test_same_version_ledger_resumes(self, tmp_path):
        calls = []

        def runner(c):
            calls.append(c.fix_sha)
            return Skip("not_valid")

        for _ in range(2):
            run_campaign(Path("/unused"), output_dir=tmp_path, stages=(),
                         candidates=_cands(1), organism_runner=runner)
        assert calls == ["sha000"]

    def test_swebench_style_call_over_legacy_ledger_is_refused(self, tmp_path):
        import pytest

        self._legacy(tmp_path)
        with pytest.raises(LedgerSchemaMismatch):
            run_campaign(tmp_path, output_dir=tmp_path, candidates=_cands(1),
                         organism_runner=lambda c: Skip("not_valid"))

    def _ledger(self, out, *lines):
        out.mkdir(parents=True, exist_ok=True)
        (out / "campaign_ledger.jsonl").write_text("\n".join(lines) + "\n")

    _ROW = json.dumps({"fix_sha": "sha000", "tool": "tools/t.py", "status": "not_valid",
                       "gate_schema_version": "2"})

    def test_a_legacy_row_after_a_versioned_one_is_refused(self, tmp_path):
        self._ledger(tmp_path, self._ROW, json.dumps(
            {"fix_sha": "sha001", "tool": "tools/t.py", "status": "not_valid"}))
        with pytest.raises(LedgerSchemaMismatch, match="gate schema 1"):
            check_ledger_schema(tmp_path)

    @pytest.mark.parametrize("bad", ['{"fix_sha": "sha001"', "[1, 2]", '"row"'],
                             ids=["torn", "array", "string"])
    def test_an_unreadable_row_is_refused_by_line(self, tmp_path, bad):
        self._ledger(tmp_path, self._ROW, bad)
        with pytest.raises(LedgerSchemaMismatch,
                           match="line 2 is unreadable.*start a new --output-dir"):
            check_ledger_schema(tmp_path)

    def test_blank_lines_are_skipped_and_the_ledger_resumes(self, tmp_path):
        self._ledger(tmp_path, "", self._ROW, "   ")
        calls = []

        run_campaign(Path("/unused"), output_dir=tmp_path, stages=(), candidates=_cands(1),
                     organism_runner=lambda c: calls.append(c))

        assert calls == []

    def test_a_numeric_version_matches_its_string(self, tmp_path):
        self._ledger(tmp_path, json.dumps({"fix_sha": "sha000", "tool": "tools/t.py",
                                           "status": "not_valid", "gate_schema_version": 2}))
        check_ledger_schema(tmp_path)


class TestCampaignCli:
    def test_legacy_ledger_exits_two_before_any_model(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        (out / "campaign_ledger.jsonl").write_text(json.dumps(
            {"fix_sha": "sha000", "tool": "tools/t.py", "status": "not_valid"}) + "\n")
        with patch("evolution.code.campaign.resolve_default_lm") as lm, \
             patch("evolution.code.campaign.run_campaign") as campaign:
            res = CliRunner().invoke(main, [
                "--repo", str(tmp_path), "--output-dir", str(out),
            ], env={"COLUMNS": "200"})
        lm.assert_not_called()
        campaign.assert_not_called()
        assert res.exit_code == 2, res.output
        assert "gate schema 1" in " ".join(res.output.split())

    def test_refused_hermes_profile_exits_two_before_harvest(self, tmp_path):
        root = Path.home() / ".hermes"
        root.mkdir(parents=True)
        (root / "active_profile").write_text("ghost")
        with patch("evolution.code.campaign.harvest_candidates") as harvest:
            res = CliRunner().invoke(main, [
                "--repo", str(tmp_path), "--output-dir", str(tmp_path / "out"),
            ], env={"COLUMNS": "200"})
        harvest.assert_not_called()
        assert res.exit_code == 2, res.output
        assert "hermes profile create ghost" in res.output
        assert "Hermes home" in res.output
        assert isinstance(res.exception, SystemExit)


class TestUnpricedModelPolicy:
    def _run(self, tmp_path, model="openai/qwen3-8b", monkeypatch=None, **kwargs):
        from tests.code.conftest import ProposerProbe

        self.probe = ProposerProbe(model)
        if monkeypatch is not None:
            self.probe.spy_raw_lm(monkeypatch)
        with patch("evolution.code.campaign.resolve_default_lm", side_effect=self.probe.resolve), \
             patch("evolution.code.campaign.prune_orphan_worktrees", return_value=0), \
             patch("evolution.code.campaign.harvest_candidates", return_value=[]):
            return run_campaign(tmp_path, output_dir=tmp_path / "out", max_cost_usd=5.0,
                                **kwargs)

    def test_refused_under_ceiling(self, tmp_path, monkeypatch):
        from evolution.core.lm_timing_callback import UnpricedModelRefused

        with pytest.raises(UnpricedModelRefused):
            self._run(tmp_path, monkeypatch=monkeypatch)
        assert not (tmp_path / "out" / "campaign_report.json").exists()
        assert self.probe.built == [] and self.probe.raw_lms == []

    def test_priced_proposer_builds_through_the_factory(self, tmp_path):
        from evolution.core.lm_timing_callback import COST_LEDGER

        self._run(tmp_path, model="openai/gpt-4.1-mini", proposer_model="openai/gpt-4.1-mini")
        assert self.probe.resolve_calls == [
            {"role": "optimizer", "explicit_model": "openai/gpt-4.1-mini"}]
        assert [lm.copies for lm in self.probe.built] == [
            [dict(temperature=0.7, max_tokens=32000)]]
        assert COST_LEDGER._allow_unpriced is False

    def test_a_factory_error_exits_two_from_the_cli(self, tmp_path):
        from evolution.core.hermes_provider import HermesProviderError
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe(
            "openai/gpt-4.1-mini",
            factory_error=HermesProviderError("Nous Portal agent key mint failed"))
        with patch("evolution.code.campaign.resolve_default_lm", side_effect=probe.resolve), \
             patch("evolution.code.campaign.prune_orphan_worktrees", return_value=0), \
             patch("evolution.code.campaign.harvest_candidates") as harvest:
            res = CliRunner().invoke(main, ["--repo", str(tmp_path), "--max-cost-usd", "5",
                                            "--output-dir", str(tmp_path / "out")])
        assert res.exit_code == 2, res.output
        out = " ".join(res.output.split())
        assert "Authentication:" in out and "mint failed" in out
        harvest.assert_not_called()

    def test_opt_out_runs(self, tmp_path):
        report = self._run(tmp_path, allow_unpriced_models=True)
        assert report["n_organisms"] == 0

    def test_cli_refusal_exits_two(self, tmp_path):
        from evolution.core.hermes_provider import ResolvedLM

        unpriced = ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="t")
        with patch("evolution.code.campaign.resolve_default_lm", return_value=unpriced), \
             patch("evolution.code.campaign.prune_orphan_worktrees", return_value=0), \
             patch("evolution.code.campaign.harvest_candidates") as harvest:
            res = CliRunner().invoke(main, [
                "--repo", str(tmp_path), "--output-dir", str(tmp_path / "out"),
                "--max-cost-usd", "5",
            ], env={"COLUMNS": "200"})
        harvest.assert_not_called()
        assert res.exit_code == 2, res.output
        assert "Unpriced model" in res.output
        assert "--allow-unpriced-models" in res.output
        assert isinstance(res.exception, SystemExit)
        assert not (tmp_path / "out" / "campaign_report.json").exists()
