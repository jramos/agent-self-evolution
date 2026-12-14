"""CLI boundaries of ``evolve_code`` (no LM, no worktree)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import litellm
from click.testing import CliRunner

from evolution.code import worktree
from evolution.code.evolve_code import main
from evolution.core import lm_timing_callback
from evolution.core.hermes_provider import ResolvedLM
from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    _log_litellm_cost,
    _log_litellm_failure,
)


def test_refused_hermes_profile_exits_two_before_repair(tmp_path):
    root = Path.home() / ".hermes"
    root.mkdir(parents=True)
    (root / "active_profile").write_text("ghost")
    env = MagicMock(unsafe=True)  # the env has an assert_authoritative method
    env.run_test.return_value = worktree.TestRun(
        passed=False, output="1 failed", duration_seconds=0.1, exit_code=1
    )
    with patch("evolution.code.evolve_code.WorktreeEnv.create", return_value=env), \
         patch("evolution.code.evolve_code.RepairEngine") as engine:
        res = CliRunner().invoke(main, [
            "--repo", str(tmp_path), "--tool", "tools/t.py",
            "--visible-test", "tests/test_t.py", "--holdout-test", "tests/test_h.py",
            "--output-dir", str(tmp_path / "out"),
        ], env={"COLUMNS": "200"})
    engine.assert_not_called()
    env.destroy.assert_called_once()
    assert res.exit_code == 2, res.output
    assert "hermes profile create ghost" in res.output
    assert "Hermes home" in res.output
    assert isinstance(res.exception, SystemExit)


_PRICED = ResolvedLM(model="openai/gpt-4o-mini", lm_kwargs={}, source="test")
_REJECT = {"schema_version": "1", "decision": "reject"}


def _reject_gate(*_args, **_kwargs):
    return SimpleNamespace(deploy=False, reason="r", decision=dict(_REJECT))


def _spend(usd: float) -> None:
    resp = SimpleNamespace(model="gpt-4o-mini", usage=None)
    with patch("evolution.core.lm_timing_callback.litellm.completion_cost",
               return_value=usd):
        _log_litellm_cost({"model": "gpt-4o-mini"}, resp, None, None)


def _fail_with(exc: BaseException) -> None:
    _log_litellm_failure({"model": "gpt-4o-mini"}, exc, None, None)


def _spend_two_dollars(*_args, **_kwargs):
    _spend(2.0)
    lm_timing_callback._raise_if_aborted()
    return MagicMock()


def _run(tmp_path, fake_repair, *extra, resolved=_PRICED, gate_side_effect=_reject_gate):
    env = MagicMock(unsafe=True)
    env.run_test.return_value = worktree.TestRun(
        passed=False, output="1 failed", duration_seconds=0.1, exit_code=1
    )
    with patch("evolution.code.evolve_code.WorktreeEnv.create", return_value=env), \
         patch("evolution.code.evolve_code.resolve_default_lm", return_value=resolved), \
         patch("evolution.code.evolve_code.RepairEngine") as engine, \
         patch("evolution.code.evolve_code.run_code_gate",
               side_effect=gate_side_effect) as gate, \
         patch("evolution.code.evolve_code.build_repair_trace"), \
         patch("evolution.code.evolve_code.write_repair_trace"):
        engine.return_value.repair.side_effect = fake_repair
        res = CliRunner().invoke(main, [
            "--repo", str(tmp_path), "--tool", "tools/t.py",
            "--visible-test", "tests/test_t.py", "--holdout-test", "tests/test_h.py",
            "--output-dir", str(tmp_path / "out"), *extra,
        ], env={"COLUMNS": "200"})
    return SimpleNamespace(res=res, env=env, engine=engine, gate=gate)


def _gate(tmp_path) -> dict:
    return json.loads((tmp_path / "out" / "gate_decision.json").read_text())


class TestCostCeiling:
    def test_cost_ceiling_writes_aborted_gate(self, tmp_path):
        run = _run(tmp_path, _spend_two_dollars, "--max-cost-usd", "1.5")
        assert run.res.exit_code == 1, run.res.output
        gate = _gate(tmp_path)
        assert gate["decision"] == "aborted"
        assert gate["reason"] == "cost_ceiling_exceeded"
        assert gate["schema_version"] == "1"
        assert gate["artifact_type"] == "code"
        assert gate["target_tool"] == "tools/t.py"
        assert gate["cost_ceiling_usd"] == 1.5
        assert gate["cost_at_abort_usd"] == 2.0
        assert gate["run_inputs"]["max_cost_usd"] == 1.5
        assert gate["run_inputs"]["allow_unpriced_models"] is False
        run.env.destroy.assert_called_once()
        run.gate.assert_not_called()

    def test_ceiling_crossed_by_the_last_call_aborts_before_the_gate(self, tmp_path):
        def last_call_overruns(*_args, **_kwargs):
            _spend(2.0)
            return MagicMock(fixed=True)

        with patch("evolution.code.evolve_code._open_pr") as open_pr:
            run = _run(tmp_path, last_call_overruns, "--max-cost-usd", "1.5")
        assert run.res.exit_code == 1, run.res.output
        gate = _gate(tmp_path)
        assert gate["decision"] == "aborted"
        assert gate["reason"] == "cost_ceiling_exceeded"
        assert gate["cost_at_abort_usd"] == 2.0
        assert gate["artifact_type"] == "code"
        run.gate.assert_not_called()
        open_pr.assert_not_called()
        run.env.destroy.assert_called_once()

    def test_alias_max_total_cost_usd_arms_the_ceiling(self, tmp_path):
        run = _run(tmp_path, _spend_two_dollars, "--max-total-cost-usd", "1.5")
        assert run.res.exit_code == 1, run.res.output
        gate = _gate(tmp_path)
        assert gate["decision"] == "aborted"
        assert gate["cost_ceiling_usd"] == 1.5

    def test_no_ceiling_flag_never_aborts(self, tmp_path):
        run = _run(tmp_path, _spend_two_dollars)
        assert run.res.exit_code == 1, run.res.output
        gate = _gate(tmp_path)
        assert gate["decision"] == "reject"
        assert gate["cost_summary"]["total_cost_usd"] == 2.0
        assert run.gate.call_args.kwargs["run_inputs"]["max_cost_usd"] is None


class TestAuthAbortTiming:
    def test_stale_abort_state_is_reset_at_start(self, tmp_path):
        COST_LEDGER.set_ceiling(0.0)
        _spend(1.0)
        COST_LEDGER._set_auth_abort("stale")

        def fake_repair(*_args, **_kwargs):
            lm_timing_callback._raise_if_aborted()
            return MagicMock()

        run = _run(tmp_path, fake_repair)
        assert run.res.exit_code == 1, run.res.output
        assert _gate(tmp_path)["decision"] == "reject"

    def test_mid_repair_auth_failure_exits_two_without_gate(self, tmp_path):
        def fake_repair(*_args, **_kwargs):
            _fail_with(litellm.AuthenticationError(
                message="invalid api key", llm_provider="openai", model="gpt-4o-mini"))
            lm_timing_callback._raise_if_aborted()
            return MagicMock()

        run = _run(tmp_path, fake_repair)
        assert run.res.exit_code == 2, run.res.output
        assert "Authentication" in run.res.output
        assert not (tmp_path / "out" / "gate_decision.json").exists()
        run.env.destroy.assert_called_once()

    def test_auth_sentinel_after_last_call_does_not_change_decision(self, tmp_path):
        def late_auth_gate(*args, **kwargs):
            COST_LEDGER._set_auth_abort("late")
            return _reject_gate(*args, **kwargs)

        run = _run(tmp_path, _spend_two_dollars, gate_side_effect=late_auth_gate)
        assert run.res.exit_code == 1, run.res.output
        gate = _gate(tmp_path)
        assert gate["decision"] == "reject"
        assert gate["cost_summary"]["total_cost_usd"] == 2.0

    def test_transient_failure_attempts_do_not_abort(self, tmp_path):
        def fake_repair(*_args, **_kwargs):
            _fail_with(litellm.RateLimitError(
                message="429", llm_provider="openai", model="gpt-4o-mini"))
            _fail_with(litellm.Timeout(
                message="timed out", model="gpt-4o-mini", llm_provider="openai"))
            _fail_with(litellm.ServiceUnavailableError(
                message="503", llm_provider="openai", model="gpt-4o-mini",
                response=httpx.Response(
                    503, request=httpx.Request("POST", "https://api.openai.com/v1"))))
            lm_timing_callback._raise_if_aborted()
            return MagicMock()

        run = _run(tmp_path, fake_repair)
        assert run.res.exit_code == 1, run.res.output
        gate = _gate(tmp_path)
        assert gate["decision"] == "reject"
        assert gate["cost_summary"]["total_cost_usd"] == 0.0
        assert COST_LEDGER.get_auth_abort_message() is None


class TestUnpricedProposer:
    def test_unpriced_remote_proposer_refused_before_repair(self, tmp_path):
        unpriced = ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="test")
        run = _run(tmp_path, _spend_two_dollars, "--max-cost-usd", "5", resolved=unpriced)
        assert run.res.exit_code == 2, run.res.output
        assert "--allow-unpriced-models" in run.res.output
        run.engine.assert_not_called()
        run.env.destroy.assert_called_once()
        assert not (tmp_path / "out" / "gate_decision.json").exists()

    def test_opt_out_runs_unpriced_proposer(self, tmp_path):
        unpriced = ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="test")
        run = _run(tmp_path, _spend_two_dollars, "--max-cost-usd", "5",
                   "--allow-unpriced-models", resolved=unpriced)
        assert run.res.exit_code == 1, run.res.output
        gate = _gate(tmp_path)
        assert gate["decision"] == "reject"
        assert run.gate.call_args.kwargs["run_inputs"]["allow_unpriced_models"] is True
