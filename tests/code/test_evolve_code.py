"""CLI boundaries of ``evolve_code`` (no LM, no worktree)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import litellm
import pytest
from click.testing import CliRunner

from evolution.code import worktree
from evolution.code.evolve_code import _open_pr, main
from evolution.code.repair import RepairResult, RoundRecord
from evolution.core import lm_timing_callback
from evolution.core.deploy_target import DeployTargetChanged, text_sha256
from evolution.core.hermes_provider import ResolvedLM
from evolution.core.pr_automation import PRResult
from evolution.core.quality_gate import write_gate_decision
from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    _log_litellm_cost,
    _log_litellm_failure,
)
from tests.code.conftest import make_outcomes


def test_refused_hermes_profile_exits_two_before_repair(tmp_path):
    root = Path.home() / ".hermes"
    root.mkdir(parents=True)
    (root / "active_profile").write_text("ghost")
    env = MagicMock(unsafe=True)  # the env has an assert_authoritative method
    env.run_test.return_value = worktree.TestRun(
        passed=False, output="1 failed", duration_seconds=0.1, exit_code=1,
        outcomes=make_outcomes(1, {"tests/test_t.py::test_x": "failed"}),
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
    resp = SimpleNamespace(
        model="gpt-4o-mini",
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )
    with patch("evolution.core.lm_timing_callback.litellm.completion_cost",
               return_value=usd):
        _log_litellm_cost({"model": "gpt-4o-mini"}, resp, None, None)


def _fail_with(exc: BaseException) -> None:
    _log_litellm_failure({"model": "gpt-4o-mini"}, exc, None, None)


_UNFIXED = RepairResult(fixed=False, fixed_round=None, final_source=None, rounds=[])


def _spend_two_dollars(*_args, **_kwargs):
    _spend(2.0)
    lm_timing_callback._raise_if_aborted()
    return _UNFIXED


def _run(tmp_path, fake_repair, *extra, resolved=_PRICED, gate_side_effect=_reject_gate,
         read_tool=None, resolver=None):
    env = MagicMock(unsafe=True)
    if read_tool is not None:
        env.read_tool.side_effect = read_tool
    env.run_test.return_value = worktree.TestRun(
        passed=False, output="1 failed", duration_seconds=0.1, exit_code=1,
        outcomes=make_outcomes(1, {"tests/test_t.py::test_x": "failed"}),
    )
    with patch("evolution.code.evolve_code.WorktreeEnv.create", return_value=env), \
         patch("evolution.code.evolve_code.resolve_default_lm", return_value=resolved,
               side_effect=resolver), \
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
        assert gate["schema_version"] == "2"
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
            return _UNFIXED

        run = _run(tmp_path, fake_repair)
        assert run.res.exit_code == 1, run.res.output
        assert _gate(tmp_path)["decision"] == "reject"

    def test_mid_repair_auth_failure_exits_two_without_gate(self, tmp_path):
        def fake_repair(*_args, **_kwargs):
            _fail_with(litellm.AuthenticationError(
                message="invalid api key", llm_provider="openai", model="gpt-4o-mini"))
            lm_timing_callback._raise_if_aborted()
            return _UNFIXED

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
            return _UNFIXED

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

    def test_refused_proposer_is_never_built(self, tmp_path, monkeypatch):
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe("openai/qwen3-8b").spy_raw_lm(monkeypatch)
        run = _run(tmp_path, _spend_two_dollars, "--max-cost-usd", "5", resolver=probe.resolve)
        assert run.res.exit_code == 2, run.res.output
        assert probe.built == [] and probe.raw_lms == []

    def test_proposer_builds_through_the_factory(self, tmp_path):
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe("openai/gpt-4.1-mini")
        _run(tmp_path, _spend_two_dollars, "--max-cost-usd", "5",
             "--proposer-model", "openai/gpt-4.1-mini", resolver=probe.resolve)
        assert probe.resolve_calls == [
            {"role": "optimizer", "explicit_model": "openai/gpt-4.1-mini"}]
        assert [lm.copies for lm in probe.built] == [[dict(temperature=0.7, max_tokens=32000)]]
        assert COST_LEDGER._allow_unpriced is False

    def test_a_factory_error_exits_through_the_auth_handler(self, tmp_path):
        from evolution.core.hermes_provider import HermesProviderError
        from tests.code.conftest import ProposerProbe

        probe = ProposerProbe(
            "openai/gpt-4.1-mini",
            factory_error=HermesProviderError("Nous Portal agent key mint failed"))
        run = _run(tmp_path, _spend_two_dollars, "--max-cost-usd", "5", resolver=probe.resolve)
        assert run.res.exit_code == 2, run.res.output
        out = " ".join(run.res.output.split())
        assert "Authentication:" in out and "mint failed" in out
        run.engine.assert_not_called()

    def test_opt_out_runs_unpriced_proposer(self, tmp_path):
        unpriced = ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="test")
        run = _run(tmp_path, _spend_two_dollars, "--max-cost-usd", "5",
                   "--allow-unpriced-models", resolved=unpriced)
        assert run.res.exit_code == 1, run.res.output
        gate = _gate(tmp_path)
        assert gate["decision"] == "reject"
        assert run.gate.call_args.kwargs["run_inputs"]["allow_unpriced_models"] is True


def _deploy_gate(*_args, **_kwargs):
    return SimpleNamespace(
        deploy=True, reason="ok",
        decision={"schema_version": "1", "decision": "deploy"},
    )


def _fixed_repair(*_args, **_kwargs):
    return RepairResult(fixed=True, fixed_round=1, final_source="x = 2\n", rounds=[])


def _run_pr(tmp_path, create_pr_stub, *extra):
    env = MagicMock(unsafe=True)
    env.read_tool.return_value = "x = 1\n"
    env.run_test.return_value = worktree.TestRun(
        passed=False, output="1 failed", duration_seconds=0.1, exit_code=1,
        outcomes=make_outcomes(1, {"tests/test_t.py::test_x": "failed"}),
    )
    with patch("evolution.code.evolve_code.WorktreeEnv.create", return_value=env), \
         patch("evolution.code.evolve_code.subprocess.run",
               return_value=SimpleNamespace(returncode=0, stderr="")), \
         patch("evolution.code.evolve_code.resolve_default_lm", return_value=_PRICED), \
         patch("evolution.code.evolve_code.RepairEngine") as engine, \
         patch("evolution.code.evolve_code.run_code_gate", side_effect=_deploy_gate), \
         patch("evolution.code.evolve_code.build_repair_trace"), \
         patch("evolution.code.evolve_code.write_repair_trace"), \
         patch("evolution.code.evolve_code.create_pr", side_effect=create_pr_stub) as pr:
        engine.return_value.repair.side_effect = _fixed_repair
        res = CliRunner().invoke(main, [
            "--repo", str(tmp_path), "--tool", "tools/t.py",
            "--visible-test", "tests/test_t.py", "--holdout-test", "tests/test_h.py",
            "--output-dir", str(tmp_path / "out"), *extra,
        ], env={"COLUMNS": "200"})
    return SimpleNamespace(res=res, env=env, pr=pr)


def _refusing_create_pr(**kwargs):
    try:
        kwargs["render_artifact"](b"x = 9\n")
    except DeployTargetChanged as exc:
        return PRResult(status="skipped", reason=f"base_changed: {exc}",
                        base_sha256="b" * 64, refusal=exc)
    raise AssertionError("renderer accepted a changed base")


class TestCreatePrBase:
    def test_base_changed_exits_four_and_is_recorded(self, tmp_path):
        run = _run_pr(tmp_path, _refusing_create_pr, "--create-pr")
        assert run.res.exit_code == 4, run.res.output
        gate = _gate(tmp_path)
        assert gate["pr_created"]["status"] == "skipped"
        assert gate["pr_created"]["reason"].startswith("base_changed")
        assert gate["deploy_target"]["refused"] is True
        assert gate["deploy_target"]["path"] == "tools/t.py"
        (check,) = gate["deploy_target"]["checks"]
        assert check["writer"] == "create_pr"
        assert check["against"] == "origin/main:tools/t.py"
        assert check["found_sha256"] == text_sha256("x = 9\n")
        assert check["result"] == "refused"
        assert check["reason"] == "target_changed"

    def test_base_changed_prints_the_refusal_panel(self, tmp_path):
        run = _run_pr(tmp_path, _refusing_create_pr, "--create-pr")
        assert run.res.exit_code == 4, run.res.output
        out = run.res.output
        assert "Deploy refused" in out
        assert "--create-pr refused: origin/main:tools/t.py differs from the scored" in out
        assert "Nothing was written." in out
        assert "evolved_t.py" in out
        assert "repair_trace.json" not in out  # patched out, so not on disk

    def test_renderer_hashes_the_pre_repair_file(self, tmp_path):
        seen = {}

        def stub(**kwargs):
            seen["rendered"] = kwargs["render_artifact"](b"x = 1\n")
            try:
                kwargs["render_artifact"](b"x = 9\n")
            except DeployTargetChanged:
                seen["refused"] = True
            return PRResult(status="created", url="u", base_sha256="a" * 64)

        run = _run_pr(tmp_path, stub, "--create-pr")
        assert run.res.exit_code == 0, run.res.output
        assert seen == {"rendered": b"x = 2\n", "refused": True}
        assert "allow_dirty" not in run.pr.call_args.kwargs
        gate = _gate(tmp_path)
        check = gate["deploy_target"]["checks"][0]
        assert check["writer"] == "create_pr"
        assert check["against"] == "origin/main:tools/t.py"
        assert check["result"] == "matched"

    def test_gate_written_once_after_pr(self, tmp_path):
        order = MagicMock()
        real_write = write_gate_decision

        def stub(**kwargs):
            order("create_pr")
            return PRResult(status="created", url="u", base_sha256="a" * 64)

        def write(*args, **kwargs):
            order("write_gate_decision")
            return real_write(*args, **kwargs)

        with patch("evolution.code.evolve_code.write_gate_decision", side_effect=write):
            run = _run_pr(tmp_path, stub, "--create-pr")
        assert run.res.exit_code == 0, run.res.output
        assert [c.args[0] for c in order.call_args_list] == ["create_pr", "write_gate_decision"]

    def test_pr_failing_before_the_check_records_an_error_check(self, tmp_path):
        run = _run_pr(
            tmp_path, lambda **_k: PRResult(status="failed", reason="fetch failed"),
            "--create-pr")
        assert run.res.exit_code == 5, run.res.output
        (check,) = _gate(tmp_path)["deploy_target"]["checks"]
        assert check["result"] == "error"
        assert check["reason"] == "fetch failed"

    def test_pr_failure_after_push_exits_five_with_branch_hint(self, tmp_path):
        run = _run_pr(
            tmp_path,
            lambda **_k: PRResult(
                status="failed", reason="gh pr create failed: auth",
                branch="evolve/t", commit_sha="c" * 40, pushed="yes"),
            "--create-pr")
        assert run.res.exit_code == 5, run.res.output
        flat = " ".join(
            run.res.output.replace("│", " ").replace("┃", " ").split())
        assert "PR not opened" in flat
        assert "gh pr create --head evolve/t" in flat

    def test_pr_exception_is_recorded_then_reraised(self, tmp_path):
        def boom(**_kwargs):
            raise RuntimeError("boom")

        run = _run_pr(tmp_path, boom, "--create-pr")
        assert isinstance(run.res.exception, RuntimeError)
        assert run.res.exit_code not in (0, 4, 5)
        gate = _gate(tmp_path)
        assert gate["pr_created"] == {
            "status": "failed", "reason": "RuntimeError: boom",
            "branch": None, "commit_sha": None, "url": None, "pushed": "no",
        }
        (check,) = gate["deploy_target"]["checks"]
        assert check["writer"] == "create_pr"
        assert check["result"] == "error"
        assert check["reason"] == "RuntimeError: boom"
        assert check["found_sha256"] is None

    def test_pr_created_disabled_without_flag(self, tmp_path):
        run = _run_pr(tmp_path, _refusing_create_pr)
        assert run.res.exit_code == 0, run.res.output
        gate = _gate(tmp_path)
        assert gate["pr_created"]["status"] == "disabled"
        assert "deploy_target" not in gate
        run.pr.assert_not_called()

    def test_unrelated_upstream_change_proceeds(self, tmp_path):
        import os
        import subprocess

        genv = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}

        def git(cwd, *args):
            subprocess.run(["git", "-C", str(cwd), *args], check=True,
                           capture_output=True, env=genv)

        bare, work, other = tmp_path / "r.git", tmp_path / "work", tmp_path / "other"
        subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)],
                       check=True, capture_output=True, env=genv)
        subprocess.run(["git", "clone", str(bare), str(work)],
                       check=True, capture_output=True, env=genv)
        (work / "tools").mkdir()
        (work / "tools" / "t.py").write_text("x = 1\n")
        git(work, "add", ".")
        git(work, "commit", "-m", "seed")
        git(work, "push", "origin", "HEAD:main")
        subprocess.run(["git", "clone", str(bare), str(other)],
                       check=True, capture_output=True, env=genv)
        (other / "README.md").write_text("hi\n")
        git(other, "add", ".")
        git(other, "commit", "-m", "unrelated")
        git(other, "push", "origin", "HEAD:main")
        (work / "tools" / "t.py").write_text("x = 2\n")

        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "gh":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="https://github.com/o/r/pull/1\n", stderr="")
            kwargs["env"] = genv
            return real_run(cmd, *args, **kwargs)

        env = SimpleNamespace(worktree=work)
        out = tmp_path / "out"
        out.mkdir()
        with patch("evolution.core.pr_automation.subprocess.run", side_effect=fake_run):
            result = _open_pr(env, "tools/t.py", "x = 2\n", "x = 1\n",
                              {"decision": "deploy"}, out, "main", "evolve/", False, None)
        assert result.status == "created", result.reason
        assert result.refusal is None


def _precheck(tmp_path, outcomes):
    """Run the CLI up to the visible pre-check with the base run's outcomes given."""
    env = MagicMock(unsafe=True)
    env.run_test.return_value = worktree.TestRun(
        passed=outcomes.process_exit == 0, output="", duration_seconds=0.1,
        exit_code=outcomes.process_exit, outcomes=outcomes,
    )
    with patch("evolution.code.evolve_code.WorktreeEnv.create", return_value=env), \
         patch("evolution.code.evolve_code.resolve_default_lm", return_value=_PRICED), \
         patch("evolution.code.evolve_code.RepairEngine") as engine:
        res = CliRunner().invoke(main, [
            "--repo", str(tmp_path), "--tool", "tools/t.py",
            "--visible-test", "tests/test_t.py", "--holdout-test", "tests/test_h.py",
            "--output-dir", str(tmp_path / "out"),
        ], env={"COLUMNS": "200"})
    return SimpleNamespace(res=res, env=env, engine=engine)


class TestVisiblePreCheck:
    def test_visible_failure_filtered_by_marker_is_refused(self, tmp_path):
        run = _precheck(tmp_path, make_outcomes(
            0, {"tests/test_t.py::test_ok": "passed"},
            deselected=("tests/test_t.py::test_bug",)))
        assert run.res.exit_code == 2, run.res.output
        assert "filtered" in run.res.output
        assert "tests/test_t.py::test_bug" in run.res.output
        run.engine.assert_not_called()

    def test_all_skipped_visible_test_is_refused(self, tmp_path):
        run = _precheck(tmp_path, make_outcomes(0, {"tests/test_t.py::test_x": "skipped"}))
        assert run.res.exit_code == 2, run.res.output
        assert "did not run" in run.res.output
        run.engine.assert_not_called()

    def test_a_visible_test_that_passes_has_nothing_to_repair(self, tmp_path):
        run = _precheck(tmp_path, make_outcomes(0, {"tests/test_t.py::test_x": "passed"}))
        assert run.res.exit_code == 0, run.res.output
        assert "already passes" in run.res.output
        run.engine.assert_not_called()

    def test_an_unrecorded_run_did_not_run_cleanly(self, tmp_path):
        from evolution.code.outcomes import RunOutcomes

        run = _precheck(tmp_path, RunOutcomes(recorded=False, process_exit=1))
        assert run.res.exit_code == 2, run.res.output
        assert "did not run cleanly" in run.res.output
        run.engine.assert_not_called()


def test_a_refused_repair_prints_the_refusal(tmp_path):
    refusal = "not repaired: the unrepaired test run did not report ['t.py::a']"
    refused = RepairResult(fixed=False, fixed_round=None, final_source=None,
                           rounds=[RoundRecord(round=0, proposed=False, output_tail=refusal)])

    run = _run(tmp_path, lambda *a, **k: refused)

    assert refusal in run.res.output
    assert "repair failed after" not in run.res.output


_FINAL = "def f():\n    return 1\n"


def _deploy_gate(*_args, **_kwargs):
    return SimpleNamespace(deploy=True, reason="ok",
                           decision={"decision": "deploy", "reason": "ok",
                                     "guards": {"source_unchanged": True}})


def _missing(_relpath):
    raise FileNotFoundError(_relpath)


@pytest.mark.parametrize("read_tool,exit_code,reason", [
    (lambda _relpath: _FINAL, 0, "ok"),
    (lambda _relpath: _FINAL + "# rewritten\n", 1,
     "tools/t.py changed during after full-suite benchmark"),
    (_missing, 1,
     "tools/t.py changed during after full-suite benchmark (unreadable: FileNotFoundError)"),
], ids=["unchanged", "rewritten", "deleted"])
def test_the_full_suite_benchmark_verdict_covers_the_source_it_ran(tmp_path, read_tool,
                                                                    exit_code, reason):
    fixed = RepairResult(fixed=True, fixed_round=1, final_source=_FINAL,
                         rounds=[RoundRecord(round=1, proposed=True, test_passed=True)])
    with patch("evolution.code.evolve_code.run_benchmark_hook",
               return_value={"passed": True, "exit_code": 0}):
        run = _run(tmp_path, lambda *a, **k: fixed, "--benchmark-cmd", "true",
                   gate_side_effect=_deploy_gate, read_tool=read_tool)

    assert run.res.exit_code == exit_code, run.res.output
    gate = _gate(tmp_path)
    assert gate["reason"] == reason
    if exit_code:
        assert gate["decision"] == "reject"
        assert gate["guards"]["source_unchanged"] is False
        assert gate["guards"]["source_changed_stage"] == "after full-suite benchmark"
