"""A provider or Hermes home error keeps the optimized section and records the abort.

Drives the real ``evolve_prompt_section`` with the real Hermes/Claude sources;
only the optimizer, LM setup, judge and closed-loop validator are stubbed, and
the error is raised from the seam the run actually reaches at each stage.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from evolution.core import quality_gate
from evolution.core.hermes_home import HermesHomeError
from evolution.core.hermes_provider import HermesProviderError
from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    UnpricedModelRefused,
    _raise_if_aborted,
)
from evolution.core.pr_automation import disabled_pr_block
from evolution.prompts.evolve_prompt_section import evolve_prompt_section, main
from evolution.validation.agent_runner import AgentRateLimited
from tests.prompts.test_evolve_prompt_section import _fake_repo, _suite
from tests.prompts.test_evolve_prompt_section_unchanged import (
    _BASELINE,
    _MOD,
    _POLICY,
    _SECTION,
    TestPreflightCeilingAndGrowth as _PreflightTests,
    _FakeValidator,
    _gate,
    _raising_gepa,
    _run_claude_routing,
    _stubs,
)

CHANGED = "Save durable facts about the user, always."

_RECORD_KEYS = {
    "schema_version", "decision", "reason", "error_type", "stage", "decision_signal",
    "cost", "run_inputs", "pr_created", "artifact_type", "target_section",
    "baseline_chars", "candidate_preserved", "candidate_sha256", "judge_scores",
    "lm_integrity",
}


@pytest.fixture(autouse=True)
def _reset_ledger():
    yield
    COST_LEDGER.reset()


def _raise_hermes(
    tmp_path: Path, exc: BaseException, *, evolved: str = CHANGED, reports=None,
    floor_text: Optional[str] = None, out: Optional[Path] = None, patches: tuple = (),
    **kwargs,
):
    """Run the Hermes target, expect ``exc`` to propagate, and return the run dir."""
    repo = _fake_repo(tmp_path)
    suite = _suite(tmp_path)
    out = out if out is not None else tmp_path / "out"
    with _stubs(_SECTION, evolved, [exc] if reports is None else reports,
                floor_text=floor_text), contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        with pytest.raises(type(exc)) as ei:
            evolve_prompt_section(
                section_name=_SECTION, hermes_repo=repo, tasks_path=suite,
                output_dir=out, skip_saturation_check=True, iterations=1,
                compile_floor=floor_text is not None, **kwargs,
            )
    assert ei.value is exc
    return out


def _assert_preserved(out: Path, gate: dict, stage: str = "post_optimization") -> None:
    saved = (out / "evolved_section.txt").read_bytes()
    assert saved == CHANGED.encode()
    assert (out / "baseline_section.txt").read_bytes() == _BASELINE.encode()
    assert (gate["decision"], gate["reason"], gate["stage"]) == (
        "aborted", "provider_abort", stage,
    )
    assert gate["candidate_preserved"] is True
    assert gate["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def _assert_no_candidate(out: Path, gate: dict, stage: str) -> None:
    assert (gate["decision"], gate["reason"], gate["stage"]) == (
        "aborted", "provider_abort", stage,
    )
    assert gate["candidate_preserved"] is False
    assert "candidate_sha256" not in gate
    assert not (out / "evolved_section.txt").exists()
    assert not (out / "baseline_section.txt").exists()


def test_deploy_gate_validator_error_keeps_the_section(tmp_path):
    out = _raise_hermes(tmp_path, HermesProviderError("x"))
    _assert_preserved(out, _gate(out))


def test_floor_probe_error_keeps_the_section(tmp_path):
    out = _raise_hermes(tmp_path, HermesProviderError("x"), floor_text="FLOOR")
    _assert_preserved(out, _gate(out))
    assert len(_FakeValidator.calls) == 1


@pytest.mark.parametrize("seam", ["resolve_default_lm", "instantiate_lm"])
def test_lm_setup_error_is_recorded_before_the_search(tmp_path, seam):
    exc = HermesProviderError("x")
    out = _raise_hermes(tmp_path, exc, patches=(patch(f"{_MOD}.{seam}", side_effect=exc),))
    _assert_no_candidate(out, _gate(out), "preflight")
    assert _FakeValidator.calls == []


def test_search_error_records_the_optimization_stage(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "evolved_section.txt").write_text("STALE")
    exc = HermesProviderError("x")
    _raise_hermes(tmp_path, exc, out=out,
                  patches=(patch(f"{_MOD}.dspy.GEPA", new=_raising_gepa(exc)),))
    gate = _gate(out)
    assert (gate["reason"], gate["stage"]) == ("provider_abort", "optimization")
    assert gate["candidate_preserved"] is False
    assert "candidate_sha256" not in gate
    assert (out / "evolved_section.txt").read_bytes() == b"STALE"
    assert not (out / "baseline_section.txt").exists()


def test_record_schema_field_by_field(tmp_path):
    out = _raise_hermes(tmp_path, HermesProviderError("leaked sk-SECRET-1 in the body"))
    text = (out / "gate_decision.json").read_text()
    gate = json.loads(text)
    assert set(gate) == _RECORD_KEYS
    assert "saturation_preflight" not in gate
    assert gate["schema_version"] == "5"
    assert gate["error_type"] == "HermesProviderError"
    assert "cost" in gate and "cost_summary" not in gate
    assert gate["decision_signal"] == "closed_loop"
    assert gate["pr_created"] == disabled_pr_block()
    assert gate["artifact_type"] == "prompt_section"
    assert gate["target_section"] == _SECTION
    assert gate["baseline_chars"] == len(_BASELINE)
    assert "leaked" not in text
    assert "sk-SECRET-1" not in text


def test_record_carries_the_preflight_when_it_ran(tmp_path):
    exc = HermesProviderError("x")
    out = tmp_path / "out"
    with patch(f"{_MOD}.saturation_preflight",
               new=_PreflightTests._fake_preflight({}, 0.5)), \
            pytest.raises(HermesProviderError) as ei:
        _run_claude_routing(tmp_path, [exc], out=out, skip_saturation_check=False)
    assert ei.value is exc
    gate = _gate(out)
    assert set(gate) == _RECORD_KEYS | {"saturation_preflight"}
    assert gate["saturation_preflight"]["holdout_score"] == 0.5
    assert (gate["target_section"], gate["baseline_chars"]) == ("POLICY", len(_POLICY))
    assert gate["stage"] == "post_optimization"


def test_report_and_orchestrator_accept_the_record(tmp_path):
    from evolution.orchestrator.run import reconcile
    from generate_report import _extract_run_data

    out = _raise_hermes(tmp_path, HermesProviderError("x"))
    assert _extract_run_data(out)["decision"] == "aborted"
    assert reconcile(_gate(out), 2) == ("aborted", "aborted")


def test_gate_writer_oserror_keeps_the_provider_error(tmp_path, monkeypatch, caplog):
    def raise_oserror(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(quality_gate, "write_provider_abort", raise_oserror)
    with caplog.at_level("WARNING"):
        out = _raise_hermes(tmp_path, HermesProviderError("x"))
    assert not (out / "gate_decision.json").exists()
    assert (out / "evolved_section.txt").read_bytes() == CHANGED.encode()
    assert any(
        r.levelname == "WARNING" and "gate_decision.json" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize("failing", ["baseline_section.txt", "evolved_section.txt"])
def test_failed_candidate_save_keeps_the_provider_error(
    tmp_path, monkeypatch, caplog, failing,
):
    import evolution.prompts.evolve_prompt_section as mod

    real_write_artifact = mod.write_artifact

    def write_artifact(path: Path, text: str) -> str:
        if path.name == failing:
            raise OSError("disk full")
        return real_write_artifact(path, text)

    monkeypatch.setattr(mod, "write_artifact", write_artifact)
    with caplog.at_level("WARNING", logger=mod.logger.name):
        out = _raise_hermes(tmp_path, HermesProviderError("x"), floor_text="FLOOR")
    gate = _gate(out)
    assert (gate["decision"], gate["reason"]) == ("aborted", "provider_abort")
    assert gate["candidate_preserved"] is False
    assert "candidate_sha256" not in gate
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(failing in m and "disk full" in m for m in warnings)
    other = ({"baseline_section.txt", "evolved_section.txt"} - {failing}).pop()
    assert not any(other in m for m in warnings)


def test_handler_runs_with_the_auth_sentinel_armed(tmp_path):
    def validate(inputs):
        COST_LEDGER._set_auth_abort("auth probe")
        _raise_if_aborted()

    repo = _fake_repo(tmp_path)
    suite = _suite(tmp_path)
    out = tmp_path / "out"
    with _stubs(_SECTION, CHANGED, []), \
            patch.object(_FakeValidator, "validate", side_effect=validate), \
            pytest.raises(HermesProviderError):
        evolve_prompt_section(
            section_name=_SECTION, hermes_repo=repo, tasks_path=suite,
            output_dir=out, skip_saturation_check=True, iterations=1,
        )
    gate = _gate(out)
    _assert_preserved(out, gate)
    assert "auth probe" not in (out / "gate_decision.json").read_text()


def test_unchanged_section_writes_nothing(tmp_path):
    out = _raise_hermes(tmp_path, HermesProviderError("x"), evolved=_BASELINE,
                        floor_text="FLOOR")
    _assert_no_candidate(out, _gate(out), "post_optimization")


def test_stale_files_overwritten_only_for_a_changed_candidate(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "evolved_section.txt").write_text("STALE")
    (out / "gate_decision.json").write_text(json.dumps({"decision": "deploy"}))
    _raise_hermes(tmp_path, HermesProviderError("x"), out=out, floor_text="FLOOR")
    gate = _gate(out)
    saved = (out / "evolved_section.txt").read_bytes()
    assert b"STALE" not in saved
    _assert_preserved(out, gate)


def test_stale_file_untouched_for_an_unchanged_candidate(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "evolved_section.txt").write_text("STALE")
    _raise_hermes(tmp_path, HermesProviderError("x"), out=out, evolved=_BASELINE,
                  floor_text="FLOOR")
    gate = _gate(out)
    assert gate["stage"] == "post_optimization"
    assert gate["candidate_preserved"] is False
    assert "candidate_sha256" not in gate
    assert (out / "evolved_section.txt").read_bytes() == b"STALE"
    assert not (out / "baseline_section.txt").exists()


def test_home_error_is_covered_and_named(tmp_path):
    # HermesHomeError is a RuntimeError; provider resolution is where a run
    # meets it, and nothing there absorbs it before the run's handler.
    exc = HermesHomeError("bad profile")
    out = _raise_hermes(
        tmp_path, exc, patches=(patch(f"{_MOD}.resolve_default_lm", side_effect=exc),),
    )
    gate = _gate(out)
    assert (gate["reason"], gate["error_type"], gate["stage"]) == (
        "provider_abort", "HermesHomeError", "preflight",
    )
    assert "bad profile" not in (out / "gate_decision.json").read_text()


def test_unpriced_model_refused_in_setup_is_unrecorded(tmp_path):
    exc = UnpricedModelRefused(["m"], 5.0)
    out = _raise_hermes(
        tmp_path, exc,
        patches=(patch(f"{_MOD}.enforce_unpriced_model_policy", side_effect=exc),),
    )
    assert not (out / "gate_decision.json").exists()


def test_rate_limit_still_returns_its_own_reason(tmp_path):
    repo = _fake_repo(tmp_path)
    suite = _suite(tmp_path)
    out = tmp_path / "out"
    with _stubs(_SECTION, CHANGED, []), \
            patch(f"{_MOD}.dspy.GEPA", new=_raising_gepa(AgentRateLimited("x"))):
        result = evolve_prompt_section(
            section_name=_SECTION, hermes_repo=repo, tasks_path=suite,
            output_dir=out, skip_saturation_check=True, iterations=1,
        )
    assert result == {"decision": "aborted", "reason": "agent_rate_limited"}
    gate = _gate(out)
    assert (gate["decision"], gate["reason"]) == ("aborted", "agent_rate_limited")
    assert "error_type" not in gate


def test_cli_exits_2_with_the_panel_and_leaves_a_record(tmp_path):
    repo = _fake_repo(tmp_path)
    suite = _suite(tmp_path)
    out = tmp_path / "out"
    with _stubs(_SECTION, CHANGED, [HermesProviderError("hermes auth add x")]):
        res = CliRunner().invoke(main, [
            "--target", "hermes", "--section", _SECTION, "--hermes-repo", str(repo),
            "--tasks", str(suite), "--output-dir", str(out),
            "--skip-saturation-check", "--iterations", "1",
        ], env={"COLUMNS": "200"})
    assert res.exit_code == 2, res.output
    assert isinstance(res.exception, SystemExit)
    assert "Authentication" in res.output
    gate = _gate(out)
    assert (gate["reason"], gate["stage"]) == ("provider_abort", "post_optimization")
    assert gate["candidate_preserved"] is True
