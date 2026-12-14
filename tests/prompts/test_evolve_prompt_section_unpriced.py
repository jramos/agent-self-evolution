"""Under its default cost ceiling the prompt-section CLI refuses unpriced remote
models before any agent run, exempts local endpoints, and labels a mid-run
unpriced abort as such."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from evolution.core.hermes_provider import ResolvedLM
from evolution.core.lm_timing_callback import CostCeilingExceeded
from evolution.prompts.evolve_prompt_section import evolve_prompt_section, main
from tests.prompts.test_evolve_prompt_section import _fake_repo, _suite
from tests.prompts.test_evolve_prompt_section_unchanged import (
    _BASELINE,
    _MOD,
    _SECTION,
    _raising_gepa,
    _stubs,
)


class _Reached(Exception):
    pass


def _invoke(tmp_path: Path, resolved: ResolvedLM, *extra: str):
    tmp_path.mkdir(exist_ok=True)
    repo = _fake_repo(tmp_path)
    suite = _suite(tmp_path)
    with patch(f"{_MOD}.resolve_default_lm", return_value=resolved), \
         patch(f"{_MOD}.instantiate_lm", side_effect=_Reached()), \
         patch("evolution.validation.hermes_runner.HermesAgentRunner.run",
               side_effect=AssertionError("agent ran")) as agent:
        res = CliRunner().invoke(main, [
            "--target", "hermes", "--section", _SECTION, "--hermes-repo", str(repo),
            "--tasks", str(suite), "--output-dir", str(tmp_path / "out"), *extra,
        ], env={"COLUMNS": "200"})
    return res, agent


def _assert_refused(res, agent, model: str, out: Path) -> None:
    assert res.exit_code == 2, res.output
    assert not (out / "gate_decision.json").exists()
    assert model in res.output
    assert "$150.0000 cost ceiling" in res.output
    assert "--allow-unpriced-models" in res.output
    assert isinstance(res.exception, SystemExit)
    agent.assert_not_called()


def test_remote_unpriced_custom_provider_fails_actionably(tmp_path):
    resolved = ResolvedLM(model="openai/qwen3-8b",
                          lm_kwargs={"api_base": "https://gw.example.com/v1"},
                          source="hermes-config:custom")
    res, agent = _invoke(tmp_path, resolved)
    _assert_refused(res, agent, "openai/qwen3-8b", tmp_path / "out")


def test_nous_portal_needs_opt_out(tmp_path):
    resolved = ResolvedLM(model="openai/Hermes-4-405B", lm_kwargs={},
                          source="hermes-config:nous",
                          endpoint="https://inference-api.nousresearch.com/v1")
    res, agent = _invoke(tmp_path / "refused", resolved)
    _assert_refused(res, agent, "openai/Hermes-4-405B", tmp_path / "refused" / "out")
    res, _ = _invoke(tmp_path / "allowed", resolved, "--allow-unpriced-models")
    assert isinstance(res.exception, _Reached), res.output


def test_local_judge_needs_no_flag(tmp_path):
    resolved = ResolvedLM(model="openai/qwen3-8b",
                          lm_kwargs={"api_base": "http://127.0.0.1:11434/v1"}, source="t")
    res, _ = _invoke(tmp_path, resolved)
    assert isinstance(res.exception, _Reached), res.output


def test_local_factory_endpoint_needs_no_flag(tmp_path):
    resolved = ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="t",
                          endpoint="http://127.0.0.1:8080/v1")
    res, _ = _invoke(tmp_path, resolved)
    assert isinstance(res.exception, _Reached), res.output


def test_mid_run_unpriced_abort_is_labeled_unpriced(tmp_path):
    repo = _fake_repo(tmp_path)
    out = tmp_path / "out"
    exc = CostCeilingExceeded(0.0, 150.0, reason="unpriced_model", model="qwen3-8b")
    with _stubs(_SECTION, _BASELINE, []), patch(f"{_MOD}.dspy.GEPA", new=_raising_gepa(exc)):
        result = evolve_prompt_section(
            section_name=_SECTION, hermes_repo=repo, tasks_path=_suite(tmp_path),
            output_dir=out, skip_saturation_check=True, iterations=1,
        )
    gate = json.loads((out / "gate_decision.json").read_text())
    assert result == {"decision": "aborted", "reason": "unpriced_model"}
    assert gate["reason"] == "unpriced_model"
    assert gate["unpriced_model"] == "qwen3-8b"


def test_max_total_cost_usd_alias_arms_the_ceiling(tmp_path):
    resolved = ResolvedLM(model="openai/qwen3-8b",
                          lm_kwargs={"api_base": "https://gw.example.com/v1"},
                          source="hermes-config:custom")
    res, agent = _invoke(tmp_path, resolved, "--max-total-cost-usd", "5")
    assert res.exit_code == 2, res.output
    assert "$5.0000 cost ceiling" in res.output
    assert "--allow-unpriced-models" in res.output
    agent.assert_not_called()
