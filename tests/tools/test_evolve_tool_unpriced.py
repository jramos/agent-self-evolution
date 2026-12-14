"""Under a cost ceiling the tool CLI refuses unpriced remote models before any spend."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from evolution.core.hermes_provider import ResolvedLM
from evolution.tools.evolve_tool import main

_UNPRICED = ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="t")


class _Reached(Exception):
    pass


def _tool_dir(tmp_path: Path) -> Path:
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    (tools_dir / "__init__.py").write_text("")
    (tools_dir / "my_tools.py").write_text(
        'WRITE_FILE_SCHEMA = {\n'
        '    "name": "write_file",\n'
        '    "description": "Write to a file.",\n'
        '    "input_schema": {"type": "object", "properties": {}},\n'
        '}\n'
    )
    return tools_dir


def _invoke(tmp_path: Path, *extra: str):
    with patch("evolution.tools.evolve_tool.resolve_default_lm", return_value=_UNPRICED), \
         patch("evolution.tools.evolve_tool.SyntheticDatasetBuilder",
               side_effect=_Reached()) as builder:
        res = CliRunner().invoke(main, [
            "--tool", "write_file", "--manifest", str(_tool_dir(tmp_path)),
            "--no-preflight", "--no-cost-suggest", "--output-dir", str(tmp_path / "run"), *extra,
        ], env={"COLUMNS": "200"})
    return res, builder


def test_unpriced_remote_model_refused_before_spend(tmp_path):
    res, builder = _invoke(tmp_path, "--max-total-cost-usd", "5")
    assert res.exit_code == 2, res.output
    assert "Unpriced model" in res.output
    assert "openai/qwen3-8b" in res.output
    assert "--allow-unpriced-models" in res.output
    builder.assert_not_called()
    assert "Run stopped: " in (tmp_path / "run" / "run.log").read_text()
    assert not (tmp_path / "run" / "gate_decision.json").exists()


def test_max_cost_usd_alias_arms_the_ceiling(tmp_path):
    res, builder = _invoke(tmp_path, "--max-cost-usd", "5")
    assert res.exit_code == 2, res.output
    assert "--allow-unpriced-models" in res.output
    builder.assert_not_called()


def test_opt_out_proceeds(tmp_path):
    res, _ = _invoke(tmp_path, "--max-total-cost-usd", "5", "--allow-unpriced-models")
    assert isinstance(res.exception, _Reached), res.output


def test_no_ceiling_proceeds(tmp_path):
    res, _ = _invoke(tmp_path)
    assert isinstance(res.exception, _Reached), res.output


def _invoke_with_preflight(tmp_path: Path, resolved: ResolvedLM, preflight, *extra: str):
    with patch("evolution.tools.evolve_tool.resolve_default_lm", return_value=resolved), \
         patch("evolution.tools.evolve_tool._preflight_lm_credentials", side_effect=preflight), \
         patch("evolution.tools.evolve_tool.SyntheticDatasetBuilder",
               side_effect=_Reached()) as builder:
        res = CliRunner().invoke(main, [
            "--tool", "write_file", "--manifest", str(_tool_dir(tmp_path)),
            "--no-cost-suggest", "--output-dir", str(tmp_path / "run"), *extra,
        ], env={"COLUMNS": "200"})
    return res, builder


def test_refusal_precedes_the_credential_probe(tmp_path):
    res, builder = _invoke_with_preflight(
        tmp_path, _UNPRICED, AssertionError("credential probe ran before the refusal"),
        "--max-total-cost-usd", "5",
    )
    assert res.exit_code == 2, res.output
    assert "Unpriced model" in res.output
    builder.assert_not_called()
    assert not (tmp_path / "run" / "gate_decision.json").exists()


def test_local_unpriced_endpoint_passes_the_real_preflight(tmp_path):
    from functools import partial

    from evolution.core.lm_timing_callback import COST_LEDGER
    from tests.conftest import _ORIGINAL_LM_APIS, _REAL_PREFLIGHT

    def mock_only(**kw):
        assert "mock_response" not in kw
        return _ORIGINAL_LM_APIS["completion"](mock_response="ok", **kw)

    local = ResolvedLM(
        model="openai/qwen3-8b",
        lm_kwargs={"api_base": "http://127.0.0.1:11434/v1", "api_key": "sk-fake"},
        source="t",
    )
    res, builder = _invoke_with_preflight(
        tmp_path, local, partial(_REAL_PREFLIGHT, completion_fn=mock_only),
        "--max-total-cost-usd", "5",
    )
    assert isinstance(res.exception, _Reached), res.output
    builder.assert_called_once()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not COST_LEDGER.summary()["by_model"]:
        time.sleep(0.02)
    assert COST_LEDGER.summary()["by_model"]["qwen3-8b"]["calls"] == 1
    assert COST_LEDGER.abort_exception() is None
