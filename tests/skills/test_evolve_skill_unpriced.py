"""Under a cost ceiling the skill CLI refuses unpriced remote models before any spend."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from evolution.skills.evolve_skill import main


class _Reached(Exception):
    pass


def _skill_root(tmp_path: Path) -> Path:
    root = tmp_path / "skills"
    (root / "demo-skill").mkdir(parents=True)
    (root / "demo-skill" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: a test skill\n---\n\nDo X.\n"
    )
    return root


def _invoke(tmp_path: Path, *extra: str):
    with patch("evolution.skills.evolve_skill.SyntheticDatasetBuilder",
               side_effect=_Reached()) as builder:
        res = CliRunner().invoke(main, [
            "--skill", "demo-skill", "--skill-source-dir", str(_skill_root(tmp_path)),
            "--optimizer-model", "openai/qwen3-8b", "--eval-model", "openai/qwen3-8b",
            "--no-preflight", "--output-dir", str(tmp_path / "run"), *extra,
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


def test_refusal_precedes_the_credential_probe(tmp_path):
    with patch("evolution.skills.evolve_skill._preflight_lm_credentials",
               side_effect=AssertionError("credential probe ran before the refusal")), \
         patch("evolution.skills.evolve_skill.SyntheticDatasetBuilder",
               side_effect=_Reached()) as builder:
        res = CliRunner().invoke(main, [
            "--skill", "demo-skill", "--skill-source-dir", str(_skill_root(tmp_path)),
            "--optimizer-model", "openai/qwen3-8b", "--eval-model", "openai/qwen3-8b",
            "--output-dir", str(tmp_path / "run"), "--max-total-cost-usd", "5",
        ], env={"COLUMNS": "200"})
    assert res.exit_code == 2, res.output
    assert "Unpriced model" in res.output
    builder.assert_not_called()
    assert not (tmp_path / "run" / "gate_decision.json").exists()
