"""--target {hermes,claude} wiring for evolve_prompt_section (no LM/agent calls)."""
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from evolution.core.hermes_home import HermesHomeError
from evolution.prompts.backend import build_backend
from evolution.prompts.evolve_prompt_section import main

_SUITE = (
    '{"task_id":"a","expected_action":"convention","required_cmd_substr":["bin/check"],'
    '"forbidden_cmd_substr":["pytest"],"user_message":"run tests","fixture_setup":{}}\n'
    '{"task_id":"b","expected_action":"convention","required_cmd_substr":["bin/run"],'
    '"forbidden_cmd_substr":["python app.py"],"user_message":"run app","fixture_setup":{}}\n'
)


def test_claude_target_dry_run_seeds_from_region(tmp_path):
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text(
        "# Project\n<!-- evolve:CONV start -->\nseed conventions\n<!-- evolve:CONV end -->\n"
    )
    suite = tmp_path / "s.jsonl"
    suite.write_text(_SUITE)
    res = CliRunner().invoke(main, [
        "--target", "claude", "--section", "CONV", "--claude-md", str(claude_md),
        "--tasks", str(suite), "--dry-run", "--output-dir", str(tmp_path / "out"),
    ])
    assert res.exit_code == 0, res.output
    assert "Target: claude" in res.output


def test_claude_target_requires_claude_md(tmp_path):
    suite = tmp_path / "s.jsonl"
    suite.write_text(_SUITE)
    res = CliRunner().invoke(main, [
        "--target", "claude", "--section", "CONV",
        "--tasks", str(suite), "--dry-run", "--output-dir", str(tmp_path / "out"),
    ])
    assert res.exit_code != 0  # missing --claude-md


def test_hermes_target_still_requires_hermes_repo(tmp_path):
    suite = tmp_path / "s.jsonl"
    suite.write_text(_SUITE)
    res = CliRunner().invoke(main, [
        "--target", "hermes", "--section", "X",
        "--tasks", str(suite), "--dry-run", "--output-dir", str(tmp_path / "out"),
    ])
    assert res.exit_code != 0  # missing --hermes-repo


def _hermes_repo(tmp_path: Path) -> Path:
    (tmp_path / "repo" / "agent").mkdir(parents=True)
    (tmp_path / "repo" / "agent" / "prompt_builder.py").write_text('X = "baseline text"\n')
    return tmp_path / "repo"


def _activate(name: str) -> None:
    root = Path.home() / ".hermes"
    root.mkdir(parents=True, exist_ok=True)
    (root / "active_profile").write_text(name)


@pytest.mark.parametrize(
    "profile, expected",
    [("ghost", "hermes profile create ghost"), ("Bad Name!", "[a-z0-9][a-z0-9_-]{0,63}")],
)
def test_prompt_section_refused_profile_exits_two(tmp_path, profile, expected):
    _activate(profile)
    repo = _hermes_repo(tmp_path)
    suite = tmp_path / "s.jsonl"
    suite.write_text(_SUITE)
    res = CliRunner().invoke(main, [
        "--target", "hermes", "--section", "X", "--hermes-repo", str(repo),
        "--tasks", str(suite), "--dry-run", "--output-dir", str(tmp_path / "out"),
    ], env={"COLUMNS": "200"})
    assert res.exit_code == 2, res.output
    assert expected in res.output
    assert "Hermes home" in res.output
    assert isinstance(res.exception, SystemExit)


def test_claude_target_refused_profile_exits_two_before_any_lm(tmp_path):
    _activate("ghost")
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text(
        "# Project\n<!-- evolve:CONV start -->\nseed conventions\n<!-- evolve:CONV end -->\n"
    )
    suite = tmp_path / "s.jsonl"
    suite.write_text(_SUITE)
    unreachable = AssertionError("reached past the Hermes-home refusal")
    with patch("evolution.prompts.evolve_prompt_section.dspy.GEPA", side_effect=unreachable) as gepa, \
         patch("evolution.prompts.evolve_prompt_section.instantiate_lm",
               side_effect=unreachable) as instantiate, \
         patch("evolution.validation.claude_runner.ClaudeCodeAgentRunner.run",
               side_effect=unreachable) as agent:
        res = CliRunner().invoke(main, [
            "--target", "claude", "--section", "CONV", "--claude-md", str(claude_md),
            "--tasks", str(suite), "--output-dir", str(tmp_path / "out"),
        ], env={"COLUMNS": "200"})
    gepa.assert_not_called()
    instantiate.assert_not_called()
    agent.assert_not_called()
    assert res.exit_code == 2, res.output
    assert "hermes profile create ghost" in res.output
    assert "Hermes home" in res.output
    assert isinstance(res.exception, SystemExit)


def test_hermes_backend_refuses_dangling_profile(tmp_path):
    root = Path.home() / ".hermes"
    root.mkdir(parents=True, exist_ok=True)
    (root / "active_profile").write_text("ghost")
    with pytest.raises(HermesHomeError):
        build_backend(
            "hermes", section_name="X", hermes_repo=_hermes_repo(tmp_path), claude_md=None,
            output_dir=tmp_path, agent_model=None, task_timeout_seconds=None,
            baseline_override_file=None,
        )


_ROUTING_SUITE = (
    '{"task_id":"a","expected_action":"skill_select","acceptable_skills":["x"],'
    '"user_message":"plan a feature"%s}\n'
    '{"task_id":"b","expected_action":"skill_select","acceptable_skills":[],'
    '"user_message":"hello"%s}\n'
)


def _routing_setup(tmp_path, row_catalog=None):
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text(
        "# Project\n<!-- evolve:POLICY start -->\nuse skills\n<!-- evolve:POLICY end -->\n"
    )
    extra = f',"skills_src":"{row_catalog}"' if row_catalog else ""
    suite = tmp_path / "s.jsonl"
    suite.write_text(_ROUTING_SUITE % (extra, extra))
    return claude_md, suite


def _catalog(tmp_path):
    cat = tmp_path / "catalog"
    (cat / "x").mkdir(parents=True)
    (cat / "x" / "SKILL.md").write_text("---\nname: x\ndescription: d\n---\nbody\n")
    return cat


def _invoke(tmp_path, claude_md, suite, *extra, target="claude"):
    args = ["--target", target, "--section", "POLICY", "--tasks", str(suite), "--dry-run",
            "--output-dir", str(tmp_path / "out")]
    if target == "claude":
        args += ["--claude-md", str(claude_md)]
    else:
        args += ["--hermes-repo", str(tmp_path)]
    return CliRunner().invoke(main, args + list(extra))


def test_skills_src_missing_dir_is_usage_error(tmp_path):
    claude_md, suite = _routing_setup(tmp_path)
    res = _invoke(tmp_path, claude_md, suite, "--skills-src", str(tmp_path / "nope"))
    assert res.exit_code == 2, res.output


def test_skills_src_without_skill_md_is_usage_error(tmp_path):
    claude_md, suite = _routing_setup(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    res = _invoke(tmp_path, claude_md, suite, "--skills-src", str(empty))
    assert res.exit_code == 2, res.output
    assert "SKILL.md" in res.output


def test_allowed_tools_empty_item_is_usage_error(tmp_path):
    claude_md, suite = _routing_setup(tmp_path)
    res = _invoke(tmp_path, claude_md, suite, "--agent-tools", "Read,,Skill")
    assert res.exit_code == 2, res.output


@pytest.mark.parametrize("flag", ["--skills-src", "--agent-tools"])
def test_hermes_target_with_routing_flags_is_usage_error(tmp_path, flag):
    claude_md, suite = _routing_setup(tmp_path)
    value = str(_catalog(tmp_path)) if flag == "--skills-src" else "Skill"
    res = _invoke(tmp_path, claude_md, suite, flag, value, target="hermes")
    assert res.exit_code == 2, res.output
    assert "--target claude" in res.output


def test_flags_reach_backend(tmp_path, monkeypatch):
    import evolution.prompts.evolve_prompt_section as eps

    seen = {}

    class _Stop(Exception):
        pass

    def fake_build_backend(target, **kwargs):
        seen.update(kwargs)
        raise _Stop()

    monkeypatch.setattr(eps, "build_backend", fake_build_backend)
    claude_md, suite = _routing_setup(tmp_path)
    cat = _catalog(tmp_path)
    res = _invoke(tmp_path, claude_md, suite, "--skills-src", str(cat),
                  "--agent-tools", "Skill")
    assert isinstance(res.exception, _Stop)
    assert seen["skills_src"] == cat
    assert seen["tools"] == ["Skill"]


def test_skill_select_row_without_catalog_fails_before_spend(tmp_path):
    from evolution.prompts.evolve_prompt_section import evolve_prompt_section

    claude_md, suite = _routing_setup(tmp_path)
    with pytest.raises(ValueError, match="skill catalog"):
        evolve_prompt_section("POLICY", None, suite, target="claude", claude_md=claude_md,
                              dry_run=True, output_dir=tmp_path / "out")


def test_row_catalog_without_skill_md_fails_before_spend(tmp_path):
    from evolution.prompts.evolve_prompt_section import evolve_prompt_section

    (tmp_path / "rowcat").mkdir()
    claude_md, suite = _routing_setup(tmp_path, row_catalog="rowcat")
    with pytest.raises(ValueError, match="SKILL.md"):
        evolve_prompt_section("POLICY", None, suite, target="claude", claude_md=claude_md,
                              dry_run=True, output_dir=tmp_path / "out")


def test_routing_suite_with_catalog_dry_runs(tmp_path):
    claude_md, suite = _routing_setup(tmp_path)
    res = _invoke(tmp_path, claude_md, suite, "--skills-src", str(_catalog(tmp_path)),
                  "--agent-tools", "Skill")
    assert res.exit_code == 0, res.output


_PINNED_SUITE = (
    '{"task_id":"a","expected_action":"convention","required_cmd_substr":["bin/check"],'
    '"user_message":"run tests","split":"train"}\n'
    '{"task_id":"b","expected_action":"convention","required_cmd_substr":["bin/run"],'
    '"user_message":"run app","split":"holdout"}\n'
)


def _pinned_dry_run(tmp_path, *extra):
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("<!-- evolve:CONV start -->\nseed\n<!-- evolve:CONV end -->\n")
    suite = tmp_path / "pinned.jsonl"
    suite.write_text(_PINNED_SUITE)
    return CliRunner().invoke(main, [
        "--target", "claude", "--section", "CONV", "--claude-md", str(claude_md),
        "--tasks", str(suite), "--dry-run", "--output-dir", str(tmp_path / "out"), *extra,
    ])


def test_pinned_suite_ignores_explicit_ratio_with_notice(tmp_path):
    res = _pinned_dry_run(tmp_path, "--holdout-ratio", "0.5")
    assert res.exit_code == 0, res.output
    assert "pins its train/holdout split" in res.output


def test_pinned_suite_without_ratio_has_no_notice(tmp_path):
    res = _pinned_dry_run(tmp_path)
    assert res.exit_code == 0, res.output
    assert "pins its train/holdout split" not in res.output
    assert "1 train / 1 holdout" in res.output


def test_saturation_ceiling_cli_range(tmp_path):
    res = _pinned_dry_run(tmp_path, "--saturation-ceiling", "1.5")
    assert res.exit_code == 2, res.output


def test_run_inputs_holdout_ratio_records_effective_value(tmp_path):
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("<!-- evolve:CONV start -->\nseed\n<!-- evolve:CONV end -->\n")
    suite = tmp_path / "s.jsonl"
    suite.write_text(_SUITE)
    out = tmp_path / "out"
    res = CliRunner().invoke(main, [
        "--target", "claude", "--section", "CONV", "--claude-md", str(claude_md),
        "--tasks", str(suite), "--dry-run", "--output-dir", str(out), "--holdout-ratio", "0.3",
    ])
    assert res.exit_code == 0, res.output
    import json
    ri = json.loads((out / "gate_decision.json").read_text())["run_inputs"]
    assert ri["holdout_ratio"] == 0.3 and ri["split"] == "ratio"


def test_saturation_ceiling_with_skip_check_is_usage_error(tmp_path):
    res = _pinned_dry_run(tmp_path, "--saturation-ceiling", "0.85", "--skip-saturation-check")
    assert res.exit_code == 2, res.output
    assert "--saturation-ceiling" in res.output


def test_run_inputs_holdout_ratio_default_and_pinned_explicit(tmp_path):
    import json

    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text("<!-- evolve:CONV start -->\nseed\n<!-- evolve:CONV end -->\n")
    suite = tmp_path / "s.jsonl"
    suite.write_text(_SUITE)
    out = tmp_path / "out"
    res = CliRunner().invoke(main, ["--target", "claude", "--section", "CONV",
                                    "--claude-md", str(claude_md), "--tasks", str(suite),
                                    "--dry-run", "--output-dir", str(out),
                                    "--agent-tools", "Skill"])
    assert res.exit_code == 0, res.output
    ri = json.loads((out / "gate_decision.json").read_text())["run_inputs"]
    assert (ri["holdout_ratio"], ri["split"], ri["valset"]) == (0.5, "ratio", "holdout")
    assert ri["agent_tools"] == ["Skill"]
    (tmp_path / "p").mkdir()
    pinned = _pinned_dry_run(tmp_path / "p", "--holdout-ratio", "0.5")
    assert pinned.exit_code == 0, pinned.output
    ri = json.loads((tmp_path / "p" / "out" / "gate_decision.json").read_text())["run_inputs"]
    assert ri["holdout_ratio"] is None
