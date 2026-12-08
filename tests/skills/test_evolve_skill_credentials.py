"""Every skill candidate path rejects a candidate that introduces a credential:
the final candidate, the compiled floor, and the knee-point static validator.
The key shape is built at runtime; no credential-shaped literal is in source."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tests.skills.test_evolve_skill_cl_aware_gate import (
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _patch_stack,
    _run_evolve,
)
from tests.skills.test_evolve_skill_deletion_report import (  # noqa: F401 — fixture used by name
    _cl_cache,
    _run_healthy,
    rich_skill_dir,
)
from tests.skills.test_evolve_skill_unchanged_candidate import _compiled_floor, _floor_report

KEY = "AKIA" + "A1B2" * 4


def test_final_candidate_with_a_new_key_is_rejected(rich_skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    _run_healthy(rich_skill_dir, f"Use this skill when deploying.\n\nexport AWS_KEY={KEY}\n")
    payload = _latest_gate_decision(tmp_path)
    assert payload["reason"] == "static_constraint_failure"
    assert "no_new_credentials" in payload["failed_constraints"]
    assert KEY not in str(payload)
    failed = (_latest_run_dir(tmp_path) / "evolved_FAILED.md").read_text()
    assert KEY not in failed and "[REDACTED:aws_access_key]" in failed


def test_a_key_already_in_the_baseline_is_not_a_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    skills_root = tmp_path / "skills"
    (skills_root / "demo-skill").mkdir(parents=True)
    (skills_root / "demo-skill" / "SKILL.md").write_text(
        f"---\nname: demo-skill\ndescription: Deploy the service.\n---\n\nexport AWS_KEY={KEY}\nThen deploy.\n",
    )
    _run_healthy(skills_root, f"Deploy with care.\n\nexport AWS_KEY={KEY}\n")
    assert _latest_gate_decision(tmp_path)["reason"] != "static_constraint_failure"


def test_a_key_in_the_baseline_header_is_not_new_to_a_candidate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    skills_root = tmp_path / "skills"
    (skills_root / "demo-skill").mkdir(parents=True)
    (skills_root / "demo-skill" / "SKILL.md").write_text(
        f"---\nname: demo-skill\ndescription: Deploy with {KEY}.\n---\n\nThen deploy.\n",
    )
    _run_healthy(skills_root, "Deploy with care.\n")
    assert _latest_gate_decision(tmp_path)["reason"] != "static_constraint_failure"


@pytest.mark.parametrize("raw", [
    "---\nname: demo-skill\ndescription: Deploy.\n\nNo closing line.\n",
    "# demo-skill\n\nNo header at all.\n",
])
def test_a_baseline_header_no_candidate_can_pass_aborts_before_spending(raw, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    skills_root = tmp_path / "skills"
    (skills_root / "demo-skill").mkdir(parents=True)
    (skills_root / "demo-skill" / "SKILL.md").write_text(raw)
    builder = MagicMock()
    with _patch_stack(sat_report=_healthy_report(), fake_cache=MagicMock()), \
            patch("evolution.skills.evolve_skill.SyntheticDatasetBuilder", builder), \
            pytest.raises(SystemExit) as exit_info:
        _run_evolve(skill_dir=skills_root)
    assert exit_info.value.code == 1
    builder.assert_not_called()


def test_compiled_floor_with_a_new_key_does_not_deploy(rich_skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    with _patch_stack(
        sat_report=_floor_report([1.0] * 7),
        fake_cache=_cl_cache([True, True, True, True, True, False, False]),
        evolved_body="Use this skill when deploying the service.",
    ), _compiled_floor(), patch(
        "evolution.validation.suite_compiler.compile_suite_floor", return_value=f"Floor rule {KEY}.",
    ):
        _run_evolve(skill_dir=rich_skill_dir, extra_kwargs={"compile_floor": True})
    assert _latest_gate_decision(tmp_path).get("reason") != "floor_fallback"


class _Stop(Exception):
    pass


def test_knee_point_static_validator_rejects_a_new_key(rich_skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    captured = {}

    def capture(**kwargs):
        captured["validator"] = kwargs["static_validator"]
        raise _Stop

    with patch("evolution.skills.evolve_skill.select_knee_point", side_effect=capture), \
            pytest.raises(_Stop):
        with _patch_stack(sat_report=_healthy_report(), fake_cache=MagicMock(),
                          evolved_body="Use this skill when deploying."):
            _run_evolve(skill_dir=rich_skill_dir, extra_kwargs={"knee_point_strategy": "smallest"})
    results = captured["validator"](f"Body with {KEY}.")
    credential = next(r for r in results if r.constraint_name == "no_new_credentials")
    assert not credential.passed
