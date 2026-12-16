"""``--apply`` and ``--create-pr`` write a SKILL.md only while it is still the
text the run scored.

Drift is injected by the evolved-holdout scorer, which runs after the run
read SKILL.md and before the deploy. Reuses the real ``evolve()`` harness
from the CL-aware gate suite; no LM calls, no real repos.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, Optional
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.core import quality_gate
from evolution.core.deploy_target import (
    EXIT_DEPLOY_TARGET_CHANGED,
    DeployTargetChanged,
    text_sha256,
)
from evolution.core.pr_automation import EXIT_PR_FAILED, PRFailed, PRResult
from evolution.skills import evolve_skill
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _SKILL_FRONTMATTER,
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _patch_stack,
    _run_evolve,
)
from tests.skills.test_evolve_skill_deletion_report import _GUTTED_BODY, _RICH_BODY

_ORIGINAL = f"---\n{_SKILL_FRONTMATTER}\n---\n\n{_RICH_BODY}\n"


@pytest.fixture
def rich_skill_dir(tmp_path: Path) -> Path:
    skills_root = tmp_path / "skills"
    skill_path = skills_root / "demo-skill"
    skill_path.mkdir(parents=True)
    (skill_path / "SKILL.md").write_text(_ORIGINAL)
    return skills_root


def _skill_md(skills_root: Path) -> Path:
    return skills_root / "demo-skill" / "SKILL.md"


def _deploy(
    skills_root: Path,
    *,
    edit: Optional[Callable[[], None]] = None,
    extra_kwargs: Optional[dict] = None,
) -> None:
    def _score(*_args, **_kwargs):
        if edit is not None:
            edit()
        return (0.5, [0.5] * 10)

    with _patch_stack(
        sat_report=_healthy_report(),
        fake_cache=MagicMock(),
        evolved_body=_GUTTED_BODY,
        holdout_evolved_mean=0.5,
    ), patch(
        "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
        side_effect=_score,
    ):
        _run_evolve(skill_dir=skills_root, extra_kwargs=extra_kwargs)


def _apply_kwargs() -> dict:
    return {"apply_in_place": True}


def _pr_kwargs() -> dict:
    return {"create_pr_flag": True}


class TestApply:
    def test_apply_refuses_edit_made_after_read(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)

        def _edit() -> None:
            with skill_md.open("a") as fh:
                fh.write("\nuser edit\n")

        with pytest.raises(DeployTargetChanged) as info:
            _deploy(rich_skill_dir, edit=_edit, extra_kwargs=_apply_kwargs())

        edited = skill_md.read_text()
        assert edited.endswith("user edit\n")
        run = _latest_run_dir(tmp_path)
        assert info.value.run_dir.resolve() == run.resolve()
        gate = _latest_gate_decision(tmp_path)
        assert gate["decision"] == "deploy"
        assert gate["deploy_target"]["refused"] is True
        assert gate["deploy_target"]["checks"][0] == {
            "writer": "apply",
            "against": str(skill_md),
            "found_sha256": text_sha256(edited),
            "result": "refused",
            "reason": "target_changed",
        }
        assert (run / "evolved_skill.md").exists()
        assert (run / "baseline_skill.md").exists()
        assert (run / "metrics.json").exists()

    def test_refusal_finalised_exactly_once(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)
        real_write_text = Path.write_text
        metrics_writes: list[Path] = []

        def _spy_write_text(self, *args, **kwargs):
            if self.name == "metrics.json":
                metrics_writes.append(self)
            return real_write_text(self, *args, **kwargs)

        gate_spy = MagicMock(wraps=quality_gate.write_gate_decision)
        with patch.object(evolve_skill, "write_gate_decision", gate_spy), \
                patch.object(Path, "write_text", _spy_write_text), \
                pytest.raises(DeployTargetChanged):
            _deploy(
                rich_skill_dir,
                edit=lambda: skill_md.write_bytes(b"moved\n"),
                extra_kwargs=_apply_kwargs(),
            )

        assert gate_spy.call_count == 1
        assert gate_spy.call_args.args[1]["deploy_target"]["refused"] is True
        assert len(metrics_writes) == 1

    def test_apply_os_error_is_recorded_then_reraised(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)
        real_replace = os.replace

        def _replace(src, dst, *args, **kwargs):
            if Path(dst).resolve() == skill_md.resolve():
                raise OSError("disk")
            return real_replace(src, dst, *args, **kwargs)

        gate_spy = MagicMock(wraps=quality_gate.write_gate_decision)
        with patch.object(evolve_skill, "write_gate_decision", gate_spy), \
                patch("evolution.core.atomic_write.os.replace", side_effect=_replace), \
                pytest.raises(OSError, match="disk"):
            _deploy(rich_skill_dir, extra_kwargs=_apply_kwargs())

        checks = _latest_gate_decision(tmp_path)["deploy_target"]["checks"]
        assert checks[0]["result"] == "error"
        assert checks[0]["reason"] == "OSError: disk"
        assert gate_spy.call_count == 1
        assert skill_md.read_text() == _ORIGINAL
        assert sorted(p.name for p in skill_md.parent.iterdir()) == ["SKILL.md"]

    def test_apply_matches_and_writes_when_unchanged(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)

        _deploy(rich_skill_dir, extra_kwargs=_apply_kwargs())

        assert "--apply: wrote" in capsys.readouterr().out

        run = _latest_run_dir(tmp_path)
        assert skill_md.read_text() == (run / "evolved_skill.md").read_text()
        block = _latest_gate_decision(tmp_path)["deploy_target"]
        assert block["checks"][0]["writer"] == "apply"
        assert block["checks"][0]["result"] == "matched"
        assert block["checks"][0]["found_sha256"] == block["read_sha256"] == text_sha256(_ORIGINAL)
        assert block["refused"] is False

    def test_apply_writes_through_a_symlinked_skill_md(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)
        real = tmp_path / "shared" / "SKILL.md"
        real.parent.mkdir()
        real.write_text(_ORIGINAL)
        skill_md.unlink()
        skill_md.symlink_to(real)

        _deploy(rich_skill_dir, extra_kwargs=_apply_kwargs())

        evolved = (_latest_run_dir(tmp_path) / "evolved_skill.md").read_text()
        assert skill_md.is_symlink()
        assert real.read_text() == evolved
        check = _latest_gate_decision(tmp_path)["deploy_target"]["checks"][0]
        assert (check["against"], check["result"]) == (str(skill_md), "matched")
        assert sorted(p.name for p in real.parent.iterdir()) == ["SKILL.md"]

    def test_apply_refuses_deleted_target(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)

        with pytest.raises(DeployTargetChanged):
            _deploy(
                rich_skill_dir,
                edit=lambda: skill_md.unlink(missing_ok=True),
                extra_kwargs=_apply_kwargs(),
            )

        check = _latest_gate_decision(tmp_path)["deploy_target"]["checks"][0]
        assert (check["result"], check["found_sha256"]) == ("refused", None)
        assert not skill_md.exists()

    def test_apply_refuses_undecodable_target(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)

        with pytest.raises(DeployTargetChanged):
            _deploy(
                rich_skill_dir,
                edit=lambda: skill_md.write_bytes(b"\xff\xfe"),
                extra_kwargs=_apply_kwargs(),
            )

        check = _latest_gate_decision(tmp_path)["deploy_target"]["checks"][0]
        assert check["result"] == "refused"
        assert check["found_sha256"] == hashlib.sha256(b"\xff\xfe").hexdigest()
        assert skill_md.read_bytes() == b"\xff\xfe"

    def test_apply_skips_plugin_cache_without_refusing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
    ):
        monkeypatch.chdir(tmp_path)
        skills_root = tmp_path / ".claude" / "plugins" / "cache" / "v" / "p" / "1" / "skills"
        (skills_root / "demo-skill").mkdir(parents=True)
        skill_md = _skill_md(skills_root)
        skill_md.write_text(_ORIGINAL)

        _deploy(skills_root, extra_kwargs=_apply_kwargs())

        assert skill_md.read_text() == _ORIGINAL
        block = _latest_gate_decision(tmp_path)["deploy_target"]
        assert block["checks"] == [{
            "writer": "apply",
            "against": str(skill_md),
            "found_sha256": None,
            "result": "skipped",
            "reason": "plugin_cache",
        }]
        assert block["refused"] is False
        assert "--apply: wrote" not in capsys.readouterr().out

    def test_no_flags_records_empty_checks(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)

        _deploy(rich_skill_dir)

        assert _latest_gate_decision(tmp_path)["deploy_target"] == {
            "unit": "file",
            "path": str(skill_md),
            "read_sha256": text_sha256(_ORIGINAL),
            "checks": [],
            "refused": False,
        }
        assert skill_md.read_text() == _ORIGINAL


class TestCreatePr:
    def test_pr_refusal_is_recorded(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        refusal = DeployTargetChanged(
            writer="create_pr", target="t", unit="file",
            expected_sha256="a" * 64, found_sha256="b" * 64,
        )
        result = PRResult(
            status="skipped", reason="base_changed: x",
            base_sha256="b" * 64, refusal=refusal,
        )
        with patch("evolution.skills.evolve_skill.create_pr", return_value=result), \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path), \
                pytest.raises(DeployTargetChanged) as info:
            _deploy(rich_skill_dir, extra_kwargs=_pr_kwargs())

        assert info.value is refusal
        assert info.value.run_dir.resolve() == _latest_run_dir(tmp_path).resolve()
        gate = _latest_gate_decision(tmp_path)
        assert gate["deploy_target"]["checks"] == [{
            "writer": "create_pr",
            "against": "origin/main:skills/demo-skill/SKILL.md",
            "found_sha256": refusal.found_sha256,
            "result": "refused",
            "reason": "target_changed",
        }]
        assert gate["deploy_target"]["refused"] is True
        assert gate["pr_created"]["reason"] == "base_changed: x"

    def test_pr_receives_whole_file_renderer(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        captured: dict = {}

        def _stub(**kwargs):
            captured["render"] = kwargs["render_artifact"]
            captured["out"] = kwargs["render_artifact"](_ORIGINAL.encode())
            return PRResult(
                status="created", branch="evolve/x", commit_sha="c" * 40,
                url="https://example.invalid/pr/1",
                base_sha256=hashlib.sha256(_ORIGINAL.encode()).hexdigest(),
            )

        with patch("evolution.skills.evolve_skill.create_pr", side_effect=_stub), \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path):
            _deploy(rich_skill_dir, extra_kwargs=_pr_kwargs())

        run = _latest_run_dir(tmp_path)
        assert captured["out"] == (run / "evolved_skill.md").read_bytes()
        with pytest.raises(DeployTargetChanged) as info:
            captured["render"](b"other")
        assert info.value.target == "origin/main:skills/demo-skill/SKILL.md"
        assert _latest_gate_decision(tmp_path)["deploy_target"]["checks"] == [{
            "writer": "create_pr",
            "against": "origin/main:skills/demo-skill/SKILL.md",
            "found_sha256": text_sha256(_ORIGINAL),
            "result": "matched",
            "reason": None,
        }]

    def test_pr_refusal_skips_apply_when_both_flags_set(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)
        refusal = DeployTargetChanged(
            writer="create_pr", target="t", unit="file",
            expected_sha256="a" * 64, found_sha256="b" * 64,
        )
        result = PRResult(status="skipped", reason="base_changed: x", refusal=refusal)
        with patch("evolution.skills.evolve_skill.create_pr", return_value=result), \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path), \
                pytest.raises(DeployTargetChanged) as info:
            _deploy(rich_skill_dir, extra_kwargs={**_pr_kwargs(), **_apply_kwargs()})

        assert info.value is refusal
        assert skill_md.read_text() == _ORIGINAL
        checks = _latest_gate_decision(tmp_path)["deploy_target"]["checks"]
        assert [(c["writer"], c["result"]) for c in checks] == [("create_pr", "refused")]

    def test_pr_failed_records_an_error_check(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        result = PRResult(status="failed", reason="fetch failed")
        with patch("evolution.skills.evolve_skill.create_pr", return_value=result), \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path), \
                pytest.raises(PRFailed):
            _deploy(rich_skill_dir, extra_kwargs=_pr_kwargs())

        gate = _latest_gate_decision(tmp_path)
        assert gate["deploy_target"]["checks"] == [{
            "writer": "create_pr", "against": "origin/main:skills/demo-skill/SKILL.md",
            "found_sha256": None, "result": "error", "reason": "fetch failed",
        }]
        assert gate["deploy_target"]["refused"] is False
        assert gate["pr_created"]["status"] == "failed"

    def test_failed_pr_raises_after_everything_is_written(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        result = PRResult(
            "failed", reason="gh pr create failed: x", branch="evolve/x",
            commit_sha="c" * 40, pushed="yes",
        )
        gate_spy = MagicMock(wraps=quality_gate.write_gate_decision)
        with patch("evolution.skills.evolve_skill.create_pr", return_value=result), \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path), \
                patch.object(evolve_skill, "write_gate_decision", gate_spy), \
                pytest.raises(PRFailed) as info:
            _deploy(rich_skill_dir, extra_kwargs=_pr_kwargs())

        run = _latest_run_dir(tmp_path)
        assert info.value.result is result
        assert info.value.run_dir.resolve() == run.resolve()
        assert gate_spy.call_count == 1
        assert (run / "evolved_skill.md").exists()
        assert (run / "baseline_skill.md").exists()
        assert (run / "metrics.json").exists()
        gate = _latest_gate_decision(tmp_path)
        assert gate["decision"] == "deploy"
        assert gate["pr_created"]["pushed"] == "yes"

    def test_create_pr_exception_is_recorded_then_reraised(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        gate_spy = MagicMock(wraps=quality_gate.write_gate_decision)
        with patch("evolution.skills.evolve_skill.create_pr", side_effect=RuntimeError("boom")), \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path), \
                patch.object(evolve_skill, "write_gate_decision", gate_spy), \
                pytest.raises(RuntimeError) as info:
            _deploy(rich_skill_dir, extra_kwargs=_pr_kwargs())

        assert not isinstance(info.value, PRFailed)
        assert str(info.value) == "boom"
        assert gate_spy.call_count == 1
        run = _latest_run_dir(tmp_path)
        assert (run / "evolved_skill.md").exists()
        assert (run / "baseline_skill.md").exists()
        gate = _latest_gate_decision(tmp_path)
        assert gate["decision"] == "deploy"
        assert gate["pr_created"]["status"] == "failed"
        assert gate["pr_created"]["reason"] == "RuntimeError: boom"
        assert gate["pr_created"]["pushed"] == "no"
        assert gate["deploy_target"]["checks"] == [{
            "writer": "create_pr", "against": "origin/main:skills/demo-skill/SKILL.md",
            "found_sha256": None, "result": "error", "reason": "RuntimeError: boom",
        }]
        assert gate["deploy_target"]["refused"] is False

    def test_find_git_root_exception_is_recorded_then_reraised(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)
        with patch("evolution.skills.evolve_skill.find_git_root", side_effect=ValueError("bad")), \
                patch("evolution.skills.evolve_skill.create_pr") as create_pr_mock, \
                pytest.raises(ValueError):
            _deploy(rich_skill_dir, extra_kwargs=_pr_kwargs())

        create_pr_mock.assert_not_called()
        gate = _latest_gate_decision(tmp_path)
        assert gate["pr_created"]["status"] == "failed"
        assert gate["pr_created"]["reason"] == "ValueError: bad"
        assert gate["deploy_target"]["checks"] == [{
            "writer": "create_pr", "against": str(skill_md),
            "found_sha256": None, "result": "error", "reason": "ValueError: bad",
        }]

    def test_skipped_pr_returns_normally(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        with patch("evolution.skills.evolve_skill.find_git_root", return_value=None):
            _deploy(rich_skill_dir, extra_kwargs=_pr_kwargs())

        gate = _latest_gate_decision(tmp_path)
        assert gate["pr_created"]["status"] == "skipped"
        assert gate["deploy_target"]["checks"] == []

    def test_failed_pr_does_not_skip_apply(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)
        result = PRResult(status="failed", reason="fetch failed")
        with patch("evolution.skills.evolve_skill.create_pr", return_value=result), \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path), \
                pytest.raises(PRFailed):
            _deploy(rich_skill_dir, extra_kwargs={**_pr_kwargs(), **_apply_kwargs()})

        assert skill_md.read_text() == (_latest_run_dir(tmp_path) / "evolved_skill.md").read_text()
        checks = _latest_gate_decision(tmp_path)["deploy_target"]["checks"]
        assert [(c["writer"], c["result"]) for c in checks] == [
            ("create_pr", "error"), ("apply", "matched"),
        ]

    def test_apply_refusal_outranks_failed_pr(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        skill_md = _skill_md(rich_skill_dir)
        result = PRResult(status="failed", reason="fetch failed")
        with patch("evolution.skills.evolve_skill.create_pr", return_value=result), \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path), \
                pytest.raises(DeployTargetChanged):
            _deploy(
                rich_skill_dir,
                edit=lambda: skill_md.write_bytes(b"moved\n"),
                extra_kwargs={**_pr_kwargs(), **_apply_kwargs()},
            )

        assert skill_md.read_bytes() == b"moved\n"
        checks = _latest_gate_decision(tmp_path)["deploy_target"]["checks"]
        assert [(c["writer"], c["result"]) for c in checks] == [
            ("create_pr", "error"), ("apply", "refused"),
        ]

    def test_evolve_accepts_deprecated_pr_allow_dirty(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        result = PRResult(status="created", branch="evolve/x", commit_sha="c" * 40,
                          url="https://example.invalid/pr/1", pushed="yes")
        with patch("evolution.skills.evolve_skill.create_pr", return_value=result) as create_pr_mock, \
                patch("evolution.skills.evolve_skill.find_git_root", return_value=tmp_path), \
                pytest.warns(DeprecationWarning, match="pr_allow_dirty"):
            _deploy(rich_skill_dir, extra_kwargs={**_pr_kwargs(), "pr_allow_dirty": True})

        create_pr_mock.assert_called_once()
        assert "allow_dirty" not in create_pr_mock.call_args.kwargs


class TestCli:
    def test_apply_and_create_pr_are_mutually_exclusive(self):
        with patch("evolution.skills.evolve_skill.evolve") as fake_evolve:
            result = CliRunner().invoke(
                evolve_skill.main, ["--skill", "demo-skill", "--apply", "--create-pr"],
            )

        assert result.exit_code == 2
        assert "mutually exclusive" in result.output
        fake_evolve.assert_not_called()

    def test_refusal_exits_four_with_panel(self, tmp_path: Path):
        refusal = DeployTargetChanged(
            writer="apply", target=str(tmp_path / "SKILL.md"), unit="file",
            expected_sha256="a" * 64, found_sha256="b" * 64,
        )
        refusal.run_dir = tmp_path
        with patch("evolution.skills.evolve_skill.evolve", side_effect=refusal):
            result = CliRunner().invoke(
                evolve_skill.main, ["--skill", "demo-skill", "--apply"],
            )

        assert result.exit_code == EXIT_DEPLOY_TARGET_CHANGED == 4
        assert "Deploy refused" in result.output
        assert "--apply refused" in result.output

    def test_pr_failure_exits_five_with_panel(self, tmp_path: Path):
        failure = PRFailed(
            PRResult(
                "failed", reason="gh pr create failed: auth", branch="evolve/x",
                commit_sha="c" * 40, pushed="yes",
            ),
            base_branch="main",
        )
        failure.run_dir = tmp_path
        with patch("evolution.skills.evolve_skill.evolve", side_effect=failure):
            result = CliRunner().invoke(
                evolve_skill.main, ["--skill", "demo-skill", "--create-pr"],
                env={"COLUMNS": "200"},
            )

        assert result.exit_code == EXIT_PR_FAILED == 5
        flat = " ".join(result.output.replace("│", " ").split())
        assert "PR not opened" in flat
        assert "gh pr create --head evolve/x --base main" in flat
        assert "did not directly modify your checkout" in flat

    def test_create_pr_that_returns_normally_exits_zero(self):
        with patch("evolution.skills.evolve_skill.evolve") as fake:
            result = CliRunner().invoke(evolve_skill.main, ["--skill", "demo-skill", "--create-pr"])

        assert result.exit_code == 0, result.output
        assert fake.call_args.kwargs["create_pr_flag"] is True

    def test_pr_allow_dirty_cli_flag_is_accepted(self):
        with patch("evolution.skills.evolve_skill.evolve") as fake:
            result = CliRunner().invoke(
                evolve_skill.main, ["--skill", "demo-skill", "--create-pr", "--pr-allow-dirty"],
            )

        assert result.exit_code == 0, result.output
        assert fake.call_args.kwargs["pr_allow_dirty"] is True
