"""``evolve_tool --apply`` refuses a manifest whose selector surface changed
after the run read it, and records every deploy attempt in
``gate_decision.json`` before surfacing a refusal.

Runs the real ``evolve()`` through the CL-aware gate harness; drift is
injected from inside the fake GEPA ``compile``, i.e. after the run read the
manifest and before the deploy.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Callable
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.core.deploy_target import (
    EXIT_DEPLOY_TARGET_CHANGED,
    DeployTargetChanged,
    DeployTargetLocked,
)
from evolution.core.holdout_eval import HoldoutRows
from evolution.core.pr_automation import EXIT_PR_FAILED, PRFailed, PRResult
from evolution.core.quality_gate import write_gate_decision
from evolution.tools import evolve_tool
from evolution.tools.tool_source import MCPManifestSource
from evolution.validation.validator import exclusive_target_lock
from tests.tools.test_evolve_tool_cl_aware_gate import (
    _healthy_report,
    _make_fake_gepa,
    _patch_stack,
    _run_evolve,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "tool_manifests"
EVOLVED_DESCRIPTION = (
    "Find files in the repository by name or glob pattern. "
    "Returns matching file paths."
)

_HERMES_MODULE = '''\
SEARCH_FILES_SCHEMA = {
    "name": "search_files",
    "description": "Find things.",
    "parameters": {"type": "object", "properties": {}},
}

LIST_DIRECTORY_SCHEMA = {
    "name": "list_directory",
    "description": "List the entries of a directory.",
    "parameters": {"type": "object", "properties": {}},
}
'''


@pytest.fixture
def temp_manifest(tmp_path: Path) -> Path:
    dst = tmp_path / "manifest.json"
    dst.write_text((FIXTURES / "multiple_tools.json").read_text())
    return dst


@pytest.fixture
def hermes_tools(tmp_path: Path) -> Path:
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    (tools_dir / "search.py").write_text(_HERMES_MODULE)
    return tools_dir


def _drifting_gepa(edit: Callable[[], None]):
    base = _make_fake_gepa(EVOLVED_DESCRIPTION)

    class _DriftingGEPA(base):
        def compile(self, baseline_module, *, trainset, valset):
            edit()
            return super().compile(baseline_module, trainset=trainset, valset=valset)

    return _DriftingGEPA


def _run_deploy(
    manifest_path: Path,
    run_dir: Path,
    *,
    edit: Callable[[], None] | None = None,
    **extra,
):
    with _patch_stack(
        sat_report=_healthy_report(), fake_cache=MagicMock(),
        evolved_description=EVOLVED_DESCRIPTION, holdout_evolved_mean=0.5,
    ), patch(
        "evolution.tools.evolve_tool._holdout_evaluate_with_metric",
        return_value=HoldoutRows(0.5, [0.5] * 10),
    ), patch(
        "evolution.tools.evolve_tool.dspy.GEPA",
        new=_drifting_gepa(edit or (lambda: None)),
    ):
        return _run_evolve(
            manifest_path=manifest_path, output_dir=run_dir,
            extra_kwargs={"apply": True, **extra},
        )


def _run_with_patched_pr(manifest_path: Path, run_dir: Path, *patches):
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(),
            evolved_description=EVOLVED_DESCRIPTION, holdout_evolved_mean=0.5,
        ))
        stack.enter_context(patch(
            "evolution.tools.evolve_tool._holdout_evaluate_with_metric",
            return_value=HoldoutRows(0.5, [0.5] * 10),
        ))
        stack.enter_context(patch(
            "evolution.tools.evolve_tool.dspy.GEPA", new=_drifting_gepa(lambda: None),
        ))
        for extra_patch in patches:
            stack.enter_context(extra_patch)
        return _run_evolve(
            manifest_path=manifest_path, output_dir=run_dir,
            extra_kwargs={"create_pr_flag": True},
        )


def _gate(run_dir: Path) -> dict:
    return json.loads((run_dir / "gate_decision.json").read_text())


def _target(manifest_path: Path) -> dict:
    return next(t for t in json.loads(manifest_path.read_text())["tools"] if t["name"] == "search_files")


class TestApplyDeployTarget:
    def test_apply_refuses_neighbour_edit_made_mid_run(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"

        def edit():
            temp_manifest.write_text(temp_manifest.read_text().replace("Run grep over", "Run ripgrep over"))

        with patch(
            "evolution.tools.evolve_tool.write_gate_decision", wraps=write_gate_decision,
        ) as gate_spy, pytest.raises(DeployTargetChanged) as excinfo:
            _run_deploy(temp_manifest, run_dir, edit=edit)

        assert excinfo.value.run_dir == run_dir
        assert "Run ripgrep over" in temp_manifest.read_text()
        assert _target(temp_manifest)["description"] == "Find things."
        gate = _gate(run_dir)
        assert gate["decision"] == "deploy"
        assert gate["deploy_target"]["unit"] == "selector_surface"
        assert gate["deploy_target"]["path"] == str(temp_manifest.resolve())
        assert gate["deploy_target"]["refused"] is True
        check = gate["deploy_target"]["checks"][0]
        assert check["writer"] == "apply"
        assert check["result"] == "refused"
        assert check["reason"] == "target_changed"
        assert (run_dir / "evolved_manifest.json").exists()
        assert (run_dir / "baseline_manifest.json").exists()
        assert (run_dir / "metrics.json").exists()
        assert gate_spy.call_count == 1

    def test_apply_schema_only_edit_mid_run_is_applied(self, temp_manifest: Path, tmp_path: Path, capsys):
        run_dir = tmp_path / "run"

        def edit():
            temp_manifest.write_text(temp_manifest.read_text().replace('"File name pattern"', '"Glob pattern"'))

        _run_deploy(temp_manifest, run_dir, edit=edit)

        target = _target(temp_manifest)
        assert target["description"] == EVOLVED_DESCRIPTION
        assert target["inputSchema"]["properties"]["pattern"]["description"] == "Glob pattern"
        block = _gate(run_dir)["deploy_target"]
        assert block["refused"] is False
        assert block["checks"][0]["result"] == "matched"
        assert block["checks"][0]["found_sha256"] == block["read_sha256"]
        assert "--apply: wrote" in capsys.readouterr().out

    def test_plugin_cache_skip_is_recorded_and_not_announced(
        self, temp_manifest: Path, tmp_path: Path, capsys,
    ):
        run_dir = tmp_path / "run"
        before = temp_manifest.read_bytes()
        with patch(
            "evolution.tools.tool_source._is_claude_code_plugin_cache_path", return_value=True,
        ):
            _run_deploy(temp_manifest, run_dir)

        check = _gate(run_dir)["deploy_target"]["checks"][0]
        assert check == {
            "writer": "apply",
            "against": str(temp_manifest.resolve()),
            "found_sha256": None,
            "result": "skipped",
            "reason": "plugin_cache",
        }
        assert temp_manifest.read_bytes() == before
        assert "--apply: wrote" not in capsys.readouterr().out

    def test_hermes_lock_held_refuses(self, hermes_tools: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        source_file = hermes_tools / "search.py"
        before = source_file.read_bytes()

        with exclusive_target_lock(hermes_tools), pytest.raises(DeployTargetLocked):
            _run_deploy(hermes_tools, run_dir)

        assert source_file.read_bytes() == before
        block = _gate(run_dir)["deploy_target"]
        assert block["unit"] == "selector_surface"
        assert block["checks"][0]["result"] == "refused"
        assert block["checks"][0]["reason"] == "target_locked"

    def test_hermes_apply_writes_under_lock(self, hermes_tools: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        _run_deploy(hermes_tools, run_dir)

        assert EVOLVED_DESCRIPTION in (hermes_tools / "search.py").read_text()
        assert _gate(run_dir)["deploy_target"]["checks"][0]["result"] == "matched"
        with exclusive_target_lock(hermes_tools):
            pass

    def test_hermes_lock_is_taken_on_the_real_file_directory(self, tmp_path: Path):
        from types import SimpleNamespace

        from evolution.validation import validator

        real_dir = tmp_path / "real"
        real_dir.mkdir()
        tools_dir = tmp_path / "tools"
        tools_dir.mkdir()
        (real_dir / "search.py").write_text(_HERMES_MODULE)
        link = tools_dir / "search.py"
        link.symlink_to(real_dir / "search.py")
        locked = []

        @contextlib.contextmanager
        def record(dir_path):
            locked.append(Path(os.path.realpath(dir_path)))
            yield

        manifest = MagicMock()
        manifest.find_tool.return_value = SimpleNamespace(source_location=(link, 1))
        source = MagicMock()
        source.apply_evolved.return_value = "applied"
        with patch.object(validator, "exclusive_target_lock", record):
            status = evolve_tool._locked_hermes_apply(
                source, manifest, tools_dir, "search", "new", expected_sha256="x",
            )
        assert status == "applied"
        assert locked == [Path(os.path.realpath(real_dir))]

    def test_os_error_recorded_then_reraised(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        with patch.object(
            MCPManifestSource, "apply_evolved", side_effect=OSError("disk full"),
        ), patch(
            "evolution.tools.evolve_tool.write_gate_decision", wraps=write_gate_decision,
        ) as gate_spy, pytest.raises(OSError, match="disk full"):
            _run_deploy(temp_manifest, run_dir)

        assert gate_spy.call_count == 1
        block = _gate(run_dir)["deploy_target"]
        assert block["refused"] is False
        assert block["checks"][0]["result"] == "error"
        assert block["checks"][0]["reason"] == "OSError: disk full"
        assert (run_dir / "metrics.json").exists()


class TestCli:
    def test_apply_and_create_pr_are_mutually_exclusive(self, temp_manifest: Path):
        with patch("evolution.tools.evolve_tool.evolve") as fake_evolve:
            result = CliRunner().invoke(evolve_tool.main, [
                "--tool", "search_files", "--manifest", str(temp_manifest),
                "--apply", "--create-pr",
            ])

        assert result.exit_code == 2
        assert "mutually exclusive" in result.output
        fake_evolve.assert_not_called()

    def test_refusal_exits_four_with_panel(self, temp_manifest: Path, tmp_path: Path):
        refusal = DeployTargetChanged(
            writer="apply", target=str(temp_manifest), unit="selector_surface",
            expected_sha256="a" * 64, found_sha256="b" * 64,
        )
        refusal.run_dir = tmp_path
        with patch("evolution.tools.evolve_tool.evolve", side_effect=refusal):
            result = CliRunner().invoke(evolve_tool.main, [
                "--tool", "search_files", "--manifest", str(temp_manifest), "--apply",
            ])

        assert result.exit_code == EXIT_DEPLOY_TARGET_CHANGED == 4
        assert "Deploy refused" in result.output
        assert "--apply refused" in result.output


    def test_pr_failure_exits_five_with_panel(self, temp_manifest: Path, tmp_path: Path):
        failure = PRFailed(
            PRResult(
                "failed", reason="gh pr create failed: auth", branch="evolve/x",
                commit_sha="c" * 40, pushed="yes",
            ),
            base_branch="main",
        )
        failure.run_dir = tmp_path
        with patch("evolution.tools.evolve_tool.evolve", side_effect=failure):
            result = CliRunner().invoke(evolve_tool.main, [
                "--tool", "search_files", "--manifest", str(temp_manifest), "--create-pr",
            ], env={"COLUMNS": "200"})

        assert result.exit_code == EXIT_PR_FAILED == 5
        flat = " ".join(result.output.replace("│", " ").split())
        assert "PR not opened" in flat
        assert "gh pr create --head evolve/x --base main" in flat
        assert "did not directly modify your checkout" in flat

    def test_create_pr_that_returns_normally_exits_zero(self, temp_manifest: Path):
        with patch("evolution.tools.evolve_tool.evolve") as fake:
            result = CliRunner().invoke(evolve_tool.main, [
                "--tool", "search_files", "--manifest", str(temp_manifest), "--create-pr",
            ])

        assert result.exit_code == 0, result.output
        assert fake.call_args.kwargs["create_pr_flag"] is True

    def test_pr_allow_dirty_cli_flag_is_accepted(self, temp_manifest: Path):
        with patch("evolution.tools.evolve_tool.evolve") as fake:
            result = CliRunner().invoke(evolve_tool.main, [
                "--tool", "search_files", "--manifest", str(temp_manifest),
                "--create-pr", "--pr-allow-dirty",
            ])

        assert result.exit_code == 0, result.output
        assert fake.call_args.kwargs["pr_allow_dirty"] is True


class TestCreatePr:
    @pytest.fixture(autouse=True)
    def _git_env(self, monkeypatch):
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
        for who in ("AUTHOR", "COMMITTER"):
            monkeypatch.setenv(f"GIT_{who}_NAME", "t")
            monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@t")

    @staticmethod
    def _git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout

    @staticmethod
    def _rich_manifest() -> str:
        data = json.loads((FIXTURES / "multiple_tools.json").read_text())
        data["server"] = {"name": "demo", "version": "1.0"}
        for tool in data["tools"]:
            tool["annotations"] = {"readOnlyHint": True}
        return json.dumps(data, indent=2) + "\n"

    def _repo(self, tmp_path: Path, text: str | None = None, *, attributes: str | None = None):
        text = self._rich_manifest() if text is None else text
        bare, clone = tmp_path / "remote.git", tmp_path / "clone"
        subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
        subprocess.run(["git", "clone", str(bare), str(clone)], check=True, capture_output=True)
        self._git(clone, "checkout", "-b", "main")
        if attributes is not None:
            (clone / ".gitattributes").write_text(attributes)
        (clone / "tools.json").write_bytes(text.encode("utf-8"))
        self._git(clone, "add", ".")
        self._git(clone, "commit", "-m", "manifest")
        self._git(clone, "push", "-u", "origin", "main")
        return bare, clone

    def _push_from_other(self, tmp_path: Path, bare: Path, edit: Callable[[str], str]) -> None:
        other = tmp_path / "other"
        subprocess.run(["git", "clone", str(bare), str(other)], check=True, capture_output=True)
        self._git(other, "checkout", "main")
        path = other / "tools.json"
        path.write_bytes(edit(path.read_bytes().decode("utf-8")).encode("utf-8"))
        self._git(other, "commit", "-am", "upstream edit")
        self._git(other, "push", "origin", "main")

    def _run_pr(self, manifest_path: Path, run_dir: Path):
        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "gh":
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="https://example.invalid/pr/1\n", stderr=""
                )
            return real_run(cmd, *args, **kwargs)

        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(),
            evolved_description=EVOLVED_DESCRIPTION, holdout_evolved_mean=0.5,
        ), patch(
            "evolution.tools.evolve_tool._holdout_evaluate_with_metric",
            return_value=HoldoutRows(0.5, [0.5] * 10),
        ), patch(
            "evolution.tools.evolve_tool.dspy.GEPA", new=_drifting_gepa(lambda: None),
        ), patch("evolution.core.pr_automation.subprocess.run", side_effect=fake_run):
            return _run_evolve(
                manifest_path=manifest_path, output_dir=run_dir,
                extra_kwargs={"create_pr_flag": True, "pr_base_branch": "main"},
            )

    def test_evolve_accepts_deprecated_pr_allow_dirty(self, temp_manifest: Path, tmp_path: Path):
        result = PRResult(status="created", branch="evolve/x", commit_sha="c" * 40,
                          url="https://example.invalid/pr/1", pushed="yes")
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(),
            evolved_description=EVOLVED_DESCRIPTION, holdout_evolved_mean=0.5,
        ), patch(
            "evolution.tools.evolve_tool._holdout_evaluate_with_metric",
            return_value=HoldoutRows(0.5, [0.5] * 10),
        ), patch(
            "evolution.tools.evolve_tool.dspy.GEPA", new=_drifting_gepa(lambda: None),
        ), patch(
            "evolution.tools.evolve_tool.create_pr", return_value=result,
        ) as create_pr_mock, patch(
            "evolution.tools.evolve_tool.find_git_root", return_value=temp_manifest.resolve().parent,
        ), pytest.warns(DeprecationWarning, match="pr_allow_dirty"):
            _run_evolve(
                manifest_path=temp_manifest, output_dir=tmp_path / "run",
                extra_kwargs={"create_pr_flag": True, "pr_allow_dirty": True},
            )

        create_pr_mock.assert_called_once()
        assert "allow_dirty" not in create_pr_mock.call_args.kwargs

    def test_failed_pr_raises_after_everything_is_written(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        result = PRResult(
            "failed", reason="gh pr create failed: x", branch="evolve/x",
            commit_sha="c" * 40, pushed="yes",
        )
        with patch(
            "evolution.tools.evolve_tool.write_gate_decision", wraps=write_gate_decision,
        ) as gate_spy, pytest.raises(PRFailed) as info:
            _run_with_patched_pr(
                temp_manifest, run_dir,
                patch("evolution.tools.evolve_tool.create_pr", return_value=result),
                patch(
                    "evolution.tools.evolve_tool.find_git_root",
                    return_value=temp_manifest.resolve().parent,
                ),
            )

        assert info.value.result is result
        assert info.value.run_dir.resolve() == run_dir.resolve()
        assert gate_spy.call_count == 1
        assert (run_dir / "evolved_manifest.json").exists()
        assert (run_dir / "baseline_manifest.json").exists()
        assert (run_dir / "metrics.json").exists()
        gate = _gate(run_dir)
        assert gate["decision"] == "deploy"
        assert gate["pr_created"]["pushed"] == "yes"
        assert gate["deploy_target"]["checks"] == [{
            "writer": "create_pr", "against": "origin/main:manifest.json",
            "found_sha256": None, "result": "error", "reason": "gh pr create failed: x",
        }]

    def test_create_pr_exception_is_recorded_then_reraised(
        self, temp_manifest: Path, tmp_path: Path,
    ):
        run_dir = tmp_path / "run"
        with patch(
            "evolution.tools.evolve_tool.write_gate_decision", wraps=write_gate_decision,
        ) as gate_spy, pytest.raises(RuntimeError) as info:
            _run_with_patched_pr(
                temp_manifest, run_dir,
                patch("evolution.tools.evolve_tool.create_pr", side_effect=RuntimeError("boom")),
                patch(
                    "evolution.tools.evolve_tool.find_git_root",
                    return_value=temp_manifest.resolve().parent,
                ),
            )

        assert not isinstance(info.value, PRFailed)
        assert str(info.value) == "boom"
        assert gate_spy.call_count == 1
        assert (run_dir / "evolved_manifest.json").exists()
        assert (run_dir / "baseline_manifest.json").exists()
        gate = _gate(run_dir)
        assert gate["decision"] == "deploy"
        assert gate["pr_created"]["status"] == "failed"
        assert gate["pr_created"]["reason"] == "RuntimeError: boom"
        assert gate["pr_created"]["pushed"] == "no"
        assert gate["deploy_target"]["checks"] == [{
            "writer": "create_pr", "against": "origin/main:manifest.json",
            "found_sha256": None, "result": "error", "reason": "RuntimeError: boom",
        }]
        assert gate["deploy_target"]["refused"] is False

    def test_find_git_root_exception_is_recorded_then_reraised(
        self, temp_manifest: Path, tmp_path: Path,
    ):
        run_dir = tmp_path / "run"
        with patch("evolution.tools.evolve_tool.create_pr") as create_pr_mock, \
                pytest.raises(ValueError):
            _run_with_patched_pr(
                temp_manifest, run_dir,
                patch("evolution.tools.evolve_tool.find_git_root", side_effect=ValueError("bad")),
            )

        create_pr_mock.assert_not_called()
        gate = _gate(run_dir)
        assert gate["pr_created"]["status"] == "failed"
        assert gate["pr_created"]["reason"] == "ValueError: bad"
        assert gate["deploy_target"]["checks"] == [{
            "writer": "create_pr", "against": str(temp_manifest.resolve()),
            "found_sha256": None, "result": "error", "reason": "ValueError: bad",
        }]

    def test_skipped_pr_returns_normally(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        _run_with_patched_pr(
            temp_manifest, run_dir,
            patch("evolution.tools.evolve_tool.find_git_root", return_value=None),
        )

        gate = _gate(run_dir)
        assert gate["pr_created"]["status"] == "skipped"
        assert gate["deploy_target"]["checks"] == []

    def test_failed_pr_does_not_skip_apply(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        result = PRResult(status="failed", reason="fetch failed")
        with patch("evolution.tools.evolve_tool.create_pr", return_value=result), patch(
            "evolution.tools.evolve_tool.find_git_root",
            return_value=temp_manifest.resolve().parent,
        ), pytest.raises(PRFailed):
            _run_deploy(temp_manifest, run_dir, create_pr_flag=True)

        assert _target(temp_manifest)["description"] == EVOLVED_DESCRIPTION
        checks = _gate(run_dir)["deploy_target"]["checks"]
        assert [(c["writer"], c["result"]) for c in checks] == [
            ("create_pr", "error"), ("apply", "matched"),
        ]

    def test_apply_refusal_outranks_failed_pr(self, temp_manifest: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        result = PRResult(status="failed", reason="fetch failed")

        def edit():
            temp_manifest.write_text(
                temp_manifest.read_text().replace("Run grep over", "Run ripgrep over")
            )

        with patch("evolution.tools.evolve_tool.create_pr", return_value=result), patch(
            "evolution.tools.evolve_tool.find_git_root",
            return_value=temp_manifest.resolve().parent,
        ), pytest.raises(DeployTargetChanged):
            _run_deploy(temp_manifest, run_dir, edit=edit, create_pr_flag=True)

        assert "Run ripgrep over" in temp_manifest.read_text()
        assert _target(temp_manifest)["description"] == "Find things."
        checks = _gate(run_dir)["deploy_target"]["checks"]
        assert [(c["writer"], c["result"]) for c in checks] == [
            ("create_pr", "error"), ("apply", "refused"),
        ]

    def test_push_failure_leaves_checkout_and_exits_five(self, tmp_path: Path):
        _, clone = self._repo(tmp_path)
        self._git(clone, "remote", "set-url", "--push", "origin", str(tmp_path / "nope.git"))
        status_before = self._git(clone, "status", "--porcelain")
        run_dir = tmp_path / "run"

        with pytest.raises(PRFailed) as info:
            self._run_pr(clone / "tools.json", run_dir)

        assert info.value.result.pushed == "no"
        assert info.value.run_dir == run_dir
        assert self._git(clone, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
        assert self._git(clone, "status", "--porcelain") == status_before
        assert self._git(clone, "branch", "--list", "evolve/*") == ""
        gate = _gate(run_dir)
        assert gate["pr_created"]["status"] == "failed"
        assert gate["pr_created"]["pushed"] == "no"

        with patch("evolution.tools.evolve_tool.evolve", side_effect=info.value):
            result = CliRunner().invoke(evolve_tool.main, [
                "--tool", "search_files", "--manifest", str(clone / "tools.json"), "--create-pr",
            ], env={"COLUMNS": "200"})

        assert result.exit_code == EXIT_PR_FAILED == 5
        flat = " ".join(result.output.replace("│", " ").split())
        assert "PR not opened" in flat
        assert "Nothing was pushed" in flat

    def test_neighbour_edit_upstream_is_base_changed(self, tmp_path: Path):
        bare, clone = self._repo(tmp_path)
        self._push_from_other(tmp_path, bare, lambda t: t.replace("Run grep over", "Run ripgrep over"))
        run_dir = tmp_path / "run"

        with pytest.raises(DeployTargetChanged) as excinfo:
            self._run_pr(clone / "tools.json", run_dir)

        assert excinfo.value.run_dir == run_dir
        gate = _gate(run_dir)
        assert gate["pr_created"]["status"] == "skipped"
        assert gate["pr_created"]["reason"].startswith("base_changed: ")
        check = gate["deploy_target"]["checks"][0]
        assert check["writer"] == "create_pr"
        assert check["against"] == "origin/main:tools.json"
        assert check["result"] == "refused"
        assert gate["deploy_target"]["refused"] is True

    def test_pr_keeps_unknown_keys_and_touches_only_target(self, tmp_path: Path):
        bare, clone = self._repo(tmp_path)
        run_dir = tmp_path / "run"

        self._run_pr(clone / "tools.json", run_dir)

        gate = _gate(run_dir)
        assert gate["pr_created"]["status"] == "created"
        branch = gate["pr_created"]["branch"]
        check = gate["deploy_target"]["checks"][0]
        assert (check["writer"], check["result"]) == ("create_pr", "matched")
        assert check["found_sha256"] == gate["deploy_target"]["read_sha256"]
        diff = self._git(bare, "diff", "main", branch, "--", "tools.json")
        changed = [
            ln for ln in diff.splitlines()
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))
        ]
        assert len(changed) == 2
        assert changed[0].startswith("-") and changed[1].startswith("+")
        assert all('"description"' in ln for ln in changed)
        assert EVOLVED_DESCRIPTION in changed[1]
        head = self._git(bare, "show", f"{branch}:tools.json")
        assert '"annotations"' in head and '"server"' in head

    def test_schema_only_upstream_edit_still_creates_pr(self, tmp_path: Path):
        bare, clone = self._repo(tmp_path)
        self._push_from_other(tmp_path, bare, lambda t: t.replace('"File name pattern"', '"Glob pattern"'))
        run_dir = tmp_path / "run"

        self._run_pr(clone / "tools.json", run_dir)

        pr_created = _gate(run_dir)["pr_created"]
        assert pr_created["status"] == "created"
        head = self._git(bare, "show", f"{pr_created['branch']}:tools.json")
        assert "Glob pattern" in head
        assert EVOLVED_DESCRIPTION in head

    @pytest.mark.parametrize(
        "edit",
        [
            lambda t: t + "{ not json",
            lambda t: '{"server": "demo"}\n',
            lambda t: "[" + t + "]\n",
        ],
        ids=["invalid_json", "no_tools_key", "top_level_list"],
    )
    def test_invalid_json_on_base_is_refused(self, tmp_path: Path, edit):
        bare, clone = self._repo(tmp_path)
        self._push_from_other(tmp_path, bare, edit)
        base_raw = subprocess.run(
            ["git", "-C", str(bare), "cat-file", "-p", "main:tools.json"],
            check=True, capture_output=True,
        ).stdout
        run_dir = tmp_path / "run"

        with pytest.raises(DeployTargetChanged):
            self._run_pr(clone / "tools.json", run_dir)

        gate = _gate(run_dir)
        assert gate["pr_created"]["reason"].startswith("base_changed: ")
        check = gate["deploy_target"]["checks"][0]
        assert check["result"] == "refused"
        assert check["found_sha256"] == hashlib.sha256(base_raw).hexdigest()

    def test_renderer_failure_still_writes_the_gate(self, tmp_path: Path):
        _, clone = self._repo(tmp_path)
        run_dir = tmp_path / "run"
        encode_error = UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates not allowed")

        with patch.object(
            MCPManifestSource, "render_evolved", side_effect=encode_error,
        ), patch(
            "evolution.tools.evolve_tool.write_gate_decision", wraps=write_gate_decision,
        ) as gate_spy, pytest.raises(PRFailed) as info:
            self._run_pr(clone / "tools.json", run_dir)

        assert info.value.run_dir == run_dir
        assert gate_spy.call_count == 1
        gate = _gate(run_dir)
        assert gate["pr_created"]["status"] == "failed"
        assert gate["pr_created"]["reason"].startswith("render failed: UnicodeEncodeError")
        (check,) = gate["deploy_target"]["checks"]
        assert check["result"] == "error"
        assert check["reason"].startswith("render failed: UnicodeEncodeError")
        assert check["found_sha256"] is None
        assert gate["deploy_target"]["refused"] is False
        assert self._git(clone, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
        assert self._git(clone, "branch", "--list", "evolve/*") == ""

    def test_pr_preserves_base_formatting_and_crlf(self, tmp_path: Path):
        text = (
            '{\n\t"tools": [\n\t\t{\n\t\t\t"name": "search_files",\n'
            '\t\t\t"description": "Find things. caf\u00e9",\n'
            '\t\t\t"inputSchema": {"type": "object", "properties": {}}\n\t\t}\n\t]\n}\n'
        )
        bare, clone = self._repo(tmp_path, text, attributes="*.json text eol=crlf\n")
        run_dir = tmp_path / "run"

        self._run_pr(clone / "tools.json", run_dir)

        pr_created = _gate(run_dir)["pr_created"]
        assert pr_created["status"] == "created"
        branch = pr_created["branch"]
        diff = self._git(bare, "diff", "main", branch, "--", "tools.json")
        changed = [
            ln for ln in diff.splitlines()
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))
        ]
        assert len(changed) == 2 and all('"description"' in ln for ln in changed)
        blob = self._git(bare, "show", f"{branch}:tools.json")
        base = self._git(bare, "show", "main:tools.json")
        assert blob == base.replace(
            '"Find things. caf\u00e9"', json.dumps(EVOLVED_DESCRIPTION, ensure_ascii=False)
        )
        assert "\r" not in blob

    def test_hermes_source_pr_is_skipped_without_git(self, hermes_tools: Path, tmp_path: Path):
        run_dir = tmp_path / "run"
        with _patch_stack(
            sat_report=_healthy_report(), fake_cache=MagicMock(),
            evolved_description=EVOLVED_DESCRIPTION, holdout_evolved_mean=0.5,
        ), patch(
            "evolution.tools.evolve_tool._holdout_evaluate_with_metric",
            return_value=HoldoutRows(0.5, [0.5] * 10),
        ), patch(
            "evolution.tools.evolve_tool.dspy.GEPA", new=_drifting_gepa(lambda: None),
        ), patch("evolution.core.pr_automation.subprocess.run") as run:
            _run_evolve(
                manifest_path=hermes_tools, output_dir=run_dir,
                extra_kwargs={"create_pr_flag": True},
            )

        run.assert_not_called()
        gate = _gate(run_dir)
        assert gate["pr_created"]["status"] == "skipped"
        assert gate["pr_created"]["reason"].startswith("pr_unsupported_source")
        check = gate["deploy_target"]["checks"][0]
        assert check == {
            "writer": "create_pr",
            "against": str(hermes_tools.resolve()),
            "found_sha256": None,
            "result": "skipped",
            "reason": "pr_unsupported_source",
        }
        assert gate["deploy_target"]["refused"] is False
