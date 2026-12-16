"""--apply on a prompt section writes only while the live section still has the
text the run read; edits elsewhere in the file survive.

Drift is injected inside the closed-loop gate's ``validate``: the
``_prompt_builder_guard`` byte-restores ``prompt_builder.py`` after GEPA, so an
edit made any earlier would be undone before the deploy reads the target.
"""

from __future__ import annotations

import ast
import contextlib
import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from evolution.core.deploy_target import (
    EXIT_DEPLOY_TARGET_CHANGED,
    DeployTargetChanged,
    DeployTargetLocked,
    attempt_deploy_write,
    deploy_target_block,
    text_sha256,
)
from evolution.core.quality_gate import write_gate_decision
from evolution.prompts import evolve_prompt_section as eps
from evolution.prompts.backend import build_backend
from evolution.prompts.claude_prompt_source import ClaudeCodePromptSource
from evolution.prompts.hermes_prompt_source import HermesPromptSource
from evolution.validation.validator import exclusive_target_lock
from tests.prompts.test_evolve_prompt_section_unchanged import (
    _BASELINE,
    _MOD,
    _POLICY,
    _SECTION,
    _FakeValidator,
    _gate,
    _report,
    _run_claude_routing,
    _run_hermes,
)

_EVOLVED = "Save durable, specific facts about the user's preferences."
_CLAUDE_EVOLVED = _POLICY + " Always."


def _region(name: str, body: str) -> str:
    return f"<!-- evolve:{name} start -->\n{body}\n<!-- evolve:{name} end -->\n"


@contextlib.contextmanager
def _during_gate(action):
    """Run ``action`` inside the deploy gate's validate, then return its report."""
    real = _FakeValidator.validate

    def validate(self, inputs):
        action()
        return real(self, inputs)

    with patch.object(_FakeValidator, "validate", new=validate):
        yield


@contextlib.contextmanager
def _count_gate_writes():
    with patch(f"{_MOD}.write_gate_decision", wraps=write_gate_decision) as spy:
        yield spy


def _builder(tmp_path: Path) -> Path:
    return tmp_path / "agent" / "prompt_builder.py"


def _claude_backend(tmp_path: Path, text: str):
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text(text)
    backend = build_backend(
        "claude", section_name="CONV", hermes_repo=None, claude_md=claude_md,
        output_dir=tmp_path / "out", agent_model=None, task_timeout_seconds=None,
        baseline_override_file=None,
    )
    return backend, claude_md


class TestPromptBackendDeploy:
    def test_deploy_returns_applied_and_writes(self, tmp_path):
        backend, claude_md = _claude_backend(tmp_path, "# P\n" + _region("CONV", "Use uv."))

        assert backend.target_region_sha256 == text_sha256("Use uv.")
        assert backend.deploy("CONV", "new") == "applied"
        assert ClaudeCodePromptSource(claude_md).read("CONV") == "new"

    def test_deploy_refuses_changed_region(self, tmp_path):
        backend, claude_md = _claude_backend(tmp_path, "# P\n" + _region("CONV", "Use uv."))
        claude_md.write_text("# P\n" + _region("CONV", "Use poetry."))
        before = claude_md.read_bytes()

        with pytest.raises(DeployTargetChanged) as info:
            backend.deploy("CONV", "new")

        assert info.value.found_sha256 == text_sha256("Use poetry.")
        assert claude_md.read_bytes() == before

    def test_attempt_deploy_write_records_matched_for_backend(self, tmp_path):
        backend, _ = _claude_backend(tmp_path, _region("CONV", "Use uv."))
        block = deploy_target_block(
            unit="section", path=str(backend.deploy_target),
            read_sha256=backend.target_region_sha256,
        )

        held = attempt_deploy_write(
            block, writer="apply", against=str(backend.deploy_target),
            write=lambda: backend.deploy("CONV", "new"),
        )

        assert held is None
        assert block["checks"][0]["result"] == "matched"


class TestHermesApply:
    def test_hermes_constant_edit_during_gate_refuses(self, tmp_path):
        builder = _builder(tmp_path)
        user_text = 'MEMORY_GUIDANCE = "User edited this."\n'

        with _during_gate(lambda: builder.write_text(user_text)), _count_gate_writes() as spy, \
                pytest.raises(DeployTargetChanged) as info:
            _run_hermes(tmp_path, _EVOLVED, [_report("pass", wins=1)], apply=True)

        out = tmp_path / "out"
        gate = _gate(out)
        assert builder.read_text() == user_text
        assert gate["decision"] == "deploy"
        assert gate["deploy_target"]["unit"] == "section"
        assert gate["deploy_target"]["read_sha256"] == text_sha256(_BASELINE)
        assert gate["deploy_target"]["checks"][0]["result"] == "refused"
        assert gate["deploy_target"]["checks"][0]["found_sha256"] == text_sha256("User edited this.")
        assert gate["deploy_target"]["refused"] is True
        assert (out / "deployed_section.txt").read_text() == _EVOLVED
        assert not (out / "metrics.json").exists()
        assert spy.call_count == 1
        assert info.value.run_dir == out

    def test_hermes_other_constant_edit_is_applied(self, tmp_path):
        builder = _builder(tmp_path)

        def edit_other():
            builder.write_text('OTHER = "kept"\n\n' + builder.read_text())

        with _during_gate(edit_other):
            result, gate, _, _ = _run_hermes(
                tmp_path, _EVOLVED, [_report("pass", wins=1)], apply=True,
            )

        source = HermesPromptSource(tmp_path)
        assert result["applied"] is True
        ast.parse(builder.read_bytes())
        assert builder.read_text().startswith('OTHER = "kept"\n\n')
        assert source.read("OTHER") == "kept"
        assert source.read(_SECTION) == _EVOLVED
        assert gate["deploy_target"]["checks"][0]["result"] == "matched"
        assert gate["deploy_target"]["checks"][0]["found_sha256"] == text_sha256(_BASELINE)

    def test_hermes_lock_held_refuses(self, tmp_path):
        builder = _builder(tmp_path)
        with contextlib.ExitStack() as lock_holder:
            def hold_lock():
                lock_holder.enter_context(exclusive_target_lock(builder.parent))

            with _during_gate(hold_lock), _count_gate_writes() as spy, \
                    pytest.raises(DeployTargetLocked):
                _run_hermes(tmp_path, _EVOLVED, [_report("pass", wins=1)], apply=True)

        gate = _gate(tmp_path / "out")
        check = gate["deploy_target"]["checks"][0]
        assert check["result"] == "refused"
        assert check["reason"] == "target_locked"
        assert gate["deploy_target"]["refused"] is True
        assert spy.call_count == 1
        assert HermesPromptSource(tmp_path).read(_SECTION) == _BASELINE

    def test_hermes_lock_is_taken_on_the_real_file_directory(self, tmp_path):
        from unittest.mock import MagicMock

        from evolution.prompts import backend as backend_mod

        real_dir = tmp_path / "real"
        real_dir.mkdir()
        link_dir = tmp_path / "agent"
        link_dir.mkdir()
        (real_dir / "prompt_builder.py").write_text("X = 1\n")
        link = link_dir / "prompt_builder.py"
        link.symlink_to(real_dir / "prompt_builder.py")
        locked = []

        @contextlib.contextmanager
        def record(dir_path):
            locked.append(Path(os.path.realpath(dir_path)))
            yield

        backend = backend_mod.PromptBackend(
            source=MagicMock(spec=HermesPromptSource),
            installer=MagicMock(),
            runner=MagicMock(),
            baseline_text="X",
            deploy_target=link,
            target_region_sha256=None,
        )
        with patch.object(backend_mod, "exclusive_target_lock", record), \
                patch.object(backend_mod.PromptBackend, "_check_and_write", return_value="applied"):
            assert backend.deploy(_SECTION, "new") == "applied"
        assert locked == [Path(os.path.realpath(real_dir))]

    def test_hermes_builder_deleted_refuses(self, tmp_path):
        builder = _builder(tmp_path)

        with _during_gate(builder.unlink), pytest.raises(DeployTargetChanged) as info:
            _run_hermes(tmp_path, _EVOLVED, [_report("pass", wins=1)], apply=True)

        check = _gate(tmp_path / "out")["deploy_target"]["checks"][0]
        assert info.value.found_sha256 is None
        assert check["result"] == "refused"
        assert check["found_sha256"] is None
        assert not builder.exists()

    def test_deploy_without_apply_records_block_without_checks(self, tmp_path):
        result, gate, builder, before = _run_hermes(
            tmp_path, _EVOLVED, [_report("pass", wins=1)],
        )

        assert result["applied"] is False
        assert gate["deploy_target"]["checks"] == []
        assert gate["deploy_target"]["refused"] is False
        assert (tmp_path / "out" / "deployed_section.txt").read_text() == _EVOLVED
        assert builder.read_bytes() == before

    def test_floor_deploy_writes_baseline_plus_floor_file(self, tmp_path):
        result, gate, _, _ = _run_hermes(
            tmp_path, _BASELINE, [_report("pass", wins=1), _report("pass")],
            floor_text="FLOOR", apply=True,
        )

        assert gate["reason"] == "floor_fallback"
        deployed = (tmp_path / "out" / "deployed_section.txt").read_text()
        assert deployed == _BASELINE + "\n\n" + "FLOOR"
        assert gate["deploy_target"]["checks"][0]["result"] == "matched"


class TestClaudeApply:
    def _claude_md(self, tmp_path: Path) -> Path:
        return tmp_path / "CLAUDE.md"

    def test_claude_region_edit_refuses(self, tmp_path):
        claude_md = self._claude_md(tmp_path)
        claude_md.write_text("# Project\n" + _region("POLICY", _POLICY))
        edited = "# Project\n" + _region("POLICY", "User's own policy.")

        with _during_gate(lambda: claude_md.write_text(edited)), \
                pytest.raises(DeployTargetChanged):
            _run_claude_routing(tmp_path, apply=True)

        gate = _gate(tmp_path / "out")
        assert claude_md.read_text() == edited
        assert gate["deploy_target"]["checks"][0]["result"] == "refused"
        assert (tmp_path / "out" / "deployed_section.txt").read_text() == _CLAUDE_EVOLVED

    def test_claude_edit_outside_region_is_applied_and_kept(self, tmp_path):
        claude_md = self._claude_md(tmp_path)
        claude_md.write_text("# Project\n" + _region("POLICY", _POLICY))

        def edit_outside():
            claude_md.write_text(claude_md.read_text() + "\n## Notes\nKeep me.\n")

        with _during_gate(edit_outside):
            _, gate = _run_claude_routing(tmp_path, apply=True)

        assert "## Notes\nKeep me." in claude_md.read_text()
        assert ClaudeCodePromptSource(claude_md).read("POLICY") == _CLAUDE_EVOLVED
        assert gate["deploy_target"]["checks"][0]["result"] == "matched"

    def test_override_with_unchanged_live_region_is_applied(self, tmp_path):
        claude_md = self._claude_md(tmp_path)
        claude_md.write_text("# Project\n" + _region("POLICY", "Live policy."))

        _, gate = _run_claude_routing(tmp_path, apply=True)

        assert gate["deploy_target"]["read_sha256"] == text_sha256("Live policy.")
        assert gate["deploy_target"]["checks"][0]["result"] == "matched"
        assert ClaudeCodePromptSource(claude_md).read("POLICY") == _CLAUDE_EVOLVED

    def test_override_absent_region_stays_absent_is_appended(self, tmp_path):
        claude_md = self._claude_md(tmp_path)
        claude_md.write_text("# Project\n")

        _, gate = _run_claude_routing(tmp_path, apply=True)

        assert gate["deploy_target"]["read_sha256"] is None
        assert gate["deploy_target"]["checks"][0]["result"] == "matched"
        assert claude_md.read_text() == "# Project\n" + _region("POLICY", _CLAUDE_EVOLVED)

    def test_override_region_appearing_mid_run_refuses(self, tmp_path):
        claude_md = self._claude_md(tmp_path)
        claude_md.write_text("# Project\n")
        appeared = "# Project\n" + _region("POLICY", "Someone else's policy.")

        with _during_gate(lambda: claude_md.write_text(appeared)), \
                pytest.raises(DeployTargetChanged) as info:
            _run_claude_routing(tmp_path, apply=True)

        check = _gate(tmp_path / "out")["deploy_target"]["checks"][0]
        assert info.value.expected_sha256 is None
        assert check["result"] == "refused"
        assert check["found_sha256"] == text_sha256("Someone else's policy.")
        assert claude_md.read_text() == appeared

    def test_duplicated_region_errors_but_gate_written_once(self, tmp_path):
        claude_md = self._claude_md(tmp_path)
        claude_md.write_text("# Project\n" + _region("POLICY", _POLICY))

        def duplicate():
            claude_md.write_text(claude_md.read_text() + _region("POLICY", "again"))

        with _during_gate(duplicate), _count_gate_writes() as spy, \
                pytest.raises(ValueError, match="multiple times"):
            _run_claude_routing(tmp_path, apply=True)

        check = _gate(tmp_path / "out")["deploy_target"]["checks"][0]
        assert check["result"] == "error"
        assert check["reason"].startswith("ValueError:")
        assert spy.call_count == 1


class TestCli:
    def test_refusal_exits_four_with_panel(self, tmp_path):
        repo = tmp_path / "repo"
        (repo / "agent").mkdir(parents=True)
        (repo / "agent" / "prompt_builder.py").write_text(f'{_SECTION} = "{_BASELINE}"\n')
        suite = tmp_path / "s.jsonl"
        suite.write_text("")
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        for name in ("evolved_section.txt", "baseline_section.txt", "deployed_section.txt"):
            (run_dir / name).write_text(_EVOLVED)
        refusal = DeployTargetChanged(
            writer="apply", target=str(repo / "agent" / "prompt_builder.py"),
            unit="section", expected_sha256="a" * 64, found_sha256="b" * 64,
        )
        refusal.run_dir = run_dir

        with patch.object(eps, "evolve_prompt_section", side_effect=refusal):
            result = CliRunner().invoke(eps.main, [
                "--section", _SECTION, "--hermes-repo", str(repo),
                "--tasks", str(suite), "--apply",
            ])

        assert result.exit_code == EXIT_DEPLOY_TARGET_CHANGED == 4
        assert "Deploy refused" in result.output
        assert "--apply refused" in result.output
        output = re.sub(r"[\s│]", "", result.output)
        for name in ("evolved_section.txt", "baseline_section.txt", "deployed_section.txt"):
            assert name in output
