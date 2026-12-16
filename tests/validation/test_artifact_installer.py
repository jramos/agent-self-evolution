"""Tests for HermesToolDescriptionInstaller._extract_description.

Verifies the installer accepts both input shapes the harness sees in
practice:
  - Hermes tool-module .py file (a hand-edited baseline)
  - MCP-shape manifest .json (evolve_tool's output, plumbed through
    --benchmark-cmd as EVOLVED_PATH / BASELINE_PATH)
"""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from evolution.validation.artifact_installer import HermesToolDescriptionInstaller


# ---- Hermes .py fixture ----

_PY_FIXTURE = '''\
"""Stub tool module."""

from tools.registry import registry

PATCH_SCHEMA = {
    "name": "patch",
    "description": "Apply targeted edits.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}

registry.register(PATCH_SCHEMA, lambda **kw: None)
'''


# ---- MCP JSON fixture ----

_JSON_FIXTURE = {
    "tools": [
        {
            "name": "patch",
            "description": "Apply targeted edits from JSON.",
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        }
    ]
}


@pytest.fixture
def fake_hermes_repo(tmp_path):
    """A minimal hermes-agent-shaped repo with a registry stub + the patch
    tool. Just enough that HermesToolSource discovers it."""
    repo = tmp_path / "hermes-agent"
    tools = repo / "tools"
    tools.mkdir(parents=True)
    # Minimal registry stub so the AST walker doesn't choke on imports.
    (tools / "__init__.py").write_text("")
    (tools / "registry.py").write_text(
        "class _Registry:\n"
        "    def register(self, schema, handler):\n"
        "        pass\n"
        "registry = _Registry()\n"
    )
    (tools / "file_tools.py").write_text(_PY_FIXTURE)
    return repo


class TestExtractDescription:
    def test_extracts_from_hermes_py_module(self, fake_hermes_repo, tmp_path):
        evolved_py = tmp_path / "evolved_file_tools.py"
        evolved_py.write_text(_PY_FIXTURE.replace(
            '"description": "Apply targeted edits."',
            '"description": "Evolved patch description."',
        ))
        installer = HermesToolDescriptionInstaller(
            hermes_repo=fake_hermes_repo,
            tool_name="patch",
        )
        desc = installer._extract_description(evolved_py)
        assert desc == "Evolved patch description."

    def test_extracts_from_mcp_manifest_json(self, fake_hermes_repo, tmp_path):
        evolved_json = tmp_path / "evolved_manifest.json"
        evolved_json.write_text(json.dumps(_JSON_FIXTURE))
        installer = HermesToolDescriptionInstaller(
            hermes_repo=fake_hermes_repo,
            tool_name="patch",
        )
        desc = installer._extract_description(evolved_json)
        assert desc == "Apply targeted edits from JSON."

    def test_extracts_from_mcp_manifest_json_relative_path(
        self, fake_hermes_repo, tmp_path, monkeypatch
    ):
        # Reproduces the --benchmark-cmd flow: EVOLVED_PATH arrives as a
        # path relative to the orchestrator's CWD (e.g.
        # "output/tools/<ts>/evolved_manifest.json"). The prior impl piped
        # this through MCPManifestSource.find_manifest, which prepended the
        # input's own parent and doubled the path.
        out_dir = tmp_path / "output" / "tools" / "run1"
        out_dir.mkdir(parents=True)
        (out_dir / "evolved_manifest.json").write_text(json.dumps(_JSON_FIXTURE))
        monkeypatch.chdir(tmp_path)
        installer = HermesToolDescriptionInstaller(
            hermes_repo=fake_hermes_repo,
            tool_name="patch",
        )
        rel_path = Path("output/tools/run1/evolved_manifest.json")
        desc = installer._extract_description(rel_path)
        assert desc == "Apply targeted edits from JSON."

    def test_json_target_tool_missing_raises(self, fake_hermes_repo, tmp_path):
        evolved_json = tmp_path / "evolved_manifest.json"
        evolved_json.write_text(json.dumps({
            "tools": [
                {"name": "other_tool", "description": "x", "inputSchema": {}}
            ]
        }))
        installer = HermesToolDescriptionInstaller(
            hermes_repo=fake_hermes_repo,
            tool_name="patch",
        )
        with pytest.raises(KeyError):
            installer._extract_description(evolved_json)


# ---------------------------------------------------------------------------
# SkillFileInstaller
# ---------------------------------------------------------------------------


from evolution.validation.artifact_installer import SkillFileInstaller


@pytest.fixture
def baseline_skill(tmp_path):
    """A read-only source skill directory the installer must not mutate."""
    src_root = tmp_path / "source_skills" / "systematic_debugging"
    src_root.mkdir(parents=True)
    skill_md = src_root / "SKILL.md"
    skill_md.write_text(
        "---\nname: systematic_debugging\n---\n\n# Baseline body\n"
    )
    # Sibling file the skill might reference — must also be copied.
    (src_root / "examples.md").write_text("baseline examples")
    return skill_md


class TestSkillFileInstallerConstruction:
    def test_copies_skill_directory_into_workdir(self, baseline_skill, tmp_path):
        workdir = tmp_path / "workdir"
        workdir.mkdir()
        installer = SkillFileInstaller(
            skill_source_path=baseline_skill,
            skill_name="systematic_debugging",
            workdir=workdir,
        )
        # The target_path lives under the workdir.
        assert installer.target_path == (
            workdir / "skills" / "systematic_debugging" / "SKILL.md"
        )
        assert installer.target_path.is_file()
        # Sibling files are copied too — agents may reference them.
        sibling = workdir / "skills" / "systematic_debugging" / "examples.md"
        assert sibling.is_file()
        assert sibling.read_text() == "baseline examples"

    def test_skills_src_attribute_points_at_skills_root(self, baseline_skill, tmp_path):
        # The validator threads this into TaskRunContext so the runner
        # can stage it into its per-task sandbox.
        workdir = tmp_path / "workdir"
        workdir.mkdir()
        installer = SkillFileInstaller(
            skill_source_path=baseline_skill,
            skill_name="systematic_debugging",
            workdir=workdir,
        )
        assert installer.skills_src == workdir / "skills"

    def test_missing_source_raises(self, tmp_path):
        workdir = tmp_path / "workdir"
        workdir.mkdir()
        with pytest.raises(FileNotFoundError):
            SkillFileInstaller(
                skill_source_path=tmp_path / "does_not_exist.md",
                skill_name="x",
                workdir=workdir,
            )

    def test_missing_workdir_raises(self, baseline_skill, tmp_path):
        with pytest.raises(NotADirectoryError):
            SkillFileInstaller(
                skill_source_path=baseline_skill,
                skill_name="x",
                workdir=tmp_path / "does_not_exist",
            )


class TestSkillFileInstallerInstall:
    def test_install_overwrites_target_with_candidate_text(self, baseline_skill, tmp_path):
        workdir = tmp_path / "workdir"
        workdir.mkdir()
        installer = SkillFileInstaller(
            skill_source_path=baseline_skill,
            skill_name="systematic_debugging",
            workdir=workdir,
        )
        candidate = tmp_path / "candidate.md"
        candidate.write_text("# Evolved body\n")
        sha = installer.install(candidate)
        assert installer.target_path.read_text() == "# Evolved body\n"
        # Returned sha matches the post-install bytes.
        import hashlib
        assert sha == hashlib.sha256(b"# Evolved body\n").hexdigest()

    def test_install_does_not_mutate_source(self, baseline_skill, tmp_path):
        """The whole point of the workdir copy: the user's actual skill
        on disk is never touched, even when we install a candidate."""
        workdir = tmp_path / "workdir"
        workdir.mkdir()
        original = baseline_skill.read_text()
        installer = SkillFileInstaller(
            skill_source_path=baseline_skill,
            skill_name="systematic_debugging",
            workdir=workdir,
        )
        candidate = tmp_path / "candidate.md"
        candidate.write_text("# Different body\n")
        installer.install(candidate)
        assert baseline_skill.read_text() == original


class TestSkillFileInstallerVerifyBackup:
    def _installer(self, baseline_skill, tmp_path):
        workdir = tmp_path / "workdir"
        workdir.mkdir()
        return SkillFileInstaller(
            skill_source_path=baseline_skill,
            skill_name="systematic_debugging",
            workdir=workdir,
        )

    def test_accepts_valid_utf8_backup(self, baseline_skill, tmp_path):
        installer = self._installer(baseline_skill, tmp_path)
        backup = tmp_path / "backup.md"
        backup.write_text("# Some skill text\n")
        # Does not raise.
        installer.verify_backup(backup)

    def test_rejects_empty_backup(self, baseline_skill, tmp_path):
        installer = self._installer(baseline_skill, tmp_path)
        backup = tmp_path / "backup.md"
        backup.write_bytes(b"")
        with pytest.raises(ValueError, match="empty"):
            installer.verify_backup(backup)

    def test_rejects_invalid_utf8(self, baseline_skill, tmp_path):
        installer = self._installer(baseline_skill, tmp_path)
        backup = tmp_path / "backup.md"
        backup.write_bytes(b"\xff\xfe\x00\x00invalid")
        with pytest.raises(ValueError, match="not valid UTF-8"):
            installer.verify_backup(backup)


# ---- HermesPromptSectionInstaller ----

import textwrap

from evolution.validation.artifact_installer import (
    HermesPromptSectionInstaller,
    sha256_of,
)


def _fake_hermes_repo(tmp_path: Path) -> Path:
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "prompt_builder.py").write_text(textwrap.dedent('''\
        """Stub prompt_builder."""

        MEMORY_GUIDANCE = (
            "You have persistent memory. "
            "Save durable facts."
        )

        SKILLS_GUIDANCE = "After a complex task, save the approach."
    '''))
    return tmp_path


class TestHermesPromptSectionInstaller:
    def test_target_path_is_prompt_builder(self, tmp_path):
        repo = _fake_hermes_repo(tmp_path)
        installer = HermesPromptSectionInstaller(repo, "MEMORY_GUIDANCE")
        assert installer.target_path == repo / "agent" / "prompt_builder.py"

    def test_install_splices_candidate_and_returns_sha(self, tmp_path):
        repo = _fake_hermes_repo(tmp_path)
        installer = HermesPromptSectionInstaller(repo, "MEMORY_GUIDANCE")
        candidate = tmp_path / "candidate.txt"
        candidate.write_text("EVOLVED memory guidance body.")

        returned_sha = installer.install(candidate)

        pb = repo / "agent" / "prompt_builder.py"
        assert returned_sha == sha256_of(pb)
        # The new text is live; the sibling section is untouched.
        from evolution.prompts.hermes_prompt_source import HermesPromptSource
        src = HermesPromptSource(repo)
        assert src.read("MEMORY_GUIDANCE") == "EVOLVED memory guidance body."
        assert src.read("SKILLS_GUIDANCE") == "After a complex task, save the approach."
        # File still parses.
        import ast
        ast.parse(pb.read_text())

    def test_verify_backup_rejects_non_python(self, tmp_path):
        repo = _fake_hermes_repo(tmp_path)
        installer = HermesPromptSectionInstaller(repo, "MEMORY_GUIDANCE")
        bad = tmp_path / "bad.cl_backup"
        bad.write_text("def broken(:\n")
        with pytest.raises(SyntaxError):
            installer.verify_backup(bad)

    def test_verify_backup_accepts_valid_python(self, tmp_path):
        repo = _fake_hermes_repo(tmp_path)
        installer = HermesPromptSectionInstaller(repo, "MEMORY_GUIDANCE")
        good = tmp_path / "good.cl_backup"
        good.write_text("X = 'ok'\n")
        installer.verify_backup(good)  # must not raise


# ---------------------------------------------------------------------------
# HermesToolDescriptionInstaller against a real ClosedLoopValidator
# ---------------------------------------------------------------------------

_TWO_SCHEMA_MODULE = '''\
READ_FILE_SCHEMA = {
    "name": "read_file",
    "description": "Read a file.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}

WRITE_FILE_SCHEMA = {
    "name": "write_file",
    "description": "Write a file.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}
'''


class TestHermesToolDescriptionInstallerIntegration:
    def _repo(self, tmp_path: Path) -> Path:
        root = tmp_path / "hermes"
        (root / "tools").mkdir(parents=True)
        (root / "tools" / "file_tools.py").write_text(_TWO_SCHEMA_MODULE)
        return root

    def test_validator_round_trip_restores_live_file(self, tmp_path):
        from evolution.tools.hermes_source import HermesToolSource
        from evolution.validation.agent_runner import AgentRunResult
        from evolution.validation.task import TaskSuite
        from evolution.validation.validator import ClosedLoopValidator, ValidationInputs

        root = self._repo(tmp_path)
        live = root / "tools" / "file_tools.py"
        original = live.read_bytes()

        suite_path = tmp_path / "suite.jsonl"
        suite_path.write_text("".join(
            json.dumps({"task_id": f"t{i}", "user_message": "read it", "expected_tools": ["read_file"]})
            + "\n"
            for i in range(2)
        ))
        baseline = tmp_path / "baseline_file_tools.py"
        baseline.write_text(_TWO_SCHEMA_MODULE)
        evolved = tmp_path / "evolved_manifest.json"
        evolved.write_text(json.dumps({"tools": [
            {"name": "read_file", "description": "Evolved read.", "inputSchema": {}},
            {"name": "write_file", "description": "Write a file.", "inputSchema": {}},
        ]}))

        seen: list[str] = []

        class _RecordingRunner:
            def run(self, ctx):
                manifest = HermesToolSource(root / "tools").find_manifest(root / "tools")
                seen.append(manifest.find_tool("read_file").description)
                return AgentRunResult(
                    tool_calls_seq=["read_file"], final_text_tail="ok",
                    duration_seconds=0.1, model_name="test-model",
                )

        validator = ClosedLoopValidator(
            installer=HermesToolDescriptionInstaller(root, "read_file"),
            runner=_RecordingRunner(),
            reps=1,
        )
        validator.validate(ValidationInputs(
            tool_name="read_file",
            suite=TaskSuite.from_jsonl(suite_path),
            baseline_artifact=baseline,
            evolved_artifact=evolved,
        ))

        assert seen == ["Read a file.", "Read a file.", "Evolved read.", "Evolved read."]
        assert live.read_bytes() == original
        assert not list((root / "tools").glob("*.cl_backup"))
        assert not list((root / "tools").glob("*.bak"))

    def test_install_uses_fresh_offsets_after_line_shift(self, tmp_path):
        import ast

        from evolution.tools.hermes_source import HermesToolSource

        root = self._repo(tmp_path)
        installer = HermesToolDescriptionInstaller(root, "read_file")
        live = root / "tools" / "file_tools.py"
        live.write_text('"""Header."""\n' + live.read_text())
        evolved = tmp_path / "evolved_manifest.json"
        evolved.write_text(json.dumps({"tools": [
            {"name": "read_file", "description": "Evolved read.", "inputSchema": {}},
        ]}))

        installer.install(evolved)

        ast.parse(live.read_bytes())
        assert live.read_text().splitlines()[0] == '"""Header."""'
        manifest = HermesToolSource(root / "tools").find_manifest(root / "tools")
        assert manifest.find_tool("read_file").description == "Evolved read."
        assert manifest.find_tool("write_file").description == "Write a file."

    def test_install_reports_a_tool_missing_from_the_live_manifest(self, tmp_path):
        root = self._repo(tmp_path)
        installer = HermesToolDescriptionInstaller(root, "read_file")
        live = root / "tools" / "file_tools.py"
        live.write_text(live.read_text().replace('"name": "read_file"', '"name": "load_file"'))
        before = live.read_bytes()
        evolved = tmp_path / "evolved_manifest.json"
        evolved.write_text(json.dumps({"tools": [
            {"name": "read_file", "description": "Evolved read.", "inputSchema": {}},
        ]}))

        with pytest.raises(KeyError, match="target tool 'read_file' not in manifest"):
            installer.install(evolved)
        assert live.read_bytes() == before


def test_no_public_atomic_write_bytes_in_installer_module():
    import evolution.validation.artifact_installer as m

    assert not hasattr(m, "atomic_write_bytes")


def test_skill_installer_write_keeps_copied_mode(baseline_skill, tmp_path):
    baseline_skill.chmod(0o755)
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    inst = SkillFileInstaller(
        skill_source_path=baseline_skill,
        skill_name="systematic_debugging",
        workdir=workdir,
    )
    cand = tmp_path / "cand.md"
    cand.write_text("---\nname: systematic_debugging\n---\n\n# Evolved\n")
    inst.install(cand)
    assert oct(stat.S_IMODE(inst.target_path.stat().st_mode)) == "0o755"
