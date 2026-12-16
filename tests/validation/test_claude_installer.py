"""ClaudeAppendPromptInstaller — candidate append-prompt for closed-loop validation."""
import stat

import pytest

from evolution.validation.artifact_installer import ClaudeAppendPromptInstaller


def test_baseline_written_at_construction(tmp_path):
    inst = ClaudeAppendPromptInstaller(workdir=tmp_path, baseline_text="seed conventions")
    assert inst.target_path.read_text() == "seed conventions"
    assert inst.target_path.parent == tmp_path


def test_install_overwrites_with_candidate(tmp_path):
    inst = ClaudeAppendPromptInstaller(workdir=tmp_path, baseline_text="seed")
    src = tmp_path / "cand.txt"
    src.write_text("evolved conventions")
    sha = inst.install(src)
    assert inst.target_path.read_text() == "evolved conventions"
    assert len(sha) == 64


def test_install_text_helper(tmp_path):
    inst = ClaudeAppendPromptInstaller(workdir=tmp_path, baseline_text="seed")
    inst.install_text("direct text")
    assert inst.target_path.read_text() == "direct text"


def test_verify_backup_rejects_empty(tmp_path):
    inst = ClaudeAppendPromptInstaller(workdir=tmp_path, baseline_text="x")
    bad = tmp_path / "empty"
    bad.write_bytes(b"")
    with pytest.raises(ValueError):
        inst.verify_backup(bad)


def test_verify_backup_accepts_valid_utf8(tmp_path):
    inst = ClaudeAppendPromptInstaller(workdir=tmp_path, baseline_text="x")
    ok = tmp_path / "ok"
    ok.write_text("some conventions")
    inst.verify_backup(ok)  # no raise


def test_missing_workdir_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        ClaudeAppendPromptInstaller(workdir=tmp_path / "nope", baseline_text="x")


def _mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_append_file_is_private_in_a_permissive_workdir(tmp_path, set_umask):
    set_umask(0o022)
    tmp_path.chmod(0o755)
    inst = ClaudeAppendPromptInstaller(workdir=tmp_path, baseline_text="seed")
    assert oct(_mode(inst.target_path)) == "0o600"
    src = tmp_path / "cand.txt"
    src.write_text("evolved")
    inst.install(src)
    assert oct(_mode(inst.target_path)) == "0o600"
    inst.install_text("y")
    assert oct(_mode(inst.target_path)) == "0o600"


def test_every_append_write_passes_private_mode(tmp_path, monkeypatch):
    from evolution.validation import artifact_installer as mod

    real = mod._atomic_write_bytes
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "_atomic_write_bytes", spy)
    inst = ClaudeAppendPromptInstaller(workdir=tmp_path, baseline_text="seed")
    src = tmp_path / "cand.txt"
    src.write_text("evolved")
    inst.install(src)
    inst.install_text("y")
    assert [c.get("new_file_mode") for c in calls] == [0o600, 0o600, 0o600]


def test_existing_permissive_append_file_is_made_private(tmp_path):
    existing = tmp_path / "append_system_prompt.txt"
    existing.write_text("old")
    existing.chmod(0o644)
    inst = ClaudeAppendPromptInstaller(workdir=tmp_path, baseline_text="seed")
    assert oct(_mode(inst.target_path)) == "0o600"

    inst.target_path.chmod(0o644)
    inst.install_text("y")
    assert oct(_mode(inst.target_path)) == "0o600"

    src = tmp_path / "cand.txt"
    src.write_text("evolved")
    inst.target_path.chmod(0o644)
    inst.install(src)
    assert oct(_mode(inst.target_path)) == "0o600"
    assert inst.target_path.read_text() == "evolved"
