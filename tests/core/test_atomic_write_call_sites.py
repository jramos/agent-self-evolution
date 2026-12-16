"""Every write that replaces a user's file goes through ``evolution.core.atomic_write``.

A private temp-file-plus-replace copy drifts from the helper in what it
preserves (mode, group, symlink), so any module outside ``_ALLOWED`` that
calls a replace/rename primitive fails here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

_ALLOWED = {
    "evolution/core/atomic_write.py",
    "evolution/core/pr_automation.py",
    "evolution/core/split_snapshot.py",
    "evolution/code/_outcome_plugin.py",
}

_MIGRATED = [
    "evolution/tools/tool_source.py",
    "evolution/tools/hermes_source.py",
    "evolution/prompts/hermes_prompt_source.py",
    "evolution/prompts/claude_prompt_source.py",
    "evolution/skills/evolve_skill.py",
    "evolution/validation/artifact_installer.py",
    "evolution/validation/validator.py",
    "evolution/prompts/evolve_prompt_section.py",
]

_QUALIFIED = {("os", "replace"), ("os", "rename"), ("shutil", "move")}


def _is_replace_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    func = node.func
    if isinstance(func.value, ast.Name) and (func.value.id, func.attr) in _QUALIFIED:
        return True
    # Path.replace/rename take one target; str.replace takes two and is excluded.
    return (
        func.attr in {"replace", "rename"}
        and len(node.args) == 1
        and not node.keywords
    )


def _parse(rel: str) -> ast.Module:
    path = _REPO_ROOT / rel
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _replace_call_lines(rel: str) -> list[int]:
    return [node.lineno for node in ast.walk(_parse(rel)) if _is_replace_call(node)]


def _package_files() -> list[str]:
    return sorted(
        p.relative_to(_REPO_ROOT).as_posix()
        for p in (_REPO_ROOT / "evolution").rglob("*.py")
    )


def test_no_private_replace_implementations():
    violations = [
        f"{rel}:{line}"
        for rel in _package_files()
        if rel not in _ALLOWED
        for line in _replace_call_lines(rel)
    ]
    assert violations == []


@pytest.mark.parametrize("rel", sorted(_ALLOWED))
def test_allowlist_has_no_dead_entries(rel: str):
    assert _replace_call_lines(rel), f"{rel} no longer replaces a file; drop it from _ALLOWED"


@pytest.mark.parametrize("rel", _MIGRATED)
def test_migrated_modules_import_the_core_helper(rel: str):
    imported = {
        alias.name
        for node in ast.walk(_parse(rel))
        if isinstance(node, ast.ImportFrom) and node.module == "evolution.core.atomic_write"
        for alias in node.names
    }
    assert imported & {"atomic_write_bytes", "atomic_write_text"}, (
        f"{rel} does not import the core atomic-write helper"
    )
