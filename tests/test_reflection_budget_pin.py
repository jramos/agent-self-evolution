"""The GEPA reflection LM's output cap is one constant shared by every tier."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import evolution.core.config as core_config_module
import evolution.skills.evolve_skill as skill_module
import evolution.tools.evolve_tool as tool_module
import evolution.prompts.evolve_prompt_section as prompt_module
from evolution.core.hermes_provider import instantiate_lm as real_instantiate_lm
from evolution.prompts.evolve_prompt_section import evolve_prompt_section
from tests.prompts.test_evolve_prompt_section import _fake_repo, _suite
from tests.prompts.test_evolve_prompt_section_unchanged import (
    _BASELINE as _PROMPT_BASELINE,
    _SECTION,
    _stubs,
)
from tests.tools.test_evolve_tool_unchanged_candidate import (
    _BASELINE as _TOOL_BASELINE,
    _run_healthy,
    temp_manifest,  # noqa: F401 — pytest fixture, used by name
)

_OVERRIDE = 40000


@pytest.fixture(autouse=True)
def _override_budget(monkeypatch):
    monkeypatch.setattr(core_config_module, "REFLECTION_MAX_TOKENS", _OVERRIDE)


def _reflection_calls(recorder: MagicMock) -> list:
    return [
        c for c in recorder.call_args_list
        if c.kwargs.get("request_timeout") == 300 and c.kwargs.get("num_retries") == 2
    ]


def _assert_one_reflection_call(recorder: MagicMock) -> None:
    calls = _reflection_calls(recorder)
    assert len(calls) == 1
    assert calls[0].kwargs["max_tokens"] == _OVERRIDE


def test_skill_runner_uses_core_constant():
    class _FakeGEPA:
        def __init__(self, **kwargs):
            pass

        def compile(self, baseline_module, *, trainset, valset):
            return object()

    recorder = MagicMock(wraps=real_instantiate_lm)
    with patch.object(skill_module, "instantiate_lm", recorder), \
            patch.object(skill_module.dspy, "GEPA", _FakeGEPA):
        skill_module._default_gepa_runner(
            baseline_module=object(), trainset=[], valset=[],
            metric=lambda *a, **kw: 0.0, gepa_budget="light",
            optimizer_model="openai/gpt-4o-mini", seed=42,
        )
    _assert_one_reflection_call(recorder)


def test_tool_entrypoint_uses_core_constant(temp_manifest, tmp_path):  # noqa: F811
    recorder = MagicMock(wraps=real_instantiate_lm)
    with patch.object(tool_module, "instantiate_lm", recorder):
        _run_healthy(temp_manifest, tmp_path / "run", _TOOL_BASELINE)
    _assert_one_reflection_call(recorder)


def test_prompt_entrypoint_uses_core_constant(tmp_path):
    repo = _fake_repo(tmp_path)
    with _stubs(_SECTION, _PROMPT_BASELINE, []):
        with patch(f"{prompt_module.__name__}.instantiate_lm") as recorder:
            evolve_prompt_section(
                section_name=_SECTION, hermes_repo=repo, tasks_path=_suite(tmp_path),
                output_dir=tmp_path / "out", skip_saturation_check=True, iterations=1,
            )
    _assert_one_reflection_call(recorder)


_EVOLUTION_ROOT = Path(core_config_module.__file__).resolve().parent.parent


@pytest.mark.parametrize("tier", ["skills", "tools", "prompts"])
def test_no_literal_reflection_budget(tier):
    """The budget's value lives only in core config; a tier that spells it
    out would drift from the constant."""
    found = []
    for path in sorted((_EVOLUTION_ROOT / tier).rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Constant)
                and type(node.value) is int
                and node.value == 32000
            ):
                found.append(f"{path.name}:{node.lineno}")
    assert found == []
