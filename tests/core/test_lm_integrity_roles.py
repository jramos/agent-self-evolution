"""Role inventory: every production LM path records under its own role and
applies that role's policy to a truncated reply.

Each path drives the real object through a real ``dspy.LM`` and litellm's
``mock_response`` path, so a call site that loses its ``lm_role`` scope lands
in ``unscoped`` and fails here. The ``lm_seam`` fixture and the reply helpers
are shared with the dataset-generation and relevance tests.
"""

from __future__ import annotations

import ast
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal
from unittest.mock import patch

import dspy
import litellm
import pytest
from dspy.utils.exceptions import AdapterParseError

import evolution.core.lm_timing_callback as ltc
from evolution.core.config import EvolutionConfig
from evolution.core.dataset_builder import SyntheticDatasetBuilder
from evolution.core.external_importers import RelevanceFilter
from evolution.core.fitness import LLMJudge
from evolution.core.hermes_provider import ResolvedLM
from evolution.core.lm_integrity import ROLES, LMOutputTruncated
from evolution.core.lm_timing_callback import COST_LEDGER
from evolution.prompts.prompt_judge import SaveCallJudge
from evolution.prompts.prompt_module import PromptModule, _render_instructions
from evolution.prompts.prompt_proposer import PromptSectionProposer
from evolution.skills.budget_aware_proposer import BudgetAwareProposer
from evolution.skills.skill_module import SkillModule
from evolution.tools.session_mining import ToolRelevanceFilter
from evolution.tools.tool_judge import ToolJudge
from evolution.tools.tool_module import ToolModule, _render_manifest_for_prompt
from evolution.tools.tool_proposer import BudgetAwareToolProposer
from evolution.tools.tool_source import ToolManifest
from tests.conftest import _ORIGINAL_LM_APIS
from tests.core.test_lm_integrity_seam import _body

MODEL = "openai/gpt-4.1"
SERVED = "gpt-4.1-2025-04-14"
MANIFEST_PATH = Path(__file__).parent.parent / "fixtures" / "tool_manifests" / "multiple_tools.json"
SECTION = "MEMORY_GUIDANCE"


class ScriptedReplies:
    """Provider bodies served one per litellm call, in call order. Pass it as
    ``mock_response`` when one LM must answer successive calls differently.
    """

    def __init__(self, *bodies: dict) -> None:
        self._bodies = list(bodies)
        self._lock = threading.Lock()

    def next(self) -> dict:
        with self._lock:
            return self._bodies.pop(0)


def _scripted(kw: dict) -> dict:
    assert "mock_response" in kw, "only mock_response calls may reach litellm"
    if isinstance(kw["mock_response"], ScriptedReplies):
        kw = {**kw, "mock_response": kw["mock_response"].next()}
    return kw


def _completion(**kw):
    return _ORIGINAL_LM_APIS["completion"](**_scripted(kw))


async def _acompletion(**kw):
    return await _ORIGINAL_LM_APIS["acompletion"](**_scripted(kw))


@pytest.fixture
def lm_seam(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Restore litellm only for ``mock_response`` calls, turn cost recording on,
    and start from an empty ledger."""
    monkeypatch.setattr(litellm, "completion", _completion)
    monkeypatch.setattr(litellm, "acompletion", _acompletion)
    monkeypatch.setattr(ltc, "_COST_RECORDING", True)
    monkeypatch.setattr(litellm, "success_callback", list(litellm.success_callback or []))
    (tmp_path / "skills").mkdir()
    monkeypatch.setenv("SKILL_SOURCES_HERMES_REPO", str(tmp_path))
    COST_LEDGER.reset()
    yield
    COST_LEDGER.reset()


def reply(finish_reason: str, content: str) -> dict:
    """One provider body for ``MODEL`` with this finish reason."""
    return _body(SERVED, finish_reason, content)


def resolved_lm(mock_response: dict | ScriptedReplies) -> ResolvedLM:
    """A resolved ``MODEL`` whose ``dspy.LM`` answers with ``mock_response``."""
    return ResolvedLM(
        MODEL,
        {"api_key": "sk-fake", "cache": False, "mock_response": mock_response},
        "test",
    )


def mock_config(mock_response: dict | ScriptedReplies) -> EvolutionConfig:
    """An ``EvolutionConfig`` whose every role resolves to the mock LM."""
    config = EvolutionConfig()
    config.get_lm = lambda role: resolved_lm(mock_response)
    return config


def _mock_lm(finish_reason: str, content: str) -> dspy.LM:
    return dspy.LM(
        MODEL, max_tokens=50, api_key="sk-fake", cache=False,
        mock_response=reply(finish_reason, content),
    )


def _manifest() -> ToolManifest:
    return ToolManifest.from_json_file(MANIFEST_PATH)


def _improved(text: str) -> str:
    return f"[[ ## improved_instruction ## ]]\n{text}\n\n[[ ## completed ## ]]"


SKILL_CONTENT = "[[ ## reasoning ## ]]\nr\n\n[[ ## output ## ]]\ndone"
TOOL_CONTENT = "[[ ## reasoning ## ]]\nr\n\n[[ ## chosen_tool ## ]]\nsearch_files"
PROMPT_CONTENT = "[[ ## reasoning ## ]]\nr\n\n[[ ## response ## ]]\ndone"
JUDGE_CONTENT = (
    "[[ ## reasoning ## ]]\nr\n\n[[ ## correctness ## ]]\n0.9\n\n"
    "[[ ## procedure_following ## ]]\n0.8\n\n[[ ## conciseness ## ]]\n0.7\n\n"
    "[[ ## feedback ## ]]\nok"
)
SAVE_JUDGE_CONTENT = "[[ ## reasoning ## ]]\nr\n\n[[ ## quality ## ]]\n0.9\n\n[[ ## feedback ## ]]\nok"
TEST_CASES_CONTENT = (
    '[[ ## reasoning ## ]]\nr\n\n[[ ## test_cases ## ]]\n'
    '[{"task_input": "x", "expected_behavior": "y"}]\n\n[[ ## completed ## ]]'
)
BUCKET_CONTENT = '{"tasks": [{"task": "locate the config", "correct_tool": "search_files"}]}'
RELEVANCE_CONTENT = (
    '[[ ## reasoning ## ]]\nr\n\n[[ ## scoring ## ]]\n'
    '{"relevant": true, "expected_behavior": "group by topic", '
    '"difficulty": "easy", "category": "sorting"}\n\n[[ ## completed ## ]]'
)
TOOL_RELEVANCE_CONTENT = (
    '[[ ## reasoning ## ]]\nr\n\n[[ ## scoring ## ]]\n'
    '{"relevant": true, "correct_tool": "search_files", "confidence": 0.9}\n\n'
    "[[ ## completed ## ]]"
)
CUT_CONTENT = "[[ ## reasoning ## ]]\ncut"
TOOL_CANDIDATE = {"task_input": "Find Python tests", "invoked_tool": "search_files", "source": "hermes"}


def _skill_proposer(finish_reason: str, content: str | None = None) -> Any:
    proposer = BudgetAwareProposer(baseline_chars=100)
    content = content or _improved("Do the revised thing.")
    with dspy.context(lm=_mock_lm(finish_reason, content)):
        return proposer(
            candidate={"predict": "old instruction"},
            reflective_dataset={"predict": [{"Inputs": "i", "Generated Outputs": "o", "Feedback": "f"}]},
            components_to_update=["predict"],
        )


def _tool_proposer(finish_reason: str, content: str | None = None) -> Any:
    manifest = _manifest()
    proposer = BudgetAwareToolProposer(
        target_tool_name="search_files",
        manifest=manifest,
        target_description="Find things.",
        baseline_chars=len("Find things."),
    )
    improved = _render_manifest_for_prompt(manifest, "search_files", "Find files.")
    with dspy.context(lm=_mock_lm(finish_reason, content or _improved(improved))):
        return proposer(
            candidate={proposer.component_name: "current"},
            reflective_dataset={proposer.component_name: [{"Feedback": "f"}]},
            components_to_update=[proposer.component_name],
        )


def _prompt_proposer(finish_reason: str, content: str | None = None) -> Any:
    proposer = PromptSectionProposer(section_name=SECTION, baseline_chars=100)
    improved = _render_instructions(SECTION, "revised")
    with dspy.context(lm=_mock_lm(finish_reason, content or _improved(improved))):
        return proposer(
            candidate={"passthrough.predict": _render_instructions(SECTION, "original")},
            reflective_dataset={"passthrough.predict": [{"Feedback": "f"}]},
            components_to_update=["passthrough.predict"],
        )


def _skill_module(finish_reason: str, content: str = SKILL_CONTENT) -> Any:
    with dspy.context(lm=_mock_lm(finish_reason, content)):
        return SkillModule("Do the thing.")(task_input="x")


def _tool_module(finish_reason: str, content: str = TOOL_CONTENT) -> Any:
    module = ToolModule("search_files", _manifest(), "Find files by pattern.")
    with dspy.context(lm=_mock_lm(finish_reason, content)):
        return module(task="find a file")


def _prompt_module(finish_reason: str, content: str = PROMPT_CONTENT) -> Any:
    module = PromptModule(section_name=SECTION, candidate_text="body")
    with dspy.context(lm=_mock_lm(finish_reason, content)):
        return module(task="anything", closed_loop_task_id="t")


def _llm_judge(finish_reason: str, content: str = JUDGE_CONTENT) -> Any:
    return LLMJudge(mock_config(reply(finish_reason, content))).score("t", "e", "a")


def _tool_judge(finish_reason: str, content: str = JUDGE_CONTENT) -> Any:
    return ToolJudge(mock_config(reply(finish_reason, content))).score("t", "a", "b", "r")


def _save_call_judge(finish_reason: str, content: str = SAVE_JUDGE_CONTENT) -> Any:
    judge = SaveCallJudge(mock_config(reply(finish_reason, content)))
    return judge.score_with_feedback(task="t", expected_content="e", saved_content="s")


def _synthetic_generate(finish_reason: str, content: str = TEST_CASES_CONTENT) -> Any:
    builder = SyntheticDatasetBuilder(mock_config(reply(finish_reason, content)))
    return builder.generate(artifact_text="skill", artifact_type="skill", num_cases=1)


def _bucket_generate(finish_reason: str, content: str = BUCKET_CONTENT) -> Any:
    builder = SyntheticDatasetBuilder(mock_config(reply(finish_reason, content)))
    return builder._call_lm_for_bucket(
        manifest=_manifest(), target_tool="search_files", bucket="target_correct",
        count=1, previously_generated=[], with_reminder=False,
    )


def _skill_relevance(finish_reason: str, content: str = RELEVANCE_CONTENT) -> Any:
    resolved = resolved_lm(reply(finish_reason, content))
    with patch("evolution.core.external_importers.resolve_default_lm", return_value=resolved):
        return RelevanceFilter(model=None).filter_and_score(
            [{"task_input": "sort these messages by topic", "source": "claude-code"}],
            "categorize", "Sort text into topics.", max_examples=10,
        )


def _tool_relevance(finish_reason: str, content: str = TOOL_RELEVANCE_CONTENT) -> Any:
    resolved = resolved_lm(reply(finish_reason, content))
    with patch("evolution.tools.session_mining.resolve_default_lm", return_value=resolved):
        examples, _ = ToolRelevanceFilter(MODEL, _manifest()).filter_and_score(
            [dict(TOOL_CANDIDATE)], max_examples=10,
        )
    return examples


@dataclass(frozen=True)
class ProductionPath:
    role: str
    policy: Literal["raise", "record", "drop"]
    drive: Callable[..., Any]
    parses_in_scope: bool = True


PATHS = {
    "BudgetAwareProposer": ProductionPath("reflection", "raise", _skill_proposer),
    "BudgetAwareToolProposer": ProductionPath("reflection", "raise", _tool_proposer),
    "PromptSectionProposer": ProductionPath("reflection", "raise", _prompt_proposer),
    "SkillModule": ProductionPath("task", "raise", _skill_module),
    "ToolModule": ProductionPath("task", "raise", _tool_module),
    "PromptModule": ProductionPath("task", "record", _prompt_module),
    "LLMJudge": ProductionPath("judge", "raise", _llm_judge),
    "ToolJudge": ProductionPath("judge", "raise", _tool_judge),
    "SaveCallJudge": ProductionPath("judge", "raise", _save_call_judge),
    "SyntheticDatasetBuilder.generate": ProductionPath("dataset_gen", "raise", _synthetic_generate),
    "SyntheticDatasetBuilder._call_lm_for_bucket": ProductionPath(
        "dataset_gen", "raise", _bucket_generate, parses_in_scope=False,
    ),
    "RelevanceFilter": ProductionPath("relevance", "drop", _skill_relevance),
    "ToolRelevanceFilter": ProductionPath("relevance", "drop", _tool_relevance),
}


def _truncated_in(role: str) -> int:
    return sum(row["truncated"] for row in COST_LEDGER.integrity_summary()["by_role"][role].values())


@pytest.mark.usefixtures("lm_seam")
@pytest.mark.parametrize("name", list(PATHS))
def test_role_inventory(name: str):
    path = PATHS[name]

    complete = path.drive("stop")
    assert set(COST_LEDGER.integrity_summary()["by_role"]) == {path.role}
    assert _truncated_in(path.role) == 0
    if path.policy == "drop":
        assert len(complete) == 1

    COST_LEDGER.reset()
    if path.policy == "raise":
        with pytest.raises(LMOutputTruncated) as excinfo:
            path.drive("length")
        assert excinfo.value.role == path.role
    else:
        truncated = path.drive("length")
        if path.policy == "drop":
            assert truncated == []
    assert set(COST_LEDGER.integrity_summary()["by_role"]) == {path.role}
    assert _truncated_in(path.role) == 1


@pytest.mark.usefixtures("lm_seam")
@pytest.mark.parametrize("name", list(PATHS))
def test_role_inventory_unparseable_cut(name: str, caplog: pytest.LogCaptureFixture):
    """A reply cut before the field the adapter needs fails to parse; the
    parse error surfaces as the truncation, so each role's policy still
    applies."""
    path = PATHS[name]
    if path.policy == "drop":
        with caplog.at_level(logging.WARNING):
            assert path.drive("length", CUT_CONTENT) == []
        assert any("LMOutputTruncated" in r.getMessage() for r in caplog.records)
    else:
        with pytest.raises(LMOutputTruncated) as excinfo:
            path.drive("length", CUT_CONTENT)
        assert excinfo.value.role == path.role
        if path.parses_in_scope:
            assert isinstance(excinfo.value.__cause__, AdapterParseError)
    assert set(COST_LEDGER.integrity_summary()["by_role"]) == {path.role}
    assert _truncated_in(path.role) >= 1


def test_inventory_covers_every_role():
    assert {path.role for path in PATHS.values()} == set(ROLES)


_PREDICTOR_NAMES = {"Predict", "ChainOfThought"}
_EVOLUTION_ROOT = Path(__file__).resolve().parents[2] / "evolution"


def _constructs_predictor(tree: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _PREDICTOR_NAMES
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "dspy"
        for node in ast.walk(tree)
    )


def _references(tree: ast.AST, name: str) -> bool:
    return any(
        (isinstance(node, ast.Name) and node.id == name)
        or (isinstance(node, ast.Attribute) and node.attr == name)
        for node in ast.walk(tree)
    )


def test_every_predictor_module_scopes_its_calls():
    """A module that builds a dspy predictor calls it inside an ``lm_role``
    scope, directly or through the reflection proposer's checked call.
    Tier 4 and Tier 5 drive no in-process predictors and are out of scope."""
    unscoped = []
    for path in sorted(_EVOLUTION_ROOT.rglob("*.py")):
        relative = path.relative_to(_EVOLUTION_ROOT)
        if relative.parts[0] in {"code", "monitor"}:
            continue
        tree = ast.parse(path.read_text())
        if _constructs_predictor(tree) and not (
            _references(tree, "lm_role") or _references(tree, "_propose_checked")
        ):
            unscoped.append(str(relative))
    assert unscoped == []
