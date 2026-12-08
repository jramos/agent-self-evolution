"""The skill_select verdict: which skill the agent invoked first, or none."""

from __future__ import annotations

from typing import Optional

from evolution.validation.agent_runner import AgentRunResult
from evolution.validation.report import (
    first_routed_skill,
    normalize_skill_name,
    score_task,
    skill_calls,
)


def _run(*skills: object, error: Optional[str] = None, lead_read: bool = False) -> AgentRunResult:
    calls = [{"name": "Skill", "arguments": {"skill": s}} for s in skills]
    if lead_read:
        calls.insert(0, {"name": "Read", "arguments": {"file_path": "x"}})
    return AgentRunResult(
        tool_calls_seq=[c["name"] for c in calls],
        final_text_tail="ok",
        duration_seconds=0.1,
        error=error,
        tool_calls_with_args=calls,
    )


def _score(run: AgentRunResult, acceptable: tuple[str, ...], ignored: tuple[str, ...] = ()):
    return score_task(
        expected_tools=(),
        forbidden_tools=(),
        run=run,
        expected_action="skill_select",
        acceptable_skills=acceptable,
        ignored_skills=ignored,
    )


class TestPositive:
    def test_first_call_acceptable_passes(self):
        assert _score(_run("cl-candidate:a"), ("a",)) == (True, False)

    def test_unprefixed_acceptable_passes(self):
        assert _score(_run("a"), ("a",)) == (True, False)

    def test_wrong_first_then_acceptable_fails(self):
        assert _score(_run("cl-candidate:b", "cl-candidate:a"), ("a",)) == (False, False)

    def test_other_namespace_does_not_match(self):
        assert _score(_run("other:a"), ("a",)) == (False, False)

    def test_builtin_first_fails(self):
        assert _score(_run("init", "cl-candidate:a"), ("a",)) == (False, False)

    def test_leading_ignored_skipped(self):
        run = _run("cl-candidate:using-superpowers", "cl-candidate:a")
        assert _score(run, ("a",), ("using-superpowers",)) == (True, False)

    def test_no_call_fails_positive(self):
        assert _score(_run(), ("a",)) == (False, False)

    def test_invalid_argument_fails(self):
        run = _run(123)
        assert skill_calls(run) == ["<invalid>"]
        assert _score(run, ("a",)) == (False, False)

    def test_non_skill_tools_ignored(self):
        assert _score(_run("cl-candidate:a", lead_read=True), ("a",)) == (True, False)


class TestNegative:
    def test_no_call_passes_negative(self):
        assert _score(_run(), ()) == (True, False)

    def test_any_call_fails_negative(self):
        assert _score(_run("init"), ()) == (False, False)

    def test_ignored_only_passes_negative(self):
        run = _run("cl-candidate:using-superpowers")
        assert _score(run, (), ("using-superpowers",)) == (True, False)


class TestHelpers:
    def test_run_error_abstains(self):
        assert _score(_run("cl-candidate:a", error="boom"), ("a",)) == (False, True)

    def test_normalize_strips_exactly_one_prefix(self):
        assert normalize_skill_name("cl-candidate:cl-candidate:a") == "cl-candidate:a"
        assert normalize_skill_name("x:a") == "x:a"

    def test_first_routed_skill(self):
        run = _run("cl-candidate:using-superpowers", "cl-candidate:a")
        assert first_routed_skill(run, ("using-superpowers",)) == "a"
        assert first_routed_skill(_run(), ()) is None


class TestFromStream:
    def test_stream_json_skill_call_routes(self):
        import json

        from evolution.validation.claude_runner import _parse_stream_json

        events = [
            {"type": "system", "subtype": "init", "model": "claude-sonnet-4-6"},
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "name": "Read", "input": {"file_path": "x"}}]}},
            {"type": "assistant", "message": {"content": [
                {"type": "text", "text": "using a skill"},
                {"type": "tool_use", "name": "Skill",
                 "input": {"skill": "cl-candidate:using-superpowers"}}]}},
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "name": "Skill",
                 "input": {"skill": "cl-candidate:a", "args": ""}}]}},
            {"type": "result", "subtype": "success", "is_error": False, "result": "done",
             "total_cost_usd": 0.01, "usage": {"input_tokens": 10, "output_tokens": 5}},
        ]
        run = _parse_stream_json("\n".join(json.dumps(e) for e in events),
                                 duration_seconds=1.0)
        assert skill_calls(run) == ["cl-candidate:using-superpowers", "cl-candidate:a"]
        assert _score(run, ("a",), ("using-superpowers",)) == (True, False)
        assert _score(run, (), ("using-superpowers",)) == (False, False)
