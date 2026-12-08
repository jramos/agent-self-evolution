"""Reflection feedback for skill_select tasks names what the agent invoked."""

from __future__ import annotations

from typing import Optional

from evolution.prompts.evolve_prompt_section import _run_one_task_score
from evolution.validation.agent_runner import AgentRunResult, TaskRunContext
from evolution.validation.task import Task


class _SequenceRunner:
    def __init__(self, skills: list[Optional[str]]) -> None:
        self.skills = list(skills)

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        name = self.skills.pop(0)
        calls = [] if name is None else [{"name": "Skill", "arguments": {"skill": name}}]
        return AgentRunResult(
            tool_calls_seq=[c["name"] for c in calls], final_text_tail="ZZ-BASELINE-ZZ? no",
            duration_seconds=0.1, tool_calls_with_args=calls,
        )


def _feedback(task: Task, skills: list[Optional[str]]) -> str:
    result = _run_one_task_score(
        task, runner=_SequenceRunner(skills), layer2_factory=lambda t: None,
        layer2_threshold=0.7, reps=len(skills),
    )
    return result.feedback


def _routing_task(acceptable: tuple[str, ...]) -> Task:
    return Task(task_id="t", user_message="m", expected_action="skill_select",
                acceptable_skills=acceptable, ignored_skills=("using-superpowers",))


def test_positive_feedback_names_observed_and_acceptable():
    fb = _feedback(_routing_task(("a",)), ["cl-candidate:b", None, "cl-candidate:a"])
    assert "installed skill(s) a;" in fb
    assert "first skill invoked per run: b, none, a" in fb
    assert "passed 1/3" in fb


def test_negative_feedback_names_fired_skill():
    fb = _feedback(_routing_task(()), ["cl-candidate:brainstorming", None, None])
    assert "needs no installed skill" in fb
    assert "skill invoked per run: brainstorming, none, none" in fb
    assert "passed 2/3" in fb


def test_feedback_has_no_baseline_text():
    fb = _feedback(_routing_task(("a",)), ["cl-candidate:a"])
    assert "ZZ-BASELINE-ZZ" not in fb


def test_non_routing_feedback_unchanged():
    task = Task(task_id="t", user_message="m", expected_tools=("Read",))

    class _ReadRunner:
        def run(self, ctx):
            return AgentRunResult(
                tool_calls_seq=["Read"], final_text_tail="ok", duration_seconds=0.1,
                tool_calls_with_args=[{"name": "Read", "arguments": {}}],
            )

    result = _run_one_task_score(task, runner=_ReadRunner(), layer2_factory=lambda t: None,
                                 layer2_threshold=0.7, reps=1)
    assert result.feedback == "passed 1/1; objective: expected=['Read'], forbidden=[]"


def test_abstained_reps_not_listed_in_feedback():
    class _Runner:
        def __init__(self):
            self.runs = [
                AgentRunResult(tool_calls_seq=["Skill"], final_text_tail="ok",
                               duration_seconds=0.1,
                               tool_calls_with_args=[{"name": "Skill",
                                                      "arguments": {"skill": "cl-candidate:a"}}]),
                AgentRunResult(tool_calls_seq=[], final_text_tail="", duration_seconds=0.1,
                               error="stub"),
                AgentRunResult(tool_calls_seq=[], final_text_tail="ok", duration_seconds=0.1),
            ]

        def run(self, ctx):
            return self.runs.pop(0)

    result = _run_one_task_score(_routing_task(("a",)), runner=_Runner(),
                                 layer2_factory=lambda t: None, layer2_threshold=0.7, reps=3)
    assert "first skill invoked per run: a, none." in result.feedback
    assert "passed 1/2 (1 abstained)" in result.feedback
