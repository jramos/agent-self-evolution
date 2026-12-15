"""Agent runner protocol for closed-loop validation.

A runner takes one task and returns what the agent actually did. The
validator scores the result against the task's expected / forbidden
tool sets — never trusting the agent's exit code, which is unreliable
across backends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Protocol, TypedDict

AgentCostSource = Literal["actual", "computed", "estimated", "uncaptured"]

# Plugin name ``ClaudeCodeAgentRunner`` stages a task's skill dir under
# (``--plugin-dir``), so Claude namespaces those skills as ``cl-candidate:<skill>``.
# Defined here so the skill_select verdict can strip it without importing the runner.
CANDIDATE_PLUGIN_NAME = "cl-candidate"


class AgentRateLimited(BaseException):
    """The agent backend kept answering with usage-limit/overload stubs.

    A ``BaseException`` (like ``CostCeilingExceeded``) so ``dspy.Evaluate``'s
    per-call error swallower can't absorb it: every further run would only
    abstain, so the run stops instead of scoring noise."""


class AgentTokens(TypedDict, total=False):
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int


@dataclass(frozen=True)
class AgentRunResult:
    """What one agent invocation produced.

    ``tool_calls_seq`` is the ordered list of tool *names* (not the full
    tool_call dicts) the agent invoked during the session. The validator
    only needs names for the expected / forbidden membership tests.

    ``tool_calls_with_args`` carries the same calls in order as
    ``{"name", "arguments"}`` dicts (arguments parsed from the
    LLM-emitted JSON). The compound-verdict Layer 2 judge needs the
    argument payloads — e.g. the content of a ``memory(action='add')``
    call — which ``tool_calls_seq`` discards.

    ``error`` is set when the runner itself failed to drive the agent
    (subprocess timeout, no session written, parse failure). It's
    distinct from "agent invoked a tool that failed" — that's still a
    valid run, just one where the agent struggled. Tasks with ``error``
    are counted as *abstentions* in the report, not as failures, so a
    transient timeout doesn't masquerade as evidence of regression.
    """

    tool_calls_seq: list[str]
    final_text_tail: str
    duration_seconds: float
    model_name: Optional[str] = None
    error: Optional[str] = None
    session_path: Optional[Path] = None
    tool_calls_with_args: list[dict] = field(default_factory=list)
    # ``agent_cost_usd is None`` ⟺ ``agent_cost_source == "uncaptured"`` (cost
    # unknown, counts $0 toward the ceiling but is flagged); ``0.0`` is a
    # genuinely free run.
    agent_cost_usd: Optional[float] = None
    agent_cost_source: AgentCostSource = "uncaptured"
    # True only alongside a non-None ``agent_cost_usd``: part of the run's usage
    # went unpriced, so the dollars are a lower bound.
    agent_cost_partial: bool = False
    agent_tokens: AgentTokens = field(default_factory=dict)
    full_text: Optional[str] = None  # untruncated final agent message; None unless captured
    # Calls made by a delegate the agent launched, as
    # ``{"name", "arguments", "parent"}``. Never evidence that the agent itself
    # acted; scorers read them only to fail a forbidden tool or command.
    nested_tool_calls: list[dict] = field(default_factory=list)
    # Every model that served the run; ``()`` means unknown.
    observed_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskRunContext:
    """Per-task state the validator hands the runner.

    ``fixture_dir`` is the per-task ``mkdtemp`` directory the validator
    populated from ``Task.fixture_setup`` before calling the runner.

    ``skills_src`` is a skill dir (``<skill>/SKILL.md`` entries) the runner
    stages into the per-task sandbox: a row's fixture skill, the skill
    installer's evolved candidate, or a run-wide routing catalog. Hermes
    copies it under ``skills/``; Claude wraps it as the ``cl-candidate`` plugin.
    """

    user_message: str
    fixture_dir: Path
    extra_env: dict[str, str] = field(default_factory=dict)
    skills_src: Optional[Path] = None


class AgentRunner(Protocol):
    """Drive an agent through a single task and capture the result."""

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        ...
