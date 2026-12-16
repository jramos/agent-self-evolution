"""Completion state and served-model identity of in-process LM responses.

``response_facts`` classifies one raw provider response (a litellm chat
``ModelResponse`` or a Responses-API ``ResponsesAPIResponse``) as
``complete``, ``truncated`` or ``unknown``. The ``BaseLM`` guard feeds every
response, cache hits included, to the innermost ``lm_role`` scope; a call site
then calls ``scope.raise_if_incomplete()`` to refuse a reply nobody can
certify as whole.

litellm rewrites a missing or ``null`` chat ``finish_reason`` to ``"stop"``
before the guard sees it, so a server that omits the field reads as
``complete``. Anthropic and Bedrock reasons litellm does not map (such as
``pause_turn`` or ``model_context_window_exceeded``) also arrive as plain
``"stop"``. Only an unmapped reason on the OpenAI wire survives, as
``provider_specific_fields["native_finish_reason"]``. Gateways such as
OpenRouter send a native reason on every reply, so a native reason that is
itself a complete chat reason (``"stop"``, ``"tool_calls"``) is complete.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Iterator, Literal

CompletionState = Literal["complete", "truncated", "unknown"]
CostStatus = Literal["priced", "unpriced", "malformed_usage"]
COST_STATUSES: tuple[str, ...] = CostStatus.__args__

ROLES = ("task", "judge", "reflection", "dataset_gen", "relevance")
UNSCOPED = "unscoped"
UNREPORTED = "<unreported>"

ROLE_CONSEQUENCES: dict[str, str] = {
    "task": "the output is not scored (a prompt-section passthrough only records it)",
    "judge": "the judgement is not used",
    "reflection": "the proposal is skipped",
    "dataset_gen": "dataset generation stops",
    "relevance": "the candidate is dropped",
    UNSCOPED: "recorded only",
}

ScoreClass = Literal["clean", "clamped", "suspected_scale", "non_finite", "unparseable"]
SCORE_CLASSES: tuple[str, ...] = ScoreClass.__args__
_SCALE_FORM = re.compile(
    r"[+-]?\d+(?:\.\d+)?\s*(?:/\s*\d+(?:\.\d+)?|%|out of\s+\d+(?:\.\d+)?)", re.IGNORECASE
)

JUDGE_NAMES = ("skill_judge", "tool_judge", "save_call_judge")
SEARCH_ARM = "search"
_NAMED_HOLDOUT_ARMS = {
    "baseline": "holdout/baseline",
    "evolved": "holdout/evolved",
    "preflight baseline": "holdout/preflight baseline",
}
ARMS = (
    SEARCH_ARM,
    *_NAMED_HOLDOUT_ARMS.values(),
    "holdout/band",
    "holdout/unlabelled",
    "holdout/other",
)
_BAND_LABEL = re.compile(r"band\[\d+\]")


def classify_score_string(value: object) -> ScoreClass:
    """The class of one judge score string; never changes the value a parser returns."""
    try:
        text = str(value).strip()
    except Exception:
        return "unparseable"
    try:
        number = float(text)
    except (ValueError, TypeError):
        return "suspected_scale" if _SCALE_FORM.fullmatch(text) else "unparseable"
    if not math.isfinite(number):
        return "non_finite"
    if 0.0 <= number <= 1.0:
        return "clean"
    if 1.0 < number <= 100.0:
        return "suspected_scale"
    return "clamped"


RECOGNISED_COMPLETE_NATIVE = frozenset(
    {"end_turn", "stop_sequence", "eos", "eos_token", "STOP", "COMPLETE", "tool_use"}
)
_COMPLETE_FINISH_REASONS = frozenset({"stop", "tool_calls", "function_call"})
_SEVERITY: dict[str, int] = {"complete": 0, "unknown": 1, "truncated": 2}
_SNAPSHOT_SUFFIX = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")


@dataclass(frozen=True)
class ResponseFacts:
    state: CompletionState
    reason: str
    served_model: str | None


def _served_model(response: Any) -> str | None:
    model = getattr(response, "model", None)
    return model if isinstance(model, str) and model else None


def _choice_facts(choice: Any) -> tuple[CompletionState, str]:
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason is None or finish_reason == "":
        return "unknown", "no_finish_reason"
    if not isinstance(finish_reason, str):
        return "unknown", str(finish_reason)
    if finish_reason == "length":
        return "truncated", "length"
    if finish_reason in _COMPLETE_FINISH_REASONS:
        fields = getattr(choice, "provider_specific_fields", None)
        native = fields.get("native_finish_reason") if isinstance(fields, dict) else None
        if native is not None and not (
            isinstance(native, str)
            and (native in RECOGNISED_COMPLETE_NATIVE or native in _COMPLETE_FINISH_REASONS)
        ):
            return "unknown", f"native:{native}"
        return "complete", finish_reason
    return "unknown", finish_reason


def _responses_facts(response: Any) -> tuple[CompletionState, str]:
    status = getattr(response, "status", None)
    if status == "completed":
        return "complete", "status:completed"
    if status == "incomplete":
        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None)
        if reason == "max_output_tokens":
            return "truncated", "incomplete:max_output_tokens"
        return "unknown", f"incomplete:{reason}"
    return "unknown", f"status:{status}"


def response_facts(response: Any) -> ResponseFacts:
    """Classify one raw LM response. Chat choices aggregate worst-of:
    ``truncated`` beats ``unknown``, which beats ``complete``.
    """
    served = _served_model(response)
    if not hasattr(response, "choices") and hasattr(response, "status"):
        state, reason = _responses_facts(response)
        return ResponseFacts(state=state, reason=reason, served_model=served)
    try:
        choices = list(getattr(response, "choices", None) or [])
    except TypeError:
        choices = []
    if not choices:
        return ResponseFacts(state="unknown", reason="no_choices", served_model=served)
    state, reason = max(
        (_choice_facts(choice) for choice in choices),
        key=lambda facts: _SEVERITY[facts[0]],
    )
    return ResponseFacts(state=state, reason=reason, served_model=served)


def normalize_model_id(name: str) -> str:
    """The last ``/`` segment, casefolded, without a trailing
    ``-YYYY-MM-DD`` or ``-YYYYMMDD`` snapshot suffix.
    """
    return _SNAPSHOT_SUFFIX.sub("", name.rsplit("/", 1)[-1].casefold())


def same_model(requested: str, served: str) -> bool:
    """Whether ``served`` is ``requested`` up to provider prefix, case and a
    dated snapshot suffix.
    """
    return normalize_model_id(requested) == normalize_model_id(served)


class LMOutputIncomplete(Exception):
    """An LM reply whose final response is not known to be complete.

    An ``Exception`` rather than a ``BaseException`` on purpose: GEPA then
    skips the proposal, holdout scoring marks the row unscored, and dspy's
    evaluators apply their failure score.
    """

    def __init__(
        self,
        *,
        role: str,
        model: str,
        state: CompletionState,
        reason: str,
        max_output_tokens: int | None,
    ) -> None:
        self.role = role
        self.model = model
        self.state = state
        self.reason = reason
        self.max_output_tokens = max_output_tokens
        super().__init__(
            f"{role} LM output {state} ({reason}) from {model}; "
            f"max_output_tokens={max_output_tokens}"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        fields = {
            "role": self.role,
            "model": self.model,
            "state": self.state,
            "reason": self.reason,
            "max_output_tokens": self.max_output_tokens,
        }
        return _rebuild_incomplete, (type(self), fields, self.args)


def _rebuild_incomplete(
    cls: type[LMOutputIncomplete], fields: dict[str, Any], args: tuple[Any, ...]
) -> LMOutputIncomplete:
    exc = cls(**fields)
    exc.args = args
    return exc


class LMOutputTruncated(LMOutputIncomplete):
    """The final response stopped at its output cap."""


class LMOutputUnverified(LMOutputIncomplete):
    """The final response's completion state is unknown."""


class LMCallScope:
    """The responses seen by one role-scoped call, in arrival order, as
    ``(model, max_output_tokens, facts)``.
    """

    def __init__(self, role: str) -> None:
        self.role = role
        self.facts: list[tuple[str, int | None, ResponseFacts]] = []
        self._lock = threading.Lock()

    def add(self, model: str, max_output_tokens: int | None, facts: ResponseFacts) -> None:
        with self._lock:
            self.facts.append((model, max_output_tokens, facts))

    def incomplete_error(self) -> LMOutputIncomplete | None:
        """The error for the last response when it is not ``complete``, else
        ``None``. Only the last one counts because dspy's adapter fallback
        retries in sequence and returns the output of the last call.
        """
        with self._lock:
            if not self.facts:
                return None
            model, cap, facts = self.facts[-1]
        if facts.state == "complete":
            return None
        exc_type = LMOutputTruncated if facts.state == "truncated" else LMOutputUnverified
        return exc_type(
            role=self.role,
            model=model,
            state=facts.state,
            reason=facts.reason,
            max_output_tokens=cap,
        )

    def raise_if_incomplete(self) -> None:
        """Raise ``incomplete_error()`` when there is one."""
        exc = self.incomplete_error()
        if exc is not None:
            raise exc


_ACTIVE_SCOPE: contextvars.ContextVar[LMCallScope | None] = contextvars.ContextVar(
    "lm_integrity_scope", default=None
)

_GUARD_INSTALLED = False


def mark_guard_installed() -> None:
    """Record that the ``BaseLM`` guard feeding ``lm_role`` scopes is in place."""
    global _GUARD_INSTALLED
    _GUARD_INSTALLED = True


@contextlib.contextmanager
def lm_role(role: str) -> Iterator[LMCallScope]:
    """Collect the facts of every LM response made inside the block under
    ``role``. Scopes nest; only the innermost receives responses.

    An ``Exception`` leaving the block after an incomplete last response
    (typically the adapter failing to parse a cut reply) is replaced by that
    response's ``LMOutputIncomplete``, chained from it. Raises
    ``RuntimeError`` when the guard was never installed, since no scope
    would then see a response and every reply would pass as complete.
    """
    if role not in ROLES:
        raise ValueError(f"unknown LM role {role!r}; expected one of {ROLES}")
    if not _GUARD_INSTALLED:
        raise RuntimeError(
            "LM integrity guard not installed; import evolution.core.lm_timing_callback "
            "before opening an LM role scope"
        )
    scope = LMCallScope(role)
    token = _ACTIVE_SCOPE.set(scope)
    try:
        yield scope
    except LMOutputIncomplete:
        raise
    except Exception as exc:
        incomplete = scope.incomplete_error()
        if incomplete is None:
            raise
        raise incomplete from exc
    finally:
        _ACTIVE_SCOPE.reset(token)


def active_scope() -> LMCallScope | None:
    """The innermost ``lm_role`` scope of this context, if any."""
    return _ACTIVE_SCOPE.get()


_ACTIVE_ARM: contextvars.ContextVar[str] = contextvars.ContextVar(
    "judge_arm", default=SEARCH_ARM
)


def arm_for_label(label: str | None) -> str:
    """The closed arm name for a holdout pass ``label``; the label itself is
    never used as a name, so an arbitrary label cannot become a key."""
    if label is None:
        return "holdout/unlabelled"
    if label in _NAMED_HOLDOUT_ARMS:
        return _NAMED_HOLDOUT_ARMS[label]
    if _BAND_LABEL.fullmatch(label):
        return "holdout/band"
    return "holdout/other"


@contextlib.contextmanager
def judge_arm(arm: str) -> Iterator[None]:
    """Attribute judge scores parsed inside the block to ``arm``. Outside any
    block the arm is ``"search"``. Raises ``ValueError`` for an arm not in
    ``ARMS``."""
    if arm not in ARMS:
        raise ValueError(f"unknown judge arm {arm!r:.40}; expected one of {ARMS}")
    token = _ACTIVE_ARM.set(arm)
    try:
        yield
    finally:
        _ACTIVE_ARM.reset(token)


def current_judge_arm() -> str:
    """The arm judge scores parsed in this context are counted under."""
    return _ACTIVE_ARM.get()


_INTEGRITY_KEYS = ("n_truncated", "n_unknown_completion", "n_served_model_mismatch", "by_role")


def validate_integrity_block(value: Any) -> None:
    """Raise ``ValueError`` unless ``value`` is a well-formed ``lm_integrity`` block."""
    if (
        not isinstance(value, Mapping)
        or any(key not in value for key in _INTEGRITY_KEYS)
        or not isinstance(value["by_role"], Mapping)
    ):
        raise ValueError(
            "lm_integrity must be a mapping with n_truncated, n_unknown_completion, "
            "n_served_model_mismatch and by_role"
        )


_JUDGE_SCORES_KEYS = frozenset({"n_scores", "n_off_format", "by_class", "by_judge"})
_JUDGE_SCORE_ROW_KEYS = frozenset({"n_scores", *SCORE_CLASSES})


def _check_count(value: Any, path: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"judge_scores count {path} must be a non-negative int")
    return value


def _judge_scores_invariant(holds: bool, name: str) -> None:
    if not holds:
        raise ValueError(f"judge_scores invariant failed: {name}")


def validate_judge_scores_block(value: Any) -> None:
    """Raise ``ValueError`` unless ``value`` is a well-formed ``judge_scores``
    block: exact key sets, closed judge, arm and class names, non-negative
    int counts, and every total equal to the sum of its rows. A supplied
    value is never echoed except an unknown judge or arm name, cut to 40
    characters."""
    if not isinstance(value, Mapping) or set(value) != _JUDGE_SCORES_KEYS:
        raise ValueError(
            "judge_scores must be a mapping with exactly n_scores, n_off_format, "
            "by_class and by_judge"
        )
    by_class = value["by_class"]
    if not isinstance(by_class, Mapping) or set(by_class) != set(SCORE_CLASSES):
        raise ValueError(
            "judge_scores.by_class must have exactly the classes "
            + ", ".join(SCORE_CLASSES)
        )
    by_judge = value["by_judge"]
    if not isinstance(by_judge, Mapping) or not all(
        isinstance(arms, Mapping) for arms in by_judge.values()
    ):
        raise ValueError("judge_scores.by_judge must be a mapping of judge to arm to row")
    n_scores = _check_count(value["n_scores"], "n_scores")
    n_off_format = _check_count(value["n_off_format"], "n_off_format")
    class_totals = {cls: _check_count(by_class[cls], f"by_class.{cls}") for cls in SCORE_CLASSES}
    rows: list[dict[str, int]] = []
    for judge, arms in by_judge.items():
        if judge not in JUDGE_NAMES:
            raise ValueError(f"judge_scores.by_judge has unknown judge {judge!r:.40}")
        for arm, row in arms.items():
            if arm not in ARMS:
                raise ValueError(f"judge_scores.by_judge.{judge} has unknown arm {arm!r:.40}")
            if not isinstance(row, Mapping) or set(row) != _JUDGE_SCORE_ROW_KEYS:
                raise ValueError(
                    f"judge_scores row {judge}/{arm} must be a mapping with exactly "
                    "n_scores and the five classes"
                )
            rows.append({
                key: _check_count(row[key], f"by_judge.{judge}.{arm}.{key}")
                for key in ("n_scores", *SCORE_CLASSES)
            })
    _judge_scores_invariant(
        all(row["n_scores"] == sum(row[cls] for cls in SCORE_CLASSES) for row in rows),
        "row_n_scores",
    )
    _judge_scores_invariant(n_scores == sum(row["n_scores"] for row in rows), "n_scores")
    _judge_scores_invariant(
        all(class_totals[cls] == sum(row[cls] for row in rows) for cls in SCORE_CLASSES),
        "by_class",
    )
    _judge_scores_invariant(n_off_format == n_scores - class_totals["clean"], "n_off_format")
