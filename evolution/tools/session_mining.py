"""Mine Hermes session logs for tool-selection evaluation data.

The tool-path analog of ``evolution.core.external_importers``.
Walks Hermes sessions via the shared ``iter_hermes_session_lineages`` helper,
extracts ``(user_task, invoked_tool)`` tuples from
``role: user → role: assistant.tool_calls`` sequences, and re-judges each
tuple against the *current* manifest with a confidence-banded LLM judge.

Claude Code's ``~/.claude/history.jsonl`` and Copilot's
``~/.copilot/session-state/*/events.jsonl`` carry only user/assistant text, no
``tool_use`` blocks, so they aren't mined for tool selection.

Claude Code's richer *project* transcripts (``~/.claude/projects/*/*.jsonl``)
DO carry ``tool_use`` blocks, but are deliberately NOT mined here either. A
spike measured why: (1) the only framework-evolvable tools are MCP
descriptions, and within the privacy-safe scope (a single project's own
transcripts) MCP calls are ~0; (2) Claude turns are multi-step (≈14 tool
calls/turn), so judging one call out of a turn with no turn context — the
``(task, invoked_tool, manifest)`` shape below — flips its misselection label
~20% of the time vs. judging it with context, i.e. the label is a context
artifact that would poison GEPA, not a description defect. Turn-level
tool-sequence evaluation (judge whole turns with context, confusable pairs
only) is tracked as a separate roadmap item; the single-call miner is not
viable for Claude.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import dspy

from evolution.core.dataset_builder import (
    EvalDataset,
    EvalExample,
    mined_group_of,
    mined_split_of,
    mined_split_ratios,
    prompt_dedup_key,
    split_examples,
)
from evolution.core.external_importers import (
    _relevance_flag,
    contains_secret,
    iter_hermes_session_lineages,
    parse_scoring_json,
)
from evolution.core.hermes_provider import instantiate_lm, resolve_default_lm
from evolution.core.lm_integrity import lm_role
from evolution.core.split_snapshot import save_mined_split
from evolution.tools.tool_source import ToolManifest

logger = logging.getLogger(__name__)


# Mirrors the skill-path threshold in `HermesSessionImporter.extract_messages`.
MIN_TASK_LENGTH = 10


def _extract_tool_name(tool_call: dict) -> Optional[str]:
    """Pull a tool name from a tool_call object across the two shapes
    Hermes sessions emit in practice: OpenAI-style nested
    ``{"function": {"name": ...}}`` and the flat ``{"name": ...}``.
    """
    function = tool_call.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        if isinstance(name, str) and name:
            return name
    name = tool_call.get("name")
    return name if isinstance(name, str) and name else None


class HermesToolImporter:
    """Extract ``(task, invoked_tool)`` candidates from Hermes session logs.

    Stateless. Returns ``(candidates, drop_counts)`` so the orchestrator
    can surface the drop breakdown in ``gate_decision.json``.

    Per-user-message rule: scan forward to the next ``role: assistant``
    message *before* the next ``role: user``; if that assistant emitted
    ``tool_calls``, take the **last** call's function name. The last call
    is more often the one that resolved the user's intent — earlier
    calls in a chain tend to be "get oriented" reads.
    """

    @staticmethod
    def extract_candidates(
        manifest: ToolManifest,
        limit: int = 0,
        split_of: Optional[Callable[[Mapping[str, Any]], str]] = None,
    ) -> tuple[list[dict], dict[str, int]]:
        """Walk all Hermes sessions and return candidate (task, tool) pairs.

        Args:
            manifest: Current manifest. Used to filter out invocations of
                tools that aren't being evolved (and don't exist in the
                manifest under evolution).
            limit: Cap on emitted candidates, applied after dedup so repeated
                prompts never use it. ``0`` means no cap. Every session is
                read either way, since a conflict can surface in any of them.
            split_of: Maps a candidate to the split its conversation lands
                in. When given, a prompt whose copies span more than one split
                is dropped.

        Returns:
            ``(candidates, drops)`` where ``candidates`` is a list of
            ``{source, task_input, invoked_tool, session_id, lineage_id}`` dicts and
            ``drops`` is a per-reason counter. The orchestrator passes
            both into the next pipeline stage. A prompt (by
            ``prompt_dedup_key``) yields one candidate, the first in walk
            order; ``duplicate`` counts the other copies. A prompt mined with
            more than one manifest tool has no trustworthy label, so all its copies are
            dropped and counted as ``conflicting_tool``. With ``split_of``, a
            single-tool prompt whose copies fall on different splits is
            dropped and counted as ``cross_split``, so the kept copy cannot
            carry the prompt across the split.
        """
        manifest_names = {t.name for t in manifest.tools}
        candidates: list[dict] = []
        drops = {
            "short_task": 0,
            "slash_command": 0,
            "secret": 0,
            "no_tool_calls": 0,
            "non_manifest": 0,
            "duplicate": 0,
            "conflicting_tool": 0,
            "cross_split": 0,
        }

        for session_id, lineage_id, msg_list in iter_hermes_session_lineages():
            for i, msg in enumerate(msg_list):
                if msg.get("role") != "user":
                    continue

                user_text = msg.get("content", "") or ""
                if len(user_text) < MIN_TASK_LENGTH:
                    drops["short_task"] += 1
                    continue
                if user_text.lstrip().startswith("/"):
                    drops["slash_command"] += 1
                    continue
                if contains_secret(user_text):
                    drops["secret"] += 1
                    continue

                invoked = _find_invoked_tool(msg_list, start=i + 1)
                if invoked is None:
                    drops["no_tool_calls"] += 1
                    continue
                if invoked not in manifest_names:
                    drops["non_manifest"] += 1
                    continue

                candidates.append({
                    "source": "hermes",
                    "task_input": user_text,
                    "invoked_tool": invoked,
                    "session_id": session_id,
                    "lineage_id": lineage_id,
                })

        by_prompt: dict[str, list[dict]] = {}
        for cand in candidates:
            by_prompt.setdefault(prompt_dedup_key(cand["task_input"]), []).append(cand)
        kept: list[dict] = []
        for copies in by_prompt.values():
            if len({c["invoked_tool"] for c in copies}) > 1:
                drops["conflicting_tool"] += len(copies)
                continue
            if split_of is not None and len({split_of(c) for c in copies}) > 1:
                drops["cross_split"] += len(copies)
                continue
            kept.append(copies[0])
            drops["duplicate"] += len(copies) - 1

        return (kept[:limit] if limit else kept), drops


def _find_invoked_tool(messages: list[dict], start: int) -> Optional[str]:
    """Scan forward for the next assistant tool_call, stopping at the
    next user message. Returns the last tool_call's name on that
    assistant turn, or None if no tool call appeared before the next
    user message.
    """
    for j in range(start, len(messages)):
        role = messages[j].get("role")
        if role == "user":
            return None
        if role != "assistant":
            continue
        tool_calls = messages[j].get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue
        last = tool_calls[-1]
        if isinstance(last, dict):
            name = _extract_tool_name(last)
            if name:
                return name
    return None


# Confidence-band thresholds for the judge's misselection label flip.
# The judge reads the same manifest the agent saw, so it shares the
# agent's blind spot for whatever tool is currently being evolved —
# the high threshold is the mitigation. Drop the noisy middle entirely:
# false-flipped labels poison GEPA's reflective feedback.
HIGH_CONFIDENCE_THRESHOLD = 0.85
LOW_CONFIDENCE_THRESHOLD = 0.6

CATEGORY_AGREED = "agreed"
CATEGORY_MISSELECTION = "misselection"


class ToolRelevanceFilter:
    """LLM-judge re-assessment of candidates against the current manifest.

    For each ``(task, invoked_tool)`` candidate, the judge picks the tool
    it would have chosen given the current manifest and reports a
    confidence in [0, 1]. The label decision table:

    ===========================  ===========================  ===========
    Judge state                  Action                        Category
    ===========================  ===========================  ===========
    ``relevant=False``           drop                          —
    agree, any confidence        keep                          ``agreed``
    disagree, conf ≥ 0.85        keep with flipped label       ``misselection``
    disagree, 0.6 ≤ conf < 0.85  drop (noisy middle)           —
    disagree, conf < 0.6         drop                          —
    ===========================  ===========================  ===========

    The judge can hallucinate a ``correct_tool`` not in the manifest;
    those disagreements are dropped with their own counter.
    """

    class ScoreToolSelection(dspy.Signature):
        """Score whether the invoked tool was the right choice for the task.

        Return JSON with:
        - relevant: boolean (is this a realistic tool-selection task at all?)
        - correct_tool: string (which tool from the manifest you would pick)
        - confidence: float in [0, 1] (how confident you are in correct_tool)
        """
        task: str = dspy.InputField(desc="The user's task")
        invoked_tool: str = dspy.InputField(desc="The tool the agent actually invoked")
        manifest_summary: str = dspy.InputField(
            desc="Current manifest: each line is '- <tool_name>: <description>'"
        )
        scoring: str = dspy.OutputField(
            desc="JSON object with: relevant, correct_tool, confidence"
        )

    def __init__(self, model: str, manifest: ToolManifest, seed: int = 42):
        self.scorer = dspy.ChainOfThought(self.ScoreToolSelection)
        self.model = model
        self.manifest = manifest
        self.manifest_names = {t.name for t in manifest.tools}
        self.seed = seed
        self._manifest_summary = _render_manifest_summary(manifest)
        self._error_logged = False

    def filter_and_score(
        self,
        candidates: list[dict],
        max_examples: int = 200,
    ) -> tuple[list[EvalExample], dict[str, int]]:
        """Score candidates; emit EvalExamples per the band rule.

        Cost ceiling: at most ``max_examples * 2`` judge calls. Stops
        early once ``max_examples`` examples have been collected.

        Returns ``(examples, band_drops)`` where ``band_drops`` counts
        the reasons candidates were rejected by the judge layer.
        """
        examples: list[EvalExample] = []
        band_drops = {
            "judge_irrelevant": 0,
            "judge_error": 0,
            "noisy_middle": 0,
            "low_confidence": 0,
            "unknown_correct_tool": 0,
        }

        self._error_logged = False
        _lm = resolve_default_lm(role="judge", explicit_model=self.model)
        lm = instantiate_lm(_lm, temperature=0.0, max_tokens=2000)
        budget = candidates[: max_examples * 2]

        for cand in budget:
            scoring = self._score_one(cand, lm)
            relevant = None if scoring is None else _relevance_flag(scoring.get("relevant"))
            if relevant is None:
                band_drops["judge_error"] += 1
                continue
            if not relevant:
                band_drops["judge_irrelevant"] += 1
                continue

            # Checked only after the flag, so a bare {"relevant": false} stays a
            # legitimate rejection; a claimed relevance with no usable tool name
            # is a malformed reply.
            correct_tool = scoring.get("correct_tool")
            if not isinstance(correct_tool, str) or not correct_tool.strip():
                band_drops["judge_error"] += 1
                continue
            correct_tool = correct_tool.strip()
            raw_confidence = scoring.get("confidence", 0.0)
            try:
                confidence = (
                    0.0 if isinstance(raw_confidence, bool)
                    else float(raw_confidence or 0.0)
                )
            except (TypeError, ValueError, OverflowError):
                confidence = 0.0
            if not math.isfinite(confidence):
                confidence = 0.0

            invoked = cand["invoked_tool"]
            decision = self._decide(invoked, correct_tool, confidence)
            if decision is None:
                # Bookkeeping for the drop band.
                if correct_tool and correct_tool != invoked and correct_tool not in self.manifest_names:
                    band_drops["unknown_correct_tool"] += 1
                elif confidence < LOW_CONFIDENCE_THRESHOLD:
                    band_drops["low_confidence"] += 1
                else:
                    band_drops["noisy_middle"] += 1
                continue

            expected, category = decision
            task_input = cand["task_input"][:2000]
            examples.append(EvalExample(
                task_input=task_input,
                expected_behavior=expected,
                difficulty="medium",
                category=category,
                source=cand["source"],
                split_group=mined_group_of(cand),
            ))

            if len(examples) >= max_examples:
                break

        return examples, band_drops

    def _score_one(self, candidate: dict, lm) -> Optional[dict]:
        try:
            with dspy.context(lm=lm), lm_role("relevance") as scope:
                result = self.scorer(
                    task=candidate["task_input"][:1000],
                    invoked_tool=candidate["invoked_tool"],
                    manifest_summary=self._manifest_summary,
                )
            scope.raise_if_incomplete()
        except Exception as e:
            if not self._error_logged:
                self._error_logged = True
                logger.warning(
                    "Tool relevance scoring failed (%s: %s); later failures are only counted",
                    type(e).__name__, e,
                )
            return None
        return parse_scoring_json(getattr(result, "scoring", None))

    def _decide(
        self,
        invoked: str,
        correct_tool: str,
        confidence: float,
    ) -> Optional[tuple[str, str]]:
        """Apply the confidence-band decision table.

        Returns ``(expected_behavior, category)`` if the example is kept,
        ``None`` if dropped (the caller bookkeeps which band it fell in).
        """
        if correct_tool == invoked:
            return invoked, CATEGORY_AGREED
        if correct_tool not in self.manifest_names:
            return None
        if confidence >= HIGH_CONFIDENCE_THRESHOLD:
            return correct_tool, CATEGORY_MISSELECTION
        return None


def _render_manifest_summary(manifest: ToolManifest) -> str:
    """Render the manifest as the judge's reference list."""
    return "\n".join(f"- {t.name}: {t.description}" for t in manifest.tools)


def build_tool_dataset_from_sessions(
    manifest: ToolManifest,
    target_tool: str,
    output_path: Optional[Path],
    model: str,
    max_examples: int = 200,
    seed: int = 42,
    accept_split_drift: bool = False,
) -> tuple[EvalDataset, dict[str, int]]:
    """Mine Hermes sessions, re-judge against the current manifest, and split.

    ``target_tool`` is informational in v1 (used for logging only) — the
    sampling is uniform across whatever the importer surfaces. v2 may bias
    toward examples whose ``expected_behavior == target_tool``.

    Returns ``(dataset, drops)`` where ``drops`` is a flat dict combining
    the importer-stage and judge-stage drop counters:

    Importer-stage keys (set by ``HermesToolImporter``):
      short_task, slash_command, secret, no_tool_calls, non_manifest,
      duplicate, conflicting_tool, cross_split

    Judge-stage keys (set by ``ToolRelevanceFilter``):
      judge_irrelevant, judge_error, noisy_middle, low_confidence,
      unknown_correct_tool

    Both stages contribute to the dataset audit so the operator can see
    why N candidates became M examples. The ``non_manifest`` count
    specifically lands in ``gate_decision.json.dataset`` as
    ``dropped_non_manifest_count`` (the most operator-relevant figure).

    Writes per-split JSONL and the split snapshot to ``output_path`` if given;
    raises ``SplitDriftError`` before writing when the rebuild would move
    recorded prompts across the holdout boundary and ``accept_split_drift`` is
    false.
    """
    candidates, importer_drops = HermesToolImporter.extract_candidates(
        manifest, limit=max_examples * 2, split_of=mined_split_of(seed),
    )
    logger.info(
        "tool sessiondb: target=%s — found %d candidates from Hermes sessions; "
        "importer drops: %s",
        target_tool, len(candidates), importer_drops,
    )

    if not candidates:
        return EvalDataset(), dict(importer_drops)

    judge = ToolRelevanceFilter(model=model, manifest=manifest, seed=seed)
    examples, judge_drops = judge.filter_and_score(candidates, max_examples=max_examples)
    logger.info(
        "tool sessiondb: target=%s — judge produced %d examples; "
        "judge drops: %s",
        target_tool, len(examples), judge_drops,
    )

    drops = {**importer_drops, **judge_drops}

    if not examples:
        return EvalDataset(), drops

    ratios = mined_split_ratios()
    dataset = split_examples(examples, seed=seed, **ratios)

    if output_path is not None:
        save_mined_split(
            dataset,
            output_path,
            miner="tool",
            sources=["hermes"],
            seed=seed,
            ratios=(ratios["train_ratio"], ratios["val_ratio"], ratios["holdout_ratio"]),
            accept_split_drift=accept_split_drift,
        )

    return dataset, drops
