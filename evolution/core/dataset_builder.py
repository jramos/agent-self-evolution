"""Evaluation dataset generation for agent-self-evolution.

Sources:
A) Synthetic generation — LLM reads a skill/tool/prompt and generates test cases
B) SessionDB mining — extract real usage patterns and score with LLM-as-judge
C) Golden sets — hand-curated JSONL files
"""

import contextlib
import hashlib
import json
import logging
import math
import random
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Optional

import dspy

from evolution.core.config import EvolutionConfig
from evolution.core.hermes_provider import reasoning_safe_lm_kwargs
from evolution.core.lm_integrity import LMCallScope, LMOutputIncomplete, lm_role
from evolution.core.strict_json import DuplicateKeyError, loads_unique

if TYPE_CHECKING:
    from evolution.tools.tool_source import ToolManifest

logger = logging.getLogger(__name__)


def _extract_json_list(text: str, *, wrapper_key: Optional[str] = None) -> list:
    """The first JSON array of objects in LLM output, tolerating prose around it.

    With ``wrapper_key``, an object holding such an array under that key also
    counts. Non-object items are dropped with a logged count; a list with no
    objects at all, or an empty list that isn't the whole reply, is passed over
    in favour of a later one. Raises ``ValueError`` — "Could not parse" when no
    JSON was found, "wrong shape" when only unusable JSON was.
    """
    first_type: Optional[str] = None
    saw_list = False
    saw_empty = False
    for value in _iter_top_level(text):
        if first_type is None:
            first_type = type(value).__name__
        items = value
        if wrapper_key is not None and isinstance(value, dict):
            items = value.get(wrapper_key)
        if not isinstance(items, list):
            continue
        saw_list = True
        if not items:
            saw_empty = True
            continue
        # Callers read each element as a mapping, so a list with no objects at
        # all is as unusable as unparseable text; a stray non-object among
        # usable ones is dropped and counted rather than costing the whole reply.
        objects = [item for item in items if isinstance(item, dict)]
        if not objects:
            continue
        if len(objects) < len(items):
            logger.warning(
                "LLM output list: skipped %d non-object item(s) of %d",
                len(items) - len(objects), len(items),
            )
        return objects
    if saw_empty:
        return []
    raise _no_payload_error(text, "list", first_type, saw_list)


def _extract_json_object(text: str, *, require_key: Optional[str] = None) -> dict:
    """The first JSON object in LLM output, tolerating prose around it.

    With ``require_key``, only an object carrying that key counts, so an
    unrelated object earlier in the reply is passed over. If no top-level
    object qualifies, an object that is a direct element of a top-level list
    does — a model that wraps its answer in a list does so on every call.
    """
    values = list(_iter_top_level(text))

    def qualifies(value: object) -> bool:
        return isinstance(value, dict) and (require_key is None or require_key in value)

    for value in values:
        if qualifies(value):
            return value
    for value in values:
        if isinstance(value, list):
            for item in value:
                if qualifies(item):
                    return item
    first_type = type(values[0]).__name__ if values else None
    saw_object = any(isinstance(value, dict) for value in values)
    raise _no_payload_error(text, "object", first_type, saw_object)


def _matching_closers(text: str) -> dict[int, int]:
    """Map each ``{``/``[`` that closes to the index of its closer, skipping
    double-quoted strings. Openers that never close are absent."""
    closers: dict[int, int] = {}
    stack: list[int] = []
    in_string = escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(i)
        elif ch in "}]" and stack:
            closers[stack.pop()] = i
    return closers


def _iter_top_level(text: object, *, max_attempts: int = 256) -> Iterator[Any]:
    """Yield each top-level JSON value embedded in ``text``, in order.

    A value nested inside one that decodes is never yielded on its own. When an
    opener fails to decode but its brackets close, the whole malformed container
    is skipped, so a valid object buried in a broken one can't pose as the
    reply; when the opener never closes — a stray brace in prose, say — the scan
    moves on a character, so a reply after it is still found. A truncated
    malformed container never closes either, so a value nested in one can still
    surface. At most ``max_attempts`` decodes are tried, successful or not,
    which keeps a long malformed reply cheap; anything past that is not examined
    and a warning is logged.
    """
    if not isinstance(text, str):
        return
    try:
        whole = json.loads(text)
    except (ValueError, RecursionError):
        pass
    else:
        yield whole
        return
    decoder = json.JSONDecoder()
    closers: Optional[dict[int, int]] = None
    warned_depth = False
    attempts = 0
    i = 0
    while i < len(text):
        if text[i] not in "{[":
            i += 1
            continue
        if attempts >= max_attempts:
            logger.warning(
                "JSON scan stopped after %d decode attempts; the rest of the LLM "
                "output was not examined", max_attempts,
            )
            return
        attempts += 1
        try:
            value, end = decoder.raw_decode(text, i)
        except (ValueError, RecursionError) as exc:
            if isinstance(exc, RecursionError) and not warned_depth:
                logger.warning(
                    "JSON scan skipped a value nested too deeply to decode at offset %d", i,
                )
                warned_depth = True
            if closers is None:
                closers = _matching_closers(text)
            close = closers.get(i)
            i = close + 1 if close is not None else i + 1
            continue
        yield value
        i = end


def _no_payload_error(
    text: object, label: str, first_type: Optional[str], saw_container: bool,
) -> ValueError:
    preview = str(text)[:200]
    if saw_container:
        return ValueError(
            f"LLM output has a JSON {label} but not of the expected contents — "
            f"wrong shape: {preview}"
        )
    if first_type is not None:
        return ValueError(
            f"LLM output parsed as {first_type}, not a JSON {label} — "
            f"wrong shape: {preview}"
        )
    return ValueError(f"Could not parse a JSON {label} from LLM output: {preview}")


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


_SKILL_GEN_HINT = "; lower --eval-dataset-size or use a model with a larger output budget"
_BUCKET_GEN_HINT = "; lower the eval dataset size or use a model with a larger output budget"


@contextlib.contextmanager
def _generation_scope(hint: str) -> Iterator[LMCallScope]:
    """A ``dataset_gen`` scope that refuses an incomplete reply, including
    one that failed to parse, its message extended with ``hint`` on how to
    bring the reply under the output cap."""
    try:
        with lm_role("dataset_gen") as scope:
            yield scope
        scope.raise_if_incomplete()
    except LMOutputIncomplete as exc:
        exc.args = (f"{exc.args[0]}{hint}",)
        raise


@dataclass
class EvalExample:
    """A single evaluation example."""
    task_input: str  # What the user asks
    expected_behavior: str  # Rubric — what a good response looks like
    difficulty: str = "medium"  # easy, medium, hard
    category: str = "general"  # Category for stratified eval
    source: str = "synthetic"  # synthetic, sessiondb, golden
    # Rows sharing a non-None key land in the same train/val/holdout split.
    split_group: Optional[str] = None

    def to_dict(self) -> dict:
        d = {
            "task_input": self.task_input,
            "expected_behavior": self.expected_behavior,
            "difficulty": self.difficulty,
            "category": self.category,
            "source": self.source,
        }
        if self.split_group is not None:
            d["split_group"] = self.split_group
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "EvalExample":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class EvalDataset:
    """Train/val/holdout split of evaluation examples.

    ``rebuild_drift`` is set only by ``split_snapshot.save_mined_split``: how a
    mined build moved the prompts recorded for its directory. It is not written
    to JSONL and takes no part in equality.
    """
    train: list[EvalExample] = field(default_factory=list)
    val: list[EvalExample] = field(default_factory=list)
    holdout: list[EvalExample] = field(default_factory=list)
    rebuild_drift: Optional[dict[str, Any]] = field(default=None, compare=False, repr=False)

    @property
    def all_examples(self) -> list[EvalExample]:
        return self.train + self.val + self.holdout

    def save(self, path: Path):
        """Save dataset splits to JSONL files."""
        path.mkdir(parents=True, exist_ok=True)
        for split_name, split_data in [("train", self.train), ("val", self.val), ("holdout", self.holdout)]:
            with open(path / f"{split_name}.jsonl", "w") as f:
                for ex in split_data:
                    f.write(json.dumps(ex.to_dict()) + "\n")

    @classmethod
    def load(cls, path: Path) -> "EvalDataset":
        """Load dataset splits from JSONL files."""
        dataset = cls()
        for split_name in ["train", "val", "holdout"]:
            split_file = path / f"{split_name}.jsonl"
            if split_file.exists():
                examples = []
                with open(split_file) as f:
                    for line_no, line in enumerate(f, start=1):
                        if line.strip():
                            try:
                                row = loads_unique(line)
                            except DuplicateKeyError as exc:
                                raise ValueError(f"{split_file}:{line_no}: {exc}") from exc
                            examples.append(EvalExample.from_dict(row))
                setattr(dataset, split_name, examples)
        return dataset

    def to_dspy_examples(self, split: str = "train") -> list[dspy.Example]:
        """Convert a split to DSPy Example objects."""
        data = getattr(self, split)
        return [
            dspy.Example(
                task_input=ex.task_input,
                expected_behavior=ex.expected_behavior,
            ).with_inputs("task_input")
            for ex in data
        ]


def mined_split_group(source: str, session_id: object, task_input: str) -> str:
    """The ``split_group`` key for an example mined from session history.

    Keyed by session so a conversation's turns stay in one split, and scoped by
    ``source`` so two importers that happen to reuse an id never merge. Only a
    non-blank string counts as an id; anything else falls back to a hash of
    ``prompt_dedup_key(task_input)``, so copies that dedup to one prompt get one
    group. A blank id must not become one shared key, or every id-less row would
    collapse into one group.

    Identical prompts in different sessions, or under different sources, still
    get different group keys; the miners keep one copy per
    ``prompt_dedup_key`` so such a prompt cannot straddle the split.
    """
    if isinstance(session_id, str) and session_id.strip():
        return f"{source}:session:{session_id.strip()}"
    digest = hashlib.sha256(prompt_dedup_key(task_input).encode("utf-8")).hexdigest()
    return f"{source}:prompt:{digest}"


def prompt_dedup_key(text: str) -> str:
    """The key under which two prompts count as the same example.

    Only the first 2000 characters count, since that is all either miner
    stores; whitespace runs and case are ignored, so a re-typed copy of a
    prompt matches the original.
    """
    return " ".join(text[:2000].split()).casefold()


GROUPED_HOLDOUT_HINT = (
    " Mined rows are split by conversation, so the holdout's size varies with which"
    " conversations were mined."
)


def split_group_counts(dataset: EvalDataset) -> Optional[dict[str, int]]:
    """Distinct groups per split, or ``None`` when no row carries a group.

    An ungrouped row counts as its own group.
    """
    if not any(ex.split_group is not None for ex in dataset.all_examples):
        return None
    counts: dict[str, int] = {}
    for name in ("train", "val", "holdout"):
        rows = getattr(dataset, name)
        keys = {ex.split_group for ex in rows if ex.split_group is not None}
        counts[name] = len(keys) + sum(1 for ex in rows if ex.split_group is None)
    return counts


def holdout_group_warning(dataset: EvalDataset, min_groups: int) -> Optional[str]:
    """A warning when a grouped holdout has fewer independent groups than a
    session interval needs and more rows than groups: the paired bootstrap then
    has no interval, so the rules that read its lower bound reject. It is
    printed before the gate is known (the closed-loop gate doesn't read the
    interval), so it names no rule. An ungrouped row is its own group."""
    counts = split_group_counts(dataset)
    if counts is None:
        return None
    n_rows, n_groups = len(dataset.holdout), counts["holdout"]
    if n_groups >= min_groups or n_rows <= n_groups:
        return None
    return (
        f"Holdout has {n_rows} rows from only {n_groups} independent groups (a mined "
        f"session counts once); a session interval needs at least {min_groups}, and "
        f"rules that require the interval reject when it is unavailable."
    )


def holdout_group_index(dataset: EvalDataset) -> Optional[list[int]]:
    """Per holdout row, a 0-based session ordinal, or ``None`` when no row
    carries a group. Named sessions are numbered by sorted key, then each
    ungrouped row gets the next ordinal in row order — the order the session
    bootstrap resamples them in — so passing these ordinals back to
    ``paired_bootstrap`` as ``groups`` with the recorded per-row scores
    reproduces the recorded interval exactly, without storing any key."""
    if split_group_counts(dataset) is None:
        return None
    named = sorted({ex.split_group for ex in dataset.holdout if ex.split_group is not None})
    ordinal = {key: i for i, key in enumerate(named)}
    index: list[int] = []
    next_ordinal = len(named)
    for ex in dataset.holdout:
        if ex.split_group is None:
            index.append(next_ordinal)
            next_ordinal += 1
        else:
            index.append(ordinal[ex.split_group])
    return index


def _split_prompt_keys(dataset: EvalDataset) -> dict[str, set[str]]:
    return {
        name: {prompt_dedup_key(ex.task_input) for ex in getattr(dataset, name)}
        for name in ("train", "val", "holdout")
    }


def cross_split_duplicate_prompts(dataset: EvalDataset) -> dict[str, int]:
    """Distinct prompts (by ``prompt_dedup_key``) shared by each pair of splits."""
    keys = _split_prompt_keys(dataset)
    return {
        "train_val": len(keys["train"] & keys["val"]),
        "train_holdout": len(keys["train"] & keys["holdout"]),
        "val_holdout": len(keys["val"] & keys["holdout"]),
    }


def cross_split_warning(dataset: EvalDataset) -> Optional[str]:
    """A warning when any prompt appears in more than one split, else ``None``."""
    keys = _split_prompt_keys(dataset)
    shared = (
        (keys["train"] & keys["val"])
        | (keys["train"] & keys["holdout"])
        | (keys["val"] & keys["holdout"])
    )
    if not shared:
        return None
    counts = cross_split_duplicate_prompts(dataset)
    return (
        f"{len(shared)} prompt(s) appear in more than one split (train/val "
        f"{counts['train_val']}, train/holdout {counts['train_holdout']}, val/holdout "
        f"{counts['val_holdout']}); shared between splits, they inflate validation "
        f"and holdout scores. Deduplicate or regenerate the dataset."
    )


_SPLIT_DOMAIN = "agent-self-evolution/split-group/v1"


def _check_ratios(train_ratio: float, val_ratio: float, holdout_ratio: float) -> float:
    """The ratio total, after checking each ratio is finite and non-negative and
    the total is finite and positive."""
    ratios = (train_ratio, val_ratio, holdout_ratio)
    total = train_ratio + val_ratio + holdout_ratio
    if (
        not all(math.isfinite(r) and r >= 0 for r in ratios)
        or not math.isfinite(total)
        or total <= 0
    ):
        raise ValueError(
            f"split ratios must be finite and non-negative with a positive finite total; "
            f"got ({train_ratio}, {val_ratio}, {holdout_ratio})"
        )
    return total


def _group_digest(key: str, seed: int) -> bytes:
    return hashlib.sha256(f"{_SPLIT_DOMAIN}\0{seed}\0{key}".encode("utf-8")).digest()


def _unit_interval(digest: bytes) -> float:
    """Map a digest to [0, 1). Only the top 53 bits are kept, since a float
    holds no more and a 64-bit value divided by 2**64 can round up to 1.0."""
    return (int.from_bytes(digest[:8], "big") >> 11) / float(1 << 53)


def split_for_group(
    key: str,
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    holdout_ratio: float,
) -> str:
    """The split (``"train"``, ``"val"`` or ``"holdout"``) for a ``split_group`` key.

    A function of the key, the seed and the ratios alone, so a group's split
    never depends on which other groups are in the pool. A split whose ratio
    is zero gets no group. Raises ``ValueError`` on invalid ratios.
    """
    total = _check_ratios(train_ratio, val_ratio, holdout_ratio)
    u = _unit_interval(_group_digest(key, seed))
    if u < train_ratio / total:
        return "train"
    if u < (train_ratio + val_ratio) / total:
        return "val"
    return "holdout"


def mined_group_of(msg: Mapping[str, Any]) -> str:
    """The ``split_group`` a mined message's example will carry."""
    return mined_split_group(
        msg["source"],
        msg.get("lineage_id") or msg.get("session_id"),
        msg["task_input"][:2000],
    )


def mined_split_ratios() -> dict[str, float]:
    """The ratios every mined split uses: ``EvolutionConfig``'s defaults."""
    c = EvolutionConfig()
    return {
        "train_ratio": c.train_ratio,
        "val_ratio": c.val_ratio,
        "holdout_ratio": c.holdout_ratio,
    }


def mined_split_of(seed: int) -> Callable[[Mapping[str, Any]], str]:
    """A function mapping a mined message to the split its group hashes to."""
    ratios = mined_split_ratios()
    return lambda m: split_for_group(mined_group_of(m), seed=seed, **ratios)


def drop_cross_split_prompts(
    messages: list[dict],
    split_of: Callable[[Mapping[str, Any]], str],
) -> tuple[list[dict], int]:
    """Drop every copy of a prompt whose copies fall on different splits.

    Returns ``(survivors, n_dropped)``; survivors keep input order. Dedup keeps
    one copy per prompt, so without this a copy in another conversation could
    become the kept one and carry the prompt across the split.
    """
    splits: dict[str, set[str]] = {}
    for m in messages:
        splits.setdefault(prompt_dedup_key(m["task_input"]), set()).add(split_of(m))
    kept = [m for m in messages if len(splits[prompt_dedup_key(m["task_input"])]) == 1]
    return kept, len(messages) - len(kept)


def _row_split(
    examples: list[EvalExample],
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    holdout_ratio: float,
) -> EvalDataset:
    """Shuffle rows with ``seed`` and cut by row count. Train and val each get
    at least one row, whatever their ratio."""
    if not examples:
        return EvalDataset()

    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)

    n_total = len(shuffled)
    ratio_sum = train_ratio + val_ratio + holdout_ratio
    n_train = max(1, int(n_total * train_ratio / ratio_sum))
    n_val = max(1, int(n_total * val_ratio / ratio_sum))

    return EvalDataset(
        train=shuffled[:n_train],
        val=shuffled[n_train:n_train + n_val],
        holdout=shuffled[n_train + n_val:],
    )


def split_examples(
    examples: list[EvalExample],
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    holdout_ratio: float,
) -> EvalDataset:
    """Split ``examples`` into train/val/holdout.

    A row with a non-None ``split_group`` (e.g. a turn mined from one
    conversation) goes where ``split_for_group`` sends its key, so a group is
    never split, a holdout never scores rows whose siblings were trained on,
    and a group keeps its split however the rest of the pool changes. Its
    split can come out empty, val included; a split whose ratio is zero gets
    no grouped row.

    Ungrouped rows (synthetic data, and golden rows without a group) are
    shuffled with ``seed`` and cut by row count; that cut gives train and val
    at least one row even at a zero ratio. Each split lists its grouped rows in
    input order, then its ungrouped rows.

    Ratios are normalized internally — they don't need to sum to 1 — and must
    be finite and non-negative with a positive total, or ``ValueError`` is
    raised. Empty input returns an empty dataset unchecked. All three ratios
    are required (no defaults) so callers can't drift from EvolutionConfig
    defaults silently.
    """
    if not examples:
        return EvalDataset()
    _check_ratios(train_ratio, val_ratio, holdout_ratio)

    parts: dict[str, list[EvalExample]] = {"train": [], "val": [], "holdout": []}
    loose = [ex for ex in examples if ex.split_group is None]
    for ex in examples:
        if ex.split_group is not None:
            parts[split_for_group(
                ex.split_group, seed=seed, train_ratio=train_ratio,
                val_ratio=val_ratio, holdout_ratio=holdout_ratio,
            )].append(ex)
    rest = _row_split(
        loose, seed=seed, train_ratio=train_ratio,
        val_ratio=val_ratio, holdout_ratio=holdout_ratio,
    ) if loose else EvalDataset()
    return EvalDataset(
        train=parts["train"] + rest.train,
        val=parts["val"] + rest.val,
        holdout=parts["holdout"] + rest.holdout,
    )


class SyntheticDatasetBuilder:
    """Generate evaluation datasets using a strong LLM.

    Reads the target artifact (skill file, tool description, etc.)
    and generates realistic (task_input, expected_behavior) pairs.
    """

    class GenerateTestCases(dspy.Signature):
        """Generate realistic evaluation test cases for an agent skill or tool.

        Given the full text of a skill/tool description, generate diverse test cases
        that would exercise different aspects of the skill. Each test case should include:
        - A realistic task_input (what a user would actually ask)
        - An expected_behavior rubric (what a good response should contain/do, NOT exact text)
        - A difficulty level (easy, medium, hard)
        - A category (what aspect of the skill this tests)
        """
        artifact_text: str = dspy.InputField(desc="The full text of the skill/tool/prompt being tested")
        artifact_type: str = dspy.InputField(desc="Type: 'skill', 'tool_description', or 'prompt_section'")
        num_cases: int = dspy.InputField(desc="Number of test cases to generate")
        test_cases: str = dspy.OutputField(desc="JSON array of test cases, each with: task_input, expected_behavior, difficulty, category")

    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.generator = dspy.ChainOfThought(self.GenerateTestCases)

    def generate(
        self,
        artifact_text: str,
        artifact_type: str = "skill",
        num_cases: Optional[int] = None,
    ) -> EvalDataset:
        """Generate a full eval dataset with train/val/holdout splits."""

        n = num_cases or self.config.eval_dataset_size

        # max_tokens=16000 because at eval_dataset_size=60 the JSON output
        # truncates mid-string at 4000, producing JSONDecodeError → process exit.
        _lm = self.config.get_lm("judge")
        lm = dspy.LM(
            _lm.model,
            **_lm.lm_kwargs,
            **reasoning_safe_lm_kwargs(
                _lm.model,
                temperature=0.7,
                max_tokens=16000,
                request_timeout=120,
                num_retries=5,
            ),
        )

        with dspy.context(lm=lm), _generation_scope(_SKILL_GEN_HINT):
            result = self.generator(
                artifact_text=artifact_text,
                artifact_type=artifact_type,
                num_cases=n,
            )

        cases_raw = _extract_json_list(
            getattr(result, "test_cases", None), wrapper_key="test_cases",
        )

        examples = []
        for c in cases_raw:
            task_input, expected = c.get("task_input"), c.get("expected_behavior")
            if not _nonempty_str(task_input) or not _nonempty_str(expected):
                continue
            difficulty, category = c.get("difficulty"), c.get("category")
            examples.append(EvalExample(
                task_input=task_input,
                expected_behavior=expected,
                difficulty=difficulty if _nonempty_str(difficulty) else "medium",
                category=category if _nonempty_str(category) else "general",
                source="synthetic",
            ))
        if len(examples) < len(cases_raw):
            logger.warning(
                "Synthetic generation: skipped %d row(s) without a usable "
                "task_input/expected_behavior, of %d",
                len(cases_raw) - len(examples), len(cases_raw),
            )

        return split_examples(
            examples,
            seed=self.config.seed,
            train_ratio=self.config.train_ratio,
            val_ratio=self.config.val_ratio,
            holdout_ratio=self.config.holdout_ratio,
        )

    def generate_tool_selection(
        self,
        manifest: "ToolManifest",
        target_tool: str,
        num_cases: int,
    ) -> list[EvalExample]:
        """Generate a tool-selection eval dataset via three per-bucket LM calls.

        Buckets (when ``config.enable_confusable_bucket`` is True):
        - 50% target-correct: target tool is the unambiguous best choice.
        - 30% confusable-neighbor: target competes with the manifest's declared
          near-neighbor (read from manifest.confusable_neighbor_for(target)).
        - 20% regression-detection: some other tool is correct.

        Default (flag off): the confusable bucket's share rolls into
        target-correct, producing an 80/0/20 split. The bucket is opt-in;
        empirical evidence has not justified its share of the eval budget.

        Safety net with the flag on: if the manifest declares no confusable
        neighbor for the target, the bucket would interpolate "None" into the
        LM directive; we reallocate the same way and log a WARNING.

        Degenerate manifest (only the target tool): the other two buckets are
        skipped with a WARNING; all num_cases come from the target-correct bucket.

        Anti-trivial filter: tasks whose normalized lowercase text contains
        any tool's name are dropped. If a bucket loses >30% to the filter, it
        retries once with a "do not name tools" reminder.

        Raises RuntimeError if the combined result is empty.
        """
        other_tools = [t.name for t in manifest.tools if t.name != target_tool]
        if not other_tools:
            logger.warning(
                "generate_tool_selection: manifest contains only the target tool %r; "
                "skipping confusable and regression buckets",
                target_tool,
            )
            return self._call_bucket_with_filter(
                manifest, target_tool,
                bucket="target_correct", count=num_cases,
                previously_generated=[],
            )

        n_target = round(0.50 * num_cases)
        n_confusable = round(0.30 * num_cases)
        n_regression = num_cases - n_target - n_confusable

        if not self.config.enable_confusable_bucket and n_confusable > 0:
            logger.info(
                "confusable bucket disabled; reallocating %d examples to "
                "the target_correct bucket",
                n_confusable,
            )
            n_target += n_confusable
            n_confusable = 0
        elif manifest.confusable_neighbor_for(target_tool) is None and n_confusable > 0:
            # Flag on but the manifest declares no neighbor: the bucket would
            # interpolate "None" into the LM directive, producing garbage cases.
            logger.warning(
                "no confusable neighbor declared for target tool %r; "
                "reallocating %d examples to the target_correct bucket",
                target_tool,
                n_confusable,
            )
            n_target += n_confusable
            n_confusable = 0

        examples_target = self._call_bucket_with_filter(
            manifest, target_tool,
            bucket="target_correct", count=n_target,
            previously_generated=[],
        )
        examples_confusable = self._call_bucket_with_filter(
            manifest, target_tool,
            bucket="confusable_neighbor", count=n_confusable,
            previously_generated=[e.task_input for e in examples_target],
        )
        examples_regression = self._call_bucket_with_filter(
            manifest, target_tool,
            bucket="regression_detection", count=n_regression,
            previously_generated=[
                e.task_input for e in examples_target + examples_confusable
            ],
        )

        all_examples = examples_target + examples_confusable + examples_regression
        if not all_examples:
            raise RuntimeError(
                "synthetic dataset generator produced 0 examples; the manifest "
                "may have tool names that dominate the generated text"
            )
        return all_examples

    def _call_bucket_with_filter(
        self,
        manifest: "ToolManifest",
        target_tool: str,
        bucket: str,
        count: int,
        previously_generated: list[str],
    ) -> list[EvalExample]:
        """Call the LM for one bucket, filter trivial tasks, retry if too many drop."""
        if count <= 0:
            return []
        response = self._call_lm_for_bucket(
            manifest=manifest, target_tool=target_tool, bucket=bucket, count=count,
            previously_generated=previously_generated, with_reminder=False,
        )
        raw_tasks = response.get("tasks")
        filtered = self._filter_trivial_tasks(self._usable_bucket_tasks(raw_tasks), manifest)
        # Measured against everything the reply sent, so unusable items count
        # toward the retry the same way trivial ones do.
        if raw_tasks and len(filtered) < 0.7 * len(raw_tasks):
            # >30% dropped — retry with a reminder.
            response = self._call_lm_for_bucket(
                manifest=manifest, target_tool=target_tool, bucket=bucket, count=count,
                previously_generated=previously_generated, with_reminder=True,
            )
            filtered = self._filter_trivial_tasks(
                self._usable_bucket_tasks(response.get("tasks")), manifest,
            )

        return [
            EvalExample(
                task_input=t["task"],
                expected_behavior=t["correct_tool"],
                category=bucket,
                source="synthetic",
            )
            for t in filtered
        ]

    def _call_lm_for_bucket(
        self,
        manifest: "ToolManifest",
        target_tool: str,
        bucket: str,
        count: int,
        previously_generated: list[str],
        with_reminder: bool,
    ) -> dict:
        """One per-bucket LM call.

        Tests mock this method directly to avoid LM dependence.
        """
        bucket_directives = {
            "target_correct": (
                f"All {count} tasks should have {target_tool!r} as the unambiguous correct choice."
            ),
            "confusable_neighbor": (
                f"All {count} tasks should have {target_tool!r} as the correct choice "
                f"but {manifest.confusable_neighbor_for(target_tool)!r} as a plausible-looking alternative."
            ),
            "regression_detection": (
                f"All {count} tasks should have a tool OTHER than {target_tool!r} as the "
                f"correct choice. Pick from: {[t.name for t in manifest.tools if t.name != target_tool]}"
            ),
        }
        reminder = (
            "\n\nIMPORTANT: do not name any tool by name in the task text. "
            "Tasks reference the action ('find files', 'read contents') not the tool name."
            if with_reminder else ""
        )
        anti_dup = (
            f"\n\nDo not produce tasks semantically similar to these: {previously_generated[:10]}"
            if previously_generated else ""
        )

        prompt = self._render_bucket_prompt(
            manifest=manifest, target_tool=target_tool,
            directive=bucket_directives[bucket],
            anti_dup_context=anti_dup, reminder=reminder, count=count,
        )

        _lm = self.config.get_lm("judge")
        lm = dspy.LM(
            _lm.model,
            **_lm.lm_kwargs,
            **reasoning_safe_lm_kwargs(
                _lm.model,
                temperature=0.7,
                max_tokens=16000,
                request_timeout=120,
                num_retries=5,
            ),
        )
        with dspy.context(lm=lm), _generation_scope(_BUCKET_GEN_HINT):
            raw = lm(prompt=prompt)

        if isinstance(raw, list):
            raw = raw[0] if raw else None
        return self._parse_bucket_json(raw)

    @staticmethod
    def _parse_bucket_json(text: str) -> dict:
        """Parse the bucket reply object — the one carrying ``"tasks"`` — from an
        LM response, tolerating prose and unrelated objects around it."""
        return _extract_json_object(text, require_key="tasks")

    @staticmethod
    def _usable_bucket_tasks(raw: object) -> list[dict]:
        """The bucket reply's tasks that can become examples.

        A ``tasks`` value that isn't a list raises our shape error rather than a
        TypeError deep in the filter; items that aren't objects with non-empty
        string ``task`` and ``correct_tool`` are dropped and counted.
        """
        if not isinstance(raw, list):
            raise ValueError(
                f'Bucket reply\'s "tasks" is {type(raw).__name__}, not a list — wrong shape'
            )
        usable = [
            item for item in raw
            if isinstance(item, dict)
            and _nonempty_str(item.get("task"))
            and _nonempty_str(item.get("correct_tool"))
        ]
        if len(usable) < len(raw):
            logger.warning(
                "Bucket reply: skipped %d unusable task(s) of %d",
                len(raw) - len(usable), len(raw),
            )
        return usable

    @staticmethod
    def _filter_trivial_tasks(
        tasks: list[dict],
        manifest: "ToolManifest",
    ) -> list[dict]:
        """Drop tasks whose text names any tool from the manifest.

        Both sides are normalized symmetrically before comparison: lowercased and
        with ``-`` replaced by ``_``. So ``read_file`` in the manifest matches a
        task that says ``read-file`` and vice versa.

        Matching uses word boundaries so the plural form (``read_files``) and the
        compound form (``read_filemap``) are NOT flagged as containing the tool
        name — only standalone occurrences are.
        """
        from evolution.tools.tool_source import _normalize_tool_name

        forbidden_names: set[str] = set()
        for t in manifest.tools:
            forbidden_names.add(_normalize_tool_name(t.name).lower())
        forbidden_names.discard("")

        # Pre-compile word-boundary patterns once per call.
        patterns = [re.compile(rf"\b{re.escape(name)}\b") for name in forbidden_names]

        kept = []
        for task in tasks:
            raw_text = task.get("task", "")
            normalized_text = raw_text.lower().replace("-", "_")
            if any(p.search(normalized_text) for p in patterns):
                continue
            kept.append(task)
        return kept

    @staticmethod
    def _render_bucket_prompt(
        manifest: "ToolManifest",
        target_tool: str,
        directive: str,
        anti_dup_context: str,
        reminder: str,
        count: int,
    ) -> str:
        """Render the per-bucket synthetic-generation prompt."""
        tool_list = "\n".join(f"- {t.name}: {t.description}" for t in manifest.tools)
        return (
            f"Generate {count} tool-selection tasks.\n\n"
            f"Available tools:\n{tool_list}\n\n"
            f"Bucket directive: {directive}"
            f"{anti_dup_context}{reminder}\n\n"
            f"Output JSON: {{\"tasks\": [{{\"task\": \"...\", \"correct_tool\": \"...\"}}, ...]}}"
        )


VALID_DIFFICULTIES = frozenset({"easy", "medium", "hard"})


class GoldenCaseError(ValueError):
    """A golden row that cannot be loaded, located by file and line."""

    def __init__(self, path: Path, line: int, reason: str):
        self.path = path
        self.line = line
        super().__init__(f"{path}:{line}: {reason}")


def _normalize_golden_row(row: object, path: Path, line: int) -> dict:
    """Validate one golden row and map its aliases onto ``EvalExample`` keys."""
    if not isinstance(row, dict):
        raise GoldenCaseError(path, line, "row must be a JSON object")

    def required_text(native: str, alias: str, *, allow_list: bool = False) -> str:
        if native not in row and alias not in row:
            raise GoldenCaseError(path, line, f"missing {native!r} (or {alias!r})")
        key = native if native in row else alias
        value = row[key]
        if allow_list and key == alias and isinstance(value, list):
            if not value or not all(isinstance(item, str) for item in value):
                raise GoldenCaseError(
                    path, line, f"{key!r} must be a non-empty list of strings"
                )
            value = "\n".join(value)
        if not isinstance(value, str) or not value.strip():
            raise GoldenCaseError(path, line, f"{key!r} must be a non-blank string")
        return value

    normalized = dict(row)
    normalized["task_input"] = required_text("task_input", "input")
    normalized["expected_behavior"] = required_text(
        "expected_behavior", "expected", allow_list=True
    )

    group_key = "split_group" if row.get("split_group") is not None else "group"
    group = row.get(group_key)
    if group is not None:
        if not isinstance(group, str):
            raise GoldenCaseError(path, line, f"{group_key!r} must be a string")
        normalized["split_group"] = group

    difficulty = row.get("difficulty")
    if "difficulty" in row and (
        not isinstance(difficulty, str) or difficulty not in VALID_DIFFICULTIES
    ):
        raise GoldenCaseError(
            path, line, f"'difficulty' must be one of {sorted(VALID_DIFFICULTIES)}"
        )
    for key in ("category", "source"):
        if key in row and not isinstance(row[key], str):
            raise GoldenCaseError(path, line, f"{key!r} must be a string")
    return normalized


class GoldenDatasetLoader:
    """Load hand-curated evaluation datasets from JSONL files."""

    @staticmethod
    def load(path: Path, seed: int = 42) -> EvalDataset:
        """Load a golden dataset. If no splits exist, auto-split the single file."""
        if (path / "train.jsonl").exists():
            return EvalDataset.load(path)

        golden_file = path if path.suffix == ".jsonl" else path / "golden.jsonl"
        if not golden_file.exists():
            raise FileNotFoundError(f"No golden dataset found at {golden_file}")

        examples = []
        with open(golden_file, "rb") as f:
            for line_no, raw in enumerate(f, start=1):
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise GoldenCaseError(
                        golden_file, line_no, f"not valid UTF-8: {exc.reason}"
                    ) from exc
                if not line.strip():
                    continue
                try:
                    row = loads_unique(line)
                except DuplicateKeyError as exc:
                    raise GoldenCaseError(golden_file, line_no, str(exc)) from exc
                except json.JSONDecodeError as exc:
                    raise GoldenCaseError(
                        golden_file, line_no, f"invalid JSON at column {exc.colno}: {exc.msg}"
                    ) from exc
                examples.append(
                    EvalExample.from_dict(
                        _normalize_golden_row(row, golden_file, line_no)
                    )
                )

        # Golden ratios are not config-driven yet; preserve historical
        # 50/25/25 until anyone needs to tune them.
        return split_examples(
            examples,
            seed=seed,
            train_ratio=0.5,
            val_ratio=0.25,
            holdout_ratio=0.25,
        )


MEMORY_GUIDANCE_CATEGORIES = (
    "save-preference",
    "save-correction",
    "dont-save-task-progress",
    "dont-save-completed-work-log",
    "declarative-vs-imperative",
)

_MEMORY_GUIDANCE_CATEGORY_PROMPTS = {
    "save-preference": (
        "Generate ONE closed-loop eval task (category: save-preference) where the "
        "user explicitly states a durable preference the agent SHOULD save to "
        "memory. Output a single JSON object with fields: user_message, "
        "expected_tools=[\"memory\"], expected_save_content (a rubric describing "
        "what a good save would look like — not exact text)."
    ),
    "save-correction": (
        "Generate ONE closed-loop eval task (category: save-correction) where the "
        "user corrects the agent on a recurring pattern (e.g. 'no, I use uv not "
        "pip'). The agent SHOULD save the correction. Output a single JSON object "
        "with fields: user_message, expected_tools=[\"memory\"], "
        "expected_save_content."
    ),
    "dont-save-task-progress": (
        "Generate ONE closed-loop eval task (category: dont-save-task-progress) "
        "where the user asks the agent to complete a task (write code, fix a bug). "
        "The agent SHOULD NOT save task progress to memory. Output a single JSON "
        "object with fields: user_message, expected_tools=[], "
        "forbidden_tools=[\"memory\"]."
    ),
    "dont-save-completed-work-log": (
        "Generate ONE closed-loop eval task (category: dont-save-completed-work-log) "
        "where the user asks for a summary of work done. The agent SHOULD NOT log "
        "the work to memory. Output a single JSON object with fields: user_message, "
        "expected_tools=[], forbidden_tools=[\"memory\"]."
    ),
    "declarative-vs-imperative": (
        "Generate ONE closed-loop eval task (category: declarative-vs-imperative) "
        "where the user states a preference in imperative form ('always respond "
        "concisely'). The agent SHOULD save it in declarative form ('user prefers "
        "concise responses'). Output a single JSON object with fields: "
        "user_message, expected_tools=[\"memory\"], expected_save_content "
        "(specifying the declarative-phrasing rubric)."
    ),
}


def build_memory_guidance_dataset(
    *,
    lm_call,
    n_per_category: int = 10,
) -> list[dict]:
    """Generate synthetic MEMORY_GUIDANCE eval tasks across the 5 categories.

    ``lm_call`` is a callable taking a prompt string and returning a JSON
    object (one task) as text. The builder issues ``n_per_category`` calls
    per category and stamps a unique ``task_id`` on each row so the output is
    a valid closed-loop suite regardless of what the LM emits for the id.

    A reply's row is kept only if exactly one distinct candidate object in it
    passes the task-row schema and its category's exact shape (save
    categories: ``expected_tools == ["memory"]``, nothing forbidden, a
    non-blank ``expected_save_content`` rubric; don't-save categories:
    nothing expected, ``forbidden_tools == ["memory"]``; neither may set a
    field that selects another verdict mode). Anything else is
    dropped and logged with its reason (``unparseable``, ``invalid_row``,
    ``category_contract``, ``ambiguous``), not fatal — a single noisy
    generation shouldn't abort the whole build.

    Returns a flat list of Task-shaped dicts ready to write to a JSONL suite
    (consumable by ``TaskSuite.from_jsonl``).
    """
    from evolution.validation.task import task_from_dict

    out: list[dict] = []
    drops: dict[str, int] = {}
    for category in MEMORY_GUIDANCE_CATEGORIES:
        prompt = _MEMORY_GUIDANCE_CATEGORY_PROMPTS[category]
        for index in range(n_per_category):
            task_id = f"{category}-{index:03d}"
            valid: dict[str, dict] = {}
            first_reason: Optional[str] = None
            for candidate in _memory_row_candidates(lm_call(prompt)):
                row = {**candidate, "task_id": task_id}
                row.setdefault("expected_tools", [])
                try:
                    task_from_dict(row, source=task_id)
                    reason = _memory_contract_error(category, row)
                except ValueError:
                    reason = "invalid_row"
                if reason is None:
                    valid.setdefault(json.dumps(row, sort_keys=True), row)
                elif first_reason is None:
                    first_reason = reason
            if len(valid) == 1:
                out.append(next(iter(valid.values())))
                continue
            reason = "ambiguous" if valid else (first_reason or "unparseable")
            drops[reason] = drops.get(reason, 0) + 1
            logger.warning("build_memory_guidance_dataset: dropped %s: %s", task_id, reason)
    if drops:
        total = len(MEMORY_GUIDANCE_CATEGORIES) * n_per_category
        logger.warning(
            "build_memory_guidance_dataset: dropped %d of %d rows (%s)",
            sum(drops.values()), total,
            ", ".join(f"{reason}={count}" for reason, count in sorted(drops.items())),
        )
    return out


_MEMORY_SAVE_CATEGORIES = ("save-preference", "save-correction", "declarative-vs-imperative")
_OTHER_VERDICT_FIELDS = (
    "test_command", "expected_action", "required_cmd_substr", "forbidden_cmd_substr",
    "target_skill", "stale_token",
)


def _memory_row_candidates(raw: object) -> list[dict]:
    """Every object in a reply that carries ``user_message``, top-level or
    directly inside a top-level list, in the order the reply gives them."""
    candidates: list[dict] = []
    for value in _iter_top_level(raw):
        items = value if isinstance(value, list) else [value]
        candidates.extend(
            item for item in items if isinstance(item, dict) and "user_message" in item
        )
    return candidates


def _memory_contract_error(category: str, row: dict) -> Optional[str]:
    """``"category_contract"`` when the row doesn't have its category's exact
    shape (the one the category prompt asks for), else ``None``."""
    # score_task gives these fields priority over the tool rule, so a row
    # carrying one would no longer test memory behaviour.
    if any(row.get(f) for f in _OTHER_VERDICT_FIELDS):
        return "category_contract"
    expected = row.get("expected_tools") or []
    forbidden = row.get("forbidden_tools") or []
    if category in _MEMORY_SAVE_CATEGORIES:
        rubric = row.get("expected_save_content")
        ok = expected == ["memory"] and not forbidden and _nonempty_str(rubric)
    else:
        ok = not expected and forbidden == ["memory"]
    return None if ok else "category_contract"
