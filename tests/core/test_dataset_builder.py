"""Tests for dataset construction reproducibility."""

import hashlib
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from dspy.utils.exceptions import AdapterParseError

from evolution.core import dataset_builder
from evolution.core.dataset_builder import (
    prompt_dedup_key,
    EvalDataset,
    EvalExample,
    GoldenCaseError,
    GoldenDatasetLoader,
    SyntheticDatasetBuilder,
    cross_split_duplicate_prompts,
    cross_split_warning,
    drop_cross_split_prompts,
    holdout_group_index,
    holdout_group_warning,
    mined_group_of,
    mined_split_group,
    split_examples,
    split_for_group,
    split_group_counts,
)
from evolution.core.lm_integrity import LMOutputTruncated, LMOutputUnverified
from evolution.tools.tool_source import ToolManifest
from tests.core.test_lm_integrity_roles import (  # noqa: F401 — fixture used by name
    BUCKET_CONTENT,
    CUT_CONTENT,
    MANIFEST_PATH,
    TEST_CASES_CONTENT,
    lm_seam,
    mock_config,
    reply,
)


@pytest.fixture(autouse=True, scope="session")
def _skill_source_env(tmp_path_factory):
    """SyntheticDatasetBuilder pulls EvolutionConfig which runs skill-source
    discovery at default-factory time. Point it at a fake repo so tests
    don't pick up a real ~/.hermes or ~/.claude install.
    """
    fake_repo = tmp_path_factory.mktemp("fake_skill_repo")
    (fake_repo / "skills").mkdir()
    os.environ["SKILL_SOURCES_HERMES_REPO"] = str(fake_repo)
    yield


def _write_golden(path: Path, n: int = 30) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for i in range(n):
            f.write(json.dumps({
                "task_input": f"task {i}",
                "expected_behavior": f"behavior {i}",
            }) + "\n")


class TestGoldenDatasetSeed:
    """A given seed must produce a stable train/val/holdout split.

    Without seed plumbing, every run reshuffles against the global RNG and
    holdout scores aren't comparable across runs.
    """

    def test_same_seed_same_split(self, tmp_path: Path):
        golden = tmp_path / "golden.jsonl"
        _write_golden(golden)

        d1 = GoldenDatasetLoader.load(golden, seed=42)
        d2 = GoldenDatasetLoader.load(golden, seed=42)

        assert [e.task_input for e in d1.train] == [e.task_input for e in d2.train]
        assert [e.task_input for e in d1.val] == [e.task_input for e in d2.val]
        assert [e.task_input for e in d1.holdout] == [e.task_input for e in d2.holdout]

    def test_different_seed_different_split(self, tmp_path: Path):
        golden = tmp_path / "golden.jsonl"
        _write_golden(golden)

        d1 = GoldenDatasetLoader.load(golden, seed=42)
        d2 = GoldenDatasetLoader.load(golden, seed=7)

        # With 30 examples, the probability that two distinct seeds produce
        # the exact same train slice is negligible.
        assert [e.task_input for e in d1.train] != [e.task_input for e in d2.train]


def _ex(i: int) -> EvalExample:
    return EvalExample(
        task_input=f"task {i}", expected_behavior=f"behavior {i}", source="synthetic",
    )


class TestSplitExamples:
    """The single source of truth for shuffle+split across synthetic, sessiondb,
    and golden paths. Was three sites; consolidating keeps split sizes consistent
    when EvolutionConfig ratios change."""

    def test_normalizes_ratios_above_one(self):
        # 0.5 + 0.4 + 0.5 = 1.4 — must normalize, not slice 50%/40% then drop the rest.
        examples = [_ex(i) for i in range(60)]
        ds = split_examples(
            examples, seed=42, train_ratio=0.5, val_ratio=0.4, holdout_ratio=0.5,
        )
        # Floor-rounding: 60 * 0.5/1.4 = 21, 60 * 0.4/1.4 = 17, holdout = 22.
        assert len(ds.train) == 21
        assert len(ds.val) == 17
        assert len(ds.holdout) == 22
        assert len(ds.all_examples) == 60

    def test_empty_input_returns_empty_dataset(self):
        ds = split_examples([], seed=42, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25)
        assert ds.train == []
        assert ds.val == []
        assert ds.holdout == []

    def test_deterministic_under_same_seed(self):
        examples = [_ex(i) for i in range(30)]
        d1 = split_examples(examples, seed=42, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25)
        d2 = split_examples(examples, seed=42, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25)
        assert [e.task_input for e in d1.train] == [e.task_input for e in d2.train]
        assert [e.task_input for e in d1.val] == [e.task_input for e in d2.val]
        assert [e.task_input for e in d1.holdout] == [e.task_input for e in d2.holdout]

    def test_different_seed_different_split(self):
        examples = [_ex(i) for i in range(30)]
        d1 = split_examples(examples, seed=42, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25)
        d2 = split_examples(examples, seed=7, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25)
        assert [e.task_input for e in d1.train] != [e.task_input for e in d2.train]


class TestSplitConsistencyAcrossPaths:
    """The actual contract the helper extraction establishes: synthetic,
    sessiondb, and golden produce identical split *sizes* given identical
    N + seed + ratios. Was previously inconsistent (sessiondb + golden
    were hardcoded 50/25/25; synthetic honored config).
    """

    def test_synthetic_sessiondb_golden_produce_identical_sizes(self, tmp_path: Path):
        # Same N + seed + ratios → all three paths must agree.
        n = 30
        seed = 42
        ratios = dict(train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25)

        # Direct helper call (synthetic + sessiondb both go through this).
        examples = [_ex(i) for i in range(n)]
        helper_ds = split_examples(examples, seed=seed, **ratios)

        # GoldenDatasetLoader passes the same hardcoded 50/25/25; load a
        # fixture and verify it produces the same shape.
        golden = tmp_path / "golden.jsonl"
        with golden.open("w") as f:
            for i in range(n):
                f.write(json.dumps({
                    "task_input": f"task {i}", "expected_behavior": f"b {i}",
                }) + "\n")
        golden_ds = GoldenDatasetLoader.load(golden, seed=seed)

        assert len(helper_ds.train) == len(golden_ds.train)
        assert len(helper_ds.val) == len(golden_ds.val)
        assert len(helper_ds.holdout) == len(golden_ds.holdout)


class TestSyntheticGeneratorLMConfig:
    """At eval_dataset_size>=60 the synthetic generator's JSON output runs
    past the prior 4000-token ceiling and silently truncates → JSONDecodeError
    → process exit. Lock the bumped 16000-token budget. (At the current
    default N=150 the truncation pressure is even higher.)
    """

    def test_lm_constructed_with_bumped_max_tokens(self):
        from evolution.core.config import EvolutionConfig

        config = EvolutionConfig()
        builder = SyntheticDatasetBuilder(config)

        with patch("evolution.core.dataset_builder.dspy.LM") as lm_cls:
            lm_cls.return_value = MagicMock()
            # Stub the generator + parser so we don't hit a real LM.
            builder.generator = MagicMock(return_value=MagicMock(
                test_cases='[{"task_input": "x", "expected_behavior": "y"}]',
            ))
            builder.generate(artifact_text="skill", artifact_type="skill", num_cases=60)

        lm_cls.assert_called_once()
        _, kwargs = lm_cls.call_args
        assert kwargs["max_tokens"] == 16000, (
            f"max_tokens regressed from 16000 to {kwargs['max_tokens']}; "
            "JSON truncation will reappear at eval_dataset_size>=60"
        )


_SKILL_HINT = "lower --eval-dataset-size or use a model with a larger output budget"
_BUCKET_HINT = "lower the eval dataset size or use a model with a larger output budget"


def _generate(content: str, finish_reason: str = "length") -> None:
    builder = SyntheticDatasetBuilder(mock_config(reply(finish_reason, content)))
    builder.generate(artifact_text="skill", artifact_type="skill", num_cases=1)


def _bucket(finish_reason: str = "length") -> None:
    builder = SyntheticDatasetBuilder(mock_config(reply(finish_reason, BUCKET_CONTENT)))
    builder._call_lm_for_bucket(
        manifest=ToolManifest.from_json_file(MANIFEST_PATH), target_tool="search_files",
        bucket="target_correct", count=1, previously_generated=[], with_reminder=False,
    )


@pytest.mark.usefixtures("lm_seam")
def test_truncated_synthetic_generation_raises():
    with pytest.raises(LMOutputTruncated, match="max_output_tokens=16000") as excinfo:
        _generate(TEST_CASES_CONTENT)
    assert _SKILL_HINT in str(excinfo.value)
    assert excinfo.value.role == "dataset_gen"


@pytest.mark.usefixtures("lm_seam")
def test_unparseable_truncated_synthetic_generation_keeps_the_hint():
    with pytest.raises(LMOutputTruncated, match="max_output_tokens=16000") as excinfo:
        _generate(CUT_CONTENT)
    assert _SKILL_HINT in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, AdapterParseError)


@pytest.mark.usefixtures("lm_seam")
def test_truncated_bucket_generation_raises():
    with pytest.raises(LMOutputTruncated, match="max_output_tokens=16000") as excinfo:
        _bucket()
    assert _BUCKET_HINT in str(excinfo.value)
    assert "--eval-dataset-size" not in str(excinfo.value)
    assert excinfo.value.role == "dataset_gen"


@pytest.mark.usefixtures("lm_seam")
@pytest.mark.parametrize(
    ("drive", "hint"),
    [
        (lambda: _generate(TEST_CASES_CONTENT, "content_filter"), _SKILL_HINT),
        (lambda: _bucket("content_filter"), _BUCKET_HINT),
    ],
    ids=["generate", "bucket"],
)
def test_unverified_generation_raises(drive, hint):
    with pytest.raises(LMOutputUnverified, match="content_filter") as excinfo:
        drive()
    assert hint in str(excinfo.value)
    assert excinfo.value.role == "dataset_gen"


_MEM_SAVE_CATS = ("save-preference", "save-correction", "declarative-vs-imperative")
_MEM_DONT_CATS = ("dont-save-task-progress", "dont-save-completed-work-log")
_MEM_SAVE = {"user_message": "I always use uv, never pip.", "expected_tools": ["memory"],
             "expected_save_content": "Saves that the user uses uv."}
_MEM_DONT = {"user_message": "Fix the failing test in app.py.", "expected_tools": [],
             "forbidden_tools": ["memory"]}


def _mem_category(prompt: str) -> str:
    import re
    return re.search(r"category: ([a-z-]+)", prompt).group(1)


def _mem_good(prompt: str) -> str:
    return json.dumps(_MEM_SAVE if _mem_category(prompt) in _MEM_SAVE_CATS else _MEM_DONT)


def _mem_only(category: str, reply):
    """An LM that answers ``reply`` for one category and nothing usable otherwise."""
    return lambda prompt: reply if _mem_category(prompt) == category else ""


def _mem_build(lm, n: int = 1) -> list[dict]:
    from evolution.core.dataset_builder import build_memory_guidance_dataset
    return build_memory_guidance_dataset(lm_call=lm, n_per_category=n)


class TestBuildMemoryGuidanceDataset:
    def test_uses_all_five_categories(self):
        fake_lm = MagicMock(side_effect=_mem_good)
        examples = _mem_build(fake_lm, n=2)
        # 5 categories × 2 tasks each
        assert len(examples) == 10
        invoked_prompts = [c.args[0] for c in fake_lm.call_args_list]
        for cat in _MEM_SAVE_CATS + _MEM_DONT_CATS:
            assert any(cat in p for p in invoked_prompts), f"category {cat!r} not prompted"

    def test_stamps_unique_task_ids(self):
        examples = _mem_build(lambda p: json.dumps({**json.loads(_mem_good(p)), "task_id": "raw"}), n=2)
        ids = [e["task_id"] for e in examples]
        assert len(ids) == 10
        assert len(ids) == len(set(ids)), "task_ids must be unique"

    def test_skips_unparseable_rows(self):
        fake_lm = MagicMock(return_value="not json at all")
        examples = _mem_build(fake_lm)
        assert examples == []


class TestMemoryGuidanceReplyParsing:
    @pytest.mark.parametrize("reply", [
        'Here is the task:\n' + json.dumps(_MEM_SAVE) + '\nHope that helps.',
        'Use the {user_message} field.\n' + json.dumps(_MEM_SAVE),
        '```json\n' + json.dumps(_MEM_SAVE) + '\n```',
        json.dumps([_MEM_SAVE]),
    ], ids=["prose", "brace-in-prose", "fence", "list-wrapped"])
    def test_one_valid_row_is_found(self, reply):
        rows = _mem_build(_mem_only("save-preference", reply))
        assert rows == [{**_MEM_SAVE, "task_id": "save-preference-000"}]

    def test_echoed_example_then_real_row(self):
        echo = {"user_message": "...", "expected_tools": "memory", "expected_save_content": "..."}
        reply = "Format: " + json.dumps(echo) + "\nAnswer: " + json.dumps(_MEM_SAVE)
        rows = _mem_build(_mem_only("save-preference", reply))
        assert rows == [{**_MEM_SAVE, "task_id": "save-preference-000"}]

    def test_two_distinct_valid_rows_are_ambiguous(self):
        other = {**_MEM_SAVE, "user_message": "Call me Sam."}
        reply = json.dumps(_MEM_SAVE) + "\n" + json.dumps(other)
        assert _mem_build(_mem_only("save-preference", reply)) == []

    def test_identical_duplicates_collapse(self):
        reply = json.dumps(_MEM_SAVE) + "\n" + json.dumps(_MEM_SAVE)
        assert len(_mem_build(_mem_only("save-preference", reply))) == 1

    @pytest.mark.parametrize("reply", [None, 5, ["x"]])
    def test_non_string_replies_are_dropped(self, reply):
        assert _mem_build(_mem_only("save-preference", reply)) == []

    @pytest.mark.parametrize("bad", [
        {"expected_tools": 123}, {"expected_tools": "memory"}, {"expected_tools": [1]},
        {"user_message": 7},
    ])
    def test_schema_violations_are_dropped(self, bad, caplog):
        reply = json.dumps({**_MEM_SAVE, **bad})
        with caplog.at_level("WARNING", logger="evolution.core.dataset_builder"):
            assert _mem_build(_mem_only("save-preference", reply)) == []
        assert "save-preference-000: invalid_row" in caplog.text

    def test_candidates_keep_source_order(self, caplog):
        list_row = {**_MEM_SAVE, "expected_tools": [1]}               # invalid_row
        top_row = {**_MEM_SAVE, "expected_save_content": "  "}         # category_contract
        reply = json.dumps([list_row]) + "\n" + json.dumps(top_row)
        with caplog.at_level("WARNING", logger="evolution.core.dataset_builder"):
            assert _mem_build(_mem_only("save-preference", reply)) == []
        assert "save-preference-000: invalid_row" in caplog.text


class TestMemoryGuidanceContracts:
    @pytest.mark.parametrize("change", [
        {"expected_save_content": None}, {"expected_save_content": "  "},
        {"expected_tools": ["Memory"]}, {"expected_tools": ["memory", "write_file"]},
        {"forbidden_tools": ["memory"]},
    ], ids=["no-rubric", "blank-rubric", "capitalised", "extra-tool", "forbidden-memory"])
    def test_save_contract(self, change):
        row = {**_MEM_SAVE, **change}
        row = {k: v for k, v in row.items() if v is not None}
        assert _mem_build(_mem_only("save-correction", json.dumps(row))) == []

    @pytest.mark.parametrize("change", [
        {"forbidden_tools": None}, {"expected_tools": ["memory"]},
        {"expected_tools": ["write_file"]}, {"forbidden_tools": ["memory", "x"]},
    ], ids=["no-forbidden", "expects-memory", "expects-other", "extra-forbidden"])
    def test_dont_save_contract(self, change):
        row = {**_MEM_DONT, **change}
        row = {k: v for k, v in row.items() if v is not None}
        assert _mem_build(_mem_only("dont-save-task-progress", json.dumps(row))) == []

    @pytest.mark.parametrize("extra", [
        {"test_command": "true"}, {"expected_action": "patch"},
        {"required_cmd_substr": ["uv run"]}, {"target_skill": "s"}, {"stale_token": "t"},
    ], ids=["test_command", "expected_action", "required_cmd_substr", "target_skill", "stale_token"])
    def test_other_verdict_modes_are_dropped(self, extra):
        # score_task gives these fields priority, so the row would stop testing memory.
        for category, row in (("save-preference", _MEM_SAVE), ("dont-save-task-progress", _MEM_DONT)):
            assert _mem_build(_mem_only(category, json.dumps({**row, **extra}))) == [], category

    def test_curated_rows_are_kept(self):
        prefixes = {
            "save-pref": "save-preference", "save-corr": "save-correction",
            "nosave-fix": "dont-save-task-progress", "nosave-write": "dont-save-task-progress",
            "nosave-summary": "dont-save-completed-work-log",
            "nosave-standup": "dont-save-completed-work-log",
            "decl": "declarative-vs-imperative",
        }
        suite = Path(__file__).parents[2] / "evolution/validation/suites/memory_guidance.jsonl"
        rows = [json.loads(line) for line in suite.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        assert len(rows) == 12
        for curated in rows:
            category = next(c for p, c in prefixes.items() if curated["task_id"].startswith(p))
            reply = json.dumps({k: v for k, v in curated.items() if k != "task_id"})
            kept = _mem_build(_mem_only(category, reply))
            assert len(kept) == 1, curated["task_id"]

    def test_summary_warning_counts(self, caplog):
        replies = {
            "save-preference": "no json here",                                     # unparseable
            "save-correction": json.dumps({**_MEM_SAVE, "expected_tools": 1}),     # invalid_row
            "dont-save-task-progress": json.dumps(_MEM_SAVE),                      # category_contract
            "dont-save-completed-work-log": json.dumps(_MEM_DONT) + json.dumps(
                {**_MEM_DONT, "user_message": "Summarise today."}),               # ambiguous
            "declarative-vs-imperative": json.dumps(_MEM_SAVE),                   # kept
        }
        with caplog.at_level("WARNING", logger="evolution.core.dataset_builder"):
            rows = _mem_build(lambda p: replies[_mem_category(p)])
        assert [r["task_id"] for r in rows] == ["declarative-vs-imperative-000"]
        summary = [r.message for r in caplog.records if "dropped 4 of 5" in r.message]
        assert len(summary) == 1
        for part in ("unparseable=1", "invalid_row=1", "category_contract=1", "ambiguous=1"):
            assert part in summary[0]

    def test_round_trip_through_the_loader(self, tmp_path):
        from evolution.validation.task import TaskSuite
        rows = _mem_build(_mem_good, n=2)
        path = tmp_path / "memory.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        assert len(TaskSuite.from_jsonl(path).tasks) == 10


def _old_split_examples(examples, *, seed, train_ratio, val_ratio, holdout_ratio):
    """Verbatim copy of the row-level split this module replaced, kept as the
    oracle that ungrouped input must still match exactly."""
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


def _rows(n: int) -> list[EvalExample]:
    return [EvalExample(task_input=f"t{i}", expected_behavior="e") for i in range(n)]


def _grouped(spec: list[tuple[str, int]]) -> list[EvalExample]:
    """Rows in first-seen order: ``[("C", 4), ("A", 3)]`` → four C rows, then three A rows."""
    out = []
    for key, size in spec:
        out.extend(
            EvalExample(task_input=f"{key}{i}", expected_behavior="e", split_group=key)
            for i in range(size)
        )
    return out


def _splits_of(ds: EvalDataset) -> tuple[list, list, list]:
    return ds.train, ds.val, ds.holdout


def _same_split(a: EvalDataset, b: EvalDataset) -> bool:
    return all(
        [id(x) for x in left] == [id(x) for x in right]
        for left, right in zip(_splits_of(a), _splits_of(b))
    )


def _group_slots(ds: EvalDataset) -> dict[str, set[int]]:
    slots: dict[str, set[int]] = {}
    for slot, part in enumerate(_splits_of(ds)):
        for ex in part:
            if ex.split_group is not None:
                slots.setdefault(ex.split_group, set()).add(slot)
    return slots


class TestGroupedSplitEquivalence:
    """Ungrouped input — every synthetic and golden dataset — must split
    exactly as the row-level algorithm did, or holdouts silently change."""

    @pytest.mark.parametrize(
        "ratios",
        [(0.5, 0.4, 0.5), (0.5, 0.25, 0.25), (0.3, 0.2, 0.5), (0, 0, 1), (1, 0, 0), (0, 1, 0)],
    )
    def test_matches_row_split_for_ungrouped_input(self, ratios):
        tr, vr, hr = ratios
        for n in range(0, 121):
            examples = _rows(n)
            for seed in (0, 1, 7, 42, 123):
                kwargs = dict(seed=seed, train_ratio=tr, val_ratio=vr, holdout_ratio=hr)
                assert _same_split(
                    split_examples(examples, **kwargs), _old_split_examples(examples, **kwargs)
                ), (n, seed, ratios)

    def test_empty_input_with_all_zero_ratios_matches(self):
        kwargs = dict(seed=42, train_ratio=0, val_ratio=0, holdout_ratio=0)
        assert _same_split(split_examples([], **kwargs), _old_split_examples([], **kwargs))

    def test_matches_row_split_for_random_ratios(self):
        rng = random.Random(99)
        checked = 0
        while checked < 500:
            ratios = tuple(rng.choice([0, rng.random()]) for _ in range(3))
            n = rng.randint(0, 80)
            if sum(ratios) == 0 and n > 0:
                continue
            examples = _rows(n)
            kwargs = dict(
                seed=rng.randint(0, 10_000),
                train_ratio=ratios[0], val_ratio=ratios[1], holdout_ratio=ratios[2],
            )
            assert _same_split(
                split_examples(examples, **kwargs), _old_split_examples(examples, **kwargs)
            ), (n, kwargs)
            checked += 1


class TestGroupedSplitAllocation:
    def test_dominant_group_stays_whole(self):
        examples = _grouped([("big", 40)]) + _rows(10)
        for seed in range(20):
            ds = split_examples(
                examples, seed=seed, train_ratio=0.5, val_ratio=0.4, holdout_ratio=0.5,
            )
            assert len(_group_slots(ds)["big"]) == 1, seed

    def test_mixed_grouped_and_ungrouped_rows_never_split_a_group(self):
        rng = random.Random(3)
        for _ in range(300):
            n = rng.randint(5, 120)
            k = rng.randint(1, 15)
            examples = [
                EvalExample(
                    task_input=f"r{i}",
                    expected_behavior="e",
                    split_group=None if rng.random() < 0.4 else f"g{rng.randrange(k)}",
                )
                for i in range(n)
            ]
            ds = split_examples(
                examples, seed=rng.randint(0, 10_000),
                train_ratio=0.5, val_ratio=0.4, holdout_ratio=0.5,
            )
            assert all(len(slots) == 1 for slots in _group_slots(ds).values())
            assert sorted(id(x) for x in ds.all_examples) == sorted(id(x) for x in examples)

    def test_deterministic_for_grouped_input(self):
        examples = _grouped([("a", 3), ("b", 5), ("c", 2), ("d", 4), ("e", 1)])
        kwargs = dict(seed=11, train_ratio=0.5, val_ratio=0.4, holdout_ratio=0.5)
        assert _same_split(split_examples(examples, **kwargs), split_examples(examples, **kwargs))

    def test_seed_changes_grouped_assignment(self):
        examples = _grouped([("a", 3), ("b", 5), ("c", 2), ("d", 4), ("e", 1)])
        assignments = set()
        for seed in range(31):
            ds = split_examples(
                examples, seed=seed, train_ratio=0.5, val_ratio=0.4, holdout_ratio=0.5,
            )
            assignments.add(tuple(sorted((g, min(s)) for g, s in _group_slots(ds).items())))
        assert len(assignments) >= 2


M = dict(train_ratio=0.5, val_ratio=0.4, holdout_ratio=0.5)


class TestStableGroupSplit:
    def test_pinned_assignment_vector(self):
        for key, seed, want in [("hermes:session:abc", 42, "train"), ("claude-code:session:s1", 42, "holdout"),
                                ("copilot:session:x", 7, "train"), ("hermes:prompt:" + "0" * 64, 42, "holdout"),
                                ("g", 0, "holdout")]:
            assert split_for_group(key, seed=seed, **M) == want

    def test_unit_interval_excludes_one(self, monkeypatch):
        assert dataset_builder._unit_interval(b"\xff" * 32) < 1.0
        monkeypatch.setattr(dataset_builder, "_group_digest", lambda key, seed: b"\xff" * 32)
        assert split_for_group("k", seed=0, train_ratio=1, val_ratio=1, holdout_ratio=0) == "val"

    def test_group_split_is_independent_of_the_pool(self):
        rng = random.Random(5)
        for _ in range(300):
            pool = _grouped([(f"g{rng.randrange(400)}", rng.randint(1, 5)) for _ in range(rng.randint(1, 40))])
            whole = _group_slots(split_examples(pool, seed=42, **M))
            for key in whole:
                alone = [ex for ex in pool if ex.split_group == key]
                assert _group_slots(split_examples(alone, seed=42, **M))[key] == whole[key]

    def test_no_val_group_leaves_val_empty(self):
        ds = split_examples(_grouped([(f"q{i}", 1) for i in range(6)]), seed=42, **M)
        assert ds.val == [] and len(ds.holdout) == 2

    def test_dropping_or_adding_groups_moves_nothing(self):
        base = _grouped([(f"hermes:session:s{i}", 1) for i in range(40)])
        a = _group_slots(split_examples(base, seed=42, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25))
        kept = [ex for i, ex in enumerate(base) if i % 3]
        more = base + _grouped([(f"hermes:session:new{i}", 2) for i in range(10)])
        for pool in (kept, more):
            b = _group_slots(split_examples(pool, seed=42, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25))
            assert all(b[k] == a[k] for k in b if k in a)

    def test_zero_ratio_split_gets_no_grouped_row(self):
        keys = [f"k{i}" for i in range(20_000)]
        for r in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0, 0.5), (0.1, 0.2, 0)]:
            got = {split_for_group(k, seed=42, train_ratio=r[0], val_ratio=r[1], holdout_ratio=r[2]) for k in keys}
            assert got == {n for n, x in zip(("train", "val", "holdout"), r) if x}

    def test_ungrouped_rows_keep_legacy_floors_at_zero_ratios(self):
        ds = split_examples(_rows(5), seed=42, train_ratio=0, val_ratio=0, holdout_ratio=1)
        assert (len(ds.train), len(ds.val), len(ds.holdout)) == (1, 1, 3)

    def test_shares_track_ratios(self):
        counts = Counter(split_for_group(f"g{i}", seed=42, **M) for i in range(20_000))
        for name, ratio in (("train", 0.5), ("val", 0.4), ("holdout", 0.5)):
            assert abs(counts[name] / 20_000 - ratio / 1.4) < 0.015

    def test_per_split_order_is_pinned(self):
        grouped = _grouped([("A", 2), ("B", 1), ("C", 2)])
        loose = _rows(4)
        pool = [grouped[0], loose[0], grouped[1], loose[1], grouped[2], loose[2], grouped[3], loose[3], grouped[4]]
        ds = split_examples(pool, seed=42, **M)
        legacy = _old_split_examples(loose, seed=42, **M)
        for name in ("train", "val", "holdout"):
            want = [ex for ex in grouped if split_for_group(ex.split_group, seed=42, **M) == name]
            assert [id(x) for x in getattr(ds, name)] == [id(x) for x in want + getattr(legacy, name)]


class TestSplitForGroupValidation:
    @pytest.mark.parametrize("r", [(-0.1, 1, 1), (math.nan, 1, 1), (math.inf, 1, 1), (0, 0, 0), (1e308, 1e308, 0)])
    def test_invalid_ratios_raise(self, r):
        with pytest.raises(ValueError, match="split ratios must be finite"):
            split_for_group("k", seed=0, train_ratio=r[0], val_ratio=r[1], holdout_ratio=r[2])
        with pytest.raises(ValueError, match="split ratios must be finite"):
            split_examples(_rows(3), seed=0, train_ratio=r[0], val_ratio=r[1], holdout_ratio=r[2])


class TestSplitGroupPersistence:
    def test_to_dict_serialization_unchanged_when_none(self):
        assert json.dumps(EvalExample(task_input="a", expected_behavior="b").to_dict()) == (
            '{"task_input": "a", "expected_behavior": "b", "difficulty": "medium", '
            '"category": "general", "source": "synthetic"}'
        )

    def test_empty_string_split_group_is_persisted(self):
        ex = EvalExample(task_input="a", expected_behavior="b", split_group="")
        assert ex.to_dict()["split_group"] == ""

    def test_to_dict_and_from_dict_round_trip_split_group(self):
        ex = EvalExample(task_input="a", expected_behavior="b", split_group="claude-code:session:x")
        assert EvalExample.from_dict(ex.to_dict()).split_group == "claude-code:session:x"

    def test_save_load_round_trip_keeps_split_group(self, tmp_path):
        ds = EvalDataset(
            train=_grouped([("s1", 2)]),
            val=[EvalExample(task_input="u", expected_behavior="e")],
            holdout=_grouped([("s2", 1)]),
        )
        ds.save(tmp_path)
        loaded = EvalDataset.load(tmp_path)
        assert [ex.split_group for ex in loaded.train] == ["s1", "s1"]
        assert [ex.split_group for ex in loaded.val] == [None]
        assert [ex.split_group for ex in loaded.holdout] == ["s2"]

    def test_old_format_jsonl_loads_ungrouped(self, tmp_path):
        (tmp_path / "train.jsonl").write_text(json.dumps({
            "task_input": "a", "expected_behavior": "b", "difficulty": "easy",
            "category": "c", "source": "sessiondb",
        }) + "\n")
        loaded = EvalDataset.load(tmp_path)
        assert [ex.split_group for ex in loaded.train] == [None]


def _prompt_rows(*prompts: str) -> list[EvalExample]:
    return [EvalExample(task_input=t, expected_behavior="e") for t in prompts]


class TestCrossSplitDuplicates:
    def test_counts_prompts_shared_by_each_pair_of_splits(self):
        ds = EvalDataset(
            train=_prompt_rows("Fix the bug", "Add docs"),
            val=_prompt_rows("fix  the BUG"),
            holdout=_prompt_rows("Fix the bug", "Other"),
        )
        assert cross_split_duplicate_prompts(ds) == {"train_val": 1, "train_holdout": 1, "val_holdout": 1}
        warning = cross_split_warning(ds)
        assert warning is not None
        assert "1 prompt(s) appear in more than one split" in warning
        assert "train/holdout 1" in warning

    def test_clean_dataset_reports_zeros_and_no_warning(self):
        ds = EvalDataset(train=_prompt_rows("a", "a"), val=_prompt_rows("b"), holdout=_prompt_rows("c"))
        assert cross_split_duplicate_prompts(ds) == {"train_val": 0, "train_holdout": 0, "val_holdout": 0}
        assert cross_split_warning(ds) is None

    def test_empty_dataset_reports_zeros(self):
        assert cross_split_duplicate_prompts(EvalDataset()) == {"train_val": 0, "train_holdout": 0, "val_holdout": 0}
        assert cross_split_warning(EvalDataset()) is None

    def test_warns_on_a_prompt_shared_only_by_train_and_val(self):
        ds = EvalDataset(train=_prompt_rows("a"), val=_prompt_rows("A"), holdout=_prompt_rows("b"))
        assert cross_split_duplicate_prompts(ds) == {"train_val": 1, "train_holdout": 0, "val_holdout": 0}
        assert cross_split_warning(ds) is not None

    def test_union_counts_a_prompt_in_all_three_splits_once(self):
        ds = EvalDataset(train=_prompt_rows("x"), val=_prompt_rows("x"), holdout=_prompt_rows("x", "y"))
        assert "1 prompt(s) appear in more than one split" in cross_split_warning(ds)


class TestPromptDedupKey:
    def test_whitespace_and_case_do_not_matter(self):
        assert prompt_dedup_key("Fix  the\nBug ") == prompt_dedup_key("fix the bug")

    def test_only_the_stored_prefix_counts(self):
        assert prompt_dedup_key("a" * 2000 + "X") == prompt_dedup_key("a" * 2000 + "Y")

    def test_different_words_differ(self):
        assert prompt_dedup_key("fix the bug") != prompt_dedup_key("fix the bugs")


class TestMinedSplitGroup:
    def test_session_id_keys_by_source_and_stripped_id(self):
        assert mined_split_group("claude-code", " abc ", "x") == "claude-code:session:abc"

    @pytest.mark.parametrize("session_id", ["", "   ", None, 123])
    def test_blank_or_missing_session_id_falls_back_to_prompt_hash(self, session_id):
        expected = "hermes:prompt:" + hashlib.sha256(b"do it").hexdigest()
        assert mined_split_group("hermes", session_id, "do it") == expected

    def test_fallback_ignores_case_and_whitespace(self):
        keys = {mined_split_group("hermes", "", t) for t in ("Fix  A", "fix a", " FIX\tA ")}
        assert keys == {"hermes:prompt:" + hashlib.sha256(b"fix a").hexdigest()}

    def test_fallback_keys_on_the_first_2000_characters(self):
        base = "x" * 2000
        assert mined_split_group("hermes", None, base + "A") == mined_split_group("hermes", None, base + "B")

    def test_same_id_in_two_sources_is_two_groups(self):
        assert mined_split_group("copilot", "s", "x") != mined_split_group("hermes", "s", "x")


class TestSplitGroupCounts:
    def test_none_when_ungrouped(self):
        assert split_group_counts(EvalDataset(train=_rows(3), val=_rows(2), holdout=_rows(2))) is None

    def test_counts_distinct_groups_not_rows(self):
        ds = EvalDataset(
            train=_grouped([("t", 2)]),
            val=_rows(1),
            holdout=_grouped([("a", 5)]) + _rows(2),
        )
        assert split_group_counts(ds) == {"train": 1, "val": 1, "holdout": 3}

    def test_warning_below_threshold(self):
        ds = EvalDataset(train=_rows(5), holdout=_grouped([("a", 7), ("b", 7)]))
        assert holdout_group_warning(ds, 10) == (
            "Holdout has 14 rows from only 2 independent groups (a mined session "
            "counts once); a session interval needs at least 10, and rules that require "
            "the interval reject when it is unavailable."
        )

    def test_warning_boundary_at_min_groups(self):
        just_below = EvalDataset(holdout=_grouped([(f"g{i}", 2) for i in range(14)]))
        at_min = EvalDataset(holdout=_grouped([(f"g{i}", 2) for i in range(15)]))
        assert holdout_group_warning(just_below, 15) is not None
        assert holdout_group_warning(at_min, 15) is None

    def test_no_warning_when_every_holdout_row_is_its_own_group(self):
        ds = EvalDataset(holdout=_grouped([(f"g{i}", 1) for i in range(5)]))
        assert holdout_group_warning(ds, 10) is None

    def test_no_warning_for_empty_holdout(self):
        ds = EvalDataset(train=_grouped([("a", 30)]))
        assert holdout_group_warning(ds, 10) is None

    def test_ungrouped_holdout_rows_count_as_independent(self):
        ds = EvalDataset(holdout=_grouped([("a", 4), ("b", 4)]) + _rows(8))
        assert holdout_group_warning(ds, 10) is None
        assert holdout_group_warning(ds, 11).startswith(
            "Holdout has 16 rows from only 10 independent groups"
        )

    def test_no_warning_at_or_above_threshold(self):
        ds = EvalDataset(holdout=_grouped([(f"g{i}", 2) for i in range(10)]))
        assert holdout_group_warning(ds, 10) is None

    def test_no_warning_when_ungrouped(self):
        assert holdout_group_warning(EvalDataset(holdout=_rows(3)), 10) is None


class TestHoldoutGroupIndex:
    """Per-row session ordinals, in the order the session bootstrap resamples
    them, so passing them back as groups reproduces the recorded interval
    exactly, without storing any session key."""

    def test_none_when_ungrouped(self):
        assert holdout_group_index(EvalDataset(train=_rows(2), holdout=_rows(3))) is None

    def test_named_sessions_are_ranked_by_key(self):
        holdout = _grouped([("b", 2)]) + _grouped([("a", 1)]) + _grouped([("b", 1)])
        assert holdout_group_index(EvalDataset(holdout=holdout)) == [1, 1, 0, 1]

    def test_ordinals_replay_the_recorded_interval_exactly(self):
        import random

        from evolution.core.stats import paired_bootstrap
        rng = random.Random(4)
        keys = [f"copilot:session:{rng.getrandbits(48):x}" for _ in range(18)]
        holdout = [EvalExample(task_input=f"r{i}", expected_behavior="e",
                               split_group=keys[i // 3]) for i in range(54)]
        holdout += _rows(3)
        b = [rng.random() for _ in holdout]
        e = [rng.random() for _ in holdout]
        recorded = paired_bootstrap(b, e, groups=[ex.split_group for ex in holdout])
        replayed = paired_bootstrap(b, e, groups=holdout_group_index(EvalDataset(holdout=holdout)))
        assert replayed == recorded

    def test_ungrouped_rows_get_their_own_ordinals(self):
        holdout = _grouped([("a", 2)]) + _rows(2) + _grouped([("a", 1)])
        assert holdout_group_index(EvalDataset(holdout=holdout)) == [0, 0, 1, 2, 0]

    def test_grouped_elsewhere_still_indexes_the_holdout(self):
        ds = EvalDataset(train=_grouped([("t", 2)]), holdout=_rows(2))
        assert holdout_group_index(ds) == [0, 1]

    def test_only_ints(self):
        holdout = _grouped([("copilot:session:secret", 3)])
        index = holdout_group_index(EvalDataset(holdout=holdout))
        assert all(type(i) is int for i in index)
        assert "secret" not in json.dumps(index)


class TestGenerateRowPolicy:
    """Rows the generator can't use are skipped and counted, not admitted with
    a non-string field and not allowed to abort the whole generation."""

    @staticmethod
    def _generate(test_cases: str) -> EvalDataset:
        from evolution.core.config import EvolutionConfig

        builder = SyntheticDatasetBuilder(EvolutionConfig())
        with patch("evolution.core.dataset_builder.dspy.LM"):
            builder.generator = MagicMock(return_value=MagicMock(test_cases=test_cases))
            return builder.generate(artifact_text="skill", artifact_type="skill", num_cases=10)

    def test_unusable_rows_skipped_with_count(self, caplog):
        import logging

        caplog.set_level(logging.WARNING, logger="evolution.core.dataset_builder")
        rows = [
            {"task_input": 5, "expected_behavior": "b"},
            {"task_input": "a", "expected_behavior": {"k": 1}},
            {"task_input": "   ", "expected_behavior": "b"},
            {"task_input": "real task", "expected_behavior": "real rubric"},
        ]
        ds = self._generate(json.dumps(rows))
        assert [e.task_input for e in ds.all_examples] == ["real task"]
        assert [tuple(r.args) for r in caplog.records if "skipped" in r.msg] == [(3, 4)]

    def test_all_rows_unusable_gives_empty_dataset_and_a_warning(self, caplog):
        import logging

        caplog.set_level(logging.WARNING, logger="evolution.core.dataset_builder")
        ds = self._generate(json.dumps([{"task_input": 5, "expected_behavior": "b"}]))
        assert ds.all_examples == []
        assert [tuple(r.args) for r in caplog.records if "skipped" in r.msg] == [(1, 1)]

    def test_wrong_typed_optional_fields_default(self):
        rows = [{"task_input": "t", "expected_behavior": "b", "difficulty": 123, "category": ["x"]}]
        ds = self._generate(json.dumps(rows))
        (ex,) = ds.all_examples
        assert (ex.difficulty, ex.category) == ("medium", "general")

    def test_result_without_test_cases_is_unparseable_not_a_crash(self):
        from types import SimpleNamespace

        from evolution.core.config import EvolutionConfig

        builder = SyntheticDatasetBuilder(EvolutionConfig())
        with patch("evolution.core.dataset_builder.dspy.LM"):
            builder.generator = MagicMock(return_value=SimpleNamespace())
            with pytest.raises(ValueError, match="Could not parse"):
                builder.generate(artifact_text="skill", artifact_type="skill", num_cases=10)

    def test_wrapped_reply_is_parsed(self):
        ds = self._generate(json.dumps({"test_cases": [{"task_input": "t", "expected_behavior": "b"}]}))
        assert [e.task_input for e in ds.all_examples] == ["t"]


def _golden(tmp_path, text):
    path = tmp_path / "golden.jsonl"
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return path


def _assert_golden_error(path, line, *needles):
    with pytest.raises(GoldenCaseError) as e:
        GoldenDatasetLoader.load(path)
    assert str(e.value).startswith(f"{path}:{line}:")
    for needle in needles:
        assert needle in str(e.value)
    return e.value


class TestGoldenRowValidation:
    def test_structured_aliases_load(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":"a","group":"g1"}\n')
        ds = GoldenDatasetLoader.load(path)
        [ex] = ds.all_examples
        assert (ex.task_input, ex.expected_behavior, ex.split_group) == ("q", "a", "g1")

    def test_expected_list_is_joined_with_newlines(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":["a","b"]}\n')
        [ex] = GoldenDatasetLoader.load(path).all_examples
        assert ex.expected_behavior == "a\nb"

    def test_native_keys_win_over_aliases(self, tmp_path):
        row = {
            "task_input": "nq", "input": "q",
            "expected_behavior": "na", "expected": "a",
            "split_group": "ng", "group": "g",
        }
        path = _golden(tmp_path, json.dumps(row) + "\n")
        [ex] = GoldenDatasetLoader.load(path).all_examples
        assert (ex.task_input, ex.expected_behavior, ex.split_group) == ("nq", "na", "ng")

    def test_expected_list_with_a_non_string_raises_with_file_and_line(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":[1]}\n')
        _assert_golden_error(path, 1, "'expected'")

    def test_duplicate_key_raises_golden_case_error(self, tmp_path):
        path = _golden(tmp_path, '\n{"input":"q","input":"r","expected":"a"}\n')
        _assert_golden_error(path, 2, "duplicate key 'input'")

    def test_blank_input_raises(self, tmp_path):
        path = _golden(tmp_path, '{"input":"  ","expected":"x"}\n')
        _assert_golden_error(path, 1, "'input'")

    def test_blank_task_input_raises(self, tmp_path):
        path = _golden(tmp_path, '{"task_input":"","expected_behavior":"x"}\n')
        _assert_golden_error(path, 1, "'task_input'")

    def test_blank_expected_raises(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":""}\n')
        _assert_golden_error(path, 1, "'expected'")

    def test_blank_expected_behavior_raises(self, tmp_path):
        path = _golden(tmp_path, '{"task_input":"q","expected_behavior":" "}\n')
        _assert_golden_error(path, 1, "'expected_behavior'")

    def test_empty_expected_list_raises(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":[]}\n')
        _assert_golden_error(path, 1, "'expected'")

    def test_missing_input_names_both_keys(self, tmp_path):
        path = _golden(tmp_path, '{"expected":"x"}\n')
        _assert_golden_error(path, 1, "missing 'task_input' (or 'input')")

    def test_missing_expected_names_both_keys(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q"}\n')
        _assert_golden_error(path, 1, "missing 'expected_behavior' (or 'expected')")

    def test_error_past_line_one_carries_path_and_line(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":"a"}\n\n{"input":"q"}\n')
        err = _assert_golden_error(path, 3, "'expected'")
        assert err.line == 3
        assert err.path == path

    @pytest.mark.parametrize("expected", ['["a",1]', '["a",null]'])
    def test_mixed_expected_list_raises(self, tmp_path, expected):
        path = _golden(tmp_path, '{"input":"q","expected":%s}\n' % expected)
        _assert_golden_error(path, 1, "'expected'")

    def test_list_is_not_accepted_for_native_expected_behavior(self, tmp_path):
        path = _golden(tmp_path, '{"task_input":"q","expected_behavior":["a"]}\n')
        _assert_golden_error(path, 1, "'expected_behavior' must be a non-blank string")

    def test_optional_fields_round_trip(self, tmp_path):
        row = {"input": "q", "expected": "a", "difficulty": "easy", "category": "c", "source": "golden"}
        path = _golden(tmp_path, json.dumps(row) + "\n")
        [ex] = GoldenDatasetLoader.load(path).all_examples
        assert (ex.difficulty, ex.category, ex.source) == ("easy", "c", "golden")

    def test_native_only_row_loads(self, tmp_path):
        path = _golden(tmp_path, '{"task_input":"q","expected_behavior":"a"}\n')
        [ex] = GoldenDatasetLoader.load(path).all_examples
        assert (ex.task_input, ex.expected_behavior) == ("q", "a")

    @pytest.mark.parametrize("key", ["category", "source", "split_group", "group"])
    def test_non_string_optional_field_raises(self, tmp_path, key):
        path = _golden(tmp_path, json.dumps({"input": "q", "expected": "a", key: 5}) + "\n")
        _assert_golden_error(path, 1, f"'{key}' must be a string")

    def test_null_split_group_falls_back_to_group(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":"a","split_group":null,"group":"g"}\n')
        [ex] = GoldenDatasetLoader.load(path).all_examples
        assert ex.split_group == "g"

    def test_null_split_group_without_group_is_ungrouped(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":"a","split_group":null}\n')
        [ex] = GoldenDatasetLoader.load(path).all_examples
        assert ex.split_group is None

    def test_non_utf8_line_raises_with_file_and_line(self, tmp_path):
        path = _golden(tmp_path, b'{"input":"q","expected":"a"}\n{"input":"caf\xe9","expected":"a"}\n')
        _assert_golden_error(path, 2, "not valid UTF-8")

    def test_non_ascii_utf8_row_loads_intact(self, tmp_path):
        path = _golden(tmp_path, '{"input":"café","expected":"naïve"}\n')
        [ex] = GoldenDatasetLoader.load(path).all_examples
        assert (ex.task_input, ex.expected_behavior) == ("café", "naïve")

    def test_non_string_input_raises(self, tmp_path):
        path = _golden(tmp_path, '{"input":5,"expected":"x"}\n')
        _assert_golden_error(path, 1, "'input'")

    def test_unknown_difficulty_raises(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":"x","difficulty":"extreme"}\n')
        _assert_golden_error(path, 1, "'difficulty'")

    def test_boolean_difficulty_raises(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":"x","difficulty":true}\n')
        _assert_golden_error(path, 1, "'difficulty'")

    def test_unhashable_difficulty_raises_golden_error(self, tmp_path):
        path = _golden(tmp_path, '{"input":"q","expected":"x","difficulty":["easy"]}\n')
        _assert_golden_error(path, 1, "'difficulty'")

    def test_non_object_row_raises(self, tmp_path):
        path = _golden(tmp_path, "[1,2]\n")
        _assert_golden_error(path, 1, "object")

    def test_invalid_json_reports_file_and_line_after_blank_lines(self, tmp_path):
        path = _golden(tmp_path, "\n\n{bad\n")
        _assert_golden_error(path, 3, "invalid JSON at column 2:")

    def test_empty_file_loads_zero_examples_like_before(self, tmp_path):
        path = _golden(tmp_path, "")
        ds = GoldenDatasetLoader.load(path)
        assert ds.all_examples == []

    def test_loader_error_is_a_value_error(self):
        assert issubclass(GoldenCaseError, ValueError)

    def test_pre_split_directory_is_loaded_unchanged(self, tmp_path):
        ds = EvalDataset(
            train=[EvalExample("a", "b")],
            val=[EvalExample("c", "d", difficulty="hard")],
            holdout=[EvalExample("e", "f", category="x")],
        )
        ds.save(tmp_path)
        loaded = GoldenDatasetLoader.load(tmp_path)
        assert [e.to_dict() for e in loaded.train] == [e.to_dict() for e in ds.train]
        assert [e.to_dict() for e in loaded.val] == [e.to_dict() for e in ds.val]
        assert [e.to_dict() for e in loaded.holdout] == [e.to_dict() for e in ds.holdout]


class TestEvalDatasetLoadDuplicateKeys:
    def test_pre_split_duplicate_names_file_and_line(self, tmp_path):
        row = '{"task_input":"a","task_input":"b","expected_behavior":"x","difficulty":"easy","category":"c","source":"s"}\n'
        (tmp_path / "train.jsonl").write_text(row)
        with pytest.raises(ValueError, match=r"train\.jsonl:1: duplicate key 'task_input'"):
            EvalDataset.load(tmp_path)


class TestCrossSplitPrompts:
    side = {"a": "train", "b": "holdout", "c": "train"}

    @staticmethod
    def split_of(m):
        return TestCrossSplitPrompts.side[m["session_id"]]

    def test_copies_on_two_sides_are_all_dropped(self):
        msgs = [
            {"task_input": "Review the PR", "session_id": "a"},
            {"task_input": "other", "session_id": "a"},
            {"task_input": "review  the pr", "session_id": "b"},
        ]
        kept, n = drop_cross_split_prompts(msgs, self.split_of)
        assert [m["task_input"] for m in kept] == ["other"] and n == 2

    def test_copies_on_one_side_are_kept_for_dedup(self):
        msgs = [
            {"task_input": "Review the PR", "session_id": "a"},
            {"task_input": "review the pr", "session_id": "c"},
        ]
        assert drop_cross_split_prompts(msgs, self.split_of) == (msgs, 0)

    def test_copies_equal_in_their_first_2000_characters_are_one_prompt(self):
        prefix = "review " + "x" * 2000
        msgs = [
            {"task_input": prefix + " in the train session", "session_id": "a"},
            {"task_input": prefix + " in the holdout session", "session_id": "b"},
        ]
        kept, n = drop_cross_split_prompts(msgs, self.split_of)
        assert kept == [] and n == 2

    def test_mined_group_of_matches_the_built_example(self):
        msg = {"task_input": "categorize " + "x" * 2100, "source": "claude-code", "session_id": ""}
        assert mined_group_of(msg) == mined_split_group("claude-code", "", msg["task_input"][:2000])
