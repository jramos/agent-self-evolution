"""Tests for dataset construction reproducibility."""

import hashlib
import json
import os
import random
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from evolution.core.dataset_builder import (
    prompt_dedup_key,
    EvalDataset,
    EvalExample,
    GoldenDatasetLoader,
    SyntheticDatasetBuilder,
    cross_split_duplicate_prompts,
    cross_split_warning,
    holdout_group_warning,
    mined_split_group,
    split_examples,
    split_group_counts,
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


class TestBuildMemoryGuidanceDataset:
    def test_uses_all_five_categories(self):
        from evolution.core.dataset_builder import build_memory_guidance_dataset

        fake_lm = MagicMock()
        fake_lm.return_value = (
            '{"task_id": "raw", "user_message": "x", '
            '"expected_tools": ["memory"], '
            '"expected_save_content": "preference rubric"}'
        )
        examples = build_memory_guidance_dataset(lm_call=fake_lm, n_per_category=2)
        # 5 categories × 2 tasks each
        assert len(examples) == 10
        categories = [
            "save-preference",
            "save-correction",
            "dont-save-task-progress",
            "dont-save-completed-work-log",
            "declarative-vs-imperative",
        ]
        invoked_prompts = [c.args[0] for c in fake_lm.call_args_list]
        for cat in categories:
            assert any(cat in p for p in invoked_prompts), f"category {cat!r} not prompted"

    def test_stamps_unique_task_ids(self):
        from evolution.core.dataset_builder import build_memory_guidance_dataset

        fake_lm = MagicMock(return_value=(
            '{"user_message": "x", "expected_tools": ["memory"]}'
        ))
        examples = build_memory_guidance_dataset(lm_call=fake_lm, n_per_category=2)
        ids = [e["task_id"] for e in examples]
        assert len(ids) == len(set(ids)), "task_ids must be unique"

    def test_skips_unparseable_rows(self):
        from evolution.core.dataset_builder import build_memory_guidance_dataset

        fake_lm = MagicMock(return_value="not json at all")
        examples = build_memory_guidance_dataset(lm_call=fake_lm, n_per_category=1)
        assert examples == []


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


def _shuffled(keys: list[str], seed: int) -> list[str]:
    order = list(keys)
    random.Random(seed).shuffle(order)
    return order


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
    def test_group_straddling_a_cut_goes_whole_by_rows_placed_before_it(self):
        sizes = {"C": 4, "A": 3, "D": 2, "B": 1}
        examples = _grouped([("C", 4), ("A", 3), ("D", 2), ("B", 1)])
        for seed in range(10):
            expected_slot: dict[str, int] = {}
            expected_sizes = [0, 0, 0]
            placed = 0
            order = _shuffled(["C", "A", "D", "B"], seed)
            for key in order:
                slot = 0 if placed < 5 else 1 if placed < 8 else 2
                expected_slot[key] = slot
                placed += sizes[key]
            if 1 not in expected_slot.values():
                first_holdout = next((k for k in order if expected_slot[k] == 2), None)
                if first_holdout is not None:
                    expected_slot[first_holdout] = 1
            for key, slot in expected_slot.items():
                expected_sizes[slot] += sizes[key]

            ds = split_examples(
                examples, seed=seed, train_ratio=0.5, val_ratio=0.3, holdout_ratio=0.2,
            )

            assert _group_slots(ds) == {k: {v} for k, v in expected_slot.items()}, seed
            assert [len(ds.train), len(ds.val), len(ds.holdout)] == expected_sizes, seed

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

    def test_val_guard_moves_the_first_holdout_group_when_val_is_empty(self):
        examples = _grouped([("A", 6), ("B", 1), ("C", 1)])
        seed = next((s for s in range(201) if _shuffled(["A", "B", "C"], s)[0] == "A"), None)
        assert seed is not None
        order = _shuffled(["A", "B", "C"], seed)

        ds = split_examples(
            examples, seed=seed, train_ratio=0.5, val_ratio=0.4, holdout_ratio=0.5,
        )

        assert [ex.split_group for ex in ds.train] == ["A"] * 6
        assert [ex.split_group for ex in ds.val] == [order[1]]
        assert [ex.split_group for ex in ds.holdout] == [order[2]]

    def test_val_guard_is_a_noop_without_a_holdout_group(self):
        examples = _grouped([("A", 1), ("B", 1)])
        ds = split_examples(examples, seed=0, train_ratio=1, val_ratio=0, holdout_ratio=0)
        assert len(ds.train) == 2
        assert ds.val == [] and ds.holdout == []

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
            "counts once); the bootstrap treats them as 14 independent observations, "
            "so the interval is narrower than the evidence supports."
        )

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
