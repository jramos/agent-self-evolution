import fcntl
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from unittest.mock import patch

import pytest

from evolution.core.dataset_builder import (
    EvalDataset,
    EvalExample,
    mined_split_ratios,
    prompt_dedup_key,
    split_examples,
)
from evolution.core import split_snapshot
from evolution.core.split_snapshot import (
    SNAPSHOT_NAME,
    SplitDriftError,
    prompt_digest,
    save_mined_split,
)

_DIGEST = re.compile(r"[0-9a-f]{64}")
_FILES = ("train.jsonl", "val.jsonl", "holdout.jsonl", SNAPSHOT_NAME)
_R = mined_split_ratios()
RATIOS = (_R["train_ratio"], _R["val_ratio"], _R["holdout_ratio"])
CROSSINGS = ("holdout_to_train", "holdout_to_val", "train_val_to_holdout")


def _example(t: str, group: str | None = None) -> EvalExample:
    return EvalExample(
        task_input=t,
        expected_behavior="e",
        source="claude-code",
        split_group=group or f"claude-code:session:{t}",
    )


def _mined(rows_by_split: dict[str, list[str]]) -> EvalDataset:
    return EvalDataset(**{
        split: [_example(t) for t in rows]
        for split, rows in rows_by_split.items()
    })


def _save(dataset: EvalDataset, path: Path, *, seed: int = 42, ratios=RATIOS,
          accept: bool = False, miner: str = "skill") -> dict:
    save_mined_split(
        dataset, path, miner=miner, sources=["claude-code"], seed=seed,
        ratios=ratios, accept_split_drift=accept,
    )
    return dataset.rebuild_drift


def _snapshot(path: Path) -> dict:
    return json.loads((path / SNAPSHOT_NAME).read_text())


def _write_snapshot(path: Path, payload: object) -> None:
    (path / SNAPSHOT_NAME).write_text(json.dumps(payload))


def _bytes(path: Path) -> dict[str, bytes | None]:
    return {
        name: (path / name).read_bytes() if (path / name).exists() else None
        for name in _FILES
    }


def _pool() -> list[EvalExample]:
    return [_example(f"p{i}") for i in range(20)]


BASE = _mined({"train": ["a", "b"], "val": ["c"], "holdout": ["d", "e"]})


class TestFirstBuild:
    def test_first_build_records_and_does_not_block(self, tmp_path):
        drift = _save(_mined({"train": ["a"], "val": ["b"], "holdout": ["c"]}), tmp_path)

        assert drift["previous"] == "none"
        assert (tmp_path / SNAPSHOT_NAME).exists()
        snap = _snapshot(tmp_path)
        assert all(_DIGEST.fullmatch(k) for k in snap["prompts"])
        assert set(snap["prompts"].values()) <= {"train", "val", "holdout"}
        assert snap["kind"] == "mined"
        assert snap["version"] == 1

    @pytest.mark.parametrize("prepare", ["missing_dir", "empty_files"])
    def test_first_time_user_never_blocks(self, tmp_path, prepare):
        path = tmp_path / "fresh"
        if prepare == "empty_files":
            path.mkdir()
            for name in ("train.jsonl", "val.jsonl", "holdout.jsonl"):
                (path / name).write_text("")

        drift = _save(BASE, path)

        assert drift["previous"] == "none"
        assert all(drift[k] == 0 for k in CROSSINGS)
        assert drift["accepted"] is False
        assert all((path / name).exists() for name in _FILES)


class TestRebuild:
    def test_identical_rebuild_has_no_crossings(self, tmp_path):
        _save(BASE, tmp_path)
        drift = _save(_mined({"train": ["a", "b"], "val": ["c"], "holdout": ["d", "e"]}), tmp_path)

        assert drift["previous"] == "snapshot"
        assert drift["holdout_kept"] == drift["recorded_holdout"] == 2
        assert all(drift[k] == 0 for k in CROSSINGS)

    def test_seed_change_blocks_and_writes_nothing(self, tmp_path):
        _save(split_examples(_pool(), seed=42, **_R), tmp_path, seed=42)
        before = _bytes(tmp_path)
        resplit = split_examples(_pool(), seed=7, **_R)

        with pytest.raises(SplitDriftError) as exc:
            _save(resplit, tmp_path, seed=7)

        drift = exc.value.drift
        assert drift["recorded_holdout"] == 12
        assert drift["holdout_kept"] == 3
        assert drift["holdout_to_train"] == 6
        assert drift["holdout_to_val"] == 3
        assert drift["train_val_to_holdout"] == 2
        assert drift["seed_changed"] is True
        assert "The seed changed from 42 to 7." in str(exc.value)
        assert _bytes(tmp_path) == before
        with pytest.raises(SplitDriftError):
            _save(resplit, tmp_path, seed=7)
        assert _bytes(tmp_path) == before

    def test_accepting_records_the_new_assignment(self, tmp_path):
        _save(split_examples(_pool(), seed=42, **_R), tmp_path, seed=42)

        drift = _save(split_examples(_pool(), seed=7, **_R), tmp_path, seed=7, accept=True)
        assert drift["accepted"] is True

        again = _save(split_examples(_pool(), seed=7, **_R), tmp_path, seed=7)
        assert all(again[k] == 0 for k in CROSSINGS)
        assert again["accepted"] is False

    def test_recorded_prompts_accumulate(self, tmp_path):
        _save(_mined({"train": ["a"], "holdout": ["P"]}), tmp_path)
        _save(_mined({"train": ["a"], "holdout": ["b"]}), tmp_path)

        with pytest.raises(SplitDriftError) as exc:
            _save(_mined({"train": ["a", "P"], "holdout": ["b"]}), tmp_path)
        assert exc.value.drift["holdout_to_train"] == 1

    def test_vanished_holdout_prompt_is_not_a_crossing(self, tmp_path):
        _save(_mined({"train": ["a"], "holdout": ["P", "Q"]}), tmp_path)

        drift = _save(_mined({"train": ["a"], "holdout": ["Q"]}), tmp_path)

        assert drift["recorded_holdout"] == 2
        assert drift["holdout_kept"] == drift["recorded_holdout"] - 1
        assert all(drift[k] == 0 for k in CROSSINGS)
        assert drift["accepted"] is False
        assert _snapshot(tmp_path)["prompts"][prompt_digest("P")] == "holdout"

    def test_synthetic_save_does_not_touch_the_snapshot(self, tmp_path):
        _save(BASE, tmp_path)
        snap = (tmp_path / SNAPSHOT_NAME).read_bytes()

        synthetic = EvalDataset(
            train=[EvalExample(task_input="s1", expected_behavior="e")],
            val=[EvalExample(task_input="s2", expected_behavior="e")],
            holdout=[EvalExample(task_input="s3", expected_behavior="e")],
        )
        synthetic.save(tmp_path)
        assert (tmp_path / SNAPSHOT_NAME).read_bytes() == snap

        drift = _save(_mined({"train": ["a", "b"], "val": ["c"], "holdout": ["d", "e"]}), tmp_path)
        assert drift["previous"] == "snapshot"
        assert drift["recorded_prompts"] == 5

    def test_ratio_change_blocks(self, tmp_path):
        old = (0.5, 0.4, 0.5)
        new = (0.5, 0.25, 0.25)
        _save(
            split_examples(_pool(), seed=42, train_ratio=0.5, val_ratio=0.4, holdout_ratio=0.5),
            tmp_path, ratios=old,
        )
        before = _bytes(tmp_path)
        resplit = split_examples(
            _pool(), seed=42, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25,
        )

        with pytest.raises(SplitDriftError) as exc:
            _save(resplit, tmp_path, ratios=new)

        drift = exc.value.drift
        assert drift["recorded_holdout"] == 12
        assert drift["holdout_kept"] == 7
        assert drift["holdout_to_val"] == 5
        assert drift["holdout_to_train"] == 0
        assert drift["train_val_to_holdout"] == 0
        assert drift["ratios_changed"] is True
        assert drift["seed_changed"] is False
        assert "The split ratios changed from" in str(exc.value)
        assert _bytes(tmp_path) == before

        _save(resplit, tmp_path, ratios=new, accept=True)
        assert _snapshot(tmp_path)["ratios"] == [0.5, 0.25, 0.25]


class TestUpgrade:
    def test_upgrade_without_snapshot_blocks_even_without_crossings(self, tmp_path):
        BASE.save(tmp_path)
        before = _bytes(tmp_path)
        assert before[SNAPSHOT_NAME] is None

        with pytest.raises(SplitDriftError) as exc:
            _save(BASE, tmp_path)

        drift = exc.value.drift
        assert drift["previous"] == "bootstrap"
        assert all(drift[k] == 0 for k in CROSSINGS)
        assert drift["seed_changed"] is None
        assert "first mined build" in str(exc.value)
        assert _bytes(tmp_path) == before

        accepted = _save(BASE, tmp_path, accept=True)
        assert accepted["accepted"] is True
        assert (tmp_path / SNAPSHOT_NAME).exists()

        third = _save(BASE, tmp_path)
        assert third["previous"] == "snapshot"
        assert third["accepted"] is False

    def test_legacy_mined_jsonl_bootstraps_and_blocks(self, tmp_path):
        _mined({"train": ["a"], "val": ["b"], "holdout": ["c", "d"]}).save(tmp_path)

        with pytest.raises(SplitDriftError) as exc:
            _save(_mined({"train": ["a", "c"], "val": ["b"], "holdout": ["d"]}), tmp_path)

        drift = exc.value.drift
        assert drift["previous"] == "bootstrap"
        assert drift["holdout_to_train"] + drift["holdout_to_val"] == 1
        assert "first mined build" in str(exc.value)

    def test_synthetic_jsonl_is_not_mined(self, tmp_path):
        EvalDataset(
            train=[EvalExample(task_input="a", expected_behavior="e")],
            val=[EvalExample(task_input="b", expected_behavior="e")],
            holdout=[EvalExample(task_input="c", expected_behavior="e")],
        ).save(tmp_path)

        drift = _save(_mined({"train": ["c"], "val": ["b"], "holdout": ["a"]}), tmp_path)

        assert drift["previous"] == "not_mined"
        assert all(drift[k] == 0 for k in CROSSINGS)
        assert drift["seed_changed"] is None


def _with_prompt(snap: dict, key: str, value: str) -> dict:
    return {**snap, "prompts": {**snap["prompts"], key: value}}


_SNAPSHOT_CORRUPTIONS = {
    "not_a_dict": lambda s: [],
    "prompts_list": lambda s: {**s, "prompts": list(s["prompts"])},
    "raw_text_key": lambda s: _with_prompt(s, "raw prompt text", "train"),
    "bad_side": lambda s: _with_prompt(s, "0" * 64, "test"),
    "uppercase_key": lambda s: _with_prompt(s, "AB" * 32, "train"),
    "short_key": lambda s: _with_prompt(s, "a" * 63, "train"),
    "seed_str": lambda s: {**s, "seed": "42"},
    "seed_bool": lambda s: {**s, "seed": True},
    "assignment_int": lambda s: {**s, "assignment": 1},
    "version_bool": lambda s: {**s, "version": True},
    "version_float": lambda s: {**s, "version": 1.0},
    "ratios_two": lambda s: {**s, "ratios": [0.5, 0.4]},
    "ratios_str": lambda s: {**s, "ratios": ["0.5", 0.4, 0.5]},
    "ratios_bool": lambda s: {**s, "ratios": [True, 0.4, 0.5]},
    "ratios_inf": lambda s: {**s, "ratios": [float("inf"), 0.4, 0.5]},
    "ratios_nan": lambda s: {**s, "ratios": [0.5, float("nan"), 0.5]},
    "ratios_huge_int": lambda s: {**s, "ratios": [10**400, 0.4, 0.5]},
}

_SNAPSHOT_BYTES = {
    "truncated": b'{"version": 1, "prom',
    "not_utf8": b"\xff\xfe",
    "deep_nesting": b"[" * 100_000 + b"]" * 100_000,
}

_HOLDOUT_LINES = {
    "null": b"null\n",
    "list": b"[]\n",
    "empty_object": b"{}\n",
    "int_task_input": b'{"task_input": 3}\n',
    "int_split_group": b'{"task_input": "x", "split_group": 3}\n',
    "not_json": b"{not json\n",
    "not_utf8": b"\xff\xfe",
    "lone_surrogate": b'{"task_input": "\\ud800", "split_group": "g"}\n',
    "deep_nesting": b"[" * 100_000 + b"]" * 100_000 + b"\n",
}


class TestUnreadable:
    @pytest.mark.parametrize("corrupt", list(_SNAPSHOT_CORRUPTIONS), ids=list(_SNAPSHOT_CORRUPTIONS))
    def test_corrupt_snapshot_blocks(self, tmp_path, corrupt):
        _save(BASE, tmp_path)
        _write_snapshot(tmp_path, _SNAPSHOT_CORRUPTIONS[corrupt](_snapshot(tmp_path)))
        before = _bytes(tmp_path)

        with pytest.raises(SplitDriftError) as exc:
            _save(BASE, tmp_path)

        assert exc.value.drift["previous"] == "unreadable"
        assert exc.value.drift["reason"].startswith(f"{SNAPSHOT_NAME}: ")
        assert str(exc.value).startswith("Mined split drift: The recorded split could not be read (")
        assert _bytes(tmp_path) == before

    @pytest.mark.parametrize("content", list(_SNAPSHOT_BYTES.values()), ids=list(_SNAPSHOT_BYTES))
    def test_undecodable_snapshot_blocks(self, tmp_path, content):
        _save(BASE, tmp_path)
        (tmp_path / SNAPSHOT_NAME).write_bytes(content)
        before = _bytes(tmp_path)

        with pytest.raises(SplitDriftError) as exc:
            _save(BASE, tmp_path)

        assert exc.value.drift["previous"] == "unreadable"
        assert exc.value.drift["reason"].startswith(f"{SNAPSHOT_NAME}: ")
        assert _bytes(tmp_path) == before

    @pytest.mark.parametrize("content", list(_HOLDOUT_LINES.values()), ids=list(_HOLDOUT_LINES))
    def test_corrupt_saved_split_blocks(self, tmp_path, content):
        BASE.save(tmp_path)
        (tmp_path / "holdout.jsonl").write_bytes(content)

        with pytest.raises(SplitDriftError) as exc:
            _save(BASE, tmp_path)

        assert exc.value.drift["previous"] == "unreadable"
        assert (tmp_path / "holdout.jsonl").read_bytes() == content
        assert not (tmp_path / SNAPSHOT_NAME).exists()

    def test_missing_holdout_file_blocks(self, tmp_path):
        BASE.save(tmp_path)
        (tmp_path / "holdout.jsonl").unlink()

        with pytest.raises(SplitDriftError) as exc:
            _save(BASE, tmp_path)

        assert exc.value.drift["previous"] == "unreadable"
        assert exc.value.drift["reason"] == "holdout.jsonl missing while other split files are present"
        assert not (tmp_path / "holdout.jsonl").exists()

    @pytest.mark.parametrize("content, reason", [
        (b'{"task_input": "SECRET-ROW", "split_group": "g"}\n\n{"task_input": "SECRET-ROW", "split_group": 3}\n',
         "holdout.jsonl line 3: split_group is not a string"),
        (b'{"task_input": ["SECRET-ROW"]}\n', "holdout.jsonl line 1: task_input is not a string"),
        (b'"SECRET-ROW"\n', "holdout.jsonl line 1: not a JSON object"),
        (b'{"task_input": "SECRET-ROW\\ud800", "split_group": "g"}\n',
         "holdout.jsonl line 1: task_input is not valid Unicode"),
    ], ids=["split_group", "task_input", "not_an_object", "lone_surrogate"])
    def test_reason_names_the_line_and_field_never_the_row(self, tmp_path, content, reason):
        BASE.save(tmp_path)
        (tmp_path / "holdout.jsonl").write_bytes(content)

        with pytest.raises(SplitDriftError) as exc:
            _save(BASE, tmp_path)

        assert exc.value.drift["reason"] == reason
        message = str(exc.value)
        assert f"({reason})" in message
        assert "accepting starts a new record (prior recorded assignments are discarded)." in message
        assert "SECRET-ROW" not in message

    def test_snapshot_reason_names_the_field_never_the_key(self, tmp_path):
        _save(BASE, tmp_path)
        _write_snapshot(tmp_path, _with_prompt(_snapshot(tmp_path), "SECRET-ROW text", "train"))

        with pytest.raises(SplitDriftError) as exc:
            _save(BASE, tmp_path)

        assert exc.value.drift["reason"] == (
            f"{SNAPSHOT_NAME}: a prompts key is not a lowercase SHA-256 hex digest"
        )
        assert "SECRET-ROW" not in str(exc.value)

    def test_reason_is_none_for_a_comparable_record(self, tmp_path):
        assert _save(BASE, tmp_path)["reason"] is None
        assert _save(BASE, tmp_path)["reason"] is None

    def test_accepted_unreadable_snapshot_is_rewritten(self, tmp_path):
        BASE.save(tmp_path)
        (tmp_path / SNAPSHOT_NAME).write_text('{"version": 1, "prom')

        first = _save(BASE, tmp_path, accept=True)
        assert first["previous"] == "unreadable"
        assert first["accepted"] is True

        second = _save(BASE, tmp_path)
        assert second["previous"] == "snapshot"
        assert all(second[k] == 0 for k in CROSSINGS)


_INCOMPATIBLE = {
    "version": 2,
    "kind": "synthetic",
    "miner": "tool",
    "assignment": "group-shuffle-v0",
}


def _assert_incompatible(path: Path, field: str, reason: str) -> None:
    _save(BASE, path)
    _write_snapshot(path, {**_snapshot(path), field: _INCOMPATIBLE[field]})
    before = _bytes(path)

    with pytest.raises(SplitDriftError) as exc:
        _save(BASE, path)

    drift = exc.value.drift
    assert drift["previous"] == "incompatible"
    assert all(drift[k] == 0 for k in CROSSINGS)
    assert drift["reason"] == reason
    assert str(exc.value) == (
        "Mined split drift: mined_split.json was written for a different version, dataset kind, "
        f"miner or split assignment ({reason}), so drift cannot be ruled out; accepting starts a "
        "new record (prior recorded assignments are discarded). Nothing was saved. Re-run with "
        "--accept-split-drift to accept the new assignment."
    )
    assert _bytes(path) == before


class TestIncompatible:
    def test_wrong_version_blocks(self, tmp_path):
        _assert_incompatible(tmp_path, "version", f"{SNAPSHOT_NAME}: version is 2, expected 1")

    def test_wrong_kind_blocks(self, tmp_path):
        _assert_incompatible(tmp_path, "kind", f"{SNAPSHOT_NAME}: kind is 'synthetic', expected 'mined'")

    def test_wrong_miner_blocks(self, tmp_path):
        _assert_incompatible(tmp_path, "miner", f"{SNAPSHOT_NAME}: miner is 'tool', expected 'skill'")

    def test_wrong_assignment_blocks(self, tmp_path):
        _assert_incompatible(
            tmp_path, "assignment",
            f"{SNAPSHOT_NAME}: assignment is 'group-shuffle-v0', expected 'group-hash-v1'",
        )

    def test_another_version_is_incompatible_whatever_its_shape(self, tmp_path):
        _save(BASE, tmp_path)
        snap = _snapshot(tmp_path)
        _write_snapshot(tmp_path, {**snap, "version": 2, "prompts": list(snap["prompts"])})

        with pytest.raises(SplitDriftError) as exc:
            _save(BASE, tmp_path)

        assert exc.value.drift["previous"] == "incompatible"
        assert exc.value.drift["reason"] == f"{SNAPSHOT_NAME}: version is 2, expected 1"

    @pytest.mark.parametrize("field", list(_INCOMPATIBLE))
    def test_accepted_incompatible_snapshot_is_rewritten(self, tmp_path, field):
        _save(BASE, tmp_path)
        _write_snapshot(tmp_path, {**_snapshot(tmp_path), field: _INCOMPATIBLE[field]})

        drift = _save(BASE, tmp_path, accept=True)

        assert drift["accepted"] is True
        snap = _snapshot(tmp_path)
        assert snap["version"] == 1
        assert snap["kind"] == "mined"
        assert snap["miner"] == "skill"
        assert snap["assignment"] == "group-hash-v1"
        assert _save(BASE, tmp_path)["previous"] == "snapshot"


class TestSnapshotContents:
    def test_snapshot_contains_no_task_text(self, tmp_path):
        prompts = ["Refactor the payment SECRET-PROMPT-ALPHA", "Explain SECRET-PROMPT-BETA tests"]
        _save(_mined({"train": [prompts[0]], "holdout": [prompts[1]]}), tmp_path)

        raw = (tmp_path / SNAPSHOT_NAME).read_bytes()
        for needle in [*prompts, "SECRET-PROMPT-ALPHA", "SECRET-PROMPT-BETA",
                       *(prompt_dedup_key(p) for p in prompts)]:
            assert needle.encode("utf-8") not in raw
            assert needle.casefold().encode("utf-8") not in raw
        payload = json.loads(raw)
        assert set(payload) == {
            "version", "kind", "miner", "sources", "assignment", "seed", "ratios", "prompts",
        }
        assert payload["sources"] == ["claude-code"]
        assert all(_DIGEST.fullmatch(k) for k in payload["prompts"])

    def test_snapshot_mode_matches_the_split_files(self, tmp_path):
        _save(BASE, tmp_path)

        def mode(name: str) -> int:
            return stat.S_IMODE(os.stat(tmp_path / name).st_mode)

        assert mode(SNAPSHOT_NAME) == mode("train.jsonl")

    def test_prompt_digest_is_sha256_of_the_dedup_key(self):
        text = " Fix  THE\tbug "
        assert prompt_digest(text) == hashlib.sha256(b"fix the bug").hexdigest()


class TestSnapshotWriteFailure:
    @pytest.mark.parametrize("target", [
        "evolution.core.split_snapshot.json.dump",
        "evolution.core.split_snapshot.os.replace",
    ])
    def test_failed_snapshot_write_keeps_the_previous_record(self, tmp_path, target):
        _save(BASE, tmp_path)
        snap = (tmp_path / SNAPSHOT_NAME).read_bytes()
        rebuilt = _mined({"train": ["a", "b", "f"], "val": ["c"], "holdout": ["d", "e"]})

        with patch(target, side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                _save(rebuilt, tmp_path)

        assert EvalDataset.load(tmp_path) == rebuilt
        assert (tmp_path / SNAPSHOT_NAME).read_bytes() == snap
        assert list(tmp_path.glob("*.tmp")) == []
        rerun = _save(_mined({"train": ["a", "b"], "val": ["c"], "holdout": ["d", "e"]}), tmp_path)
        assert rerun["previous"] == "snapshot"
        assert rerun["recorded_prompts"] == 5


def _lock_is_free(path: Path) -> bool:
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


class TestDirectoryLock:
    def test_lock_is_held_from_the_check_to_the_snapshot_write(self, tmp_path, monkeypatch):
        _save(BASE, tmp_path)
        probes: list[tuple[str, bool]] = []
        read, save, write = split_snapshot.read_recorded_split, EvalDataset.save, split_snapshot._write_atomic

        def probing(name, fn):
            def wrapper(*args, **kwargs):
                probes.append((name, _lock_is_free(tmp_path)))
                return fn(*args, **kwargs)
            return wrapper

        monkeypatch.setattr(split_snapshot, "read_recorded_split", probing("read", read))
        monkeypatch.setattr(EvalDataset, "save", probing("save", save))
        monkeypatch.setattr(split_snapshot, "_write_atomic", probing("write", write))

        _save(_mined({"train": ["a", "b"], "val": ["c"], "holdout": ["d", "e"]}), tmp_path)

        assert probes == [("read", False), ("save", False), ("write", False)]
        assert _lock_is_free(tmp_path)

    def test_lock_is_released_when_the_build_blocks(self, tmp_path):
        _save(split_examples(_pool(), seed=42, **_R), tmp_path, seed=42)

        with pytest.raises(SplitDriftError):
            _save(split_examples(_pool(), seed=7, **_R), tmp_path, seed=7)

        assert _lock_is_free(tmp_path)
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(_FILES)


class TestPromptIdentity:
    def test_retyped_prompt_counts_as_the_recorded_prompt(self, tmp_path):
        _save(_mined({"train": ["a"], "holdout": ["Fix A"]}), tmp_path)

        with pytest.raises(SplitDriftError) as exc:
            _save(_mined({"train": ["a", "fix  a"]}), tmp_path)

        assert exc.value.drift["holdout_to_train"] == 1

    def test_same_side_key_change_and_new_prompts_do_not_block(self, tmp_path):
        _save(_mined({"train": ["a"], "holdout": ["P"]}), tmp_path)

        rebuilt = EvalDataset(
            train=[_example("a"), _example("new train")],
            val=[_example("new val")],
            holdout=[_example("P", group="hermes:session:re-rooted"), _example("new holdout")],
        )
        drift = _save(rebuilt, tmp_path)

        assert drift["holdout_kept"] == 1
        assert all(drift[k] == 0 for k in CROSSINGS)
        assert drift["recorded_prompts"] == 2
        assert len(_snapshot(tmp_path)["prompts"]) == 5
