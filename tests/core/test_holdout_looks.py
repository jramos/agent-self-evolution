import dataclasses
import fcntl
import json
import logging
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import pytest

from evolution.core import holdout_looks
from evolution.core.holdout_looks import (
    EXCLUDED_TASK_FIELDS,
    LEDGER_NAME,
    SCORED_TASK_FIELDS,
    holdout_digest,
    prior_looks_warnings,
    record_and_count_look,
    record_holdout_looks,
    synthetic_holdout_rows,
    task_holdout_rows,
)
from evolution.validation.task import Task


class TestDigest:
    def test_pinned_value(self):
        rows = [{"task_input": "q", "expected_behavior": "a"}]
        assert holdout_digest(rows) == (
            "4a3c3b25205fdcda321707fae87ecab2d0d707a8d3f917c20ca5c3e20c7bff8b"
        )

    def test_order_insensitive(self):
        a = {"task_input": "a", "expected_behavior": "x"}
        b = {"task_input": "b", "expected_behavior": "y"}
        assert holdout_digest([a, b]) == holdout_digest([b, a])

    def test_multiset(self):
        a = {"task_input": "a", "expected_behavior": "x"}
        assert holdout_digest([a]) != holdout_digest([a, a])

    def test_field_change_changes_digest(self):
        assert holdout_digest([{"k": "a"}]) != holdout_digest([{"k": "b"}])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="at least one row"):
            holdout_digest([])

    def test_synthetic_rows(self):
        ex = SimpleNamespace(task_input="t", expected_behavior="e", extra="z")
        assert synthetic_holdout_rows([ex]) == [
            {"task_input": "t", "expected_behavior": "e"}
        ]


class TestTaskRows:
    def test_allowlist_covers_every_task_field(self):
        fields = {f.name for f in dataclasses.fields(Task)}
        scored, excluded = set(SCORED_TASK_FIELDS), set(EXCLUDED_TASK_FIELDS)
        assert fields == scored | excluded
        assert not scored & excluded

    def test_skills_src_and_split_do_not_change_digest(self):
        def digest(**kw):
            return holdout_digest(task_holdout_rows([Task(task_id="t", user_message="m", **kw)]))

        assert digest(skills_src="a", split=None) == digest(skills_src="b", split="holdout")

    def test_tuples_serialize_as_lists(self):
        task = Task(task_id="t", user_message="m", expected_tools=("a", "b"))
        row = task_holdout_rows([task])[0]
        assert row["expected_tools"] == ["a", "b"]
        json.dumps(row)

    def test_duck_typed_objects_tolerated(self):
        row = task_holdout_rows(["not a task"])[0]
        assert set(row) == set(SCORED_TASK_FIELDS)
        assert all(v is None for v in row.values())


def _record(run, surfaces, **kw):
    return record_holdout_looks(
        run, surfaces=surfaces, artifact="skill", artifact_type="skill", decision="deploy", **kw
    )


class TestLedger:
    @pytest.fixture
    def root(self, tmp_path):
        return tmp_path / "output"

    @pytest.fixture
    def run(self, root):
        return root / "skill" / "x" / "r1"

    def test_count_then_append(self, root):
        kw = dict(surface="synthetic", digest="d", n=3, artifact="a",
                  artifact_type="skill", run_id="r", decision="deploy")
        assert record_and_count_look(root, **kw) == 0
        assert record_and_count_look(root, **kw) == 1
        lines = (root / LEDGER_NAME).read_text().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["sha256"] == "d"

    def test_surfaces_isolated(self, root):
        kw = dict(digest="d", n=1, artifact="a", artifact_type="skill",
                  run_id="r", decision="deploy")
        record_and_count_look(root, surface="synthetic", **kw)
        assert record_and_count_look(root, surface="closed_loop", **kw) == 0

    def test_count_happens_under_the_lock(self, root, monkeypatch):
        real = holdout_looks._count_prior
        seen = []

        def wrapper(text, surface, digest):
            with (root / LEDGER_NAME).open("a") as other:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen.append(True)
            return real(text, surface, digest)

        monkeypatch.setattr(holdout_looks, "_count_prior", wrapper)
        record_and_count_look(root, surface="s", digest="d", n=1, artifact="a",
                              artifact_type="skill", run_id="r", decision="deploy")
        assert seen

    def test_malformed_line_skipped(self, root, caplog):
        root.mkdir()
        (root / LEDGER_NAME).write_text('{"surface":"synthetic","sha256":"d"}\n{"surf')
        with caplog.at_level(logging.WARNING, logger=holdout_looks.logger.name):
            n = record_and_count_look(root, surface="synthetic", digest="d", n=1,
                                      artifact="a", artifact_type="skill",
                                      run_id="r", decision="deploy")
        assert n == 1
        last = (root / LEDGER_NAME).read_text().splitlines()[-1]
        assert json.loads(last)["surface"] == "synthetic"
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_unwritable_ledger_degrades(self, root, run):
        (root / LEDGER_NAME).mkdir(parents=True)
        block = _record(run, {"synthetic": ("d", 3)})
        assert block["ledger_error"] == "IsADirectoryError"
        assert block["surfaces"]["synthetic"]["prior_looks"] is None

    def test_run_local_scope(self, tmp_path):
        out = tmp_path / "custom" / "r1"
        block = _record(out, {"synthetic": ("d", 3)})
        assert block["ledger_scope"] == "run_local"
        assert block["surfaces"]["synthetic"]["prior_looks"] is None
        assert not list(tmp_path.rglob(LEDGER_NAME))

    def test_block_shape_and_warning(self, run):
        _record(run, {"synthetic": ("d", 3)})
        block = _record(run, {"synthetic": ("d", 3)})
        assert block == {
            "ledger_scope": "shared",
            "counter": "local_ledger",
            "surfaces": {"synthetic": {"sha256": "d", "n": 3, "prior_looks": 1}},
        }
        assert prior_looks_warnings(block) == [
            "Holdout reused: synthetic holdout d has 1 earlier verdict(s) "
            "on this machine's output/ ledger"
        ]

    def test_undecodable_bytes_skipped(self, root, caplog):
        root.mkdir()
        valid = b'{"surface":"synthetic","sha256":"d"}\n'
        (root / LEDGER_NAME).write_bytes(b"\xff\xfe garbage\n" + valid)
        with caplog.at_level(logging.WARNING, logger=holdout_looks.logger.name):
            n = record_and_count_look(root, surface="synthetic", digest="d", n=1,
                                      artifact="a", artifact_type="skill",
                                      run_id="r", decision="deploy")
        assert n == 1
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_undecodable_bytes_keep_record_block_counts(self, root, run):
        root.mkdir(parents=True)
        (root / LEDGER_NAME).write_bytes(b'\xff\n{"surface":"synthetic","sha256":"d"}\n')
        block = _record(run, {"synthetic": ("d", 3)})
        assert "ledger_error" not in block
        assert block["surfaces"]["synthetic"]["prior_looks"] == 1


def _concurrent_look(root: str) -> int:
    return record_and_count_look(
        Path(root), surface="synthetic", digest="d", n=1, artifact="a",
        artifact_type="skill", run_id="r", decision="deploy",
    )


class TestLedgerConcurrency:
    def test_processes_never_share_a_count(self, tmp_path):
        root = tmp_path / "output"
        root.mkdir()
        workers = 4
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(workers) as pool:
            counts = pool.map(_concurrent_look, [str(root)] * workers)
        assert sorted(counts) == list(range(workers))
        assert len((root / LEDGER_NAME).read_text().splitlines()) == workers
