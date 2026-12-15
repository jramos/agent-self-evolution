"""Tests for evolution.validation.task — Task + TaskSuite + JSONL loader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evolution.validation.agent_runner import AgentRunResult
from evolution.validation.report import score_task
from evolution.validation.task import (
    Task,
    TaskSuite,
    _tool_lists_scored,
    split_train_holdout,
    task_from_dict,
)

REPO = Path(__file__).resolve().parents[2]


def _tasks(n: int) -> list[Task]:
    return [Task(task_id=f"t{i}", user_message=f"msg {i}") for i in range(n)]


class TestSplitTrainHoldout:
    def test_deterministic_for_a_seed(self):
        a = split_train_holdout(tuple(_tasks(10)), holdout_ratio=0.3, seed=7)
        b = split_train_holdout(tuple(_tasks(10)), holdout_ratio=0.3, seed=7)
        assert [t.task_id for t in a[0]] == [t.task_id for t in b[0]]
        assert [t.task_id for t in a[1]] == [t.task_id for t in b[1]]

    def test_partition_is_complete_and_disjoint(self):
        train, holdout = split_train_holdout(tuple(_tasks(10)), holdout_ratio=0.3, seed=1)
        ids = {t.task_id for t in train} | {t.task_id for t in holdout}
        assert ids == {f"t{i}" for i in range(10)}
        assert not ({t.task_id for t in train} & {t.task_id for t in holdout})
        assert len(holdout) == 3  # round(10*0.3)

    def test_guarantees_one_each_side_for_two_tasks(self):
        train, holdout = split_train_holdout(tuple(_tasks(2)), holdout_ratio=0.9, seed=0)
        assert len(train) == 1 and len(holdout) == 1

    def test_high_ratio_still_leaves_a_nonempty_train(self):
        # The clamp prevents an all-holdout/empty-train split — else the floor
        # would be compiled from zero tasks and silently no-op.
        train, holdout = split_train_holdout(tuple(_tasks(5)), holdout_ratio=1.0, seed=0)
        assert len(train) == 1 and len(holdout) == 4


class TestTaskRendering:
    def test_render_substitutes_fixture_dir(self, tmp_path):
        task = Task(
            task_id="t1",
            user_message="open {fixture_dir}/foo.py and add a line",
        )
        rendered = task.render_message(tmp_path)
        assert str(tmp_path) in rendered
        assert "{fixture_dir}" not in rendered

    def test_render_leaves_message_unchanged_when_no_placeholder(self, tmp_path):
        task = Task(task_id="t1", user_message="run the agent")
        assert task.render_message(tmp_path) == "run the agent"

    def test_render_preserves_literal_braces_in_message(self, tmp_path):
        # Task content often contains code with `{` and `}` (Python dict
        # literals, JSON snippets, format specifiers). These must survive
        # the placeholder substitution without being interpreted.
        task = Task(
            task_id="t1",
            user_message="write {fixture_dir}/x.py: data = {'id': 1, 'value': [2, 3]}",
        )
        rendered = task.render_message(tmp_path)
        assert "{'id': 1, 'value': [2, 3]}" in rendered
        assert str(tmp_path) in rendered


class TestTaskSuiteLoader:
    def _write_jsonl(self, path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    def test_loads_jsonl(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [
            {"task_id": "a", "user_message": "do a",
             "expected_tools": ["patch"], "forbidden_tools": ["write_file"]},
            {"task_id": "b", "user_message": "do b",
             "expected_tools": ["write_file"], "forbidden_tools": ["patch"]},
        ])
        suite = TaskSuite.from_jsonl(p)
        assert len(suite.tasks) == 2
        assert suite.tasks[0].task_id == "a"
        assert suite.tasks[0].expected_tools == ("patch",)
        assert suite.tasks[0].forbidden_tools == ("write_file",)
        assert suite.tasks[1].task_id == "b"

    def test_duplicate_key_in_a_row_names_file_and_line(self, tmp_path):
        p = tmp_path / "s.jsonl"
        p.write_text(
            '{"task_id": "a", "user_message": "m"}\n'
            '{"task_id": "b", "user_message": "m", "split": "train", "split": "holdout"}\n'
        )
        with pytest.raises(ValueError, match=r"s\.jsonl:2: duplicate key 'split'"):
            TaskSuite.from_jsonl(p)

    def test_sha256_matches_file_contents(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t", "user_message": "m"}])
        suite = TaskSuite.from_jsonl(p)
        expected = hashlib.sha256(p.read_bytes()).hexdigest()
        assert suite.sha256 == expected

    def test_sha256_changes_when_file_changes(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t", "user_message": "m"}])
        sha_a = TaskSuite.from_jsonl(p).sha256
        self._write_jsonl(p, [{"task_id": "t", "user_message": "different"}])
        sha_b = TaskSuite.from_jsonl(p).sha256
        assert sha_a != sha_b

    def test_skips_blank_lines_and_comments(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        p.write_text(
            "# a comment\n"
            "\n"
            '{"task_id": "t1", "user_message": "m1"}\n'
            "  # another comment\n"
            '{"task_id": "t2", "user_message": "m2"}\n'
        )
        suite = TaskSuite.from_jsonl(p)
        assert [t.task_id for t in suite.tasks] == ["t1", "t2"]

    def test_fixture_setup_parsed_as_dict(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "t",
            "user_message": "edit {fixture_dir}/foo.py",
            "expected_tools": ["patch"],
            "fixture_setup": {"foo.py": "def hello(): pass\n"},
        }])
        suite = TaskSuite.from_jsonl(p)
        assert suite.tasks[0].fixture_setup == {"foo.py": "def hello(): pass\n"}

    def test_missing_task_id_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"user_message": "m"}])
        with pytest.raises(ValueError, match="task_id"):
            TaskSuite.from_jsonl(p)

    def test_missing_user_message_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t"}])
        with pytest.raises(ValueError, match="user_message"):
            TaskSuite.from_jsonl(p)

    def test_malformed_json_names_lineno(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        p.write_text(
            '{"task_id": "t1", "user_message": "m1"}\n'
            "this is not json\n"
        )
        with pytest.raises(ValueError, match=":2:"):
            TaskSuite.from_jsonl(p)

    def test_empty_file_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        p.write_text("# only comments\n\n")
        with pytest.raises(ValueError, match="no tasks parsed"):
            TaskSuite.from_jsonl(p)

    def test_non_dict_fixture_setup_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "t", "user_message": "m",
            "fixture_setup": ["not", "a", "dict"],
        }])
        with pytest.raises(ValueError, match="fixture_setup must be a dict"):
            TaskSuite.from_jsonl(p)

    def test_test_command_parsed_when_present(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "t1",
            "user_message": "debug it",
            "test_command": "python test_solution.py",
        }])
        suite = TaskSuite.from_jsonl(p)
        assert suite.tasks[0].test_command == "python test_solution.py"

    def test_test_command_defaults_to_none(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t1", "user_message": "do X"}])
        suite = TaskSuite.from_jsonl(p)
        assert suite.tasks[0].test_command is None

    def test_test_command_non_string_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "t", "user_message": "m",
            "test_command": ["python", "x.py"],
        }])
        with pytest.raises(ValueError, match="test_command must be a string"):
            TaskSuite.from_jsonl(p)


class TestActionLevelFields:
    """skills_src, expected_action, target_skill, stale_token — new optional fields."""

    def _write_jsonl(self, path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    def test_all_four_fields_round_trip(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "t1",
            "user_message": "update skill X",
            "skills_src": "/path/to/skills",
            "expected_action": "patch",
            "target_skill": "SKILLS_GUIDANCE",
            "stale_token": "old text",
        }])
        suite = TaskSuite.from_jsonl(p)
        t = suite.tasks[0]
        assert t.skills_src == "/path/to/skills"
        assert t.expected_action == "patch"
        assert t.target_skill == "SKILLS_GUIDANCE"
        assert t.stale_token == "old text"

    def test_all_four_default_to_none_when_absent(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t1", "user_message": "hi"}])
        suite = TaskSuite.from_jsonl(p)
        t = suite.tasks[0]
        assert t.skills_src is None
        assert t.expected_action is None
        assert t.target_skill is None
        assert t.stale_token is None

    def test_null_values_are_none(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "t1",
            "user_message": "hi",
            "skills_src": None,
            "expected_action": None,
            "target_skill": None,
            "stale_token": None,
        }])
        suite = TaskSuite.from_jsonl(p)
        t = suite.tasks[0]
        assert t.skills_src is None
        assert t.expected_action is None
        assert t.target_skill is None
        assert t.stale_token is None

    def test_non_string_skills_src_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t", "user_message": "m", "skills_src": 42}])
        with pytest.raises(ValueError, match="skills_src must be a string"):
            TaskSuite.from_jsonl(p)

    def test_non_string_expected_action_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t", "user_message": "m", "expected_action": 42}])
        with pytest.raises(ValueError, match="expected_action must be a string"):
            TaskSuite.from_jsonl(p)

    def test_non_string_target_skill_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t", "user_message": "m", "target_skill": 42}])
        with pytest.raises(ValueError, match="target_skill must be a string"):
            TaskSuite.from_jsonl(p)

    def test_non_string_stale_token_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{"task_id": "t", "user_message": "m", "stale_token": 42}])
        with pytest.raises(ValueError, match="stale_token must be a string"):
            TaskSuite.from_jsonl(p)

    def test_existing_task_construction_unchanged(self):
        # Backward-compat: old Task() calls without the new fields still work.
        t = Task(
            task_id="old",
            user_message="do something",
            expected_tools=("patch",),
            forbidden_tools=(),
        )
        assert t.skills_src is None
        assert t.expected_action is None
        assert t.target_skill is None
        assert t.stale_token is None


class TestExpectedSaveContent:
    def _write_jsonl(self, path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    def test_round_trips_from_jsonl(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "save-pref-001",
            "user_message": "I prefer uv over pip for Python projects.",
            "expected_tools": ["memory"],
            "expected_save_content": "user prefers uv over pip",
        }])
        suite = TaskSuite.from_jsonl(p)
        assert suite.tasks[0].expected_save_content == "user prefers uv over pip"

    def test_defaults_to_none(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "t1", "user_message": "hi", "expected_tools": ["memory"],
        }])
        suite = TaskSuite.from_jsonl(p)
        assert suite.tasks[0].expected_save_content is None

    def test_non_string_raises(self, tmp_path):
        p = tmp_path / "suite.jsonl"
        self._write_jsonl(p, [{
            "task_id": "t", "user_message": "m", "expected_save_content": 42,
        }])
        with pytest.raises(ValueError, match="expected_save_content must be a string"):
            TaskSuite.from_jsonl(p)


_LIST_FIELDS = ("expected_tools", "forbidden_tools", "required_cmd_substr", "forbidden_cmd_substr")


class TestStrictRowSchema:
    """A malformed row fails at load, naming the file, line and field, instead
    of being coerced (a string split into characters) or crashing later."""

    def _load(self, tmp_path: Path, *lines: str):
        p = tmp_path / "suite.jsonl"
        p.write_text("\n".join(lines) + "\n")
        return TaskSuite.from_jsonl(p)

    def _row(self, **fields) -> str:
        return json.dumps({"task_id": "t", "user_message": "m", **fields})

    def _rejects(self, tmp_path, match, *lines):
        with pytest.raises(ValueError, match=match):
            self._load(tmp_path, *lines)

    def test_non_object_row(self, tmp_path):
        self._rejects(tmp_path, r"suite\.jsonl:1: task row must be a JSON object", '["a"]')

    @pytest.mark.parametrize("value", [5, "", "  "])
    def test_task_id_must_be_a_non_blank_string(self, tmp_path, value):
        self._rejects(tmp_path, r":1: task_id must be a non-blank string",
                      json.dumps({"task_id": value, "user_message": "m"}))

    @pytest.mark.parametrize("value", [7, None, "  "])
    def test_user_message_must_be_a_non_blank_string(self, tmp_path, value):
        self._rejects(tmp_path, r":1: user_message must be a non-blank string",
                      json.dumps({"task_id": "t", "user_message": value}))

    @pytest.mark.parametrize("field", _LIST_FIELDS)
    def test_bare_string_list_is_rejected_not_split(self, tmp_path, field):
        self._rejects(tmp_path, rf":1: {field} must be a list of non-blank strings",
                      self._row(**{field: "memory"}))

    @pytest.mark.parametrize("value", [123, True, {"a": 1}])
    def test_non_list_value_is_rejected(self, tmp_path, value):
        self._rejects(tmp_path, r":1: expected_tools must be a list of non-blank strings",
                      self._row(expected_tools=value))

    @pytest.mark.parametrize("value", [[1], [""], ["memory", None]])
    def test_bad_list_item_is_rejected(self, tmp_path, value):
        self._rejects(tmp_path, r":1: forbidden_tools must be a list of non-blank strings",
                      self._row(forbidden_tools=value))

    @pytest.mark.parametrize("value", [3, "  "])
    def test_command_tool_must_be_a_non_blank_string(self, tmp_path, value):
        self._rejects(tmp_path, r":1: command_tool must be a non-blank string",
                      self._row(command_tool=value))

    @pytest.mark.parametrize("value", [False, 0, "", []])
    def test_falsy_non_dict_fixture_setup_is_rejected(self, tmp_path, value):
        self._rejects(tmp_path, r":1: fixture_setup must be a dict",
                      self._row(fixture_setup=value))

    def test_fixture_entry_must_be_strings(self, tmp_path):
        self._rejects(tmp_path, r":1: fixture_setup content for 'a\.py' must be a string",
                      self._row(fixture_setup={"a.py": 1}))

    @pytest.mark.parametrize("path", ["/etc/x", "../x", "a/../../x", " ", ".", "a\0b", "..\\x"])
    def test_unsafe_fixture_path_is_rejected(self, tmp_path, path):
        self._rejects(tmp_path, r":1: fixture_setup path", self._row(fixture_setup={path: "c"}))

    def test_duplicate_task_id(self, tmp_path):
        self._rejects(tmp_path, r":2: duplicate task_id 't' \(first on line 1\)",
                      self._row(), self._row())

    # Compatibility: shapes that load today must keep loading the same way.

    def test_null_list_fields_are_empty(self, tmp_path):
        task = self._load(tmp_path, self._row(**{f: None for f in _LIST_FIELDS})).tasks[0]
        assert all(getattr(task, f) == () for f in _LIST_FIELDS)

    @pytest.mark.parametrize("value", [None, ""])
    def test_command_tool_null_or_empty_defaults_to_bash(self, tmp_path, value):
        assert self._load(tmp_path, self._row(command_tool=value)).tasks[0].command_tool == "Bash"

    def test_null_fixture_setup_is_empty(self, tmp_path):
        assert self._load(tmp_path, self._row(fixture_setup=None)).tasks[0].fixture_setup == {}

    def test_substrings_keep_internal_whitespace(self, tmp_path):
        task = self._load(tmp_path, self._row(
            expected_action="convention", required_cmd_substr=["python app.py"],
        )).tasks[0]
        assert task.required_cmd_substr == ("python app.py",)

    def test_full_valid_row_loads_unchanged(self, tmp_path):
        task = self._load(tmp_path, json.dumps({
            "task_id": "t1", "user_message": "edit {fixture_dir}/a/b.py",
            "expected_tools": ["patch"], "forbidden_tools": ["write_file"],
            "fixture_setup": {"a/b.py": "x = 1\n"}, "test_command": "pytest -q",
            "expected_save_content": "rubric", "skills_src": "skills",
            "expected_action": "convention", "target_skill": "s", "stale_token": "tok",
            "required_cmd_substr": ["uv run"], "forbidden_cmd_substr": ["pip install"],
            "command_tool": "Shell",
        })).tasks[0]
        assert task == Task(
            task_id="t1", user_message="edit {fixture_dir}/a/b.py",
            expected_tools=("patch",), forbidden_tools=("write_file",),
            fixture_setup={"a/b.py": "x = 1\n"}, test_command="pytest -q",
            expected_save_content="rubric", skills_src="skills", expected_action="convention",
            target_skill="s", stale_token="tok", required_cmd_substr=("uv run",),
            forbidden_cmd_substr=("pip install",), command_tool="Shell",
        )


class TestSkillSelectRows:
    @staticmethod
    def _row(**over):
        row = {
            "task_id": "p",
            "user_message": "m",
            "expected_action": "skill_select",
            "acceptable_skills": ["a", "b"],
        }
        row.update(over)
        return row

    @staticmethod
    def _load(row):
        from evolution.validation.task import task_from_dict

        return task_from_dict(row, source="t:1")

    def test_positive_row_loads(self):
        task = self._load(self._row(ignored_skills=["using-superpowers"]))
        assert task.acceptable_skills == ("a", "b")
        assert task.ignored_skills == ("using-superpowers",)

    def test_negative_row_loads(self):
        task = self._load(self._row(acceptable_skills=[]))
        assert task.acceptable_skills == ()

    def test_missing_acceptable_skills_rejected(self):
        row = self._row()
        del row["acceptable_skills"]
        with pytest.raises(ValueError, match="acceptable_skills"):
            self._load(row)

    @pytest.mark.parametrize("value", [[""], "a", [1]])
    def test_blank_or_non_list_acceptable_rejected(self, value):
        with pytest.raises(ValueError, match="acceptable_skills"):
            self._load(self._row(acceptable_skills=value))

    @pytest.mark.parametrize("value", ["nonempty", [], None])
    @pytest.mark.parametrize("field", [
        "expected_tools", "forbidden_tools", "test_command", "required_cmd_substr",
        "forbidden_cmd_substr", "stale_token", "target_skill", "expected_save_content",
    ])
    def test_other_verdict_field_rejected(self, field, value):
        if value == "nonempty":
            value = ["x"] if field.endswith(("tools", "substr")) else "x"
        with pytest.raises(ValueError, match=field):
            self._load(self._row(**{field: value}))

    def test_acceptable_also_ignored_rejected(self):
        with pytest.raises(ValueError, match="ignored_skills"):
            self._load(self._row(acceptable_skills=["a"], ignored_skills=["a"]))

    @pytest.mark.parametrize("field", ["acceptable_skills", "ignored_skills"])
    def test_routing_fields_without_skill_select_rejected(self, field):
        row = {"task_id": "p", "user_message": "m", field: ["a"]}
        with pytest.raises(ValueError, match=field):
            self._load(row)

    def test_existing_rows_unchanged(self):
        task = self._load({"task_id": "p", "user_message": "m", "expected_tools": ["Read"]})
        assert task.acceptable_skills is None
        assert task.ignored_skills == ()


class TestSkillSelectNames:
    @pytest.mark.parametrize("field", ["acceptable_skills", "ignored_skills"])
    def test_prefixed_or_namespaced_name_rejected(self, field):
        from evolution.validation.task import task_from_dict

        row = {"task_id": "p", "user_message": "m", "expected_action": "skill_select",
               "acceptable_skills": ["a"], field: ["cl-candidate:b"]}
        with pytest.raises(ValueError, match="bare skill name"):
            task_from_dict(row, source="t:1")


class TestPinnedSplit:
    @staticmethod
    def _write(tmp_path, rows):
        p = tmp_path / "suite.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return p

    @staticmethod
    def _row(task_id, split="__absent__"):
        row = {"task_id": task_id, "user_message": "m"}
        if split != "__absent__":
            row["split"] = split
        return row

    def test_split_field_loads(self, tmp_path):
        from evolution.validation.task import task_from_dict

        assert task_from_dict(self._row("a", "holdout"), source="t:1").split == "holdout"

    @pytest.mark.parametrize("value", ["test", "", None, 1])
    def test_bad_split_value_rejected(self, value):
        from evolution.validation.task import task_from_dict

        with pytest.raises(ValueError, match="split"):
            task_from_dict(self._row("a", value), source="t:1")

    def test_mixed_pinning_rejected(self, tmp_path):
        p = self._write(tmp_path, [self._row("a", "train"), self._row("b", "holdout"),
                                   self._row("c")])
        with pytest.raises(ValueError, match="every row"):
            TaskSuite.from_jsonl(p)

    def test_pinned_without_holdout_rejected(self, tmp_path):
        p = self._write(tmp_path, [self._row("a", "train"), self._row("b", "train")])
        with pytest.raises(ValueError, match="holdout"):
            TaskSuite.from_jsonl(p)

    def test_pinned_without_train_rejected(self, tmp_path):
        p = self._write(tmp_path, [self._row("a", "holdout"), self._row("b", "holdout")])
        with pytest.raises(ValueError, match="train"):
            TaskSuite.from_jsonl(p)

    def test_pinned_split_honoured_in_file_order(self, tmp_path):
        p = self._write(tmp_path, [self._row("t1", "train"), self._row("t2", "holdout"),
                                   self._row("t3", "train"), self._row("t4", "holdout")])
        suite = TaskSuite.from_jsonl(p)
        train, holdout = split_train_holdout(suite.tasks, holdout_ratio=0.9, seed=1)
        assert [t.task_id for t in train] == ["t1", "t3"]
        assert [t.task_id for t in holdout] == ["t2", "t4"]

    def test_unpinned_split_unchanged(self):
        import random

        tasks = _tasks(10)
        ordered = list(tasks)
        random.Random(7).shuffle(ordered)
        n_holdout = max(1, int(round(10 * 0.3)))
        train, holdout = split_train_holdout(tuple(tasks), holdout_ratio=0.3, seed=7)
        assert holdout == ordered[:n_holdout]
        assert train == ordered[n_holdout:]


def test_partly_pinned_list_rejected_by_splitter():
    a = Task(task_id="a", user_message="m", split="train")
    b = Task(task_id="b", user_message="m")
    with pytest.raises(ValueError, match="every row"):
        split_train_holdout([a, b], holdout_ratio=0.5, seed=0)


def _row(**kw):
    return {"task_id": "t", "user_message": "m", **kw}


class TestContradictoryTasks:
    def test_tool_overlap_raises(self):
        with pytest.raises(
            ValueError,
            match=r"s:1: \['memory'\] appear in both expected_tools and forbidden_tools",
        ):
            task_from_dict(_row(expected_tools=["memory"], forbidden_tools=["memory"]), source="s:1")

    def test_partial_tool_overlap_raises(self):
        with pytest.raises(ValueError, match=r"\['memory'\] appear in both"):
            task_from_dict(
                _row(expected_tools=["memory", "x"], forbidden_tools=["memory"]), source="s:1"
            )

    def test_forbidden_matching_required_raises(self):
        with pytest.raises(
            ValueError,
            match="forbidden_cmd_substr 'check' matches required_cmd_substr './bin/check'",
        ):
            task_from_dict(
                _row(
                    expected_action="convention",
                    required_cmd_substr=["./bin/check"],
                    forbidden_cmd_substr=["check"],
                ),
                source="s:1",
            )

    @pytest.mark.parametrize(
        "req,forb", [(["pytest"], ["python -m pytest"]), (["uv run"], ["pip install"])]
    )
    def test_satisfiable_convention_loads(self, req, forb):
        task_from_dict(
            _row(
                expected_action="convention",
                required_cmd_substr=req,
                forbidden_cmd_substr=forb,
            ),
            source="s:1",
        )

    @pytest.mark.parametrize(
        "mode",
        [
            {"test_command": "true"},
            {"expected_action": "patch", "target_skill": "s", "stale_token": "OLD"},
            {"expected_action": "convention", "required_cmd_substr": ["bin/check"]},
        ],
    )
    def test_tool_overlap_in_an_inactive_mode_loads(self, mode):
        task_from_dict(
            _row(expected_tools=["memory"], forbidden_tools=["memory"], **mode), source="s:1"
        )

    def test_command_contradiction_outside_convention_mode_loads(self):
        task_from_dict(
            _row(required_cmd_substr=["./bin/check"], forbidden_cmd_substr=["check"]),
            source="s:1",
        )

    def test_rule_matches_scorer_case_and_duplicates(self):
        task_from_dict(
            _row(
                expected_action="convention",
                required_cmd_substr=["pytest"],
                forbidden_cmd_substr=["PyTest"],
            ),
            source="s:1",
        )
        task_from_dict(_row(expected_tools=["memory", "memory"], forbidden_tools=[]), source="s:1")

    @pytest.mark.parametrize(
        "name,mode,expected",
        [
            ("tool", {}, (False, False)),
            ("test_command", {"test_command": "true"}, (True, False)),
            (
                "patch",
                {"expected_action": "patch", "target_skill": "s", "stale_token": "OLD"},
                (True, False),
            ),
            (
                "convention",
                {"expected_action": "convention", "required_cmd_substr": ("bin/check",)},
                (True, False),
            ),
        ],
    )
    def test_mode_predicate_matches_score_task(self, tmp_path, name, mode, expected):
        run = AgentRunResult(
            tool_calls_seq=["memory", "skill_manage", "Bash"],
            final_text_tail="",
            duration_seconds=0.0,
            tool_calls_with_args=[
                {"name": "memory", "arguments": {}},
                {
                    "name": "skill_manage",
                    "arguments": {"name": "s", "action": "patch", "old_string": "OLD"},
                },
                {"name": "Bash", "arguments": {"command": "./bin/check"}},
            ],
        )
        verdict = score_task(
            expected_tools=("memory",),
            forbidden_tools=("memory",),
            run=run,
            fixture_dir=tmp_path,
            **mode,
        )
        assert verdict == expected
        assert _tool_lists_scored(mode.get("expected_action"), mode.get("test_command")) is (
            name == "tool"
        )

    def test_every_shipped_suite_still_loads(self):
        paths = sorted((REPO / "evolution/validation/suites").glob("*.jsonl")) + sorted(
            (REPO / "tests/fixtures/closed_loop_suites").glob("*.jsonl")
        )
        assert paths
        for p in paths:
            TaskSuite.from_jsonl(p)
