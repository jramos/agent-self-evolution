"""Task + TaskSuite for closed-loop validation."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Optional, Sequence

from evolution.core.strict_json import DuplicateKeyError, loads_unique
from evolution.validation.report import _conv_matches


@dataclass(frozen=True)
class Task:
    """A single validation task: a user message + expected agent behavior.

    ``fixture_setup`` maps ``relative_path -> content``; each entry is
    materialized into the task's per-task tmp dir before the agent runs.
    The user message is then formatted with ``{fixture_dir}`` replaced
    by that dir's absolute path so the task can reference the fixture
    files unambiguously.

    The verdict mode is chosen by the row's fields (``score_task`` in
    ``report.py`` lists them in priority order): ``expected_action`` selects
    ``skill_select`` (skill routing), ``patch`` or ``convention``; otherwise:

    - ``expected_tools`` / ``forbidden_tools`` (tool-side): pass iff at
      least one expected tool was invoked AND no forbidden tool was
      invoked. Both empty is a degenerate "no-tool task" — the pass
      rule reduces to "agent didn't invoke any forbidden tools," which
      trivially passes if forbidden is empty too.
    - ``test_command`` (skill-side): pass iff the command exits zero
      when run in ``fixture_dir`` after the agent finishes. Use when
      the verdict is "did the agent's edits make the planted test
      pass" rather than "did the agent invoke the right tools." When
      set, takes precedence over the tool-call rule.

    ``expected_save_content`` is an optional rubric (not exact text)
    describing what a good ``memory(action='add')`` would contain. It
    feeds the prompt-section compound verdict's Layer 2 content judge; it
    has no effect on the Layer 1 tool-call rule above.
    """

    task_id: str
    user_message: str
    expected_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    fixture_setup: dict[str, str] = field(default_factory=dict)
    test_command: Optional[str] = None
    expected_save_content: Optional[str] = None
    skills_src: Optional[str] = None
    expected_action: Optional[str] = None
    target_skill: Optional[str] = None
    stale_token: Optional[str] = None
    required_cmd_substr: tuple[str, ...] = ()
    forbidden_cmd_substr: tuple[str, ...] = ()
    command_tool: str = "Bash"
    acceptable_skills: Optional[tuple[str, ...]] = None
    ignored_skills: tuple[str, ...] = ()
    split: Optional[str] = None  # "train" | "holdout" pins the task's side

    def render_message(self, fixture_dir: Path) -> str:
        """Substitute ``{fixture_dir}`` in the message with the resolved path.

        Uses a plain ``str.replace`` so literal ``{`` / ``}`` in task
        content (Python dict literals, JSON snippets) survive verbatim.
        """
        return self.user_message.replace("{fixture_dir}", str(fixture_dir))


@dataclass(frozen=True)
class TaskSuite:
    """Ordered collection of tasks plus a content hash for audit.

    The sha256 lands in the validation report so regression-by-curation
    (quietly dropping a task to make a bad description pass) is caught
    at code review.
    """

    path: Path
    sha256: str
    tasks: tuple[Task, ...]

    @classmethod
    def from_jsonl(cls, path: Path) -> "TaskSuite":
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        tasks: list[Task] = []
        first_line: dict[str, int] = {}
        for lineno, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                obj = loads_unique(line)
            except DuplicateKeyError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{lineno}: invalid JSON: {exc}"
                ) from exc
            task = task_from_dict(obj, source=f"{path}:{lineno}")
            if task.task_id in first_line:
                raise ValueError(
                    f"{path}:{lineno}: duplicate task_id {task.task_id!r} "
                    f"(first on line {first_line[task.task_id]})"
                )
            first_line[task.task_id] = lineno
            tasks.append(task)
        if not tasks:
            raise ValueError(f"{path}: no tasks parsed (empty or all-comment file)")
        _check_pinned_split(tasks, source=str(path))
        return cls(path=path, sha256=sha, tasks=tuple(tasks))


_SPLITS = ("train", "holdout")


def is_pinned(tasks: Sequence[Task]) -> bool:
    """True iff every task pins its side with ``split``."""
    return bool(tasks) and all(t.split is not None for t in tasks)


def _check_pinned_split(tasks: Sequence[Task], *, source: str) -> None:
    pinned = [t for t in tasks if t.split is not None]
    if not pinned:
        return
    if len(pinned) != len(tasks):
        raise ValueError(
            f"{source}: {len(pinned)} of {len(tasks)} tasks set 'split'; either every row "
            "pins its train/holdout side or none does"
        )
    for side in _SPLITS:
        if not any(t.split == side for t in tasks):
            raise ValueError(f"{source}: a pinned suite needs at least one '{side}' task")


def split_train_holdout(
    tasks: "tuple[Task, ...] | list[Task]", *, holdout_ratio: float, seed: int
) -> tuple[list[Task], list[Task]]:
    """Deterministic train/holdout split: the suite's pinned sides, else a seeded
    shuffle (not stratified).

    A suite whose tasks pin ``split`` keeps exactly those sides, in input order,
    and ignores ``holdout_ratio`` and ``seed``. Otherwise this guarantees at least one task on each side when there are >= 2 tasks so the
    consumer (GEPA training vs. the deploy/floor gate) has something on each
    side. Shared by the prompt-section and skill closed-loop paths so both
    split identically.
    """
    _check_pinned_split(tasks, source="split_train_holdout")
    if is_pinned(tasks):
        return (
            [t for t in tasks if t.split == "train"],
            [t for t in tasks if t.split == "holdout"],
        )
    ordered = list(tasks)
    random.Random(seed).shuffle(ordered)
    n_holdout = max(1, int(round(len(ordered) * holdout_ratio)))
    n_holdout = min(n_holdout, len(ordered) - 1) if len(ordered) > 1 else len(ordered)
    holdout = ordered[:n_holdout]
    train = ordered[n_holdout:]
    return train, holdout


def _nonblank_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _string_list(obj: dict, field: str, source: str) -> tuple[str, ...]:
    # A bare string would otherwise become a tuple of its characters.
    value = obj.get(field)
    if value is None:
        return ()
    if not isinstance(value, list) or not all(_nonblank_str(v) for v in value):
        raise ValueError(f"{source}: {field} must be a list of non-blank strings (got {value!r})")
    return tuple(value)


def _check_fixture_path(path: object, source: str) -> None:
    """Fixture paths are relative POSIX paths that stay inside the fixture dir."""
    if (
        not _nonblank_str(path)
        or "\0" in path
        or "\\" in path
        or PurePosixPath(path).is_absolute()
        or ".." in PurePosixPath(path).parts
        or PurePosixPath(path).parts == ()
    ):
        raise ValueError(
            f"{source}: fixture_setup path {path!r} must be a relative path inside the "
            "fixture directory"
        )


_TOOL_LIST_BYPASS_ACTIONS = frozenset({"skill_select", "patch", "convention"})


def _tool_lists_scored(expected_action: Optional[str], test_command: Optional[str]) -> bool:
    """True iff ``score_task`` judges the row by its tool lists."""
    return expected_action not in _TOOL_LIST_BYPASS_ACTIONS and test_command is None


def task_from_dict(obj: object, *, source: str) -> Task:
    """Build a ``Task`` from one decoded suite row, raising ``ValueError``
    prefixed with ``source`` (e.g. ``path:line``) for any malformed field."""
    if not isinstance(obj, dict):
        raise ValueError(f"{source}: task row must be a JSON object (got {type(obj).__name__})")
    if "task_id" not in obj:
        raise ValueError(f"{source}: task missing required field 'task_id'")
    if "user_message" not in obj:
        raise ValueError(f"{source}: task missing required field 'user_message'")
    for required in ("task_id", "user_message"):
        if not _nonblank_str(obj[required]):
            raise ValueError(
                f"{source}: {required} must be a non-blank string (got {obj[required]!r})"
            )
    fixture_setup = obj.get("fixture_setup")
    if fixture_setup is None:
        fixture_setup = {}
    if not isinstance(fixture_setup, dict):
        raise ValueError(
            f"{source}: fixture_setup must be a dict of relative_path -> content"
        )
    for fixture_path, content in fixture_setup.items():
        _check_fixture_path(fixture_path, source)
        if not isinstance(content, str):
            raise ValueError(
                f"{source}: fixture_setup content for {fixture_path!r} must be a string "
                f"(got {type(content).__name__})"
            )
    command_tool = obj.get("command_tool")
    if command_tool is None or command_tool == "":
        command_tool = "Bash"
    elif not _nonblank_str(command_tool):
        raise ValueError(
            f"{source}: command_tool must be a non-blank string (got {command_tool!r})"
        )
    test_command = obj.get("test_command")
    if test_command is not None and not isinstance(test_command, str):
        raise ValueError(
            f"{source}: test_command must be a string (got {type(test_command).__name__})"
        )
    expected_save_content = obj.get("expected_save_content")
    if expected_save_content is not None and not isinstance(expected_save_content, str):
        raise ValueError(
            f"{source}: expected_save_content must be a string "
            f"(got {type(expected_save_content).__name__})"
        )
    skills_src = obj.get("skills_src")
    if skills_src is not None and not isinstance(skills_src, str):
        raise ValueError(
            f"{source}: skills_src must be a string (got {type(skills_src).__name__})"
        )
    expected_action = obj.get("expected_action")
    if expected_action is not None and not isinstance(expected_action, str):
        raise ValueError(
            f"{source}: expected_action must be a string "
            f"(got {type(expected_action).__name__})"
        )
    target_skill = obj.get("target_skill")
    if target_skill is not None and not isinstance(target_skill, str):
        raise ValueError(
            f"{source}: target_skill must be a string (got {type(target_skill).__name__})"
        )
    stale_token = obj.get("stale_token")
    if stale_token is not None and not isinstance(stale_token, str):
        raise ValueError(
            f"{source}: stale_token must be a string (got {type(stale_token).__name__})"
        )
    required_cmd_substr = _string_list(obj, "required_cmd_substr", source)
    forbidden_cmd_substr = _string_list(obj, "forbidden_cmd_substr", source)
    if expected_action == "convention" and not required_cmd_substr:
        raise ValueError(
            f"{source}: a convention task must declare a non-empty "
            f"'required_cmd_substr' (else the verdict always fails)."
        )
    acceptable_skills, ignored_skills = _skill_select_fields(obj, expected_action, source)
    expected_tools = _string_list(obj, "expected_tools", source)
    forbidden_tools = _string_list(obj, "forbidden_tools", source)
    if _tool_lists_scored(expected_action, test_command):
        overlap = sorted(set(expected_tools) & set(forbidden_tools))
        if overlap:
            raise ValueError(
                f"{source}: {overlap} appear in both expected_tools and forbidden_tools"
            )
    if expected_action == "convention":
        for forb in forbidden_cmd_substr:
            for req in required_cmd_substr:
                if _conv_matches(forb, req):
                    raise ValueError(
                        f"{source}: forbidden_cmd_substr {forb!r} matches "
                        f"required_cmd_substr {req!r}, so the task can never pass"
                    )
    split = obj.get("split")
    if "split" in obj and split not in _SPLITS:
        raise ValueError(
            f"{source}: split must be one of {list(_SPLITS)} when present (got {split!r})"
        )
    return Task(
        task_id=obj["task_id"],
        user_message=obj["user_message"],
        expected_tools=expected_tools,
        forbidden_tools=forbidden_tools,
        fixture_setup=dict(fixture_setup),
        test_command=test_command,
        expected_save_content=expected_save_content,
        skills_src=skills_src,
        expected_action=expected_action,
        target_skill=target_skill,
        stale_token=stale_token,
        required_cmd_substr=required_cmd_substr,
        forbidden_cmd_substr=forbidden_cmd_substr,
        command_tool=command_tool,
        acceptable_skills=acceptable_skills,
        ignored_skills=ignored_skills,
        split=split,
    )


_OTHER_VERDICT_FIELDS = (
    "expected_tools", "forbidden_tools", "test_command", "required_cmd_substr",
    "forbidden_cmd_substr", "stale_token", "target_skill", "expected_save_content",
)


def _skill_select_fields(
    obj: dict, expected_action: Optional[str], source: str
) -> tuple[Optional[tuple[str, ...]], tuple[str, ...]]:
    """Validate the routing fields; return (acceptable_skills, ignored_skills).

    A skill_select row is judged only on which skill the agent invoked first, so
    any other verdict-selecting field in the row would be silently ignored —
    reject it. Names are bare: the scorer strips the catalog prefix from the
    agent's calls, so a prefixed name here could never match."""
    if expected_action != "skill_select":
        for name in ("acceptable_skills", "ignored_skills"):
            if name in obj:
                raise ValueError(
                    f"{source}: {name} is only valid with expected_action 'skill_select'"
                )
        return None, ()
    if "acceptable_skills" not in obj:
        raise ValueError(
            f"{source}: a skill_select task must declare 'acceptable_skills' "
            "(an empty list means no skill should be invoked)"
        )
    for name in _OTHER_VERDICT_FIELDS:
        if name in obj:
            raise ValueError(f"{source}: a skill_select task must not set {name}")
    acceptable = _string_list(obj, "acceptable_skills", source)
    if obj["acceptable_skills"] is None:
        raise ValueError(f"{source}: acceptable_skills must be a list of non-blank strings")
    ignored = _string_list(obj, "ignored_skills", source)
    for name in acceptable + ignored:
        if ":" in name:
            raise ValueError(
                f"{source}: {name!r} must be a bare skill name (the catalog's "
                "'<plugin>:' prefix is stripped from the agent's calls, not written here)"
            )
    overlap = sorted(set(acceptable) & set(ignored))
    if overlap:
        raise ValueError(
            f"{source}: {overlap} appear in both acceptable_skills and ignored_skills"
        )
    return acceptable, ignored
