"""Tests for evolution.tools.session_mining — Hermes session log mining."""

import hashlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from evolution.core.dataset_builder import (
    EvalDataset,
    EvalExample,
    mined_split_ratios,
    prompt_dedup_key,
    split_examples,
    split_for_group,
)
from evolution.core import external_importers
from evolution.core.external_importers import HermesSessionImporter
from evolution.core.hermes_content import HERMES_CONTENT_JSON_PREFIX
from evolution.core.hermes_provider import ResolvedLM
from evolution.core.split_snapshot import SNAPSHOT_NAME, SplitDriftError
from evolution.tools.session_mining import (
    CATEGORY_AGREED,
    CATEGORY_MISSELECTION,
    HIGH_CONFIDENCE_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
    HermesToolImporter,
    ToolRelevanceFilter,
    _extract_tool_name,
    build_tool_dataset_from_sessions,
)
from evolution.tools.tool_source import ToolManifest
from tests.hermes_state_db import (
    EMPTY_KINDS,
    MINEABLE_TURNS,
    UNREADABLE_KINDS,
    call_with_deadline,
    expected_unusable_warning,
    importer_warnings,
    make_hermes_state_db,
    populate_hermes_home,
    state_db_of_kind,
    write_legacy_session,
)
from tests.core.test_lm_integrity_roles import (  # noqa: F401 — fixture used by name
    TOOL_RELEVANCE_CONTENT,
    lm_seam,
    reply,
    resolved_lm,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "tool_manifests"


@pytest.fixture
def manifest():
    """Manifest containing search_files, grep_in_terminal, read_file,
    cat_in_terminal, list_directory, ls_in_terminal, compute_sha256."""
    return ToolManifest.from_json_file(FIXTURES / "multiple_tools.json")


@pytest.fixture
def session_dir(tmp_path):
    """Patches HermesSessionImporter.SESSION_DIR to tmp_path for the test."""
    with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
        yield tmp_path


def _write_session(dir_path: Path, name: str, messages: list[dict], session_id: str = "") -> None:
    payload = {"messages": messages}
    if session_id:
        payload["session_id"] = session_id
    (dir_path / f"{name}.json").write_text(json.dumps(payload))


class TestHermesToolImporterFromStateDb:
    """The tool path reads ``state.db`` when present; ``iter_hermes_sessions`` is shared
    with the skill path."""

    def test_extracts_candidate_from_state_db(self, manifest, tmp_path):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [("s1", "cli", 1.0, MINEABLE_TURNS)])
        with patch.object(HermesSessionImporter, "STATE_DB", db):
            candidates, _drops = HermesToolImporter.extract_candidates(manifest)
        assert len(candidates) == 1


class TestToolMinerHomeIsolation:
    def test_hermes_paths_are_pinned_inside_tmp_path(self, tmp_path):
        home = tmp_path / "home"
        assert Path.home() == home
        assert HermesSessionImporter.SESSION_DIR == home / ".hermes" / "sessions"
        assert HermesSessionImporter.STATE_DB == home / ".hermes" / "state.db"

    def test_populated_home_outside_tmp_path_is_not_read(
        self, manifest, tmp_path, tmp_path_factory, monkeypatch
    ):
        decoy = tmp_path_factory.mktemp("decoy_home")
        assert not decoy.is_relative_to(tmp_path)
        populate_hermes_home(decoy)
        monkeypatch.setenv("HOME", str(decoy))
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []
        assert all(v == 0 for v in drops.values())


class TestToolMinerStateDbBoundary:
    @pytest.mark.parametrize("kind", UNREADABLE_KINDS + EMPTY_KINDS)
    def test_unusable_db_mines_nothing_and_warns_once(
        self, kind, manifest, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.setattr(external_importers, "_STATE_DB_BUSY_TIMEOUT_S", 0.05)
        write_legacy_session(HermesSessionImporter.session_dir(), "legacy-should-not-be-read")
        with state_db_of_kind(kind, tmp_path) as db, caplog.at_level(logging.WARNING):
            monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
            candidates, drops = call_with_deadline(
                5, lambda: HermesToolImporter.extract_candidates(manifest)
            )
            expected = expected_unusable_warning(kind, db, HermesSessionImporter.session_dir())
        assert candidates == []
        assert all(v == 0 for v in drops.values())
        assert importer_warnings(caplog) == [expected]


class TestToolMinerMalformedRows:
    """A malformed row is skipped; the rest of the history is still mined."""

    GOOD = ("good", "cli", 1.0, MINEABLE_TURNS)

    @pytest.mark.parametrize("raw", ["{}", '"str"', "5", '[1, "x"]', '[{"name": {"a": 1}}]'])
    def test_malformed_tool_calls_in_state_db(self, raw, manifest, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("bad", "cli", 2.0, [
                {"role": "user", "content": "List the files in the build directory"},
                {"role": "assistant", "content": "", "tool_calls_raw": raw},
            ]),
            self.GOOD,
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert [c["session_id"] for c in candidates] == ["good"]
        assert drops["no_tool_calls"] == 1

    def test_blob_content_in_state_db(self, manifest, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("bad", "cli", 2.0, [
                {"role": "user", "content": b"List the files in the build directory"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"function": {"name": "list_directory"}}]},
            ]),
            self.GOOD,
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        candidates, _drops = HermesToolImporter.extract_candidates(manifest)
        assert [c["session_id"] for c in candidates] == ["good"]

    @pytest.mark.parametrize("tool_calls", [{"name": "search_files"}, 5, "search_files"])
    def test_non_list_tool_calls_in_legacy_json(self, tool_calls, manifest, session_dir):
        _write_session(session_dir, "bad", [
            {"role": "user", "content": "List the files in the build directory"},
            {"role": "assistant", "content": "", "tool_calls": tool_calls},
        ], session_id="bad")
        _write_session(session_dir, "good", MINEABLE_TURNS, session_id="good")
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert [c["session_id"] for c in candidates] == ["good"]
        assert drops["no_tool_calls"] == 1


class TestImporterDedup:
    """One prompt is one candidate however many sessions it was mined from; a
    prompt mined with different tools is ambiguous and is dropped. The JSON
    walk is newest-first, so each test pins mtimes and "first" means walk order."""

    @staticmethod
    def _sessions(session_dir: Path, specs: list[tuple[str, str]]) -> None:
        for i, (prompt, tool) in enumerate(specs):
            name = f"s{i + 1}"
            _write_session(session_dir, name, [
                {"role": "user", "content": prompt},
                {"role": "assistant", "tool_calls": [{"function": {"name": tool}}]},
            ], session_id=name)
            stamp = 1_000_000 - i
            os.utime(session_dir / f"{name}.json", (stamp, stamp))

    def test_same_prompt_same_tool_keeps_the_first(self, manifest, session_dir):
        self._sessions(session_dir, [
            ("Find the config files", "search_files"),
            ("find  the Config files", "search_files"),
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert [(c["task_input"], c["session_id"]) for c in candidates] == [("Find the config files", "s1")]
        assert drops["duplicate"] == 1
        assert drops["conflicting_tool"] == 0

    def test_prompt_mined_with_two_tools_is_dropped(self, manifest, session_dir):
        self._sessions(session_dir, [
            ("Find the config files", "search_files"),
            ("find  the config files", "read_file"),
            ("List the test modules", "search_files"),
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert [c["task_input"] for c in candidates] == ["List the test modules"]
        assert drops["conflicting_tool"] == 2
        assert drops["duplicate"] == 0

    def test_duplicates_do_not_consume_the_limit(self, manifest, session_dir):
        self._sessions(session_dir, [
            ("Prompt A for the search", "search_files"),
            ("Prompt A for the search", "search_files"),
            ("Prompt B for the search", "search_files"),
            ("Prompt C for the search", "search_files"),
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest, limit=2)
        assert [c["task_input"] for c in candidates] == ["Prompt A for the search", "Prompt B for the search"]
        assert drops["duplicate"] == 1

    def test_conflicts_beyond_the_limit_are_still_counted(self, manifest, session_dir):
        self._sessions(session_dir, [
            ("Prompt B for the search", "search_files"),
            ("Prompt A for the search", "search_files"),
            ("Prompt A for the search", "read_file"),
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest, limit=1)
        assert [c["task_input"] for c in candidates] == ["Prompt B for the search"]
        assert drops["conflicting_tool"] == 2

    def test_drop_keys_always_present(self, manifest, session_dir):
        _, drops = HermesToolImporter.extract_candidates(manifest)
        assert drops["duplicate"] == 0
        assert drops["conflicting_tool"] == 0
        assert drops["cross_split"] == 0

    def test_prompt_on_two_sides_is_dropped(self, manifest, session_dir):
        self._sessions(session_dir, [("Find the config files", "search_files"),
                                     ("find  the config files", "search_files"),
                                     ("List the test modules", "search_files")])
        side = {"s1": "train", "s2": "holdout", "s3": "train"}
        candidates, drops = HermesToolImporter.extract_candidates(manifest, split_of=lambda c: side[c["session_id"]])
        assert [c["task_input"] for c in candidates] == ["List the test modules"]
        assert drops["cross_split"] == 2 and drops["duplicate"] == 0

    def test_conflicting_tool_takes_precedence(self, manifest, session_dir):
        self._sessions(session_dir, [("Find the config files", "search_files"),
                                     ("find  the config files", "read_file"),
                                     ("List the test modules", "search_files")])
        side = {"s1": "train", "s2": "holdout", "s3": "train"}
        candidates, drops = HermesToolImporter.extract_candidates(manifest, split_of=lambda c: side[c["session_id"]])
        assert [c["task_input"] for c in candidates] == ["List the test modules"]
        assert drops["conflicting_tool"] == 2
        assert drops["cross_split"] == 0 and drops["duplicate"] == 0

    def test_cross_split_drops_do_not_consume_the_limit(self, manifest, session_dir):
        self._sessions(session_dir, [("Prompt A for the search", "search_files"),
                                     ("prompt a for the  search", "search_files"),
                                     ("Prompt B for the search", "search_files"),
                                     ("Prompt C for the search", "search_files")])
        side = {"s1": "train", "s2": "holdout", "s3": "train", "s4": "train"}
        candidates, drops = HermesToolImporter.extract_candidates(
            manifest, limit=1, split_of=lambda c: side[c["session_id"]])
        assert [c["task_input"] for c in candidates] == ["Prompt B for the search"]
        assert drops["cross_split"] == 2 and drops["duplicate"] == 0

    def test_without_split_of_output_is_unchanged(self, manifest, session_dir):
        self._sessions(session_dir, [("Find the config files", "search_files"),
                                     ("find  the Config files", "search_files"),
                                     ("Read the setup notes", "read_file"),
                                     ("read the setup notes", "search_files")])
        plain = HermesToolImporter.extract_candidates(manifest)
        explicit = HermesToolImporter.extract_candidates(manifest, split_of=None)
        assert explicit == plain
        assert [(c["task_input"], c["session_id"]) for c in plain[0]] == [("Find the config files", "s1")]
        assert plain[1]["duplicate"] == 1 and plain[1]["conflicting_tool"] == 2 and plain[1]["cross_split"] == 0


class TestExtractToolName:
    """The shape-tolerant tool-name extractor."""

    def test_handles_openai_nested_shape(self):
        assert _extract_tool_name({"function": {"name": "search_files"}}) == "search_files"

    def test_handles_flat_shape(self):
        assert _extract_tool_name({"name": "search_files"}) == "search_files"

    def test_prefers_nested_when_both_present(self):
        # The nested form is the canonical OpenAI shape; prefer it.
        result = _extract_tool_name({"function": {"name": "real"}, "name": "stale"})
        assert result == "real"

    def test_returns_none_when_neither_shape_present(self):
        assert _extract_tool_name({"id": "abc"}) is None

    def test_falls_back_when_nested_missing_name(self):
        assert _extract_tool_name({"function": {}, "name": "fallback"}) == "fallback"


class TestHermesToolImporterExtraction:
    """Core extraction logic — tool_calls parsing, manifest filter, drop counters."""

    def test_extracts_single_tool_call(self, manifest, session_dir):
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "Find Python test files"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]},
            {"role": "tool", "content": "results"},
        ], session_id="abc")

        candidates, drops = HermesToolImporter.extract_candidates(manifest)

        assert len(candidates) == 1
        assert candidates[0]["task_input"] == "Find Python test files"
        assert candidates[0]["invoked_tool"] == "search_files"
        assert candidates[0]["session_id"] == "abc"
        assert candidates[0]["source"] == "hermes"

    def test_picks_last_tool_call_in_chain(self, manifest, session_dir):
        # First call is "get oriented"; last is the one that resolved intent.
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "Show me the failing test output"},
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "read_file"}},
                {"function": {"name": "search_files"}},
                {"function": {"name": "grep_in_terminal"}},
            ]},
        ])
        candidates, _ = HermesToolImporter.extract_candidates(manifest)
        assert len(candidates) == 1
        assert candidates[0]["invoked_tool"] == "grep_in_terminal"

    def test_handles_flat_tool_call_shape(self, manifest, session_dir):
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "Look for the bug in auth.py"},
            {"role": "assistant", "tool_calls": [{"name": "read_file"}]},
        ])
        candidates, _ = HermesToolImporter.extract_candidates(manifest)
        assert candidates[0]["invoked_tool"] == "read_file"

    def test_drops_non_manifest_invocations(self, manifest, session_dir):
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "Do something with terraform"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "tf_apply"}}]},
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []
        assert drops["non_manifest"] == 1

    def test_drops_when_no_tool_calls(self, manifest, session_dir):
        # Assistant answered with text only — no selection signal.
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "What does this code do?"},
            {"role": "assistant", "content": "This iterates over the list."},
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []
        assert drops["no_tool_calls"] == 1

    def test_drops_short_tasks(self, manifest, session_dir):
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]},
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []
        assert drops["short_task"] == 1

    def test_drops_slash_commands(self, manifest, session_dir):
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "/plugin install foo-bar"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]},
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []
        assert drops["slash_command"] == 1

    def test_drops_tasks_with_secrets(self, manifest, session_dir):
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "Use ANTHROPIC_API_KEY=sk-ant-api03-xyz and read main.py"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "read_file"}}]},
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []
        assert drops["secret"] == 1

    def test_stops_at_next_user_message(self, manifest, session_dir):
        # User 1's tool call would be missed if we kept scanning into User 2's turn.
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "Initial question without a tool"},
            {"role": "assistant", "content": "Sure, I'll need more info."},
            {"role": "user", "content": "Please search for foo across the repo"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]},
        ])
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert len(candidates) == 1
        assert candidates[0]["task_input"] == "Please search for foo across the repo"
        # First user message gets the "no_tool_calls" drop.
        assert drops["no_tool_calls"] == 1

    def test_handles_intervening_tool_result(self, manifest, session_dir):
        # tool_result messages between user and assistant shouldn't terminate the scan.
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "Read the config file and tell me the port"},
            {"role": "tool", "content": "earlier result"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "read_file"}}]},
        ])
        candidates, _ = HermesToolImporter.extract_candidates(manifest)
        assert len(candidates) == 1
        assert candidates[0]["invoked_tool"] == "read_file"

    def test_skips_text_only_assistant_turns_before_tool_call(self, manifest, session_dir):
        # Assistant talks first, then makes a tool call — still attributable to the user.
        _write_session(session_dir, "s1", [
            {"role": "user", "content": "Help me find a config issue"},
            {"role": "assistant", "content": "Let me look."},
            {"role": "assistant", "tool_calls": [{"function": {"name": "read_file"}}]},
        ])
        candidates, _ = HermesToolImporter.extract_candidates(manifest)
        assert len(candidates) == 1
        assert candidates[0]["invoked_tool"] == "read_file"

    def test_respects_limit(self, manifest, session_dir):
        _write_session(session_dir, "s1", [
            msg
            for i in range(5)
            for msg in (
                {"role": "user", "content": f"Read file number {i} please"},
                {"role": "assistant", "tool_calls": [{"function": {"name": "read_file"}}]},
            )
        ])
        candidates, _ = HermesToolImporter.extract_candidates(manifest, limit=3)
        assert len(candidates) == 3

    def test_empty_session_dir_returns_empty(self, manifest, session_dir):
        candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []
        assert all(v == 0 for v in drops.values())

    def test_handles_missing_session_dir(self, manifest, tmp_path):
        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path / "nope"):
            candidates, drops = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []
        assert all(v == 0 for v in drops.values())


def _make_filter_with_scorer(manifest: ToolManifest, scorer_response: str) -> ToolRelevanceFilter:
    """Build a ToolRelevanceFilter whose scorer returns a fixed JSON response."""
    rf = ToolRelevanceFilter.__new__(ToolRelevanceFilter)
    rf.model = "test-model"
    rf.manifest = manifest
    rf.manifest_names = {t.name for t in manifest.tools}
    rf.seed = 42
    rf._manifest_summary = "- search_files: Find things.\n- grep_in_terminal: Grep."
    rf.scorer = MagicMock(return_value=SimpleNamespace(scoring=scorer_response))
    return rf


def _make_filter_with_responses(manifest: ToolManifest, responses: list[str]) -> ToolRelevanceFilter:
    """Build a filter whose scorer returns a different response per call."""
    rf = _make_filter_with_scorer(manifest, scorer_response="")
    rf.scorer = MagicMock(side_effect=[SimpleNamespace(scoring=r) for r in responses])
    return rf


@pytest.fixture
def mock_dspy_for_filter():
    """Mock dspy.LM and dspy.context for ToolRelevanceFilter tests."""
    with patch("evolution.tools.session_mining.dspy") as mock:
        mock.context.return_value.__enter__ = MagicMock(return_value=None)
        mock.context.return_value.__exit__ = MagicMock(return_value=False)
        yield mock


class TestToolRelevanceFilterBandDecision:
    """The confidence-band decision table — the load-bearing rule."""

    def test_agreement_kept_with_agreed_category(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "search_files",
            "confidence": 0.5,  # confidence ignored on agreement
        }))
        candidates = [{"task_input": "Find Python tests", "invoked_tool": "search_files", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)

        assert len(examples) == 1
        assert examples[0].expected_behavior == "search_files"
        assert examples[0].category == CATEGORY_AGREED
        assert examples[0].source == "hermes"
        assert all(v == 0 for v in drops.values())

    def test_high_confidence_disagreement_flips_label(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "search_files",
            "confidence": 0.9,  # ≥ 0.85
        }))
        candidates = [{"task_input": "Find Python tests", "invoked_tool": "grep_in_terminal", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)

        assert len(examples) == 1
        assert examples[0].expected_behavior == "search_files"  # flipped
        assert examples[0].category == CATEGORY_MISSELECTION
        assert all(v == 0 for v in drops.values())

    def test_noisy_middle_disagreement_dropped(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "search_files",
            "confidence": 0.7,  # 0.6 ≤ conf < 0.85
        }))
        candidates = [{"task_input": "Find Python tests", "invoked_tool": "grep_in_terminal", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)

        assert examples == []
        assert drops["noisy_middle"] == 1

    def test_low_confidence_disagreement_dropped(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "search_files",
            "confidence": 0.3,  # < 0.6
        }))
        candidates = [{"task_input": "Find Python tests", "invoked_tool": "grep_in_terminal", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)

        assert examples == []
        assert drops["low_confidence"] == 1

    def test_judge_threshold_exactly_at_high_bound_keeps(self, manifest, mock_dspy_for_filter):
        # confidence == 0.85 → keep (boundary is inclusive at high end)
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "search_files",
            "confidence": HIGH_CONFIDENCE_THRESHOLD,
        }))
        candidates = [{"task_input": "Find Python tests", "invoked_tool": "grep_in_terminal", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)

        assert len(examples) == 1
        assert examples[0].category == CATEGORY_MISSELECTION

    def test_judge_threshold_exactly_at_low_bound_drops_as_noisy(self, manifest, mock_dspy_for_filter):
        # confidence == 0.6 → drop into noisy_middle (boundary inclusive at low side of middle band)
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "search_files",
            "confidence": LOW_CONFIDENCE_THRESHOLD,
        }))
        candidates = [{"task_input": "Find Python tests", "invoked_tool": "grep_in_terminal", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)

        assert examples == []
        assert drops["noisy_middle"] == 1


class TestToolRelevanceFilterProviderFactory:
    """The relevance LM is built from the resolved provider, so a Codex or
    Nous factory carries its own credentials into the judge calls."""

    @staticmethod
    def _score_with_factory(manifest: ToolManifest, model: str, source: str):
        fake = MagicMock()
        factory = MagicMock(return_value=fake)
        resolved = ResolvedLM(model, {}, source, lm_factory=factory)
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "search_files",
            "confidence": 0.9,
        }))
        candidates = [{"task_input": "Find Python tests", "invoked_tool": "search_files", "source": "hermes"}]
        with patch("evolution.tools.session_mining.resolve_default_lm", return_value=resolved):
            examples, _ = rf.filter_and_score(candidates, max_examples=10)
        return factory, fake, examples

    def test_codex_factory_is_used(self, manifest, mock_dspy_for_filter):
        factory, fake, examples = self._score_with_factory(
            manifest, "openai/gpt-5-codex", "hermes-config:openai-codex(base_url=x)",
        )
        factory.assert_called_once_with()
        fake.copy.assert_called_once_with(max_tokens=16000)
        mock_dspy_for_filter.LM.assert_not_called()
        assert [ex.task_input for ex in examples] == ["Find Python tests"]

    def test_nous_factory_is_used(self, manifest, mock_dspy_for_filter):
        factory, fake, examples = self._score_with_factory(
            manifest, "openai/Hermes-4-70B", "hermes-config:nous(base_url=x)",
        )
        factory.assert_called_once_with()
        fake.copy.assert_called_once_with(temperature=0.0, max_tokens=2000)
        mock_dspy_for_filter.LM.assert_not_called()
        assert [ex.task_input for ex in examples] == ["Find Python tests"]


class TestToolRelevanceFilterEdgeCases:
    """Drop reasons that aren't the confidence band itself."""

    def test_irrelevant_judgment_dropped(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, json.dumps({"relevant": False}))
        candidates = [{"task_input": "Random text", "invoked_tool": "search_files", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)
        assert examples == []
        assert drops["judge_irrelevant"] == 1

    def test_malformed_json_counted_as_judge_error(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, "the judge could not parse this task")
        candidates = [{"task_input": "Find files", "invoked_tool": "search_files", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)
        assert examples == []
        assert drops["judge_error"] == 1

    def test_judge_exception_counted_as_judge_error(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, "")
        rf.scorer = MagicMock(side_effect=RuntimeError("judge LM timed out"))
        candidates = [{"task_input": "Find files", "invoked_tool": "search_files", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)
        assert examples == []
        assert drops["judge_error"] == 1

    def test_first_judge_exception_is_logged_once(self, manifest, mock_dspy_for_filter, caplog):
        class AuthenticationError(Exception):
            pass

        rf = _make_filter_with_scorer(manifest, "")
        rf.scorer = MagicMock(side_effect=AuthenticationError("invalid api key"))
        candidates = [
            {"task_input": f"Find files {i}", "invoked_tool": "search_files", "source": "hermes"}
            for i in range(3)
        ]

        with caplog.at_level("WARNING", logger="evolution.tools.session_mining"):
            examples, drops = rf.filter_and_score(candidates, max_examples=10)

        assert examples == []
        assert drops["judge_error"] == 3
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "AuthenticationError" in warnings[0]
        assert "invalid api key" in warnings[0]
        assert "Find files" not in warnings[0]

    def test_correct_tool_outside_manifest_dropped(self, manifest, mock_dspy_for_filter):
        # The judge hallucinates a tool name not in the manifest.
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "imaginary_tool",
            "confidence": 0.95,
        }))
        candidates = [{"task_input": "Find Python tests", "invoked_tool": "search_files", "source": "hermes"}]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)
        assert examples == []
        assert drops["unknown_correct_tool"] == 1

    def test_max_examples_cap_stops_collection(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, json.dumps({
            "relevant": True,
            "correct_tool": "search_files",
            "confidence": 0.9,
        }))
        candidates = [
            {"task_input": f"Task number {i}", "invoked_tool": "search_files", "source": "hermes"}
            for i in range(20)
        ]

        examples, _ = rf.filter_and_score(candidates, max_examples=5)
        assert len(examples) == 5

    def test_cost_ceiling_caps_judge_calls(self, manifest, mock_dspy_for_filter):
        # All judgements come back irrelevant (so nothing is collected), but the
        # filter should still cap LM calls at max_examples * 2.
        rf = _make_filter_with_scorer(manifest, json.dumps({"relevant": False}))
        candidates = [
            {"task_input": f"Task number {i}", "invoked_tool": "search_files", "source": "hermes"}
            for i in range(100)
        ]

        rf.filter_and_score(candidates, max_examples=10)
        assert rf.scorer.call_count == 20  # 10 * 2

    def test_garbage_confidence_treated_as_zero(self, manifest, mock_dspy_for_filter):
        # LLM might emit "high" or null; we coerce to 0.0 and drop into low_confidence.
        rf = _make_filter_with_responses(manifest, [
            json.dumps({"relevant": True, "correct_tool": "search_files", "confidence": "high"}),
            json.dumps({"relevant": True, "correct_tool": "search_files", "confidence": None}),
        ])
        candidates = [
            {"task_input": "Find files", "invoked_tool": "grep_in_terminal", "source": "hermes"},
            {"task_input": "Find more files", "invoked_tool": "grep_in_terminal", "source": "hermes"},
        ]

        examples, drops = rf.filter_and_score(candidates, max_examples=10)
        assert examples == []
        assert drops["low_confidence"] == 2


class TestBuildToolDatasetFromSessions:
    """End-to-end orchestrator: sessions → candidates → judge → splits."""

    def test_empty_session_dir_returns_empty_dataset(self, manifest, session_dir, mock_dspy_for_filter):
        dataset, drops = build_tool_dataset_from_sessions(
            manifest=manifest,
            target_tool="search_files",
            output_path=None,
            model="test-model",
            max_examples=10,
        )
        assert dataset.train == [] and dataset.val == [] and dataset.holdout == []

    def test_full_pipeline_produces_agreed_and_misselection_examples(
        self, manifest, session_dir, mock_dspy_for_filter, tmp_path
    ):
        # Session 1: agent picked search_files for a search-y task — judge agrees.
        _write_session(session_dir, "agree", [
            {"role": "user", "content": "Find Python test files in src/"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]},
        ], session_id="sess-agree")
        # Session 2: agent picked grep_in_terminal for a search-y task — judge says
        # search_files would have been correct.
        _write_session(session_dir, "misselect", [
            {"role": "user", "content": "Locate all files matching test_*.py"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "grep_in_terminal"}}]},
        ], session_id="sess-miss")

        # Patch ToolRelevanceFilter to issue per-candidate judgements without an LM.
        # Candidates come back in session walk order; both should pass through.
        def fake_filter_and_score(self, candidates, max_examples=200):
            examples = []
            for cand in candidates:
                if cand["invoked_tool"] == "search_files":
                    examples.append(EvalExample(
                        task_input=cand["task_input"],
                        expected_behavior="search_files",
                        category=CATEGORY_AGREED,
                        source=cand["source"],
                    ))
                else:
                    examples.append(EvalExample(
                        task_input=cand["task_input"],
                        expected_behavior="search_files",
                        category=CATEGORY_MISSELECTION,
                        source=cand["source"],
                    ))
            return examples, {
                "judge_irrelevant": 0, "judge_error": 0, "noisy_middle": 0,
                "low_confidence": 0, "unknown_correct_tool": 0,
            }

        out_dir = tmp_path / "dataset_out"
        with patch.object(ToolRelevanceFilter, "filter_and_score", fake_filter_and_score):
            dataset, drops = build_tool_dataset_from_sessions(
                manifest=manifest,
                target_tool="search_files",
                output_path=out_dir,
                model="test-model",
                max_examples=10,
            )

        all_examples = dataset.all_examples
        assert len(all_examples) == 2
        categories = {ex.category for ex in all_examples}
        assert categories == {CATEGORY_AGREED, CATEGORY_MISSELECTION}
        for ex in all_examples:
            assert ex.source == "hermes"
        # All-stage drops dict has all 10 keys (5 importer + 5 judge).
        assert set(drops.keys()) >= {
            "short_task", "slash_command", "secret", "no_tool_calls", "non_manifest",
            "judge_irrelevant", "judge_error", "noisy_middle", "low_confidence",
            "unknown_correct_tool",
        }
        # JSONL written.
        assert (out_dir / "train.jsonl").exists() or (out_dir / "val.jsonl").exists() or (out_dir / "holdout.jsonl").exists()

    def _mine_one(self, manifest, session_dir, output_path):
        _write_session(session_dir, "agree", [
            {"role": "user", "content": "Find Python test files in src/"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]},
        ], session_id="sess-agree")

        def fake_filter_and_score(self, candidates, max_examples=200):
            return [
                EvalExample(
                    task_input=c["task_input"], expected_behavior="search_files",
                    category=CATEGORY_AGREED, source=c["source"],
                )
                for c in candidates
            ], {}

        with patch.object(ToolRelevanceFilter, "filter_and_score", fake_filter_and_score):
            return build_tool_dataset_from_sessions(
                manifest=manifest, target_tool="search_files", output_path=output_path,
                model="test-model", max_examples=10, accept_split_drift=True,
            )

    def test_output_path_records_the_split_snapshot(
        self, manifest, session_dir, mock_dspy_for_filter, tmp_path
    ):
        out_dir = tmp_path / "ds"
        dataset, _ = self._mine_one(manifest, session_dir, out_dir)
        assert (out_dir / "mined_split.json").exists()
        assert dataset.rebuild_drift["previous"] == "none"

    def test_no_output_path_writes_no_snapshot_and_no_drift(
        self, manifest, session_dir, mock_dspy_for_filter, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        dataset, _ = self._mine_one(manifest, session_dir, None)
        assert dataset.rebuild_drift is None
        assert not list(tmp_path.rglob("mined_split.json"))

    def test_non_manifest_drops_surface_in_returned_dict(self, manifest, session_dir, mock_dspy_for_filter):
        _write_session(session_dir, "wrong_manifest", [
            {"role": "user", "content": "Use terraform to apply the config"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "tf_apply"}}]},
        ])

        dataset, drops = build_tool_dataset_from_sessions(
            manifest=manifest,
            target_tool="search_files",
            output_path=None,
            model="test-model",
            max_examples=10,
        )
        assert dataset.all_examples == []
        assert drops["non_manifest"] == 1

    def test_no_candidates_returns_importer_drops_only(self, manifest, session_dir, mock_dspy_for_filter):
        # All sessions are too short.
        _write_session(session_dir, "short", [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]},
        ])

        dataset, drops = build_tool_dataset_from_sessions(
            manifest=manifest,
            target_tool="search_files",
            output_path=None,
            model="test-model",
            max_examples=10,
        )
        assert dataset.all_examples == []
        assert drops["short_task"] == 1
        # Judge-stage keys aren't present when the importer surfaces zero candidates.
        assert "judge_irrelevant" not in drops


_AGREEING_SCORING = json.dumps({
    "relevant": True, "correct_tool": "search_files", "confidence": 0.9,
})


class TestBuildToolDatasetSplitDrift:
    """The tool miner records its split and stops on drift like the skill
    miner, under the run's seed."""

    SHARED = "Find the shared fixture files"

    @pytest.fixture(autouse=True)
    def _skill_source_env(self, tmp_path, monkeypatch):
        fake_repo = tmp_path / "fake_skill_repo"
        (fake_repo / "skills").mkdir(parents=True)
        monkeypatch.setenv("SKILL_SOURCES_HERMES_REPO", str(fake_repo))

    @pytest.fixture
    def sessions(self, session_dir):
        for k in range(12):
            prompts = [f"Find the test files for module {k}"]
            if k in (2, 4):
                prompts.append(self.SHARED)
            turns = []
            for prompt in prompts:
                turns.append({"role": "user", "content": prompt})
                turns.append({"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]})
            _write_session(session_dir, f"s{k}", turns, session_id=f"sess-{k}")
        return session_dir

    @staticmethod
    def _build(manifest, output_path, *, seed, accept=False):
        def _init(self, model, manifest, seed=42):
            self.__dict__.update(_make_filter_with_scorer(manifest, _AGREEING_SCORING).__dict__)

        with patch.object(ToolRelevanceFilter, "__init__", _init):
            return build_tool_dataset_from_sessions(
                manifest=manifest, target_tool="search_files", output_path=output_path,
                model="test-model", max_examples=100, seed=seed, accept_split_drift=accept,
            )

    @staticmethod
    def _bytes(path: Path) -> dict[str, bytes]:
        return {
            name: (path / name).read_bytes()
            for name in ("train.jsonl", "val.jsonl", "holdout.jsonl", SNAPSHOT_NAME)
        }

    def test_first_build_records_a_tool_snapshot(self, manifest, sessions, mock_dspy_for_filter, tmp_path):
        dataset, _ = self._build(manifest, tmp_path / "ds", seed=42)

        assert dataset.rebuild_drift["previous"] == "none"
        assert dataset.rebuild_drift["accepted"] is False
        assert json.loads((tmp_path / "ds" / SNAPSHOT_NAME).read_text())["miner"] == "tool"

    def test_seed_change_blocks_and_writes_nothing(self, manifest, sessions, mock_dspy_for_filter, tmp_path):
        out = tmp_path / "ds"
        self._build(manifest, out, seed=42)
        before = self._bytes(out)

        with pytest.raises(SplitDriftError) as exc:
            self._build(manifest, out, seed=7)

        assert exc.value.drift["seed_changed"] is True
        assert self._bytes(out) == before

    def test_accepting_the_seed_change_records_it(self, manifest, sessions, mock_dspy_for_filter, tmp_path):
        out = tmp_path / "ds"
        self._build(manifest, out, seed=42)

        dataset, _ = self._build(manifest, out, seed=7, accept=True)

        assert dataset.rebuild_drift["accepted"] is True
        assert json.loads((out / SNAPSHOT_NAME).read_text())["seed"] == 7

    def test_run_seed_reaches_the_quarantine(self, manifest, sessions, mock_dspy_for_filter, tmp_path):
        ratios = mined_split_ratios()
        sides = {
            seed: {split_for_group(f"hermes:session:sess-{k}", seed=seed, **ratios) for k in (2, 4)}
            for seed in (7, 42)
        }
        assert len(sides[7]) == 2 and len(sides[42]) == 1

        at_7, drops_7 = self._build(manifest, tmp_path / "seed7", seed=7)
        at_42, drops_42 = self._build(manifest, tmp_path / "seed42", seed=42)

        assert drops_7["cross_split"] == 2
        assert self.SHARED not in {ex.task_input for ex in at_7.all_examples}
        assert drops_42["cross_split"] == 0
        assert self.SHARED in {ex.task_input for ex in at_42.all_examples}


class TestToolMiningSplitGroup:
    """Mined tool-selection turns must keep their session identity to the
    split, or one conversation lands in train and holdout at once."""

    @pytest.fixture(autouse=True)
    def _skill_source_env(self, tmp_path, monkeypatch):
        fake_repo = tmp_path / "fake_skill_repo"
        (fake_repo / "skills").mkdir(parents=True)
        monkeypatch.setenv("SKILL_SOURCES_HERMES_REPO", str(fake_repo))

    def test_examples_carry_session_group(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, _AGREEING_SCORING)
        candidates = [
            {"task_input": "Find Python tests", "invoked_tool": "search_files",
             "source": "hermes", "session_id": "sess-a"},
            {"task_input": "Find Rust tests", "invoked_tool": "search_files", "source": "hermes"},
        ]

        examples, _ = rf.filter_and_score(candidates, max_examples=10)

        by_input = {ex.task_input: ex.split_group for ex in examples}
        assert by_input["Find Python tests"] == "hermes:session:sess-a"
        assert by_input["Find Rust tests"] == (
            "hermes:prompt:" + hashlib.sha256(b"find rust tests").hexdigest()
        )

    def test_group_uses_stored_truncated_prompt(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, _AGREEING_SCORING)
        prefix = "Find " + "x" * 2100
        candidates = [
            {"task_input": prefix + "A", "invoked_tool": "search_files", "source": "hermes"},
            {"task_input": prefix + "B", "invoked_tool": "search_files", "source": "hermes"},
        ]

        examples, _ = rf.filter_and_score(candidates, max_examples=10)

        assert len(examples) == 2
        expected = "hermes:prompt:" + hashlib.sha256(prompt_dedup_key(prefix).encode()).hexdigest()
        assert [ex.split_group for ex in examples] == [expected, expected]

    def test_tool_dataset_keeps_sessions_whole(
        self, manifest, session_dir, mock_dspy_for_filter, tmp_path,
    ):
        for k in range(10):
            turns = []
            for i in range(3):
                turns.append({"role": "user", "content": f"Find the test files for module {k} part {i}"})
                turns.append({"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]})
            _write_session(session_dir, f"s{k}", turns, session_id=f"sess-{k}")

        def _init(self, model, manifest, seed=42):
            populated = _make_filter_with_scorer(manifest, _AGREEING_SCORING)
            self.__dict__.update(populated.__dict__)

        out_dir = tmp_path / "dataset_out"
        with patch.object(ToolRelevanceFilter, "__init__", _init):
            dataset, _ = build_tool_dataset_from_sessions(
                manifest=manifest,
                target_tool="search_files",
                output_path=out_dir,
                model="test-model",
                max_examples=100,
            )

        assert len(dataset.all_examples) == 30
        slots: dict[str, set[str]] = {}
        for split in ("train", "val", "holdout"):
            for ex in getattr(dataset, split):
                slots.setdefault(ex.split_group, set()).add(split)
        assert set(slots) == {f"hermes:session:sess-{k}" for k in range(10)}
        assert all(len(s) == 1 for s in slots.values()), slots

        reloaded = EvalDataset.load(out_dir)
        assert {ex.split_group for ex in reloaded.all_examples} == set(slots)

    def test_examples_key_on_lineage_id(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, _AGREEING_SCORING)
        candidates = [
            {"task_input": "Find Python tests", "invoked_tool": "search_files",
             "source": "hermes", "session_id": "s1", "lineage_id": "root"},
            {"task_input": "Find Rust tests", "invoked_tool": "search_files",
             "source": "hermes", "session_id": "s2", "lineage_id": "root"},
        ]

        examples, _ = rf.filter_and_score(candidates, max_examples=10)

        assert {ex.split_group for ex in examples} == {"hermes:session:root"}


def _chain_turns(prompt: str) -> list[dict]:
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "done",
         "tool_calls": [{"function": {"name": "search_files"}}]},
    ]


class TestToolMinerEnvelopeBoundary:
    USER_A = "Please summarise the open issues list"
    USER_C = "Thanks, that is everything for today"

    def _candidates(self, manifest, tmp_path, user_b: str, *, with_reply_a: bool):
        turns = [{"role": "user", "content": self.USER_A}]
        if with_reply_a:
            turns.append({"role": "assistant", "content": "reply A"})
        turns += [
            {"role": "user", "content": user_b},
            {
                "role": "assistant",
                "content": "reply B",
                "tool_calls": [{"function": {"name": "search_files"}}],
            },
            {"role": "user", "content": self.USER_C},
        ]
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [("s1", "cli", 1.0, turns)])
        with patch.object(HermesSessionImporter, "STATE_DB", db):
            return HermesToolImporter.extract_candidates(manifest)

    def test_approved_fixture_gives_no_candidate(self, manifest, tmp_path):
        candidates, drops = self._candidates(
            manifest, tmp_path, HERMES_CONTENT_JSON_PREFIX + "{not json", with_reply_a=True
        )
        assert candidates == []
        assert drops["short_task"] == 1
        assert drops["no_tool_calls"] == 2

    def test_malformed_envelope_row_stays_a_boundary(self, manifest, tmp_path):
        candidates, drops = self._candidates(
            manifest, tmp_path, HERMES_CONTENT_JSON_PREFIX + "{not json", with_reply_a=False
        )
        assert candidates == []
        assert drops["short_task"] == 1
        assert drops["no_tool_calls"] == 2

    def test_malformed_part_row_stays_a_boundary(self, manifest, tmp_path):
        candidates, drops = self._candidates(
            manifest,
            tmp_path,
            HERMES_CONTENT_JSON_PREFIX + json.dumps([{"type": "text"}]),
            with_reply_a=False,
        )
        assert candidates == []
        assert drops["short_task"] == 1
        assert drops["no_tool_calls"] == 2

    def test_image_turn_does_not_lend_its_tool_to_the_previous_prompt(self, manifest, tmp_path):
        image = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [("s1", "cli", 1.0, [
            {"role": "user", "content": self.USER_A},
            {"role": "user", "content": HERMES_CONTENT_JSON_PREFIX + json.dumps(image)},
            {
                "role": "assistant",
                "content": "reply B",
                "tool_calls": [{"function": {"name": "search_files"}}],
            },
        ])])
        with patch.object(HermesSessionImporter, "STATE_DB", db):
            candidates, _ = HermesToolImporter.extract_candidates(manifest)
        assert candidates == []


class TestToolLineageMining:
    def _chained_db(self, tmp_path, chains: int = 1, loners: int = 0):
        sessions, parents = [], {}
        for k in range(chains):
            for j, name in enumerate(("a", "b", "c")):
                sid = f"{name}{k}"
                sessions.append((sid, "cli", float(k * 10 + j),
                                 _chain_turns(f"Find the test files for module {k} step {name}")))
                if j:
                    parents[sid] = f"{'abc'[j - 1]}{k}"
        for k in range(loners):
            sessions.append((f"solo{k}", "cli", 1000.0 + k,
                             _chain_turns(f"Find the config files for service {k}")))
        db = tmp_path / "state.db"
        make_hermes_state_db(db, sessions, parents=parents)
        return db

    def test_candidates_carry_the_lineage(self, manifest, tmp_path):
        db = self._chained_db(tmp_path)
        with patch.object(HermesSessionImporter, "STATE_DB", db):
            candidates, _ = HermesToolImporter.extract_candidates(manifest)

        assert {c["lineage_id"] for c in candidates} == {"a0"}
        assert {c["session_id"] for c in candidates} == {"a0", "b0", "c0"}

    def test_chain_lands_in_one_split(self, manifest, mock_dspy_for_filter, tmp_path):
        db = self._chained_db(tmp_path, chains=30)
        with patch.object(HermesSessionImporter, "STATE_DB", db):
            candidates, _ = HermesToolImporter.extract_candidates(manifest)
        rf = _make_filter_with_scorer(manifest, _AGREEING_SCORING)
        examples, _ = rf.filter_and_score(candidates, max_examples=1000)
        assert len(examples) == 90

        dataset = split_examples(
            examples, seed=42, train_ratio=0.5, val_ratio=0.2, holdout_ratio=0.3,
        )

        slots: dict[str, set[str]] = {}
        for split in ("train", "val", "holdout"):
            for ex in getattr(dataset, split):
                slots.setdefault(ex.split_group, set()).add(split)
        assert set(slots) == {f"hermes:session:a{k}" for k in range(30)}
        assert all(len(s) == 1 for s in slots.values()), slots

    def test_tool_miner_logs_one_merge_record(self, manifest, tmp_path, caplog):
        db = self._chained_db(tmp_path, loners=1)
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            with patch.object(HermesSessionImporter, "STATE_DB", db):
                HermesToolImporter.extract_candidates(manifest)

        merges = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Merged ")]
        assert merges == ["Merged 4 physical Hermes sessions into 2 lineages"]


_CANDIDATE = {"task_input": "Find Python tests", "invoked_tool": "search_files", "source": "hermes"}


@pytest.mark.usefixtures("lm_seam")
def test_truncated_relevance_reply_is_judge_error(manifest):
    """An agreeing verdict that stopped at its output cap is a judge error, not
    a kept example."""
    resolved = resolved_lm(reply("length", TOOL_RELEVANCE_CONTENT))
    with patch("evolution.tools.session_mining.resolve_default_lm", return_value=resolved):
        examples, drops = ToolRelevanceFilter("openai/gpt-4.1", manifest).filter_and_score(
            [dict(_CANDIDATE)], max_examples=10,
        )
    assert examples == []
    assert drops["judge_error"] == 1


@pytest.mark.usefixtures("lm_seam")
def test_unverified_relevance_reply_is_judge_error(manifest):
    resolved = resolved_lm(reply("content_filter", TOOL_RELEVANCE_CONTENT))
    with patch("evolution.tools.session_mining.resolve_default_lm", return_value=resolved):
        examples, drops = ToolRelevanceFilter("openai/gpt-4.1", manifest).filter_and_score(
            [dict(_CANDIDATE)], max_examples=10,
        )
    assert examples == []
    assert drops["judge_error"] == 1


class TestMalformedToolScorerReply:
    """No scorer reply shape may crash tool mining; a malformed one is counted
    as a judge error, while a legitimate rejection stays judge_irrelevant."""

    @staticmethod
    def _filter_returning(manifest, result) -> ToolRelevanceFilter:
        rf = _make_filter_with_scorer(manifest, scorer_response="")
        rf.scorer = MagicMock(return_value=result)
        return rf

    @pytest.mark.parametrize("scoring", [[], {"x": 1}, 5])
    def test_non_string_scoring_counted_not_raised(self, manifest, mock_dspy_for_filter, scoring):
        rf = self._filter_returning(manifest, SimpleNamespace(scoring=scoring))
        examples, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert examples == []
        assert drops["judge_error"] == 1

    def test_missing_scoring_attribute_counted(self, manifest, mock_dspy_for_filter):
        rf = self._filter_returning(manifest, SimpleNamespace())
        examples, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert examples == []
        assert drops["judge_error"] == 1

    @pytest.mark.parametrize("correct_tool", [123, ["a"], "", "   ", "MISSING"])
    def test_wrong_typed_correct_tool_counted(self, manifest, mock_dspy_for_filter, correct_tool):
        reply = {"relevant": True, "confidence": 0.9}
        if correct_tool != "MISSING":
            reply["correct_tool"] = correct_tool
        rf = _make_filter_with_scorer(manifest, json.dumps(reply))
        examples, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert examples == []
        assert drops["judge_error"] == 1

    def test_irrelevant_reply_needs_no_other_fields(self, manifest, mock_dspy_for_filter):
        rf = _make_filter_with_scorer(manifest, json.dumps({"relevant": False}))
        _, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert drops["judge_irrelevant"] == 1
        assert drops["judge_error"] == 0

    def test_false_string_relevant_is_irrelevant(self, manifest, mock_dspy_for_filter):
        reply = {"relevant": "false", "correct_tool": "search_files", "confidence": 0.9}
        rf = _make_filter_with_scorer(manifest, json.dumps(reply))
        examples, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert examples == []
        assert drops["judge_irrelevant"] == 1

    @pytest.mark.parametrize(
        "reply",
        [
            json.dumps({"correct_tool": "search_files", "confidence": 0.9}),
            'Example: {"relevant": true} Actual: {"relevant": false}',
        ],
        ids=["missing_relevant", "ambiguous"],
    )
    def test_missing_or_ambiguous_relevant_counted(self, manifest, mock_dspy_for_filter, reply):
        rf = _make_filter_with_scorer(manifest, reply)
        _, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert drops["judge_error"] == 1

    @pytest.mark.parametrize(
        "reply",
        [
            json.dumps({"relevant": True, "correct_tool": "grep_in_terminal", "confidence": True}),
            '{"relevant": true, "correct_tool": "grep_in_terminal", "confidence": 1e999}',
        ],
        ids=["bool", "infinite"],
    )
    def test_bool_or_non_finite_confidence_is_garbage(self, manifest, mock_dspy_for_filter, reply):
        rf = _make_filter_with_scorer(manifest, reply)
        examples, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert examples == []
        assert drops["low_confidence"] == 1

    @pytest.mark.parametrize("confidence", ["NaN", "-Infinity", "1" * 400])
    def test_nan_negative_infinity_and_overflow_confidence(
        self, manifest, mock_dspy_for_filter, confidence,
    ):
        reply = '{"relevant": true, "correct_tool": "grep_in_terminal", "confidence": ' + confidence + "}"
        rf = _make_filter_with_scorer(manifest, reply)
        examples, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert examples == []
        assert drops["low_confidence"] == 1

    def test_list_wrapped_reply_is_scored(self, manifest, mock_dspy_for_filter):
        reply = '[{"relevant": true, "correct_tool": "search_files", "confidence": 0.5}]'
        rf = _make_filter_with_scorer(manifest, reply)
        examples, drops = rf.filter_and_score([dict(_CANDIDATE)], max_examples=10)
        assert len(examples) == 1
        assert drops["judge_error"] == 0

    def test_malformed_replies_reach_the_returned_drops(
        self, manifest, session_dir, mock_dspy_for_filter,
    ):
        _write_session(session_dir, "s", [
            {"role": "user", "content": "Find the Python test files in src"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "search_files"}}]},
        ], session_id="sess-1")

        def _init(self, model, manifest, seed=42):
            populated = _make_filter_with_scorer(manifest, scorer_response="")
            self.__dict__.update(populated.__dict__)
            self.scorer = MagicMock(return_value=SimpleNamespace(scoring=123))

        with patch.object(ToolRelevanceFilter, "__init__", _init):
            dataset, drops = build_tool_dataset_from_sessions(
                manifest=manifest, target_tool="search_files", output_path=None,
                model="test-model", max_examples=10,
            )
        assert dataset.all_examples == []
        assert drops["judge_error"] >= 1
