"""Tests for external session importers.

Tests cover:
  - Secret detection and filtering (true positives + false positives)
  - Skill relevance heuristics
  - Claude Code history parsing + edge cases
  - Copilot events.jsonl parsing + edge cases
  - LLM scoring JSON parser
  - RelevanceFilter with mocked DSPy
  - build_dataset_from_external orchestration
  - Input validation and normalization
  - _load_skill_text skill loader
  - CLI entry point via CliRunner
  - EvalExample serialization roundtrip
"""

import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import pytest
from click.testing import CliRunner
from rich.console import Console

from evolution.core.external_importers import (
    SECRET_PATTERNS,
    contains_secret,
    _is_relevant_to_skill,
    parse_scoring_json,
    _parse_copilot_events,
    _read_copilot_workspace,
    _load_skill_text,
    _validate_eval_example,
    build_dataset_from_external,
    dedupe_mined_messages,
    iter_hermes_sessions,
    resolve_lineage_roots,
    main,
    ClaudeCodeImporter,
    CopilotImporter,
    HermesSessionImporter,
    RelevanceFilter,
    VALID_DIFFICULTIES,
    MIN_DATASET_SIZE,
)
from evolution.core import external_importers
from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator
from evolution.core.dataset_builder import (
    EvalExample,
    mined_split_group,
    mined_split_ratios,
    prompt_dedup_key,
    split_examples,
    split_for_group,
    split_group_counts,
)
from evolution.core.hermes_content import HERMES_CONTENT_JSON_PREFIX
from evolution.core.hermes_provider import HermesProviderError, ResolvedLM
from evolution.core.split_snapshot import SNAPSHOT_NAME, SplitDriftError
from evolution.core.stats import paired_bootstrap
from tests.hermes_state_db import (
    BUSY_HINT,
    EMPTY_KINDS,
    FIFO_KIND,
    MINEABLE_TURNS,
    UNREADABLE_KINDS,
    WAL_ONLY_SESSION,
    call_with_deadline,
    expected_unusable_warning,
    importer_warnings,
    make_hermes_state_db,
    pin_hermes_home,
    populate_hermes_home,
    state_db_of_kind,
    write_legacy_session,
)
from tests.core.test_lm_integrity_roles import (  # noqa: F401 — fixture used by name
    RELEVANCE_CONTENT,
    ScriptedReplies,
    lm_seam,
    reply,
    resolved_lm,
)




class TestSecretDetection:
    """Verify that known secret formats are caught and normal text is not."""

    def test_detects_anthropic_key(self):
        assert contains_secret("here is sk-ant-api03-abc123def456 my key")

    def test_detects_openrouter_key(self):
        assert contains_secret("sk-or-v1-abcdef1234567890abcdef")

    def test_detects_github_pat(self):
        assert contains_secret("use ghp_abcdefghijklmnopqrstuvwxyz12")

    def test_detects_github_user_token(self):
        assert contains_secret("ghu_abcdef123456")

    def test_detects_slack_bot_token(self):
        assert contains_secret("SLACK_TOKEN is xoxb-123-456-abcdef")

    def test_detects_slack_app_token(self):
        assert contains_secret("xapp-1-ABC-123456-xyz")

    def test_detects_notion_token(self):
        assert contains_secret("ntn_37257299567bdiGRuYDIjhNH8uFribb461")

    def test_detects_bearer_token(self):
        assert contains_secret("Authorization: Bearer dsm_bYxe4QUvPsDjRThUu2Qb3z")

    def test_detects_env_var_anthropic(self):
        assert contains_secret("export ANTHROPIC_API_KEY=something")

    def test_detects_env_var_openai(self):
        assert contains_secret("OPENAI_API_KEY=sk-blah")

    def test_detects_long_sk_prefix(self):
        assert contains_secret("sk-proj-1234567890abcdefghij")

    def test_ignores_normal_text(self):
        assert not contains_secret("sort these messages by topic")

    def test_ignores_short_sk_prefix(self):
        # "sk" alone or "sk-foo" (short) should not trigger
        assert not contains_secret("I asked about sk")

    def test_ignores_prose_with_key_word(self):
        assert not contains_secret("the key insight is that we need to refactor")

    def test_ignores_word_bearer_in_prose(self):
        # "Bearer" followed by short token shouldn't match (< 20 chars)
        assert not contains_secret("the bearer of bad news")

    def test_ignores_code_token_discussion(self):
        # Discussing tokens in general shouldn't trigger
        assert not contains_secret("parse the JWT token from the header")

    def test_ignores_ask_substring(self):
        # "ask" contains "sk" — should not trigger
        assert not contains_secret("ask the user for their preferences")

    def test_detects_password_assignment(self):
        assert contains_secret("password=my_super_secret_123")
        assert contains_secret("password: hunter2abc")

    def test_detects_secret_assignment(self):
        assert contains_secret("secret=abc123def456")
        assert contains_secret("secret: my_api_secret_key")

    def test_detects_token_assignment_long_value(self):
        assert contains_secret("token=abcdef1234567890")
        assert contains_secret("token: eyJhbGciOiJIUzI1NiJ9")

    def test_ignores_token_assignment_short_value(self):
        # "token=abc" has < 10 chars after = so should NOT trigger
        assert not contains_secret("token=abc")

    def test_ignores_password_in_prose(self):
        # "password" without assignment operator shouldn't trigger
        assert not contains_secret("the password field should be validated")
        assert not contains_secret("reset your password using the link")

    def test_ignores_secret_in_prose(self):
        assert not contains_secret("the secret to success is consistency")
        assert not contains_secret("it's no secret that we need to refactor")

    def test_detects_openrouter_env_var(self):
        assert contains_secret("export OPENROUTER_API_KEY=sk-or-xyz")

    def test_detects_slack_bot_token_env_var(self):
        assert contains_secret("SLACK_BOT_TOKEN=xoxb-abc")

    def test_detects_github_token_env_var(self):
        assert contains_secret("GITHUB_TOKEN=ghp_abc123")

    def test_detects_aws_access_key(self):
        assert contains_secret("AKIAIOSFODNN7EXAMPLE")

    def test_detects_pem_private_key(self):
        assert contains_secret("-----BEGIN RSA PRIVATE KEY-----\nMIIEow...")
        assert contains_secret("-----BEGIN PRIVATE KEY-----\nMIIEvQ...")

    def test_detects_aws_secret_env_var(self):
        assert contains_secret("export AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG")

    def test_detects_database_url_env_var(self):
        assert contains_secret("DATABASE_URL=postgres://user:pass@host/db")

    @pytest.mark.parametrize("text", [
        "github_pat_11ABCDEFG0123456789_abcdefghijklmnopqrstuvwxyz",
        "use gho_abcdef123456", "ghs_abcdef123456", "ghr_abcdef123456",
        "Authorization: Basic dXNlcjpwYXNz",
        '{"Authorization": "Bearer abc123"}',
        "headers = {'Authorization':'Basic dXNlcjpwYXNz'}",
        "curl -H 'authorization: bearer short'",
        "Proxy-Authorization: Basic dXNlcjpwYXNz",
        "xoxp-1234-5678-abcdef", "xoxa-2-abcdef", "xoxe.xoxp-1-abcdef",
        "xoxe-1-abcdef", "xoxr-abcdef",
    ])
    def test_detects_github_token_families_and_authorization_headers(self, text):
        assert contains_secret(text)

    @pytest.mark.parametrize("text", [
        "my_authorization: Basic xyz", "authorization: pending review",
        "Basic usage", "rename my_xgho_abc_var",
        "see the disk-usage-report-generator-script",
        "foo-ghp_abc is a branch name", "call get_github_pat_status() first",
        "foo-authorization: Bearer x", "not-authorization: Basic xyz",
        "the xoxo-gossip thread",
    ])
    def test_ignores_embedded_prefixes_and_header_lookalikes(self, text):
        assert not contains_secret(text)

    def test_pattern_has_no_quantified_groups(self):
        assert not re.search(r"\)[*+{]", SECRET_PATTERNS.pattern)

    @pytest.mark.parametrize("text", [
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "-----BEGIN EC PRIVATE KEY-----",
        "-----BEGIN ENCRYPTED PRIVATE KEY-----",
        "Authorization: Token abc123def",
        'Authorization: Digest username="x"',
    ])
    def test_detects_private_key_headers_and_authorization_schemes(self, text):
        assert contains_secret(text)

    def test_drops_an_authorization_header_holding_a_shell_variable(self):
        assert contains_secret('curl -H "Authorization: Bearer $TOKEN"')

    def test_keeps_an_authorization_scheme_without_a_credential(self):
        assert not contains_secret("Authorization: Bearer")

    @pytest.mark.parametrize("text", [
        "X-Api-Key: abcd1234efgh5678",
        "HF_TOKEN=hf_abcdefghijklmnop",
        "postgres://u:p@h/db",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
    ])
    @pytest.mark.xfail(strict=True, reason="not covered by SECRET_PATTERNS")
    def test_known_misses(self, text):
        assert contains_secret(text)




class TestRelevanceHeuristics:
    """Verify cheap pre-filter catches obvious matches and rejects non-matches."""

    SKILL_TEXT = (
        "Sort any batch of text (messages, notes, emails, transcripts) "
        "into topics. Works with natural language. Detects topics automatically "
        "if none provided. Supports categorization of content by theme."
    )

    def test_matches_skill_name_keyword(self):
        assert _is_relevant_to_skill(
            "categorize these messages", "tim-categorize", self.SKILL_TEXT
        )

    def test_matches_skill_content_keywords(self):
        assert _is_relevant_to_skill(
            "sort these transcripts into topics for me",
            "tim-categorize",
            self.SKILL_TEXT,
        )

    def test_rejects_unrelated(self):
        assert not _is_relevant_to_skill(
            "deploy the app to production",
            "tim-categorize",
            self.SKILL_TEXT,
        )

    def test_short_skill_name_words_ignored(self):
        # Words <= 3 chars from skill name shouldn't trigger false matches
        assert not _is_relevant_to_skill(
            "run the test suite", "tim-tdd", "Test driven development enforcement"
        )

    def test_single_keyword_not_enough(self):
        # Requires >= 2 keyword matches from skill text
        assert not _is_relevant_to_skill(
            "send an email to the team",
            "tim-categorize",
            self.SKILL_TEXT,
        )




class TestScoringJsonParser:
    """Verify _parse_scoring_json handles various LLM output formats."""

    def test_clean_json(self):
        result = parse_scoring_json('{"relevant": true, "difficulty": "easy"}')
        assert result["relevant"] is True

    def test_json_in_markdown(self):
        text = 'Here is my assessment:\n```json\n{"relevant": false}\n```'
        result = parse_scoring_json(text)
        assert result is not None
        assert result["relevant"] is False

    def test_json_with_surrounding_text(self):
        text = 'I think this is relevant. {"relevant": true, "category": "sorting"} That is my answer.'
        result = parse_scoring_json(text)
        assert result["category"] == "sorting"

    def test_no_json_returns_none(self):
        assert parse_scoring_json("This is just plain text with no JSON") is None

    def test_malformed_json_returns_none(self):
        assert parse_scoring_json("{broken json: ???}") is None

    def test_direct_parse_fast_path(self):
        """Clean JSON should be parsed directly without regex fallback."""
        result = parse_scoring_json('{"relevant": true, "nested": {"key": "val"}}')
        assert result is not None
        assert result["relevant"] is True
        # Nested objects work via direct parse but would fail regex
        assert result["nested"]["key"] == "val"

    def test_non_dict_json_returns_none(self):
        """A JSON array or string should return None (we need a dict)."""
        assert parse_scoring_json('[1, 2, 3]') is None
        assert parse_scoring_json('"just a string"') is None

    def test_nested_braces_in_values(self):
        """JSON with braces inside string values must parse correctly."""
        text = 'Here: {"relevant": true, "expected_behavior": "handle {edge} cases"}'
        result = parse_scoring_json(text)
        assert result is not None
        assert result["relevant"] is True
        assert "{edge}" in result["expected_behavior"]

    def test_empty_string_returns_none(self):
        assert parse_scoring_json("") is None




class TestClaudeCodeImporter:
    def test_parses_history_jsonl(self, tmp_path):
        history = tmp_path / "history.jsonl"
        history.write_text(
            json.dumps({"display": "sort my slack messages by topic", "timestamp": 1700000000000, "project": "/test", "sessionId": "abc"}) + "\n"
            + json.dumps({"display": "yes go", "timestamp": 1700000001000, "project": "/test", "sessionId": "abc"}) + "\n"
            + json.dumps({"display": "here is sk-ant-api03-SECRETKEY123456789012345678 the key", "timestamp": 1700000002000, "project": "/test", "sessionId": "abc"}) + "\n"
        )

        with patch.object(ClaudeCodeImporter, "HISTORY_PATH", history):
            messages = ClaudeCodeImporter.extract_messages()

        # Second message is too short, third contains a secret.
        assert len(messages) == 1
        assert messages[0]["task_input"] == "sort my slack messages by topic"
        assert messages[0]["source"] == "claude-code"
        assert messages[0]["project"] == "/test"

    def test_handles_missing_file(self, tmp_path):
        with patch.object(ClaudeCodeImporter, "HISTORY_PATH", tmp_path / "nonexistent.jsonl"):
            messages = ClaudeCodeImporter.extract_messages()
        assert messages == []

    def test_respects_limit(self, tmp_path):
        history = tmp_path / "history.jsonl"
        lines = [
            json.dumps({"display": f"message number {i} with enough length to pass", "timestamp": i, "project": "/test", "sessionId": "s"})
            for i in range(100)
        ]
        history.write_text("\n".join(lines) + "\n")

        with patch.object(ClaudeCodeImporter, "HISTORY_PATH", history):
            messages = ClaudeCodeImporter.extract_messages(limit=5)

        assert len(messages) == 5

    def test_skips_malformed_json_lines(self, tmp_path):
        history = tmp_path / "history.jsonl"
        history.write_text(
            "this is not json\n"
            + json.dumps({"display": "valid message with sufficient length", "timestamp": 1, "project": "/test", "sessionId": "s"}) + "\n"
            + "{broken\n"
        )

        with patch.object(ClaudeCodeImporter, "HISTORY_PATH", history):
            messages = ClaudeCodeImporter.extract_messages()

        assert len(messages) == 1

    def test_skips_empty_lines(self, tmp_path):
        history = tmp_path / "history.jsonl"
        history.write_text(
            "\n\n"
            + json.dumps({"display": "valid message with enough length", "timestamp": 1, "project": "/test", "sessionId": "s"}) + "\n"
            + "\n"
        )

        with patch.object(ClaudeCodeImporter, "HISTORY_PATH", history):
            messages = ClaudeCodeImporter.extract_messages()

        assert len(messages) == 1




class TestCopilotImporter:
    def test_parses_events_jsonl(self, tmp_path):
        session_dir = tmp_path / "session-state" / "test-session-1"
        session_dir.mkdir(parents=True)
        (session_dir / "workspace.yaml").write_text("id: test-session-1\ncwd: /Users/test/project\n")

        events = [
            {"type": "session.start", "data": {"sessionId": "test-session-1"}},
            {"type": "user.message", "data": {"content": "sort these emails into categories for the team"}},
            {"type": "assistant.message", "data": {"content": "I'll categorize your emails into the following topics..."}},
            {"type": "user.message", "data": {"content": "now do the second batch"}},
            {"type": "assistant.message", "data": {"content": "Here are the categories for batch 2..."}},
        ]
        (session_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n"
        )

        with patch.object(CopilotImporter, "SESSION_DIR", tmp_path / "session-state"):
            messages = CopilotImporter.extract_messages()

        assert len(messages) == 2
        assert messages[0]["task_input"] == "sort these emails into categories for the team"
        assert messages[0]["assistant_response"] == "I'll categorize your emails into the following topics..."
        assert messages[0]["source"] == "copilot"
        assert messages[0]["project"] == "/Users/test/project"

    def test_filters_secrets_from_copilot(self, tmp_path):
        session_dir = tmp_path / "session-state" / "test-session-2"
        session_dir.mkdir(parents=True)
        (session_dir / "workspace.yaml").write_text("id: test-2\ncwd: /test\n")

        events = [
            {"type": "user.message", "data": {"content": "here is my key sk-ant-api03-SECRET123456789012345678901234"}},
            {"type": "assistant.message", "data": {"content": "I see your API key"}},
        ]
        (session_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n"
        )

        with patch.object(CopilotImporter, "SESSION_DIR", tmp_path / "session-state"):
            messages = CopilotImporter.extract_messages()

        assert len(messages) == 0

    def test_handles_missing_dir(self, tmp_path):
        with patch.object(CopilotImporter, "SESSION_DIR", tmp_path / "nonexistent"):
            messages = CopilotImporter.extract_messages()
        assert messages == []

    def test_unpaired_user_message_dropped(self, tmp_path):
        """A user message with no following assistant response is dropped."""
        session_dir = tmp_path / "session-state" / "s1"
        session_dir.mkdir(parents=True)
        (session_dir / "workspace.yaml").write_text("cwd: /test\n")

        events = [
            {"type": "user.message", "data": {"content": "hello this is a long enough message"}},
        ]
        (session_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n"
        )

        with patch.object(CopilotImporter, "SESSION_DIR", tmp_path / "session-state"):
            messages = CopilotImporter.extract_messages()

        assert len(messages) == 0

    def test_multiline_assistant_response(self, tmp_path):
        """Multiple assistant.message events concatenate into one response."""
        session_dir = tmp_path / "session-state" / "s1"
        session_dir.mkdir(parents=True)
        (session_dir / "workspace.yaml").write_text("cwd: /test\n")

        events = [
            {"type": "user.message", "data": {"content": "explain this code in detail please"}},
            {"type": "assistant.message", "data": {"content": "First, the function validates input."}},
            {"type": "assistant.message", "data": {"content": "Then it processes the data in chunks."}},
        ]
        (session_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n"
        )

        with patch.object(CopilotImporter, "SESSION_DIR", tmp_path / "session-state"):
            messages = CopilotImporter.extract_messages()

        assert len(messages) == 1
        assert "\n" in messages[0]["assistant_response"]
        assert "First" in messages[0]["assistant_response"]
        assert "chunks" in messages[0]["assistant_response"]

    def test_empty_events_file(self, tmp_path):
        session_dir = tmp_path / "session-state" / "s1"
        session_dir.mkdir(parents=True)
        (session_dir / "workspace.yaml").write_text("cwd: /test\n")
        (session_dir / "events.jsonl").write_text("")

        with patch.object(CopilotImporter, "SESSION_DIR", tmp_path / "session-state"):
            messages = CopilotImporter.extract_messages()

        assert messages == []


class TestCopilotHelpers:
    def test_read_workspace_with_cwd(self, tmp_path):
        ws = tmp_path / "workspace.yaml"
        ws.write_text("id: s1\ncwd: /Users/dev/myproject\nother: stuff\n")
        assert _read_copilot_workspace(ws) == "/Users/dev/myproject"

    def test_read_workspace_missing_file(self, tmp_path):
        assert _read_copilot_workspace(tmp_path / "nope.yaml") == ""

    def test_read_workspace_no_cwd(self, tmp_path):
        ws = tmp_path / "workspace.yaml"
        ws.write_text("id: s1\nother: stuff\n")
        assert _read_copilot_workspace(ws) == ""

    def test_parse_copilot_events_malformed_json(self, tmp_path):
        events_path = tmp_path / "events.jsonl"
        events_path.write_text(
            "not json\n"
            + json.dumps({"type": "user.message", "data": {"content": "hello this is a message"}}) + "\n"
            + json.dumps({"type": "assistant.message", "data": {"content": "hi there"}}) + "\n"
        )
        pairs = _parse_copilot_events(events_path, "s1", "/test")
        assert len(pairs) == 1

    def test_parse_copilot_events_file_not_found(self, tmp_path):
        """Outer try-catch: file doesn't exist -> returns empty list, doesn't crash."""
        pairs = _parse_copilot_events(tmp_path / "nope.jsonl", "s1", "/test")
        assert pairs == []

    def test_parse_copilot_events_permission_error(self, tmp_path):
        """Outer try-catch: unreadable file -> returns empty list, doesn't crash."""
        events_path = tmp_path / "events.jsonl"
        events_path.write_text("data")
        events_path.chmod(0o000)
        try:
            pairs = _parse_copilot_events(events_path, "s1", "/test")
            assert pairs == []
        finally:
            events_path.chmod(0o644)  # Restore for cleanup




class TestHermesSessionImporter:
    def test_parses_session_json(self, tmp_path):
        session = {
            "session_id": "test-session",
            "messages": [
                {"role": "user", "content": "Fix the bug in auth.py"},
                {"role": "assistant", "content": None, "tool_calls": [{"name": "read_file"}]},
                {"role": "tool", "content": "file contents here"},
                {"role": "assistant", "content": "I found the issue and fixed it."},
                {"role": "user", "content": "Now run the tests"},
                {"role": "assistant", "content": "All 42 tests passed."},
            ],
        }
        (tmp_path / "session_001.json").write_text(json.dumps(session))

        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            msgs = HermesSessionImporter.extract_messages()

        assert len(msgs) == 2
        assert msgs[0]["task_input"] == "Fix the bug in auth.py"
        assert msgs[0]["assistant_response"] == "I found the issue and fixed it."
        assert msgs[0]["source"] == "hermes"
        assert msgs[1]["task_input"] == "Now run the tests"
        assert msgs[1]["assistant_response"] == "All 42 tests passed."

    def test_skips_short_messages(self, tmp_path):
        session = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        }
        (tmp_path / "s.json").write_text(json.dumps(session))

        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            msgs = HermesSessionImporter.extract_messages()
        assert len(msgs) == 0

    def test_filters_secrets(self, tmp_path):
        session = {
            "messages": [
                {"role": "user", "content": "Set ANTHROPIC_API_KEY=sk-ant-api03-xyz in the env"},
                {"role": "assistant", "content": "Done."},
            ],
        }
        (tmp_path / "s.json").write_text(json.dumps(session))

        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            msgs = HermesSessionImporter.extract_messages()
        assert len(msgs) == 0

    def test_handles_missing_dir(self, tmp_path):
        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path / "nonexistent"):
            msgs = HermesSessionImporter.extract_messages()
        assert msgs == []

    def test_handles_malformed_json(self, tmp_path):
        (tmp_path / "bad.json").write_text("{not valid json")

        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            msgs = HermesSessionImporter.extract_messages()
        assert msgs == []

    def test_handles_no_assistant_response(self, tmp_path):
        session = {
            "messages": [
                {"role": "user", "content": "Do something interesting please"},
            ],
        }
        (tmp_path / "s.json").write_text(json.dumps(session))

        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            msgs = HermesSessionImporter.extract_messages()
        assert len(msgs) == 1
        assert msgs[0]["assistant_response"] == ""

    def test_respects_limit(self, tmp_path):
        session = {
            "messages": [
                {"role": "user", "content": f"Message number {i} with enough text"} for i in range(10)
            ],
        }
        (tmp_path / "s.json").write_text(json.dumps(session))

        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            msgs = HermesSessionImporter.extract_messages(limit=3)
        assert len(msgs) == 3


class TestIterHermesSessions:
    """The shared session iterator that both skill-path and tool-path miners use."""

    def test_yields_session_id_and_messages(self, tmp_path):
        session = {
            "session_id": "abc-123",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
        }
        (tmp_path / "s.json").write_text(json.dumps(session))

        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            results = list(iter_hermes_sessions())

        assert results == [("abc-123", session["messages"])]

    def test_json_sessions_strip_the_model_switch_note(self, tmp_path):
        note = "[Note: model was just switched from a to b]"
        (tmp_path / "s.json").write_text(json.dumps({
            "session_id": "s",
            "messages": [
                {"role": "user", "content": f"{note}\n\nFind the config loader"},
                {"role": "assistant", "content": f"{note} kept"},
            ],
        }))
        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            [(_, msgs)] = list(iter_hermes_sessions())
        assert msgs[0]["content"] == "Find the config loader"
        assert msgs[1]["content"] == f"{note} kept"

    def test_skips_malformed_json(self, tmp_path):
        (tmp_path / "bad.json").write_text("{not valid")
        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            assert list(iter_hermes_sessions()) == []

    def test_skips_sessions_without_messages(self, tmp_path):
        (tmp_path / "empty.json").write_text(json.dumps({"session_id": "x"}))
        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            assert list(iter_hermes_sessions()) == []

    def test_falls_back_to_filename_stem_when_session_id_missing(self, tmp_path):
        (tmp_path / "session_42.json").write_text(json.dumps({
            "messages": [{"role": "user", "content": "Anything"}],
        }))
        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            results = list(iter_hermes_sessions())
        assert results[0][0] == "session_42"

    def test_returns_empty_when_dir_missing(self, tmp_path):
        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path / "nope"):
            assert list(iter_hermes_sessions()) == []

    def test_orders_newest_first_by_mtime(self, tmp_path):
        older = tmp_path / "old.json"
        newer = tmp_path / "new.json"
        older.write_text(json.dumps({
            "session_id": "old",
            "messages": [{"role": "user", "content": "older message"}],
        }))
        newer.write_text(json.dumps({
            "session_id": "new",
            "messages": [{"role": "user", "content": "newer message"}],
        }))
        # Backdate `older` so mtime ordering is unambiguous regardless of write order.
        os.utime(older, (1000, 1000))
        os.utime(newer, (2000, 2000))

        with patch.object(HermesSessionImporter, "SESSION_DIR", tmp_path):
            results = list(iter_hermes_sessions())

        assert [sid for sid, _ in results] == ["new", "old"]


def legacy_warning() -> str:
    return (
        f"Hermes legacy session files in {HermesSessionImporter.session_dir()} carry no "
        "lineage; compressed or branched conversations may straddle the train/holdout split"
    )


@pytest.fixture(autouse=True)
def _isolate_hermes_home(tmp_path, monkeypatch):
    """Pin ``HOME``, ``SESSION_DIR`` and ``STATE_DB`` inside ``tmp_path``.

    Unassigned paths resolve the Hermes home at call time, so the fixture pins them
    inside ``tmp_path`` to keep every test off the developer's Hermes history.
    """
    pin_hermes_home(tmp_path, monkeypatch)


class TestHermesHomeIsolation:
    def test_hermes_paths_are_pinned_inside_tmp_path(self, tmp_path):
        home = tmp_path / "home"
        assert Path.home() == home
        assert HermesSessionImporter.SESSION_DIR == home / ".hermes" / "sessions"
        assert HermesSessionImporter.STATE_DB == home / ".hermes" / "state.db"

    def test_populated_home_outside_tmp_path_is_not_read(self, tmp_path, tmp_path_factory, monkeypatch):
        decoy = tmp_path_factory.mktemp("decoy_home")
        assert not decoy.is_relative_to(tmp_path)
        populate_hermes_home(decoy)
        monkeypatch.setenv("HOME", str(decoy))
        assert list(iter_hermes_sessions()) == []
        assert HermesSessionImporter.extract_messages() == []


class TestIterHermesSessionsFromDb:
    """state.db is the canonical store; iter_hermes_sessions reads it first."""

    def test_pairs_user_assistant_from_db(self, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("s1", "cli", 1.0, [
                {"role": "user", "content": "Refactor the auth module please"},
                {"role": "assistant", "content": "Done — extracted a helper."},
            ]),
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        msgs = HermesSessionImporter.extract_messages()
        assert len(msgs) == 1
        assert msgs[0]["source"] == "hermes"
        assert msgs[0]["task_input"] == "Refactor the auth module please"
        assert msgs[0]["assistant_response"] == "Done — extracted a helper."
        assert msgs[0]["session_id"] == "s1"

    def test_mines_all_sessions_source_agnostic(self, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("s1", "cli", 1.0, [
                {"role": "user", "content": "First task with enough length"},
                {"role": "assistant", "content": "First answer."},
            ]),
            ("s2", "cli", 2.0, [
                {"role": "user", "content": "Second task with enough length"},
                {"role": "assistant", "content": "Second answer."},
            ]),
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        tasks = {m["task_input"] for m in HermesSessionImporter.extract_messages()}
        assert tasks == {"First task with enough length", "Second task with enough length"}

    def test_strips_model_switch_note_prefix(self, tmp_path, monkeypatch):
        note = ("[Note: model was just switched from openai/gpt-5.4 to claude-opus-4-7 "
                "via Anthropic. Adjust your self-identification accordingly.]")
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("s1", "cli", 1.0, [
                {"role": "user", "content": f"{note}\n\nPlease summarize the changelog"},
                {"role": "assistant", "content": "Here is the summary."},
            ]),
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        msgs = HermesSessionImporter.extract_messages()
        assert len(msgs) == 1
        # Note stripped, genuine instruction kept (NOT dropped).
        assert msgs[0]["task_input"] == "Please summarize the changelog"

    def test_note_only_message_is_dropped(self, tmp_path, monkeypatch):
        note = ("[Note: model was just switched from a to b via c. "
                "Adjust your self-identification accordingly.]")
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("s1", "cli", 1.0, [
                {"role": "user", "content": note},  # nothing real after stripping
                {"role": "assistant", "content": "ok"},
            ]),
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        assert HermesSessionImporter.extract_messages() == []

    def test_tool_calls_decoded_as_list(self, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("s1", "cli", 1.0, [
                {"role": "user", "content": "Find the config file for me"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"function": {"name": "search_files"}}]},
            ]),
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        _, msg_list = list(iter_hermes_sessions())[0]
        tc = [m["tool_calls"] for m in msg_list if m["role"] == "assistant"][0]
        assert isinstance(tc, list) and tc[0]["function"]["name"] == "search_files"

    def test_malformed_tool_calls_become_none(self, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("s1", "cli", 1.0, [
                {"role": "user", "content": "Do the thing with enough length"},
                {"role": "assistant", "content": "x", "tool_calls_raw": "{not json"},
            ]),
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        _, msg_list = list(iter_hermes_sessions())[0]
        assert [m["tool_calls"] for m in msg_list if m["role"] == "assistant"] == [None]

    @pytest.mark.parametrize("raw", ["{}", '"str"', "5"])
    def test_non_list_tool_calls_become_none(self, raw, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("s1", "cli", 1.0, [
                {"role": "user", "content": "Do the thing with enough length"},
                {"role": "assistant", "content": "x", "tool_calls_raw": raw},
            ]),
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        _, msg_list = list(iter_hermes_sessions())[0]
        assert [m["tool_calls"] for m in msg_list if m["role"] == "assistant"] == [None]

    def test_non_text_content_rows_are_skipped(self, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [
            ("blob", "cli", 2.0, [
                {"role": "user", "content": b"\x00\xffbinary prompt"},
                {"role": "user", "content": "Summarize the release notes please"},
                {"role": "assistant", "content": None,
                 "tool_calls": [{"function": {"name": "read_file"}}]},
            ]),
            ("good", "cli", 1.0, MINEABLE_TURNS),
        ])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        sessions = dict(iter_hermes_sessions())
        assert sessions["blob"] == [
            {"role": "user", "content": "Summarize the release notes please", "tool_calls": None},
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "read_file"}}]},
        ]
        assert [m["content"] for m in sessions["good"]] == [m["content"] for m in MINEABLE_TURNS]


_ENVELOPE = HERMES_CONTENT_JSON_PREFIX
_USER_A = "Please summarise the open issues list"
_USER_C = "Thanks, that is everything for today"


def _envelope_session(user_b: str, *, with_reply_a: bool) -> list[dict]:
    turns = [{"role": "user", "content": _USER_A}]
    if with_reply_a:
        turns.append({"role": "assistant", "content": "reply A"})
    turns += [
        {"role": "user", "content": user_b},
        {
            "role": "assistant",
            "content": "reply B",
            "tool_calls": [{"function": {"name": "search_files"}}],
        },
        {"role": "user", "content": _USER_C},
    ]
    return turns


def _mined_pairs(tmp_path, monkeypatch, turns: list[dict]) -> list[tuple[str, str]]:
    db = tmp_path / "state.db"
    make_hermes_state_db(db, [("s1", "cli", 1.0, turns)])
    monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
    return [
        (m["task_input"], m["assistant_response"])
        for m in HermesSessionImporter.extract_messages()
    ]


class TestHermesContentEnvelope:
    def test_envelope_text_is_mined_without_the_tag(self, tmp_path, monkeypatch):
        parts = [{"type": "text", "text": "Compare the two deployment options"}]
        image = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
        mined = _mined_pairs(tmp_path, monkeypatch, [
            {"role": "user", "content": _ENVELOPE + json.dumps(parts)},
            {"role": "assistant", "content": "Option two is cheaper."},
            {"role": "user", "content": _ENVELOPE + json.dumps(image)},
            {"role": "assistant", "content": "A rising trend."},
        ])
        assert mined == [("Compare the two deployment options", "Option two is cheaper.")]
        assert all("\x00" not in task and "base64" not in task for task, _ in mined)

    def test_image_turn_is_not_mined(self, tmp_path, monkeypatch):
        parts = [
            {"type": "text", "text": "What does this chart show?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]
        mined = _mined_pairs(tmp_path, monkeypatch, [
            {"role": "user", "content": _ENVELOPE + json.dumps(parts)},
            {"role": "assistant", "content": "A rising trend."},
        ])
        assert mined == []

    def test_model_switch_note_is_stripped_after_decode(self, tmp_path, monkeypatch):
        text = "[Note: model was just switched from a to b]\n\nList the failing tests now"
        mined = _mined_pairs(tmp_path, monkeypatch, [
            {"role": "user", "content": _ENVELOPE + json.dumps([{"type": "text", "text": text}])},
            {"role": "assistant", "content": "Three tests fail."},
        ])
        assert mined == [("List the failing tests now", "Three tests fail.")]

    def test_assistant_envelope_keeps_tool_calls(self, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        parts = [{"type": "output_text", "text": "Searched the tree."}]
        make_hermes_state_db(db, [("s1", "cli", 1.0, [
            {"role": "user", "content": "Find every TODO comment in the source tree"},
            {
                "role": "assistant",
                "content": _ENVELOPE + json.dumps(parts),
                "tool_calls": [{"function": {"name": "search_files"}}],
            },
        ])])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        (_, _, msgs), = external_importers.iter_hermes_session_lineages()
        assistant = msgs[1]
        assert assistant["content"] == "Searched the tree."
        assert assistant["tool_calls"] == [{"function": {"name": "search_files"}}]

    def test_legacy_list_content_is_projected(self, tmp_path):
        session_dir = HermesSessionImporter.SESSION_DIR
        session_dir.mkdir(parents=True)
        (session_dir / "s.json").write_text(json.dumps({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "Explain the retry policy"}]},
            {"role": "assistant", "content": "It backs off twice."},
            {"role": "user", "content": [
                {"type": "text", "text": "And what about this screenshot"},
                {"type": "image_url", "image_url": {"url": "x"}},
            ]},
            {"role": "assistant", "content": "It shows a timeout."},
        ]}))
        mined = [
            (m["task_input"], m["assistant_response"])
            for m in HermesSessionImporter.extract_messages()
        ]
        assert mined == [("Explain the retry policy", "It backs off twice.")]

    def test_approved_fixture_keeps_a_response_and_b_boundary(self, tmp_path, monkeypatch):
        turns = _envelope_session(_ENVELOPE + "{not json", with_reply_a=True)
        assert _mined_pairs(tmp_path, monkeypatch, turns) == [
            (_USER_A, "reply A"),
            (_USER_C, ""),
        ]

    def test_malformed_envelope_row_stays_a_boundary(self, tmp_path, monkeypatch):
        turns = _envelope_session(_ENVELOPE + "{not json", with_reply_a=False)
        assert _mined_pairs(tmp_path, monkeypatch, turns) == [
            (_USER_A, ""),
            (_USER_C, ""),
        ]

    def test_malformed_part_row_stays_a_boundary(self, tmp_path, monkeypatch):
        turns = _envelope_session(_ENVELOPE + json.dumps([{"type": "text"}]), with_reply_a=False)
        assert _mined_pairs(tmp_path, monkeypatch, turns) == [
            (_USER_A, ""),
            (_USER_C, ""),
        ]


class TestStateDbBoundary:
    @pytest.mark.parametrize("kind", UNREADABLE_KINDS)
    def test_unreadable_db_mines_nothing_and_warns_once(self, kind, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(external_importers, "_STATE_DB_BUSY_TIMEOUT_S", 0.05)
        write_legacy_session(HermesSessionImporter.session_dir(), "legacy-should-not-be-read")
        with state_db_of_kind(kind, tmp_path) as db, caplog.at_level(logging.WARNING):
            monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
            assert call_with_deadline(5, HermesSessionImporter.extract_messages) == []
            expected = expected_unusable_warning(kind, db, HermesSessionImporter.session_dir())
        assert importer_warnings(caplog) == [expected]

    @pytest.mark.parametrize("exc, busy", [
        (sqlite3.OperationalError("database is locked"), True),
        (sqlite3.OperationalError("database table is locked"), True),
        (sqlite3.OperationalError("the database is busy"), True),
        (sqlite3.OperationalError("no such table: sessions"), False),
        (sqlite3.DatabaseError("database is locked"), False),
    ])
    def test_busy_hint_falls_back_to_the_message(self, exc, busy):
        """Hand-built errors carry no ``sqlite_errorcode``, as every error does on Python 3.10."""
        suffix = external_importers._unusable_db_suffix("unreadable", exc)
        assert suffix.endswith(BUSY_HINT) is busy

    @pytest.mark.parametrize("kind", ["directory", FIFO_KIND])
    def test_non_regular_file_is_never_opened_by_sqlite(
        self, kind, tmp_path, monkeypatch, caplog
    ):
        def refuse(*args, **kwargs):
            pytest.fail("sqlite3.connect was called on a non-regular file")

        with state_db_of_kind(kind, tmp_path) as db, caplog.at_level(logging.WARNING):
            monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
            monkeypatch.setattr(external_importers.sqlite3, "connect", refuse)
            assert call_with_deadline(5, HermesSessionImporter.extract_messages) == []
        assert importer_warnings(caplog) == [
            f"Hermes state.db at {db} is unreadable, so no Hermes sessions were mined; "
            f"legacy session files in {HermesSessionImporter.session_dir()} were not read: "
            "OSError: not a regular file"
        ]

    @pytest.mark.parametrize("kind", EMPTY_KINDS)
    def test_empty_db_mines_nothing_and_warns_once(self, kind, tmp_path, monkeypatch, caplog):
        write_legacy_session(HermesSessionImporter.session_dir(), "legacy-should-not-be-read")
        with state_db_of_kind(kind, tmp_path) as db, caplog.at_level(logging.WARNING):
            monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
            assert HermesSessionImporter.extract_messages() == []
            expected = expected_unusable_warning(kind, db, HermesSessionImporter.session_dir())
        assert expected.endswith("were not read (move state.db aside to mine legacy session files)")
        assert importer_warnings(caplog) == [expected]

    def test_sessions_without_messages_beside_a_valid_session(self, tmp_path, monkeypatch, caplog):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, [("bare", "cli", 2.0, []), ("s1", "cli", 1.0, MINEABLE_TURNS)])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        status, sessions, cause = external_importers._read_hermes_state_db(db)
        assert (status, [sid for sid, _, _ in sessions], cause) == ("ok", ["s1"], None)
        with caplog.at_level(logging.WARNING):
            assert [sid for sid, _ in iter_hermes_sessions()] == ["s1"]
        assert importer_warnings(caplog) == []

    def test_valid_symlink_is_read(self, tmp_path, monkeypatch, caplog):
        with state_db_of_kind("valid_symlink", tmp_path) as db, caplog.at_level(logging.WARNING):
            monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
            ids = [m["session_id"] for m in HermesSessionImporter.extract_messages()]
        assert ids == ["s1"]
        assert importer_warnings(caplog) == []

    def test_wal_db_with_an_open_writer_is_read(self, tmp_path, monkeypatch, caplog):
        with state_db_of_kind("wal_concurrent_writer", tmp_path) as db, \
                caplog.at_level(logging.WARNING):
            assert WAL_ONLY_SESSION.encode() not in db.read_bytes()
            assert WAL_ONLY_SESSION.encode() in Path(f"{db}-wal").read_bytes()
            status, sessions, cause = call_with_deadline(
                5, lambda: external_importers._read_hermes_state_db(db)
            )
        assert (status, cause) == ("ok", None)
        assert [sid for sid, _, _ in sessions] == [WAL_ONLY_SESSION, "s1"]
        assert importer_warnings(caplog) == []

    @pytest.mark.parametrize("kind", ["missing", "parent_is_file"])
    def test_absent_db_reads_legacy_with_only_the_lineage_warning(
        self, kind, tmp_path, monkeypatch, caplog
    ):
        write_legacy_session(HermesSessionImporter.session_dir(), "legacy-should-not-be-read")
        if kind == "missing":
            db = tmp_path / "nowhere" / "state.db"
        else:
            (tmp_path / "afile").write_text("x")
            db = tmp_path / "afile" / "state.db"
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        with caplog.at_level(logging.WARNING):
            ids = [m["session_id"] for m in HermesSessionImporter.extract_messages()]
        assert ids == ["legacy-should-not-be-read"]
        assert importer_warnings(caplog) == [legacy_warning()]

    @pytest.mark.parametrize("name", ["a b", "q?x", "h#x", "p%20x", "ünï"])
    def test_special_character_paths_open_read_only(self, name, tmp_path, monkeypatch):
        db = tmp_path / name / "state.db"
        make_hermes_state_db(db, [("s1", "cli", 1.0, MINEABLE_TURNS)])
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        assert [m["session_id"] for m in HermesSessionImporter.extract_messages()] == ["s1"]
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["home", name])

    def test_relative_state_db_path(self, tmp_path, monkeypatch):
        make_hermes_state_db(tmp_path / "rel" / "state.db", [("s1", "cli", 1.0, MINEABLE_TURNS)])
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", Path("rel/state.db"))
        assert [m["session_id"] for m in HermesSessionImporter.extract_messages()] == ["s1"]


class TestSkillNameMatching:
    """Verify that short skill names match via exact full-name check."""

    def test_short_skill_name_matches_exact(self):
        assert _is_relevant_to_skill(
            "configure the mcp server settings",
            "mcp",
            "Model Context Protocol server management",
        )

    def test_short_skill_name_tdd(self):
        assert _is_relevant_to_skill(
            "set up tdd workflow for the project",
            "tdd",
            "Test driven development enforcement",
        )

    def test_hyphenated_skill_name_matches(self):
        assert _is_relevant_to_skill(
            "I need to do a code review on this PR",
            "code-review",
            "Review pull requests and provide feedback",
        )




class TestRelevanceFilter:
    """Test RelevanceFilter with mocked LLM calls."""

    @pytest.fixture
    def mock_dspy(self):
        """Mock dspy.LM and dspy.context to avoid real LLM calls."""
        with patch("evolution.core.external_importers.dspy") as mock:
            mock.context.return_value.__enter__ = MagicMock(return_value=None)
            mock.context.return_value.__exit__ = MagicMock(return_value=False)
            yield mock

    def test_resolves_once_and_prints_the_model_it_uses(self, mock_dspy):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = None
        rf.seed = 42
        rf.scorer = MagicMock(return_value=SimpleNamespace(
            scoring='{"relevant": true, "expected_behavior": "group", "difficulty": "easy", "category": "sorting"}'
        ))
        buf = io.StringIO()
        resolve = MagicMock(return_value=ResolvedLM("openai/m1", {}, "hermes-config:openai"))
        inst = MagicMock()
        with patch("evolution.core.external_importers.resolve_default_lm", resolve), \
             patch("evolution.core.external_importers.instantiate_lm", inst), \
             patch("evolution.core.external_importers.console", Console(file=buf)):
            rf.filter_and_score(
                [{"task_input": "sort these messages by topic", "source": "claude-code"}],
                "categorize", "Sort text into topics. Categorize content.", max_examples=10,
            )

        resolve.assert_called_once_with(role="judge", explicit_model=None)
        assert inst.call_args.args[0] is resolve.return_value
        assert "Relevance model: openai/m1 (hermes-config:openai)" in buf.getvalue()

    def test_relevant_messages_become_examples(self, mock_dspy):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock()
        rf.scorer.return_value = SimpleNamespace(
            scoring='{"relevant": true, "expected_behavior": "group by topic", "difficulty": "easy", "category": "sorting"}'
        )

        messages = [
            {"task_input": "sort these messages by topic", "source": "claude-code"},
            {"task_input": "categorize my emails please", "source": "copilot", "assistant_response": "Sure!"},
        ]

        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10)

        assert len(examples) == 2
        inputs = {ex.task_input for ex in examples}
        assert "sort these messages by topic" in inputs
        assert "categorize my emails please" in inputs
        for ex in examples:
            assert ex.expected_behavior == "group by topic"
            assert ex.difficulty == "easy"

    def test_irrelevant_messages_filtered_out(self, mock_dspy):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock()
        rf.scorer.return_value = SimpleNamespace(
            scoring='{"relevant": false}'
        )

        messages = [
            {"task_input": "deploy the app to production", "source": "claude-code"},
        ]

        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics.", max_examples=10)
        assert len(examples) == 0

    def test_malformed_llm_output_counted_as_error(self, mock_dspy):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock()
        rf.scorer.return_value = SimpleNamespace(scoring="I cannot determine relevance right now")

        messages = [
            {"task_input": "sort these messages by topic please", "source": "claude-code"},
        ]

        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics.", max_examples=10)
        assert len(examples) == 0

    def test_max_examples_cap_respected(self, mock_dspy):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock()
        rf.scorer.return_value = SimpleNamespace(
            scoring='{"relevant": true, "expected_behavior": "test", "difficulty": "easy", "category": "test"}'
        )

        messages = [
            {"task_input": f"categorize message number {i} into topics", "source": "claude-code"}
            for i in range(20)
        ]

        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics. Categorize content.", max_examples=3)
        assert len(examples) == 3

    @staticmethod
    def _score_with_factory(model: str, source: str):
        fake = MagicMock()
        factory = MagicMock(return_value=fake)
        resolved = ResolvedLM(model, {}, source, lm_factory=factory)
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = None
        rf.seed = 42
        rf.scorer = MagicMock(return_value=SimpleNamespace(
            scoring='{"relevant": true, "expected_behavior": "group by topic", "difficulty": "easy", "category": "sorting"}'
        ))
        messages = [{"task_input": "categorize my emails please", "source": "claude-code"}]
        with patch("evolution.core.external_importers.resolve_default_lm", return_value=resolved):
            examples = rf.filter_and_score(messages, "categorize", "Sort text into topics.", max_examples=10)
        return factory, fake, examples

    def test_codex_factory_is_used(self, mock_dspy):
        factory, fake, examples = self._score_with_factory(
            "openai/gpt-5-codex", "hermes-config:openai-codex(base_url=x)",
        )
        factory.assert_called_once_with()
        fake.copy.assert_called_once_with(max_tokens=16000)
        mock_dspy.LM.assert_not_called()
        assert [ex.task_input for ex in examples] == ["categorize my emails please"]

    def test_nous_factory_is_used(self, mock_dspy):
        factory, fake, examples = self._score_with_factory(
            "openai/Hermes-4-70B", "hermes-config:nous(base_url=x)",
        )
        factory.assert_called_once_with()
        fake.copy.assert_called_once_with(temperature=0.0, max_tokens=2000)
        mock_dspy.LM.assert_not_called()
        assert [ex.task_input for ex in examples] == ["categorize my emails please"]

    def test_scorer_exception_counted_as_error(self, mock_dspy):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock(side_effect=RuntimeError("API timeout"))

        messages = [
            {"task_input": "sort these messages by topic please", "source": "claude-code"},
        ]

        # Should not raise — errors are caught and counted
        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics.", max_examples=10)
        assert len(examples) == 0

    def test_first_scorer_exception_is_logged_once(self, mock_dspy, caplog):
        class AuthenticationError(Exception):
            pass

        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"
        rf.scorer = MagicMock(side_effect=AuthenticationError("invalid api key"))
        messages = [
            {"task_input": f"sort these messages by topic please {i}", "source": "claude-code"}
            for i in range(3)
        ]

        with caplog.at_level("WARNING", logger="evolution.core.external_importers"):
            rf.filter_and_score(messages, "categorize", "Sort text into topics.", max_examples=10)

        assert rf.scorer.call_count == 3
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "AuthenticationError" in warnings[0]
        assert "invalid api key" in warnings[0]
        assert "sort these messages" not in warnings[0]


@pytest.mark.usefixtures("lm_seam")
def test_truncated_relevance_reply_dropped():
    """A relevant verdict that stopped at its output cap is a failed scoring,
    not an example; the complete reply after it is still kept."""
    resolved = resolved_lm(ScriptedReplies(
        reply("length", RELEVANCE_CONTENT), reply("stop", RELEVANCE_CONTENT),
    ))
    messages = [
        {"task_input": "sort these messages by topic", "source": "claude-code"},
        {"task_input": "categorize my emails please", "source": "claude-code"},
    ]
    buf = io.StringIO()
    with patch("evolution.core.external_importers.resolve_default_lm", return_value=resolved), \
         patch("evolution.core.external_importers.console", Console(file=buf, width=200)):
        examples = RelevanceFilter(model=None).filter_and_score(
            messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10,
        )

    assert len(examples) == 1
    assert examples[0].expected_behavior == "group by topic"
    assert "LLM scoring: 1/2 failed" in buf.getvalue()


@pytest.mark.usefixtures("lm_seam")
def test_unverified_relevance_reply_dropped():
    resolved = resolved_lm(reply("content_filter", RELEVANCE_CONTENT))
    buf = io.StringIO()
    with patch("evolution.core.external_importers.resolve_default_lm", return_value=resolved), \
         patch("evolution.core.external_importers.console", Console(file=buf, width=200)):
        examples = RelevanceFilter(model=None).filter_and_score(
            [{"task_input": "sort these messages by topic", "source": "claude-code"}],
            "categorize", "Sort text into topics.", max_examples=10,
        )

    assert examples == []
    assert "LLM scoring: 1/1 failed" in buf.getvalue()


def test_standalone_import_installs_the_lm_integrity_guard():
    """``python -m evolution.core.external_importers`` must refuse incomplete
    relevance replies, which needs the guard that feeds role scopes."""
    probe = (
        "import evolution.core.external_importers\n"
        "import evolution.core.lm_integrity as integrity\n"
        "from dspy.clients.lm import LM\n"
        "assert integrity._GUARD_INSTALLED\n"
        "assert getattr(LM._check_truncation, '_lm_integrity_patched', False)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr




class TestBuildDataset:
    """Test the main orchestration function."""

    def test_builds_dataset_with_splits(self, tmp_path):
        """Verify end-to-end: import -> filter -> split -> save."""
        mock_messages = [
            {"task_input": f"categorize batch {i} into topics", "source": "claude-code"}
            for i in range(10)
        ]

        mock_examples = [
            EvalExample(
                task_input=f"categorize batch {i} into topics",
                expected_behavior="group by topic",
                difficulty="easy",
                category="sorting",
                source="claude-code",
            )
            for i in range(10)
        ]

        output = tmp_path / "output"

        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=mock_messages), \
             patch.object(RelevanceFilter, "filter_and_score", return_value=mock_examples):
            dataset = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text into topics.",
                sources=["claude-code"],
                output_path=output,
                model="test-model",
                max_examples=10,
            )

        assert len(dataset.train) > 0
        assert len(dataset.val) > 0
        assert len(dataset.all_examples) == 10

        assert (output / "train.jsonl").exists()
        assert (output / "val.jsonl").exists()
        assert (output / "holdout.jsonl").exists()

    @pytest.mark.parametrize("hermes_messages, expect_hint", [
        ([], True),
        ([{"task_input": "categorize batch 0 into topics", "source": "hermes"}], False),
    ])
    def test_points_at_state_db_when_hermes_yields_nothing(
        self, hermes_messages, expect_hint, tmp_path, monkeypatch, capsys
    ):
        from rich.console import Console

        monkeypatch.setattr(external_importers, "console", Console(width=1000))
        with patch.object(HermesSessionImporter, "extract_messages", return_value=hermes_messages), \
             patch.object(RelevanceFilter, "filter_and_score", return_value=[]):
            build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text into topics.",
                sources=["hermes"],
                output_path=tmp_path / "output",
                model="test-model",
            )
        hint = (
            f"No Hermes messages were mined from {HermesSessionImporter.state_db()}; "
            "if it is unusable, the warning above names the cause."
        )
        assert (hint in capsys.readouterr().out) is expect_hint

    def test_no_state_db_hint_when_hermes_is_not_requested(self, tmp_path, monkeypatch, capsys):
        from rich.console import Console

        monkeypatch.setattr(external_importers, "console", Console(width=1000))
        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=[]):
            build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text into topics.",
                sources=["claude-code"],
                output_path=tmp_path / "output",
                model="test-model",
            )
        assert "state.db" not in capsys.readouterr().out

    def test_uses_configured_ratios_not_hardcoded_50_25(self, tmp_path):
        """Sessiondb path was hardcoded 50/25/25; must now match the synthetic
        path's normalized 0.5/0.40/0.50 → 36/29/36 of N=60. Locking this
        prevents the regression where someone tunes EvolutionConfig defaults
        and only the synthetic path picks it up.
        """
        from evolution.core.config import EvolutionConfig
        from evolution.core.dataset_builder import split_examples

        n = 60
        mock_messages = [
            {"task_input": f"categorize batch {i} into topics", "source": "claude-code"}
            for i in range(n)
        ]
        mock_examples = [
            EvalExample(
                task_input=f"categorize batch {i} into topics",
                expected_behavior="group by topic",
                difficulty="easy",
                category="sorting",
                source="claude-code",
            )
            for i in range(n)
        ]

        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=mock_messages), \
             patch.object(RelevanceFilter, "filter_and_score", return_value=mock_examples):
            sessiondb_ds = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text into topics.",
                sources=["claude-code"],
                output_path=tmp_path / "out",
                model="test-model",
                max_examples=n,
                seed=42,
            )

        # Compute the expected split via the same helper the function uses.
        cfg = EvolutionConfig()
        expected = split_examples(
            mock_examples, seed=42,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            holdout_ratio=cfg.holdout_ratio,
        )

        assert len(sessiondb_ds.train) == len(expected.train)
        assert len(sessiondb_ds.val) == len(expected.val)
        assert len(sessiondb_ds.holdout) == len(expected.holdout)
        # And confirm the new sizes are NOT the old hardcoded 50/25/25.
        assert (len(sessiondb_ds.train), len(sessiondb_ds.val)) != (30, 15)

    def test_no_messages_returns_empty_dataset(self, tmp_path):
        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=[]):
            dataset = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text into topics.",
                sources=["claude-code"],
                output_path=tmp_path / "out",
                model="test-model",
            )

        assert len(dataset.all_examples) == 0

    def test_no_relevant_examples_returns_empty_dataset(self, tmp_path):
        mock_messages = [{"task_input": "deploy the app", "source": "claude-code"}]

        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=mock_messages), \
             patch.object(RelevanceFilter, "filter_and_score", return_value=[]):
            dataset = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text into topics.",
                sources=["claude-code"],
                output_path=tmp_path / "out",
                model="test-model",
            )

        assert len(dataset.all_examples) == 0

    def test_multiple_sources(self, tmp_path):
        cc_msgs = [{"task_input": "sort from claude code session", "source": "claude-code"}]
        cp_msgs = [{"task_input": "sort from copilot session", "source": "copilot", "assistant_response": "ok"}]

        all_examples = [
            EvalExample(task_input="sort from claude code session", expected_behavior="test", source="claude-code"),
            EvalExample(task_input="sort from copilot session", expected_behavior="test", source="copilot"),
        ]

        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=cc_msgs), \
             patch.object(CopilotImporter, "extract_messages", return_value=cp_msgs), \
             patch.object(RelevanceFilter, "filter_and_score", return_value=all_examples):
            dataset = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text.",
                sources=["claude-code", "copilot"],
                output_path=tmp_path / "out",
                model="test-model",
            )

        sources = {ex.source for ex in dataset.all_examples}
        assert "claude-code" in sources
        assert "copilot" in sources

    def test_unknown_source_ignored(self, tmp_path):
        """An unrecognized source name is silently skipped."""
        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=[]):
            dataset = build_dataset_from_external(
                skill_name="test",
                skill_text="Test.",
                sources=["claude-code", "nonexistent-tool"],
                output_path=tmp_path / "out",
                model="test-model",
            )

        assert len(dataset.all_examples) == 0


def _drift_build(output: Path, *, seed: int = 42, accept: bool = False, n: int = 20, messages=None):
    if messages is None:
        messages = [{"task_input": f"p{i}", "source": "claude-code"} for i in range(n)]
    examples = [
        EvalExample(
            task_input=f"p{i}", expected_behavior="e", source="claude-code",
            split_group=f"claude-code:session:p{i}",
        )
        for i in range(n)
    ]
    with patch.object(ClaudeCodeImporter, "extract_messages", return_value=messages), \
         patch.object(RelevanceFilter, "filter_and_score", return_value=examples):
        return build_dataset_from_external(
            skill_name="categorize",
            skill_text="Sort text into topics.",
            sources=["claude-code"],
            output_path=output,
            model="test-model",
            max_examples=n,
            seed=seed,
            accept_split_drift=accept,
        )


def _split_bytes(output: Path) -> dict[str, bytes]:
    return {
        name: (output / name).read_bytes()
        for name in ("train.jsonl", "val.jsonl", "holdout.jsonl", SNAPSHOT_NAME)
    }


class TestBuildDatasetSplitDrift:
    def test_build_writes_snapshot(self, tmp_path):
        dataset = _drift_build(tmp_path / "out")

        snap = json.loads((tmp_path / "out" / SNAPSHOT_NAME).read_text())
        assert snap["miner"] == "skill"
        assert snap["sources"] == ["claude-code"]
        assert snap["seed"] == 42
        assert len(snap["prompts"]) == 20
        assert dataset.rebuild_drift["previous"] == "none"

    def test_resplit_raises_and_leaves_split_unchanged(self, tmp_path):
        output = tmp_path / "out"
        _drift_build(output, seed=42)
        before = _split_bytes(output)

        with pytest.raises(SplitDriftError) as exc:
            _drift_build(output, seed=7)

        assert exc.value.drift["seed_changed"] is True
        assert _split_bytes(output) == before

    def test_accepting_the_resplit_saves_it(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(external_importers, "console", Console(width=1000))
        output = tmp_path / "out"
        _drift_build(output, seed=42)

        dataset = _drift_build(output, seed=7, accept=True)

        assert dataset.rebuild_drift["accepted"] is True
        assert json.loads((output / SNAPSHOT_NAME).read_text())["seed"] == 7
        assert (
            "Accepted split drift: 11 recorded prompt(s) crossed the holdout boundary "
            "(holdout→train 6, holdout→val 3, train/val→holdout 2)"
        ) in capsys.readouterr().out

    def test_empty_build_writes_no_snapshot(self, tmp_path):
        fresh = tmp_path / "fresh"
        _drift_build(fresh, messages=[])
        assert not (fresh / SNAPSHOT_NAME).exists()

        output = tmp_path / "out"
        _drift_build(output)
        before = _split_bytes(output)
        dataset = _drift_build(output, seed=7, messages=[])

        assert dataset.all_examples == []
        assert _split_bytes(output) == before

    def test_cli_reports_split_drift_and_exits_1(self, tmp_path):
        drift = {
            "previous": "snapshot", "reason": None, "accepted": False,
            "recorded_prompts": 20, "recorded_holdout": 12, "holdout_kept": 3,
            "holdout_to_train": 6, "holdout_to_val": 3, "train_val_to_holdout": 2,
            "seed_changed": True, "ratios_changed": False,
            "recorded_seed": 42, "seed": 7,
            "recorded_ratios": [0.5, 0.4, 0.5], "ratios": [0.5, 0.4, 0.5],
        }
        with patch("evolution.core.external_importers._load_skill_text",
                   return_value=("test-skill", "Test skill.")), \
             patch("evolution.core.external_importers.build_dataset_from_external",
                   side_effect=SplitDriftError(drift)):
            result = CliRunner().invoke(
                main,
                ["--skill", "test-skill", "--source", "claude-code", "--output", str(tmp_path)],
                env={"COLUMNS": "400"},
            )

        assert result.exit_code == 1
        assert "Mined split drift: 11 recorded prompt(s)" in result.output
        assert "--accept-split-drift" in result.output

    @pytest.mark.parametrize("flag, expected", [(["--accept-split-drift"], True), ([], False)])
    def test_cli_forwards_accept_split_drift(self, tmp_path, flag, expected):
        builder = MagicMock()
        with patch("evolution.core.external_importers._load_skill_text",
                   return_value=("test-skill", "Test skill.")), \
             patch("evolution.core.external_importers.build_dataset_from_external", builder):
            result = CliRunner().invoke(
                main,
                ["--skill", "test-skill", "--source", "claude-code", "--output", str(tmp_path), *flag],
            )

        assert result.exit_code == 0, result.output
        assert builder.call_args.kwargs["accept_split_drift"] is expected




class TestEndToEndRoundtrip:
    """Verify the full pipeline: fake files -> import -> filter -> save -> reload.

    This is the most important test. It proves that output from
    build_dataset_from_external is loadable by GoldenDatasetLoader,
    which is the actual consumer in evolve_skill.py.
    """

    def test_output_loadable_by_golden_loader(self, tmp_path):
        """Write fake Claude Code history, run pipeline, load with GoldenDatasetLoader."""
        from evolution.core.dataset_builder import GoldenDatasetLoader

        # Create fake Claude Code history
        history = tmp_path / "history.jsonl"
        lines = [
            json.dumps({"display": f"categorize these {i} messages into topics", "timestamp": i, "project": "/test", "sessionId": "s1"})
            for i in range(20)
        ]
        history.write_text("\n".join(lines) + "\n")

        mock_examples = [
            EvalExample(
                task_input=f"categorize these {i} messages into topics",
                expected_behavior="group by theme",
                difficulty="easy",
                category="sorting",
                source="claude-code",
            )
            for i in range(8)
        ]

        output = tmp_path / "dataset"

        with patch.object(ClaudeCodeImporter, "HISTORY_PATH", history), \
             patch.object(RelevanceFilter, "filter_and_score", return_value=mock_examples):
            dataset = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text into topics.",
                sources=["claude-code"],
                output_path=output,
                model="test-model",
            )

        assert (output / "train.jsonl").exists()
        assert (output / "val.jsonl").exists()
        assert (output / "holdout.jsonl").exists()

        reloaded = GoldenDatasetLoader.load(output)
        assert len(reloaded.all_examples) == len(dataset.all_examples)

        for ex in reloaded.all_examples:
            assert ex.task_input.startswith("categorize these")
            assert ex.expected_behavior == "group by theme"
            assert ex.source == "claude-code"

    def test_full_pipeline_with_copilot_events(self, tmp_path):
        """Create real Copilot events, import, filter (mocked), save, reload."""
        from evolution.core.dataset_builder import EvalDataset

        session_dir = tmp_path / "session-state" / "test-session"
        session_dir.mkdir(parents=True)
        (session_dir / "workspace.yaml").write_text("cwd: /Users/test/project\n")

        events = [
            {"type": "user.message", "data": {"content": "sort these messages into categories for me"}},
            {"type": "assistant.message", "data": {"content": "I grouped them into 3 categories"}},
        ]
        (session_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n"
        )

        mock_examples = [
            EvalExample(
                task_input="sort these messages into categories for me",
                expected_behavior="group into categories",
                difficulty="easy",
                category="sorting",
                source="copilot",
            ),
        ]

        output = tmp_path / "dataset"

        with patch.object(CopilotImporter, "SESSION_DIR", tmp_path / "session-state"), \
             patch.object(RelevanceFilter, "filter_and_score", return_value=mock_examples):
            dataset = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text.",
                sources=["copilot"],
                output_path=output,
                model="test-model",
            )

        assert len(dataset.all_examples) == 1

        reloaded = EvalDataset.load(output)
        assert len(reloaded.all_examples) == 1
        assert reloaded.all_examples[0].task_input == "sort these messages into categories for me"




class TestLoadSkillText:
    def test_loads_skill_from_directory(self, tmp_path):
        skill_dir = tmp_path / "my-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: my-skill\n---\nDo stuff.")

        name, text = _load_skill_text("my-skill", skills_dir=tmp_path)
        assert name == "my-skill"
        assert "Do stuff." in text

    def test_loads_skill_from_subdirectory(self, tmp_path):
        sub = tmp_path / "custom" / "my-skill"
        sub.mkdir(parents=True)
        (sub / "SKILL.md").write_text("Nested skill content.")

        name, text = _load_skill_text("my-skill", skills_dir=tmp_path)
        assert name == "my-skill"
        assert "Nested skill content." in text

    def test_raises_on_missing_skill(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            _load_skill_text("nonexistent-skill", skills_dir=tmp_path)

    def test_ignores_dir_without_skill_md(self, tmp_path):
        skill_dir = tmp_path / "my-skill"
        skill_dir.mkdir()
        (skill_dir / "README.md").write_text("Not a SKILL.md file")

        with pytest.raises(FileNotFoundError):
            _load_skill_text("my-skill", skills_dir=tmp_path)




class TestValidateEvalExample:
    """Verify _validate_eval_example normalizes, rejects, and caps fields."""

    def test_valid_input_passes_through(self):
        result = _validate_eval_example(
            task_input="sort these messages by topic",
            expected_behavior="group by theme",
            difficulty="easy",
            category="sorting",
        )
        assert result is not None
        assert result["task_input"] == "sort these messages by topic"
        assert result["expected_behavior"] == "group by theme"
        assert result["difficulty"] == "easy"
        assert result["category"] == "sorting"

    def test_empty_task_input_returns_none(self):
        assert _validate_eval_example("", "behavior", "easy", "cat") is None

    def test_whitespace_task_input_returns_none(self):
        assert _validate_eval_example("   ", "behavior", "easy", "cat") is None

    def test_none_task_input_returns_none(self):
        assert _validate_eval_example(None, "behavior", "easy", "cat") is None

    def test_empty_expected_behavior_returns_none(self):
        assert _validate_eval_example("task", "", "easy", "cat") is None

    def test_whitespace_expected_behavior_returns_none(self):
        assert _validate_eval_example("task", "  \n  ", "easy", "cat") is None

    def test_none_expected_behavior_returns_none(self):
        assert _validate_eval_example("task", None, "easy", "cat") is None

    def test_invalid_difficulty_defaults_to_medium(self):
        result = _validate_eval_example("task", "behavior", "impossible", "cat")
        assert result["difficulty"] == "medium"

    def test_empty_difficulty_defaults_to_medium(self):
        result = _validate_eval_example("task", "behavior", "", "cat")
        assert result["difficulty"] == "medium"

    def test_none_difficulty_defaults_to_medium(self):
        result = _validate_eval_example("task", "behavior", None, "cat")
        assert result["difficulty"] == "medium"

    def test_difficulty_case_insensitive(self):
        result = _validate_eval_example("task", "behavior", "HARD", "cat")
        assert result["difficulty"] == "hard"

    def test_difficulty_stripped(self):
        result = _validate_eval_example("task", "behavior", "  easy  ", "cat")
        assert result["difficulty"] == "easy"

    def test_all_valid_difficulties_accepted(self):
        for diff in VALID_DIFFICULTIES:
            result = _validate_eval_example("task", "behavior", diff, "cat")
            assert result["difficulty"] == diff

    def test_empty_category_defaults_to_general(self):
        result = _validate_eval_example("task", "behavior", "easy", "")
        assert result["category"] == "general"

    def test_none_category_defaults_to_general(self):
        result = _validate_eval_example("task", "behavior", "easy", None)
        assert result["category"] == "general"

    def test_whitespace_category_defaults_to_general(self):
        result = _validate_eval_example("task", "behavior", "easy", "   ")
        assert result["category"] == "general"

    def test_task_input_capped_at_2000_chars(self):
        long_input = "x" * 5000
        result = _validate_eval_example(long_input, "behavior", "easy", "cat")
        assert result is not None
        assert len(result["task_input"]) == 2000

    def test_expected_behavior_stripped(self):
        result = _validate_eval_example("task", "  behavior with spaces  ", "easy", "cat")
        assert result["expected_behavior"] == "behavior with spaces"

    def test_category_stripped(self):
        result = _validate_eval_example("task", "behavior", "easy", "  sorting  ")
        assert result["category"] == "sorting"


class TestValidationIntegration:
    """Verify validation is wired correctly into RelevanceFilter."""

    @pytest.fixture
    def mock_dspy(self):
        with patch("evolution.core.external_importers.dspy") as mock:
            mock.context.return_value.__enter__ = MagicMock(return_value=None)
            mock.context.return_value.__exit__ = MagicMock(return_value=False)
            yield mock

    def test_empty_expected_behavior_drops_example(self, mock_dspy):
        """LLM returns relevant=True but empty expected_behavior -> example dropped."""
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock()
        rf.scorer.return_value = SimpleNamespace(
            scoring='{"relevant": true, "expected_behavior": "", "difficulty": "easy", "category": "sorting"}'
        )

        messages = [
            {"task_input": "sort these messages by topic", "source": "claude-code"},
        ]

        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10)
        assert len(examples) == 0

    def test_invalid_difficulty_normalized(self, mock_dspy):
        """LLM returns invalid difficulty -> normalized to medium."""
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock()
        rf.scorer.return_value = SimpleNamespace(
            scoring='{"relevant": true, "expected_behavior": "group", "difficulty": "ultra-hard", "category": "sorting"}'
        )

        messages = [
            {"task_input": "sort these messages by topic", "source": "claude-code"},
        ]

        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10)
        assert len(examples) == 1
        assert examples[0].difficulty == "medium"

    def test_missing_source_field_drops_message(self, mock_dspy):
        """Messages missing 'source' key are dropped before scoring."""
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock()
        rf.scorer.return_value = SimpleNamespace(
            scoring='{"relevant": true, "expected_behavior": "test", "difficulty": "easy", "category": "test"}'
        )

        messages = [
            {"task_input": "sort these messages by topic"},  # missing source
            {"task_input": "categorize emails", "source": "claude-code"},
        ]

        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10)
        assert len(examples) == 1
        assert examples[0].source == "claude-code"

    def test_missing_task_input_drops_message(self, mock_dspy):
        """Messages missing 'task_input' are dropped before scoring."""
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"

        rf.scorer = MagicMock()

        messages = [
            {"source": "claude-code"},  # missing task_input
        ]

        examples = rf.filter_and_score(messages, "categorize", "Sort text into topics.", max_examples=10)
        assert len(examples) == 0
        # scorer should never be called for invalid messages
        rf.scorer.assert_not_called()


class TestMinDatasetSizeWarning:
    """Verify MIN_DATASET_SIZE warning in build_dataset_from_external."""

    def test_small_dataset_still_returned(self, tmp_path):
        """Even with < MIN_DATASET_SIZE examples, a dataset is still returned."""
        mock_messages = [{"task_input": "sort stuff", "source": "claude-code"}]
        mock_examples = [
            EvalExample(
                task_input="sort stuff",
                expected_behavior="group by topic",
                difficulty="easy",
                category="sorting",
                source="claude-code",
            ),
        ]

        output = tmp_path / "output"

        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=mock_messages), \
             patch.object(RelevanceFilter, "filter_and_score", return_value=mock_examples):
            dataset = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text.",
                sources=["claude-code"],
                output_path=output,
                model="test-model",
            )

        # Still returns the dataset even though size < MIN_DATASET_SIZE
        assert len(dataset.all_examples) == 1
        assert MIN_DATASET_SIZE > 1  # Confirm the constant is meaningful




class TestCLI:
    """Test the Click CLI entry point using CliRunner."""

    def test_dry_run(self, tmp_path):
        skill_dir = tmp_path / "skills" / "test-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: test-skill\n---\nTest skill.")

        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=[
            {"task_input": "hello with enough length", "source": "claude-code"},
        ]):
            runner = CliRunner()
            result = runner.invoke(main, [
                "--skill", "test-skill",
                "--source", "claude-code",
                "--dry-run",
            ], catch_exceptions=False, env={"HOME": str(tmp_path.parent)})
        with patch("evolution.core.external_importers._load_skill_text", return_value=("test-skill", "Test skill.")), \
             patch.object(ClaudeCodeImporter, "extract_messages", return_value=[
                 {"task_input": "hello with enough length", "source": "claude-code"},
             ]):
            runner = CliRunner()
            result = runner.invoke(main, [
                "--skill", "test-skill",
                "--source", "claude-code",
                "--dry-run",
            ], catch_exceptions=False)

        assert result.exit_code == 0
        assert "DRY RUN" in result.output

    @staticmethod
    def _skill_patch():
        return patch("evolution.core.external_importers._load_skill_text", return_value=("test-skill", "Test skill."))

    def test_help_has_no_openrouter_default(self):
        assert "gemini-2.5-flash" not in CliRunner().invoke(main, ["--help"]).output

    def test_model_option_defaults_to_none(self):
        option = next(p for p in main.params if p.name == "model")
        assert option.default is None

    def test_no_model_flag_passes_none_through(self, tmp_path):
        with self._skill_patch(), \
             patch("evolution.core.external_importers.build_dataset_from_external") as build:
            result = CliRunner().invoke(main, [
                "--skill", "test-skill", "--output", str(tmp_path),
            ], catch_exceptions=False)

        assert result.exit_code == 0
        assert build.call_args.kwargs["model"] is None

    def test_explicit_model_is_passed_through(self, tmp_path):
        with self._skill_patch(), \
             patch("evolution.core.external_importers.build_dataset_from_external") as build:
            result = CliRunner().invoke(main, [
                "--skill", "test-skill", "--model", "x", "--output", str(tmp_path),
            ], catch_exceptions=False)

        assert result.exit_code == 0
        assert build.call_args.kwargs["model"] == "x"

    def test_empty_import_needs_no_provider(self, tmp_path):
        with self._skill_patch(), \
             patch.object(ClaudeCodeImporter, "extract_messages", return_value=[]), \
             patch.object(CopilotImporter, "extract_messages", return_value=[]), \
             patch.object(HermesSessionImporter, "extract_messages", return_value=[]), \
             patch("evolution.core.external_importers.resolve_default_lm",
                   MagicMock(side_effect=AssertionError("resolved"))):
            result = CliRunner().invoke(main, [
                "--skill", "test-skill", "--output", str(tmp_path),
            ], catch_exceptions=False)

        assert result.exit_code == 0
        assert "No messages found from any source." in result.output

    def test_unresolvable_provider_exits_2(self, tmp_path):
        msgs = [{"task_input": "categorize my emails please", "source": "claude-code"}]
        with self._skill_patch(), \
             patch.object(ClaudeCodeImporter, "extract_messages", return_value=msgs), \
             patch.object(CopilotImporter, "extract_messages", return_value=[]), \
             patch.object(HermesSessionImporter, "extract_messages", return_value=[]), \
             patch("evolution.core.external_importers.resolve_default_lm",
                   MagicMock(side_effect=HermesProviderError("no provider"))):
            result = CliRunner().invoke(main, [
                "--skill", "test-skill", "--output", str(tmp_path),
            ])

        assert result.exit_code == 2
        assert len([ln for ln in result.output.splitlines() if ln.startswith("✗")]) == 1

    def test_dry_run_resolves_nothing(self):
        msgs = [{"task_input": "categorize my emails please", "source": "claude-code"}]
        with self._skill_patch(), \
             patch.object(ClaudeCodeImporter, "extract_messages", return_value=msgs), \
             patch("evolution.core.external_importers.resolve_default_lm",
                   MagicMock(side_effect=AssertionError("resolved"))):
            result = CliRunner().invoke(main, [
                "--skill", "test-skill", "--source", "claude-code", "--dry-run",
            ], catch_exceptions=False)

        assert result.exit_code == 0

    def test_missing_skill_exits_with_error(self):
        with patch("evolution.core.external_importers._load_skill_text", side_effect=FileNotFoundError("not found")):
            runner = CliRunner()
            result = runner.invoke(main, ["--skill", "nonexistent"])

        assert result.exit_code != 0

    def test_refused_hermes_profile_exits_cleanly(self):
        root = Path.home() / ".hermes"
        root.mkdir(parents=True, exist_ok=True)
        (root / "active_profile").write_text("ghost")
        result = CliRunner().invoke(
            main, ["--skill", "x", "--source", "hermes", "--dry-run"], env={"COLUMNS": "200"}
        )
        assert result.exit_code == 2
        assert "hermes profile create ghost" in result.output
        assert isinstance(result.exception, SystemExit)

    def test_refused_profile_message_is_not_read_as_markup(self):
        root = Path.home() / ".hermes"
        root.mkdir(parents=True, exist_ok=True)
        (root / "active_profile").write_text("Bad Name!")
        result = CliRunner().invoke(
            main, ["--skill", "x", "--source", "hermes", "--dry-run"], env={"COLUMNS": "200"}
        )
        assert result.exit_code == 2
        assert "[a-z0-9][a-z0-9_-]{0,63}" in result.output

    def test_help_flag(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Import external session data" in result.output




class TestEvalExampleFormat:
    def test_roundtrip_serialization(self):
        ex = EvalExample(
            task_input="sort messages by topic",
            expected_behavior="group by theme, list topic names",
            difficulty="medium",
            category="categorize",
            source="copilot",
        )
        d = ex.to_dict()
        restored = EvalExample.from_dict(d)
        assert restored.task_input == ex.task_input
        assert restored.expected_behavior == ex.expected_behavior
        assert restored.source == "copilot"

    def test_golden_jsonl_format(self, tmp_path):
        """Verify output matches GoldenDatasetLoader expected format."""
        ex = EvalExample(
            task_input="categorize these notes",
            expected_behavior="detect topics, group by theme",
            difficulty="easy",
            category="sorting",
            source="claude-code",
        )
        jsonl_path = tmp_path / "golden.jsonl"
        jsonl_path.write_text(json.dumps(ex.to_dict()) + "\n")

        with open(jsonl_path) as f:
            data = json.loads(f.readline())

        assert set(data.keys()) == {"task_input", "expected_behavior", "difficulty", "category", "source"}


class TestRelevanceRanking:
    """Candidate ordering must put the strongest matches ahead of the caps.

    Two caps exist between the heuristic pre-filter and the produced eval set:
    the ``max_examples * 3`` candidate truncation and the scoring loop's
    ``len(examples) >= max_examples`` break. Both consume candidates in list
    order, so ordering decides which messages ever reach the LLM scorer.
    """

    SKILL_NAME = "categorize"
    SKILL_TEXT = "Sort text into topics. Categorize content by theme."

    # Qualifies only via keyword overlap (>= 2 of topics/categorize/content/theme),
    # and deliberately avoids the skill name so it cannot reach a higher tier.
    WEAK = "arrange the content by theme please"
    # Qualifies via the strongest signal: the full skill name as a substring.
    STRONG = "categorize these messages for me"

    @pytest.fixture
    def mock_dspy(self):
        with patch("evolution.core.external_importers.dspy") as mock:
            mock.context.return_value.__enter__ = MagicMock(return_value=None)
            mock.context.return_value.__exit__ = MagicMock(return_value=False)
            yield mock

    def _filter(self):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"
        rf.scorer = MagicMock()
        rf.scorer.return_value = SimpleNamespace(
            scoring='{"relevant": true, "expected_behavior": "b", "difficulty": "easy", "category": "c"}'
        )
        return rf

    @staticmethod
    def _msg(text):
        return {"task_input": text, "source": "claude-code"}

    def test_strongest_survives_the_candidate_cap(self, mock_dspy):
        """A tier-A match past ``max_examples * 3`` must not be truncated away."""
        rf = self._filter()
        # 12 weak qualifiers overflow the cap of 9; the strong match is last.
        messages = [self._msg(f"{self.WEAK} {i}") for i in range(12)]
        messages.append(self._msg(self.STRONG))

        examples = rf.filter_and_score(
            messages, self.SKILL_NAME, self.SKILL_TEXT, max_examples=3
        )

        assert self.STRONG in {ex.task_input for ex in examples}

    def test_strongest_survives_the_scoring_break(self, mock_dspy):
        """Ordering also decides the output when the cap never engages.

        Six qualifiers sit under the cap of 9, so truncation is not involved --
        the scoring loop's early break alone excludes everything after the
        first ``max_examples`` candidates.
        """
        rf = self._filter()
        messages = [self._msg(f"{self.WEAK} {i}") for i in range(5)]
        messages.append(self._msg(self.STRONG))

        examples = rf.filter_and_score(
            messages, self.SKILL_NAME, self.SKILL_TEXT, max_examples=3
        )

        assert self.STRONG in {ex.task_input for ex in examples}

    def test_scoring_order_is_strongest_first(self, mock_dspy):
        """The scorer sees candidates strongest-first, backfill last."""
        rf = self._filter()
        messages = [
            self._msg(self.WEAK),
            self._msg("deploy the app to production"),  # non-matching -> backfill
            self._msg(self.STRONG),
        ]

        rf.filter_and_score(messages, self.SKILL_NAME, self.SKILL_TEXT, max_examples=10)

        scored = [c.kwargs["user_message"] for c in rf.scorer.call_args_list]
        assert scored.index(self.STRONG) < scored.index(self.WEAK), (
            "tier-A match must be scored before a keyword-overlap-only match"
        )
        assert scored.index(self.WEAK) < scored.index("deploy the app to production"), (
            "every qualifier must be scored before any backfilled message"
        )

    def test_equal_scores_keep_import_order(self, mock_dspy):
        """Ties must resolve to import order, and do so reproducibly.

        Every message here scores identically, so the sort is pure tie-breaking.
        Comparing two runs only proves the implementation is *deterministic* --
        an unstable-but-deterministic order would pass that. Pinning the
        expected order is what actually verifies the stable sort the caller
        relies on to keep source-priority ordering intact among equals.
        """
        texts = [f"categorize batch {i} of messages" for i in range(6)]
        messages = [self._msg(text) for text in texts]

        orders = []
        for _ in range(2):
            rf = self._filter()
            rf.filter_and_score(
                messages, self.SKILL_NAME, self.SKILL_TEXT, max_examples=10
            )
            orders.append([c.kwargs["user_message"] for c in rf.scorer.call_args_list])

        assert orders[0] == texts, "tied messages must stay in import order"
        assert orders[0] == orders[1]

    def test_score_preserves_the_qualifying_set(self):
        """``_relevance_score`` must qualify exactly what the predicate did.

        The score exists to *order* candidates, never to widen or narrow which
        ones qualify. This oracle is a verbatim copy of the boolean predicate;
        any disagreement means the change altered eval-set membership.
        """
        import random as _random
        import re as _re

        from evolution.core.external_importers import _relevance_score

        def oracle(text, skill_name, skill_text):
            text_lower = text.lower()
            skill_lower = skill_name.lower().replace("-", " ").replace("_", " ")
            if skill_lower in text_lower:
                return True
            for word in skill_lower.split():
                if len(word) > 3 and word in text_lower:
                    return True
            skill_keywords = set()
            for word in skill_text[:500].lower().split():
                word = _re.sub(r"[^a-z]", "", word)
                if len(word) > 4:
                    skill_keywords.add(word)
            message_words = set(_re.sub(r"[^a-z\s]", "", text_lower).split())
            return len(message_words & skill_keywords) >= 2

        cases = [
            # Edges that have bitten this predicate before.
            ("", "categorize", self.SKILL_TEXT),
            ("anything at all", "", self.SKILL_TEXT),          # "" is in every string
            ("anything at all", "   ", self.SKILL_TEXT),
            ("run the test suite", "tim-tdd", "Test driven development"),  # <=3-char words
            ("send an email to the team", "categorize", self.SKILL_TEXT),  # overlap == 1
            ("CATEGORIZE THIS", "categorize", self.SKILL_TEXT),            # case
            ("sort content by theme", "categorize", ""),                   # empty skill text
        ]
        # Vocabulary deliberately spans the character classes the scorer's
        # normalisation touches: case folding, the two punctuation strippers, and
        # non-ASCII. A fuzz over lowercase ASCII alone leaves .lower() and both
        # re.sub calls as no-ops on every case, so it cannot exercise them.
        vocab = [
            "categorize", "Categorize", "CATEGORIZE", "content", "content,",
            "theme.", "topics!", "sort", "deploy", "email", "test", "suite",
            "messages", "tim", "tdd", "the", "a", "topic5", "42", "co-ntent",
            "th_eme", "réview", "naïve", "日本語", "  ", "\ttabbed", "categorize's",
        ]
        # Varying skill_text matters: it drives the keyword set, the 500-char
        # truncation boundary, and the len(word) > 4 filter.
        long_text = ("alpha bravo charlie delta echo foxtrot golf hotel india " * 12)
        skill_texts = [
            self.SKILL_TEXT,
            "",
            "Sort.",
            "TOPICS CONTENT THEME",
            "content théme tópics naïve",
            long_text,                      # straddles the 500-char slice
            long_text[:498] + " zulu",      # keyword split across the boundary
        ]
        rng = _random.Random(1234)
        for _ in range(2000):
            text = " ".join(rng.choices(vocab, k=rng.randint(0, 8)))
            name = rng.choice([
                "categorize", "tim-categorize", "tim_tdd", "sort", "x",
                "Fix-Python-Bugs", "", "   ", "sort content by theme", "日本語-skill",
            ])
            cases.append((text, name, rng.choice(skill_texts)))

        for text, name, skill_text in cases:
            assert bool(any(_relevance_score(text, name, skill_text))) == oracle(
                text, name, skill_text
            ), f"qualifying set changed for {text!r} / {name!r}"

    def test_single_keyword_overlap_scores_zero(self):
        """Overlap of exactly 1 must contribute nothing.

        The predicate requires >= 2 overlapping keywords. Awarding partial
        credit for a single overlap would silently widen the qualifying set,
        which is the one way this change could alter behavior.
        """
        from evolution.core.external_importers import _relevance_score

        score = _relevance_score(
            "send an email to the team", self.SKILL_NAME, self.SKILL_TEXT
        )
        assert not any(score), f"expected an all-zero score, got {score}"

    # A multi-word skill name is required to separate the middle tier from the
    # outer two: with a single-word name, "full name matched" and "one name word
    # matched" fire on identical conditions and no ordering test can tell the
    # tiers apart.
    MULTI_NAME = "fix-python-bugs"
    MULTI_TEXT = (
        "Repair broken python modules, report failing behaviour, analyse stack "
        "traces, inspect regression suites, summarise coverage metrics, and "
        "validate exception handling."
    )
    MULTI_TIER_A = "please fix python bugs in this module"
    MULTI_TIER_B = "rewrite it in python"
    MULTI_TIER_C = (
        "repair broken modules report failing behaviour analyse traces inspect "
        "regression suites summarise coverage metrics"
    )

    def test_name_word_tier_outranks_a_larger_keyword_overlap(self, mock_dspy):
        """The middle tier must beat the bottom tier regardless of magnitude.

        This is the test that distinguishes a lexicographic tuple key from any
        weighted sum. The bottom-tier message here overlaps on ~14 keywords
        while the middle-tier message matches a single name word, so a scheme
        like ``name_words * 10 + keyword_overlap`` ranks them backwards while a
        tuple ranks by tier first. Without this case, dropping the middle tier
        or swapping it with the keyword tier would pass every other test.
        """
        rf = self._filter()
        messages = [
            self._msg(self.MULTI_TIER_C),
            self._msg(self.MULTI_TIER_B),
            self._msg(self.MULTI_TIER_A),
        ]

        rf.filter_and_score(messages, self.MULTI_NAME, self.MULTI_TEXT, max_examples=10)

        scored = [c.kwargs["user_message"] for c in rf.scorer.call_args_list]
        assert scored.index(self.MULTI_TIER_A) < scored.index(self.MULTI_TIER_B), (
            "a full-name match must outrank a single name-word match"
        )
        assert scored.index(self.MULTI_TIER_B) < scored.index(self.MULTI_TIER_C), (
            "a name-word match must outrank keyword overlap, however large"
        )

    def test_tiers_are_distinguishable_for_a_multi_word_name(self):
        """Guards the premise of the ordering test above.

        If these three messages ever collapse to the same tier, the ordering
        test would still pass while proving nothing.
        """
        from evolution.core.external_importers import _relevance_score

        a = _relevance_score(self.MULTI_TIER_A, self.MULTI_NAME, self.MULTI_TEXT)
        b = _relevance_score(self.MULTI_TIER_B, self.MULTI_NAME, self.MULTI_TEXT)
        c = _relevance_score(self.MULTI_TIER_C, self.MULTI_NAME, self.MULTI_TEXT)

        assert a[0] == 1 and b[0] == 0 and c[0] == 0, (a, b, c)
        assert b[1] > 0 and c[1] == 0, (b, c)
        assert c[2] > b[1], f"bottom tier must be numerically larger to be a real test: {c} vs {b}"

    def test_ties_beyond_the_cap_keep_import_order(self, mock_dspy):
        """When every candidate ties, truncation must take the earliest.

        The stable sort is what preserves source-priority ordering among equal
        scores; asserting it here means the claim is tested rather than only
        stated in a comment.
        """
        rf = self._filter()
        texts = [f"categorize group {i}" for i in range(12)]
        messages = [self._msg(text) for text in texts]

        rf.filter_and_score(messages, self.SKILL_NAME, self.SKILL_TEXT, max_examples=3)

        scored = [c.kwargs["user_message"] for c in rf.scorer.call_args_list]
        assert scored == texts[:len(scored)]

    def test_backfill_only_corpus_still_produces_candidates(self, mock_dspy):
        """Nothing qualifying is the one path where the sort sees an empty list.

        The seeded backfill must still pad the candidate list so the LLM gets a
        usable sample rather than the run silently yielding nothing.
        """
        rf = self._filter()
        messages = [self._msg(f"deploy release {i} to production") for i in range(4)]

        examples = rf.filter_and_score(
            messages, self.SKILL_NAME, self.SKILL_TEXT, max_examples=2
        )

        assert rf.scorer.call_args_list, "backfill should still be scored"
        assert examples


_RELEVANT_SCORING = (
    '{"relevant": true, "expected_behavior": "group by topic", '
    '"difficulty": "easy", "category": "sorting"}'
)


class TestRelevanceFilterSplitGroup:
    """Mined turns must keep their conversation identity all the way to the
    split, or turns of one session land in train and holdout at once."""

    @pytest.fixture(autouse=True)
    def _skill_source_env(self, tmp_path, monkeypatch):
        fake_repo = tmp_path / "fake_skill_repo"
        (fake_repo / "skills").mkdir(parents=True)
        monkeypatch.setenv("SKILL_SOURCES_HERMES_REPO", str(fake_repo))

    @pytest.fixture
    def mock_dspy(self):
        with patch("evolution.core.external_importers.dspy") as mock:
            mock.context.return_value.__enter__ = MagicMock(return_value=None)
            mock.context.return_value.__exit__ = MagicMock(return_value=False)
            yield mock

    @staticmethod
    def _filter() -> RelevanceFilter:
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"
        rf.seed = 42
        rf.scorer = MagicMock(return_value=SimpleNamespace(scoring=_RELEVANT_SCORING))
        return rf

    def test_examples_carry_session_group(self, mock_dspy):
        messages = [
            {"task_input": "categorize message one", "source": "claude-code", "session_id": "s1"},
            {"task_input": "categorize message two", "source": "claude-code", "session_id": "s1"},
            {"task_input": "categorize message three", "source": "claude-code", "session_id": "s2"},
        ]

        examples = self._filter().filter_and_score(
            messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10,
        )

        by_input = {ex.task_input: ex.split_group for ex in examples}
        assert by_input == {
            "categorize message one": "claude-code:session:s1",
            "categorize message two": "claude-code:session:s1",
            "categorize message three": "claude-code:session:s2",
        }

    def test_prompts_equal_after_truncation_are_one_example(self, mock_dspy):
        prefix = "categorize " + "x" * 2100
        messages = [
            {"task_input": prefix + "A", "source": "claude-code"},
            {"task_input": prefix + "B", "source": "claude-code"},
        ]

        examples = self._filter().filter_and_score(
            messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10,
        )

        assert len(examples) == 1
        stored = (prefix + "A")[:2000]
        assert examples[0].split_group == (
            "claude-code:prompt:" + hashlib.sha256(prompt_dedup_key(stored).encode()).hexdigest()
        )

    def test_build_dataset_keeps_sessions_whole(self, mock_dspy, tmp_path):
        messages = [
            {
                "task_input": f"categorize session {k} message {i}",
                "source": "claude-code",
                "session_id": f"s{k}",
            }
            for k in range(12)
            for i in range(4)
        ]

        def _init(self, model, seed=42):
            self.model = model
            self.seed = seed
            self.scorer = MagicMock(return_value=SimpleNamespace(scoring=_RELEVANT_SCORING))

        output = tmp_path / "out"
        with patch.object(ClaudeCodeImporter, "extract_messages", return_value=messages), \
             patch.object(RelevanceFilter, "__init__", _init):
            dataset = build_dataset_from_external(
                skill_name="categorize",
                skill_text="Sort text into topics. Categorize content.",
                sources=["claude-code"],
                output_path=output,
                model="test-model",
                max_examples=100,
                seed=42,
            )

        assert len(dataset.all_examples) == 48
        slots: dict[str, set[str]] = {}
        for split in ("train", "val", "holdout"):
            for ex in getattr(dataset, split):
                slots.setdefault(ex.split_group, set()).add(split)
        assert len(slots) == 12
        assert all(len(s) == 1 for s in slots.values()), slots

        from evolution.core.dataset_builder import EvalDataset

        reloaded = EvalDataset.load(output)
        assert {ex.split_group for ex in reloaded.all_examples} == set(slots)


class TestRelevanceFilterDedup:
    """One prompt, mined from several sessions or sources, is one example: the
    copies would otherwise get different split groups and straddle the split."""

    @staticmethod
    def _msg(source, session, text, response=None):
        m = {"task_input": text, "source": source, "session_id": session}
        if response is not None:
            m["assistant_response"] = response
        return m

    def test_keeps_one_copy_per_prompt_across_sessions_and_sources(self):
        survivors, dropped = dedupe_mined_messages([
            self._msg("claude-code", "s1", "Review the PR"),
            self._msg("hermes", "s2", "review  the pr"),
            self._msg("claude-code", "s3", "Something else"),
        ])
        assert [m["task_input"] for m in survivors] == ["Review the PR", "Something else"]
        assert dropped == 1

    def test_prefers_the_copy_with_an_assistant_response(self):
        survivors, dropped = dedupe_mined_messages([
            self._msg("claude-code", "s1", "Review the PR"),
            self._msg("claude-code", "s3", "Other prompt"),
            self._msg("hermes", "s2", "Review the PR", response="done"),
        ])
        assert [m["source"] for m in survivors] == ["hermes", "claude-code"]
        assert survivors[0]["assistant_response"] == "done"
        assert dropped == 1

    def test_first_copy_with_a_response_wins_among_several(self):
        survivors, _ = dedupe_mined_messages([
            self._msg("copilot", "s1", "Review the PR", response="first"),
            self._msg("hermes", "s2", "Review the PR", response="second"),
        ])
        assert [m["assistant_response"] for m in survivors] == ["first"]

    def test_a_blank_response_does_not_count(self):
        survivors, _ = dedupe_mined_messages([
            self._msg("hermes", "s1", "Review the PR", response="   "),
            self._msg("hermes", "s2", "Review the PR", response="real reply"),
        ])
        assert [m["assistant_response"] for m in survivors] == ["real reply"]

    def test_survivors_keep_first_seen_order(self):
        survivors, _ = dedupe_mined_messages([
            self._msg("claude-code", "s1", "A"),
            self._msg("claude-code", "s2", "B"),
            self._msg("claude-code", "s3", "a"),
            self._msg("claude-code", "s4", "C"),
        ])
        assert [m["task_input"] for m in survivors] == ["A", "B", "C"]

    def test_duplicates_never_reach_the_scorer(self):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"
        rf.seed = 42
        rf.scorer = MagicMock(return_value=SimpleNamespace(scoring=_RELEVANT_SCORING))
        messages = [
            self._msg("claude-code", "s1", "categorize these notes"),
            self._msg("claude-code", "s2", "Categorize these  notes"),
            self._msg("claude-code", "s3", "categorize the inbox"),
        ]
        with patch("evolution.core.external_importers.dspy") as mock:
            mock.context.return_value.__enter__ = MagicMock(return_value=None)
            mock.context.return_value.__exit__ = MagicMock(return_value=False)
            examples = rf.filter_and_score(
                messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10,
            )
        assert rf.scorer.call_count == 2
        assert sorted(ex.task_input for ex in examples) == ["categorize the inbox", "categorize these notes"]


class TestScoringJsonScan:
    """A scorer reply is often wrapped in prose; a brace in that prose must not
    discard the real reply, and an echoed or nested decoy must not be read as it."""

    def test_stray_brace_before_reply(self):
        assert parse_scoring_json('see {var}: {"relevant": true}') == {"relevant": True}

    def test_unbalanced_brace_before_reply(self):
        assert parse_scoring_json('if (x) { then {"relevant": true}') == {"relevant": True}

    def test_relevant_dict_preferred_over_earlier_dict(self):
        assert parse_scoring_json('{"note": 1} {"relevant": false}') == {"relevant": False}

    def test_two_relevant_dicts_are_ambiguous(self):
        text = 'Example: {"relevant": true} Actual: {"relevant": false}'
        assert parse_scoring_json(text) is None

    def test_nested_relevant_not_picked(self):
        text = '{"metadata": {"relevant": true}, "answer": "x"}'
        assert parse_scoring_json(text) == {"metadata": {"relevant": True}, "answer": "x"}

    @pytest.mark.parametrize("value", [[], {"x": 1}, 5])
    def test_non_string_input_returns_none(self, value):
        assert parse_scoring_json(value) is None

    def test_list_wrapped_reply_still_parses(self):
        assert parse_scoring_json('Here: [{"relevant": true, "expected_behavior": "x"}]') == {
            "relevant": True, "expected_behavior": "x",
        }

    def test_identical_repeated_answer_is_not_ambiguous(self):
        assert parse_scoring_json('{"relevant": true} {"relevant": true}') == {"relevant": True}

    def test_ambiguous_reply_is_logged(self, caplog):
        import logging

        caplog.set_level(logging.WARNING, logger="evolution.core.external_importers")
        assert parse_scoring_json('{"relevant": true} {"relevant": false}') is None
        assert any("ambiguous" in r.getMessage() for r in caplog.records)

    def test_malformed_outer_object_hides_its_nested_flag(self):
        text = '{"relevant": false, "note": {"relevant": true}, broken}'
        assert parse_scoring_json(text) is None


class TestStrictScorerReply:
    """A scorer reply that is malformed must never be admitted and must be
    counted, while a legitimate irrelevant or empty reply keeps today's
    uncounted drop."""

    SKILL_NAME = "categorize"
    SKILL_TEXT = "Sort text into topics. Categorize content by theme."

    @pytest.fixture
    def mock_dspy(self):
        with patch("evolution.core.external_importers.dspy") as mock:
            mock.context.return_value.__enter__ = MagicMock(return_value=None)
            mock.context.return_value.__exit__ = MagicMock(return_value=False)
            yield mock

    def _run(self, replies, n_messages=3, max_examples=10):
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"
        rf.seed = 42
        if isinstance(replies, str):
            rf.scorer = MagicMock(return_value=SimpleNamespace(scoring=replies))
        else:
            rf.scorer = MagicMock(side_effect=[SimpleNamespace(scoring=r) for r in replies])
        messages = [
            {"task_input": f"categorize message {i} into topics", "source": "claude-code"}
            for i in range(n_messages)
        ]
        with patch("evolution.core.external_importers.console") as console:
            examples = rf.filter_and_score(
                messages, self.SKILL_NAME, self.SKILL_TEXT, max_examples=max_examples,
            )
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list if c.args)
        return examples, printed, rf.scorer

    @staticmethod
    def _reply(**fields) -> str:
        base = {"expected_behavior": "group by topic", "difficulty": "easy", "category": "sorting"}
        base.update(fields)
        return json.dumps(base)

    @pytest.mark.parametrize("flag", ["no", "0", 1, "maybe"])
    def test_string_or_numeric_relevant_is_malformed(self, mock_dspy, flag):
        examples, printed, _ = self._run(self._reply(relevant=flag))
        assert examples == []
        assert "3/3 failed" in printed

    def test_false_string_relevant_is_an_irrelevant_reply(self, mock_dspy):
        """The string "false" used to be truthy and admit the message; it now
        reads as the scorer's rejection — dropped, and not counted as an error."""
        examples, printed, _ = self._run(self._reply(relevant="false"))
        assert examples == []
        assert "failed" not in printed

    def test_true_string_relevant_admitted(self, mock_dspy):
        examples, _, _ = self._run(self._reply(relevant="True"))
        assert len(examples) == 3

    def test_clean_reply_still_admitted(self, mock_dspy):
        examples, printed, _ = self._run(self._reply(relevant=True))
        assert len(examples) == 3
        assert examples[0].expected_behavior == "group by topic"
        assert "failed" not in printed

    @pytest.mark.parametrize("value", [123, False, 0, [], ["x"], None])
    def test_wrong_typed_expected_behavior_counted(self, mock_dspy, value):
        examples, printed, _ = self._run(self._reply(relevant=True, expected_behavior=value))
        assert examples == []
        assert "3/3 failed" in printed

    @pytest.mark.parametrize("value", ["", "   "])
    def test_empty_expected_behavior_is_an_uncounted_drop(self, mock_dspy, value):
        examples, printed, _ = self._run(self._reply(relevant=True, expected_behavior=value))
        assert examples == []
        assert "failed" not in printed

    @pytest.mark.parametrize(
        "reply",
        [
            json.dumps({"expected_behavior": "group by topic"}),
            'Example: {"relevant": true} Actual: {"relevant": false}',
        ],
        ids=["missing_relevant", "ambiguous"],
    )
    def test_missing_or_ambiguous_relevant_counted(self, mock_dspy, reply):
        examples, printed, _ = self._run(reply)
        assert examples == []
        assert "3/3 failed" in printed

    @pytest.mark.parametrize("value", [123, None, "MISSING"])
    def test_rejection_ignores_the_rubric(self, mock_dspy, value):
        fields = {"relevant": False}
        if value != "MISSING":
            fields["expected_behavior"] = value
        examples, printed, _ = self._run(json.dumps(fields))
        assert examples == []
        assert "failed" not in printed

    def test_relevant_reply_without_a_rubric_key_counted(self, mock_dspy):
        examples, printed, _ = self._run(json.dumps({"relevant": True}))
        assert examples == []
        assert "3/3 failed" in printed

    def test_wrong_typed_optional_fields_default(self, mock_dspy):
        examples, printed, _ = self._run(self._reply(relevant=True, difficulty=2, category=["x"]))
        assert len(examples) == 3
        assert examples[0].difficulty == "medium"
        assert examples[0].category == "general"
        assert "failed" not in printed

    def test_error_rate_counts_only_scored_candidates(self, mock_dspy):
        replies = ["not json", self._reply(relevant=True), self._reply(relevant=True)]
        examples, printed, scorer = self._run(replies, n_messages=3, max_examples=1)
        assert len(examples) == 1
        assert scorer.call_count == 2
        assert "1/2 failed" in printed


class TestRelevanceFlag:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (True, True), (False, False), ("true", True), (" FALSE ", False),
            ("yes", None), (1, None), (0, None), (None, None), ([], None),
        ],
    )
    def test_only_booleans_and_their_strings_count(self, value, expected):
        from evolution.core.external_importers import _relevance_flag

        assert _relevance_flag(value) is expected


class TestResolveLineageRoots:
    def test_chain_resolves_to_the_top(self):
        assert resolve_lineage_roots({"a": None, "b": "a", "c": "b"}) == {"a": "a", "b": "a", "c": "a"}

    def test_fork_members_share_the_root(self):
        assert resolve_lineage_roots({"a": None, "b": "a", "c": "a"}) == {"a": "a", "b": "a", "c": "a"}

    def test_cycle_collapses_to_smallest_member_including_tail(self):
        got = call_with_deadline(
            5, lambda: resolve_lineage_roots({"x": "y", "y": "z", "z": "x", "w": "x"})
        )
        assert set(got.values()) == {"x"} and set(got) == {"x", "y", "z", "w"}

    def test_self_parent_is_its_own_root(self):
        assert call_with_deadline(5, lambda: resolve_lineage_roots({"s": "s"})) == {"s": "s"}

    def test_dangling_parent_is_the_key(self):
        assert resolve_lineage_roots({"b": "gone", "c": "gone"}) == {"b": "gone", "c": "gone"}

    def test_blank_parent_is_a_root(self):
        assert resolve_lineage_roots({"a": "", "b": "  ", "c": None}) == {"a": "a", "b": "b", "c": "c"}

    def test_deep_chain_is_iterative(self):
        parents = {f"n{i}": (f"n{i - 1}" if i else None) for i in range(50_000)}
        assert set(resolve_lineage_roots(parents).values()) == {"n0"}

    def test_result_is_independent_of_insertion_order(self):
        parents = {"x": "y", "y": "z", "z": "x", "w": "x", "b": "a", "a": None}
        reordered = dict(reversed(list(parents.items())))
        assert resolve_lineage_roots(parents) == resolve_lineage_roots(reordered)

    def test_nulled_links_after_a_prune_make_each_orphan_its_own_root(self):
        assert resolve_lineage_roots({"child1": None, "child2": None}) == {"child1": "child1", "child2": "child2"}

    def test_cycle_entered_at_a_larger_member_roots_at_the_smallest(self):
        assert resolve_lineage_roots({"y": "z", "z": "x", "x": "y"}) == {"x": "x", "y": "x", "z": "x"}

    def test_tail_entering_a_cycle_at_a_larger_member_roots_at_the_smallest(self):
        got = resolve_lineage_roots({"w": "z", "y": "z", "z": "x", "x": "y"})
        assert got == {"w": "x", "x": "x", "y": "x", "z": "x"}

    def test_deep_chain_walked_from_the_tip_is_iterative(self):
        parents = {f"n{i}": (f"n{i - 1}" if i else None) for i in reversed(range(50_000))}
        assert set(resolve_lineage_roots(parents).values()) == {"n0"}


def _turns(text: str) -> list[dict]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]


def _mine(tmp_path, monkeypatch, sessions, parents) -> list[dict]:
    db = tmp_path / "state.db"
    make_hermes_state_db(db, sessions, parents=parents)
    monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
    return HermesSessionImporter.extract_messages()


_CHAIN = [
    ("a", "cli", 1.0, _turns("first long prompt here")),
    ("b", "cli", 2.0, _turns("second long prompt here")),
    ("c", "cli", 3.0, _turns("third long prompt here")),
]


class TestHermesLineageMining:
    """Sessions Hermes links by ``parent_session_id`` are one conversation."""

    def test_compression_chain_shares_a_lineage(self, tmp_path, monkeypatch):
        msgs = _mine(tmp_path, monkeypatch, _CHAIN, {"b": "a", "c": "b"})
        assert {m["lineage_id"] for m in msgs} == {"a"}
        assert {m["session_id"] for m in msgs} == {"a", "b", "c"}

    def test_fork_and_delegate_child_join_the_parent(self, tmp_path, monkeypatch):
        sessions = [
            ("a", "cli", 1.0, _turns("parent long prompt here")),
            ("f", "cli", 2.0, _turns("forked long prompt here")),
            ("d", "cli", 3.0, _turns("delegate long prompt here")),
        ]
        msgs = _mine(tmp_path, monkeypatch, sessions, {"f": "a", "d": "a"})
        assert {m["session_id"]: m["lineage_id"] for m in msgs} == {"a": "a", "f": "a", "d": "a"}

    def test_empty_middle_session_still_links_neighbours(self, tmp_path, monkeypatch):
        sessions = [
            ("a", "cli", 1.0, _turns("first long prompt here")),
            ("b", "cli", 2.0, []),
            ("c", "cli", 3.0, _turns("third long prompt here")),
        ]
        msgs = _mine(tmp_path, monkeypatch, sessions, {"b": "a", "c": "b"})
        assert {m["session_id"]: m["lineage_id"] for m in msgs} == {"a": "a", "c": "a"}

    def test_cycle_in_state_db_is_one_lineage_and_terminates(self, tmp_path, monkeypatch):
        sessions = [
            ("x", "cli", 1.0, _turns("cycle member x prompt")),
            ("y", "cli", 2.0, _turns("cycle member y prompt")),
        ]
        msgs = call_with_deadline(
            5, lambda: _mine(tmp_path, monkeypatch, sessions, {"x": "y", "y": "x"})
        )
        assert {m["session_id"] for m in msgs} == {"x", "y"}
        assert {m["lineage_id"] for m in msgs} == {"x"}

    def test_dangling_parent_keys_on_the_missing_id(self, tmp_path, monkeypatch):
        sessions = [
            ("b", "cli", 1.0, _turns("orphan b long prompt")),
            ("c", "cli", 2.0, _turns("orphan c long prompt")),
        ]
        msgs = _mine(tmp_path, monkeypatch, sessions, {"b": "gone", "c": "gone"})
        assert {m["lineage_id"] for m in msgs} == {"gone"}
        assert {m["session_id"] for m in msgs} == {"b", "c"}

    def test_pruned_db_keeps_orphans_separate(self, tmp_path, monkeypatch):
        msgs = _mine(tmp_path, monkeypatch, _CHAIN, {})
        assert len(msgs) == 3
        assert all(m["lineage_id"] == m["session_id"] for m in msgs)

    def test_iter_hermes_sessions_keeps_the_pair_shape(self, tmp_path, monkeypatch):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, _CHAIN, parents={"b": "a", "c": "b"})
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        pairs = list(iter_hermes_sessions())
        assert all(isinstance(p, tuple) and len(p) == 2 for p in pairs)
        assert set(dict(pairs)) == {"a", "b", "c"}

    def test_lineage_key_is_scoped_by_source(self):
        assert mined_split_group("hermes", "a", "x") != mined_split_group("claude-code", "a", "x")

    def test_no_parent_column_schema_reads_sessions_newest_first_without_warnings(self, tmp_path, monkeypatch, caplog):
        db = tmp_path / "state.db"
        make_hermes_state_db(db, _CHAIN)
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
        status, _, cause = external_importers._read_hermes_state_db(db)
        assert (status, cause) == ("ok", None)
        with caplog.at_level(logging.WARNING):
            assert [sid for sid, _ in iter_hermes_sessions()] == ["c", "b", "a"]
        assert importer_warnings(caplog) == []

    def test_no_parent_column_schema_keys_on_session_id(self, tmp_path, monkeypatch):
        msgs = _mine(tmp_path, monkeypatch, _CHAIN, None)
        assert {m["session_id"] for m in msgs} == {"a", "b", "c"}
        assert all(m["lineage_id"] == m["session_id"] for m in msgs)

    def test_integer_ids_and_parents_resolve_to_a_text_lineage(self, tmp_path, monkeypatch):
        sessions = [
            (1, None, 1.0, _turns("integer root long prompt")),
            (2, 1, 2.0, _turns("integer child long prompt")),
            (3, 2, 3.0, _turns("integer grandchild prompt")),
        ]
        msgs = _mine_drifted(
            tmp_path, monkeypatch,
            "id INTEGER PRIMARY KEY, started_at REAL, parent_session_id INTEGER", sessions,
        )
        assert {m["session_id"] for m in msgs} == {1, 2, 3}
        assert {m["lineage_id"] for m in msgs} == {"1"}
        assert {
            mined_split_group("hermes", m["lineage_id"], m["task_input"]) for m in msgs
        } == {"hermes:session:1"}

    def test_blob_parent_links_to_its_text_id(self, tmp_path, monkeypatch):
        sessions = [
            ("a", None, 1.0, _turns("text root long prompt")),
            ("b", b"a", 2.0, _turns("blob-linked child prompt")),
        ]
        msgs = _mine_drifted(
            tmp_path, monkeypatch, "id TEXT PRIMARY KEY, started_at REAL, parent_session_id",
            sessions,
        )
        assert {m["session_id"]: m["lineage_id"] for m in msgs} == {"a": "a", "b": "a"}

    def test_blank_parents_in_state_db_are_roots(self, tmp_path, monkeypatch):
        msgs = _mine(tmp_path, monkeypatch, _CHAIN, {"b": "", "c": "  "})
        assert {m["session_id"]: m["lineage_id"] for m in msgs} == {"a": "a", "b": "b", "c": "c"}

    def test_parent_column_name_is_case_insensitive(self, tmp_path, monkeypatch):
        sessions = [
            ("a", None, 1.0, _turns("first long prompt here")),
            ("b", "a", 2.0, _turns("second long prompt here")),
        ]
        msgs = _mine_drifted(
            tmp_path, monkeypatch, "id TEXT PRIMARY KEY, started_at REAL, Parent_Session_Id TEXT",
            sessions,
        )
        assert {m["session_id"]: m["lineage_id"] for m in msgs} == {"a": "a", "b": "a"}

    def test_unmined_root_still_names_the_lineage(self, tmp_path, monkeypatch):
        sessions = [
            ("a", "cli", 1.0, []),
            ("b", "cli", 2.0, _turns("second long prompt here")),
            ("c", "cli", 3.0, _turns("third long prompt here")),
        ]
        msgs = _mine(tmp_path, monkeypatch, sessions, {"b": "a", "c": "b"})
        assert {m["session_id"]: m["lineage_id"] for m in msgs} == {"b": "a", "c": "a"}


def _mine_drifted(tmp_path, monkeypatch, sessions_columns: str, sessions: list) -> list[dict]:
    """Mine a ``state.db`` whose ``sessions`` table is declared as ``sessions_columns``.

    ``sessions`` is a list of ``(id, parent, started_at, turns)``; values are stored as
    given, so ids and parents can be INTEGER or BLOB, as in a hand-built db.
    """
    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        f"CREATE TABLE sessions ({sessions_columns});"
        "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id, "
        "role TEXT, content TEXT, tool_calls TEXT);"
    )
    for sid, parent, started_at, turns in sessions:
        conn.execute(
            "INSERT INTO sessions (id, started_at, parent_session_id) VALUES (?, ?, ?)",
            (sid, started_at, parent),
        )
        for m in turns:
            conn.execute(
                "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
                (sid, m["role"], m["content"]),
            )
    conn.commit()
    conn.close()
    monkeypatch.setattr(HermesSessionImporter, "STATE_DB", db)
    return call_with_deadline(5, HermesSessionImporter.extract_messages)


class TestLineageSplitGroup:
    """Hermes examples are grouped by conversation lineage, not physical session."""

    @pytest.fixture
    def mock_dspy(self):
        with patch("evolution.core.external_importers.dspy") as mock:
            mock.context.return_value.__enter__ = MagicMock(return_value=None)
            mock.context.return_value.__exit__ = MagicMock(return_value=False)
            yield mock

    def test_examples_key_on_lineage_id(self, mock_dspy):
        messages = [
            {"task_input": "categorize message one", "source": "hermes",
             "session_id": "s1", "lineage_id": "root"},
            {"task_input": "categorize message two", "source": "hermes",
             "session_id": "s2", "lineage_id": "root"},
        ]
        examples = TestRelevanceFilterSplitGroup._filter().filter_and_score(
            messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10,
        )
        assert len(examples) == 2
        assert {e.split_group for e in examples} == {"hermes:session:root"}

    def test_non_hermes_messages_keep_session_keys(self, mock_dspy):
        messages = [
            {"task_input": "categorize message one", "source": "claude-code", "session_id": "s1"},
            {"task_input": "categorize message two", "source": "claude-code", "session_id": "s2"},
        ]
        examples = TestRelevanceFilterSplitGroup._filter().filter_and_score(
            messages, "categorize", "Sort text into topics. Categorize content.", max_examples=10,
        )
        assert {e.task_input: e.split_group for e in examples} == {
            "categorize message one": "claude-code:session:s1",
            "categorize message two": "claude-code:session:s2",
        }


def _chains(n_chains: int, length: int) -> tuple[list, dict[str, str]]:
    sessions = []
    parents: dict[str, str] = {}
    for k in range(n_chains):
        for i in range(length):
            sid = f"c{k}s{i}"
            prompt = _turns(f"chain {k} turn {i} prompt")
            sessions.append((sid, "cli", float(k * length + i), prompt))
            if i:
                parents[sid] = f"c{k}s{i - 1}"
    return sessions, parents


def _mined_dataset(msgs: list[dict], key: str):
    examples = [
        EvalExample(
            task_input=m["task_input"],
            expected_behavior="answers the prompt",
            source="hermes",
            split_group=mined_split_group("hermes", m[key], m["task_input"]),
        )
        for m in msgs
    ]
    return split_examples(examples, seed=42, train_ratio=0.5, val_ratio=0.25, holdout_ratio=0.25)


class TestLineageEndToEnd:
    @pytest.fixture(autouse=True)
    def _skill_source_env(self, tmp_path, monkeypatch):
        fake_repo = tmp_path / "fake_skill_repo"
        (fake_repo / "skills").mkdir(parents=True)
        monkeypatch.setenv("SKILL_SOURCES_HERMES_REPO", str(fake_repo))

    def test_chain_lands_in_one_split(self, tmp_path, monkeypatch):
        sessions, parents = _chains(30, 4)
        msgs = _mine(tmp_path, monkeypatch, sessions, parents)
        assert len(msgs) == 120
        dataset = _mined_dataset(msgs, "lineage_id")
        chain_of = {m["task_input"]: m["session_id"].split("s")[0] for m in msgs}
        splits: dict[str, set[str]] = {}
        for name in ("train", "val", "holdout"):
            for ex in getattr(dataset, name):
                splits.setdefault(chain_of[ex.task_input], set()).add(name)
        assert len(splits) == 30
        assert all(len(s) == 1 for s in splits.values()), splits

    def test_lineage_merging_can_leave_the_holdout_without_an_interval(
        self, tmp_path, monkeypatch
    ):
        sessions, parents = _chains(40, 3)
        msgs = _mine(tmp_path, monkeypatch, sessions, parents)
        ds_session = _mined_dataset(msgs, "session_id")
        ds_lineage = _mined_dataset(msgs, "lineage_id")
        per = split_group_counts(ds_session)["holdout"]
        root = split_group_counts(ds_lineage)["holdout"]
        assert root < 15 <= per

        n = len(ds_lineage.holdout)
        b = paired_bootstrap(
            [0.5] * n, [0.6] * n,
            groups=[e.split_group for e in ds_lineage.holdout], min_groups=15,
        )
        assert b["resampled_by"] == "group"
        assert b["n_groups"] == root
        assert b["interval_available"] is False
        assert b["lower_bound"] is None

        ni = ConstraintValidator(
            EvolutionConfig(gate_mode="non_inferiority", inferiority_tolerance=0.05)
        )._check_growth_with_quality_gate("x" * 900, "x" * 1000, b)
        assert not ni.passed
        assert f"no interval: only {root} independent sessions (at least 15 needed)" in ni.message
        nr = ConstraintValidator(EvolutionConfig())._check_growth_with_quality_gate(
            "x" * 900, "x" * 1000, b
        )
        assert nr.passed

        m = len(ds_session.holdout)
        per_session = paired_bootstrap(
            [0.5] * m, [0.6] * m,
            groups=[e.split_group for e in ds_session.holdout], min_groups=15,
        )
        assert "resampled_by" not in per_session


def _merge_records(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if r.name == "evolution.core.external_importers" and r.getMessage().startswith("Merged")
    ]


class TestLineageLogging:
    def test_merge_line_reports_counts(self, tmp_path, monkeypatch, caplog):
        sessions = _CHAIN + [("z", "cli", 4.0, _turns("loner long prompt here"))]
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            _mine(tmp_path, monkeypatch, sessions, {"b": "a", "c": "b"})
        records = _merge_records(caplog)
        assert [(r.levelno, r.getMessage()) for r in records] == [
            (logging.INFO, "Merged 4 physical Hermes sessions into 2 lineages")
        ]

    def test_merge_line_counts_only_mined_sessions(self, tmp_path, monkeypatch, caplog):
        sessions = [
            ("a", "cli", 1.0, _turns("first long prompt here")),
            ("b", "cli", 2.0, []),
            ("c", "cli", 3.0, _turns("third long prompt here")),
        ]
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            _mine(tmp_path, monkeypatch, sessions, {"b": "a", "c": "b"})
        assert [r.getMessage() for r in _merge_records(caplog)] == [
            "Merged 2 physical Hermes sessions into 1 lineages"
        ]

    def test_no_merge_line_without_links(self, tmp_path, monkeypatch, caplog):
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            msgs = _mine(tmp_path, monkeypatch, _CHAIN, None)
        assert len(msgs) == 3
        assert _merge_records(caplog) == []

    def test_legacy_json_warns_once_and_keys_on_session_id(self, caplog):
        write_legacy_session(HermesSessionImporter.session_dir(), "legacy-1")
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            msgs = HermesSessionImporter.extract_messages()
        assert importer_warnings(caplog) == [legacy_warning()]
        assert [(m["session_id"], m["lineage_id"]) for m in msgs] == [("legacy-1", "legacy-1")]

    def test_legacy_warning_is_logged_before_the_first_session(self, caplog):
        write_legacy_session(HermesSessionImporter.session_dir(), "legacy-1")
        write_legacy_session(HermesSessionImporter.session_dir(), "legacy-2")
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            next(external_importers.iter_hermes_session_lineages())
        assert importer_warnings(caplog) == [legacy_warning()]

    def test_legacy_warning_not_emitted_for_empty_dir(self, caplog):
        HermesSessionImporter.session_dir().mkdir(parents=True)
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            assert HermesSessionImporter.extract_messages() == []
        assert importer_warnings(caplog) == []

    def test_legacy_warning_not_emitted_for_only_malformed_files(self, caplog):
        session_dir = HermesSessionImporter.session_dir()
        session_dir.mkdir(parents=True)
        (session_dir / "bad_utf8.json").write_bytes(b'{"messages": [{"x": "\xff\xfe"}]}')
        (session_dir / "not_json.json").write_text("not json")
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            assert list(iter_hermes_sessions()) == []
        assert importer_warnings(caplog) == []

    def test_legacy_warning_not_emitted_for_only_empty_sessions(self, caplog):
        session_dir = HermesSessionImporter.session_dir()
        session_dir.mkdir(parents=True)
        (session_dir / "x.json").write_text(json.dumps({"session_id": "x"}))
        (session_dir / "y.json").write_text(json.dumps({"session_id": "y", "messages": []}))
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            assert list(iter_hermes_sessions()) == []
        assert importer_warnings(caplog) == []

    def test_legacy_warning_fires_once_with_a_bad_file_before_a_good_one(self, caplog):
        session_dir = HermesSessionImporter.session_dir()
        write_legacy_session(session_dir, "good-old")
        write_legacy_session(session_dir, "good-new")
        bad = session_dir / "bad.json"
        bad.write_text("not json")
        newest_first = [bad, session_dir / "good-new.json", session_dir / "good-old.json"]
        for age, path in enumerate(newest_first):
            os.utime(path, (1_000_000 - age, 1_000_000 - age))
        with caplog.at_level(logging.INFO, logger="evolution.core.external_importers"):
            ids = [sid for sid, _ in iter_hermes_sessions()]
        assert ids == ["good-new", "good-old"]
        assert importer_warnings(caplog) == [legacy_warning()]


class TestRelevanceFilterQuarantine:
    """A prompt mined in conversations on both sides of the split is dropped,
    so a new copy can remove it from the holdout but never move it into train."""

    @pytest.fixture(autouse=True)
    def _skill_source_env(self, tmp_path, monkeypatch):
        fake_repo = tmp_path / "fake_skill_repo"
        (fake_repo / "skills").mkdir(parents=True)
        monkeypatch.setenv("SKILL_SOURCES_HERMES_REPO", str(fake_repo))

    @pytest.fixture
    def mock_dspy(self):
        with patch("evolution.core.external_importers.dspy") as mock:
            mock.context.return_value.__enter__ = MagicMock(return_value=None)
            mock.context.return_value.__exit__ = MagicMock(return_value=False)
            yield mock

    @staticmethod
    def _filter() -> RelevanceFilter:
        rf = RelevanceFilter.__new__(RelevanceFilter)
        rf.model = "test-model"
        rf.seed = 42
        rf.scorer = MagicMock(return_value=SimpleNamespace(scoring=_RELEVANT_SCORING))
        return rf

    def test_copy_switch_drops_the_prompt_instead_of_moving_it(self, mock_dspy):
        text = "categorize the quarterly notes"
        run1 = [{"task_input": text, "source": "claude-code", "session_id": "cc2"}]
        run2 = run1 + [{"task_input": text, "source": "hermes", "session_id": "h6", "assistant_response": "done"}]
        SKILL = "Sort text into topics. Categorize content."
        ex1 = self._filter().filter_and_score(run1, "categorize", SKILL, max_examples=10)
        assert [split_for_group(e.split_group, seed=42, **mined_split_ratios()) for e in ex1] == ["holdout"]
        rf = self._filter()
        assert rf.filter_and_score(run2, "categorize", SKILL, max_examples=10) == []
        rf.scorer.assert_not_called()

    def test_builder_quarantines_under_the_run_seed(self, mock_dspy, tmp_path):
        shared = "categorize the quarterly notes"
        messages = [
            {"task_input": shared, "source": "claude-code", "session_id": "cc0"},
            {"task_input": shared, "source": "claude-code", "session_id": "cc2"},
            *({"task_input": f"categorize batch {i} into topics", "source": "claude-code",
               "session_id": f"other{i}"} for i in range(10)),
        ]
        ratios = mined_split_ratios()
        sides = {seed: {split_for_group(f"claude-code:session:{s}", seed=seed, **ratios) for s in ("cc0", "cc2")}
                 for seed in (7, 42)}
        assert len(sides[7]) == 2 and len(sides[42]) == 1
        seeds: list[int] = []

        def _init(self, model, seed=42):
            seeds.append(seed)
            self.model = model
            self.seed = seed
            self.scorer = MagicMock(return_value=SimpleNamespace(scoring=_RELEVANT_SCORING))

        def build(seed: int):
            with patch.object(ClaudeCodeImporter, "extract_messages", return_value=messages), \
                 patch.object(RelevanceFilter, "__init__", _init):
                return build_dataset_from_external(
                    skill_name="categorize",
                    skill_text="Sort text into topics. Categorize content.",
                    sources=["claude-code"],
                    output_path=tmp_path / f"seed{seed}",
                    model="test-model",
                    max_examples=100,
                    seed=seed,
                )

        assert shared not in {ex.task_input for ex in build(7).all_examples}
        assert shared in {ex.task_input for ex in build(42).all_examples}
        assert seeds == [7, 42]
