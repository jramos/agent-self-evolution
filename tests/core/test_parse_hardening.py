"""Parsing and decoding failures should surface as our errors, not escape raw.

Three narrow cases, each a place where a malformed input crossed a boundary the
surrounding code did not expect: a bracketed-but-invalid JSON payload, a
non-UTF8 session file, and a JSON payload of the wrong shape.
"""

import json

import pytest


class TestDatasetJsonPayloads:
    """The extractors raise ValueError for unparseable LLM output.

    Two sites pulled a JSON substring out of prose and then parsed it
    unguarded, so a payload with brackets but invalid contents escaped as a raw
    JSONDecodeError past the ValueError the surrounding code raises.
    """

    def test_bracketed_but_invalid_list_raises_our_error(self):
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError, match="Could not parse"):
            _extract_json_list("here you go: [{'bad': quotes,}] hope that helps")

    def test_bracketed_but_invalid_object_raises_our_error(self):
        from evolution.core.dataset_builder import _extract_json_object

        with pytest.raises(ValueError, match="Could not parse"):
            _extract_json_object("sure: {trailing: comma,} done")

    def test_valid_json_of_the_wrong_shape_raises_our_error(self):
        """Decoding is not the only way a payload can be unusable.

        A bare list of ints parses fine and then fails much later with an
        AttributeError when something calls .get on an int -- far from the cause.
        """
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError, match="shape"):
            _extract_json_list("[1, 2, 3]")

    def test_well_formed_payloads_still_parse(self):
        from evolution.core.dataset_builder import _extract_json_list, _extract_json_object

        assert _extract_json_list('prose [{"a": 1}] more') == [{"a": 1}]
        assert _extract_json_object('prose {"a": 1} more') == {"a": 1}


class TestNonUtf8SessionFiles:
    """A stray non-UTF8 file must be skipped, not crash the importer.

    UnicodeDecodeError derives from ValueError, not OSError, so it escaped the
    guards at both read sites -- and the Claude Code history log is the likelier
    of the two to be long-lived and mixed-encoding.
    """

    def test_legacy_session_file_is_skipped(self, tmp_path, monkeypatch):
        from evolution.core.external_importers import HermesSessionImporter, iter_hermes_sessions

        (tmp_path / "bad.json").write_bytes(b'{"messages": [{"x": "\xff\xfe"}]}')
        (tmp_path / "good.json").write_text(
            json.dumps({"session_id": "s1", "messages": [{"role": "user", "content": "hi"}]})
        )
        monkeypatch.setattr(HermesSessionImporter, "SESSION_DIR", tmp_path)
        monkeypatch.setattr(HermesSessionImporter, "STATE_DB", tmp_path / "missing.db")

        sessions = dict(iter_hermes_sessions())

        assert "s1" in sessions, "a valid sibling must still be yielded"

    def test_history_log_line_is_skipped(self, tmp_path, monkeypatch):
        """Decoding happens during line iteration, outside the json guard."""
        from evolution.core.external_importers import ClaudeCodeImporter

        path = tmp_path / "history.jsonl"
        # Long enough to survive the importer's own minimum-length filter, so the
        # test is about decoding rather than about that filter.
        first, second = "summarise this transcript", "categorise these messages"
        path.write_bytes(
            json.dumps({"display": first}).encode()
            + b"\n\xff\xfe bad bytes\n"
            + json.dumps({"display": second}).encode()
            + b"\n"
        )
        monkeypatch.setattr(ClaudeCodeImporter, "HISTORY_PATH", path)

        messages = ClaudeCodeImporter.extract_messages()

        texts = [m.get("task_input") for m in messages]
        assert first in texts and second in texts


class TestMiproFallbackValset:
    """The rescue path should not lose the held-out split — or crash on an empty one."""

    def test_valset_reaches_the_optimizer(self, monkeypatch):
        """GEPA passes its valset; the fallback silently did not.

        Ours is a genuine named split, not a slice of trainset, so passing it
        replaces the optimizer's internal trainset-derived split rather than
        feeding training data back in.
        """
        import dspy

        from evolution.skills.evolve_skill import _default_mipro_runner

        seen = {}

        class _FakeMIPRO:
            def __init__(self, **kwargs):
                pass

            def compile(self, module, **kwargs):
                seen.update(kwargs)
                return module

        monkeypatch.setattr(dspy, "MIPROv2", _FakeMIPRO)
        _default_mipro_runner(
            baseline_module=object(), trainset=[1, 2], metric=lambda *a, **k: 1.0,
            seed=42, valset=[3, 4],
        )

        assert seen.get("valset") == [3, 4]

    def test_empty_valset_takes_the_internal_split(self, monkeypatch):
        """The optimizer rejects a non-None empty valset.

        Passing one straight through would turn the path that exists to survive a
        GEPA failure into a hard crash, so an empty valset must become None and
        keep today's behavior.
        """
        import dspy

        from evolution.skills.evolve_skill import _default_mipro_runner

        seen = {}

        class _FakeMIPRO:
            def __init__(self, **kwargs):
                pass

            def compile(self, module, **kwargs):
                seen.update(kwargs)
                return module

        monkeypatch.setattr(dspy, "MIPROv2", _FakeMIPRO)
        _default_mipro_runner(
            baseline_module=object(), trainset=[1, 2], metric=lambda *a, **k: 1.0,
            seed=42, valset=[],
        )

        assert seen.get("valset") is None


    def test_bad_bytes_inside_a_json_string_are_dropped_not_admitted(self, tmp_path, monkeypatch):
        """The case errors="replace" would have silently let through.

        When invalid bytes sit inside a string value rather than breaking the
        syntax, replacement-character decoding still yields valid JSON — so the
        line parses and corrupted text enters the eval dataset. Skipping the line
        is the honest outcome: quiet corruption is worse than the crash this
        guard replaced.
        """
        from evolution.core.external_importers import ClaudeCodeImporter

        path = tmp_path / "history.jsonl"
        good = "categorise these messages by topic"
        path.write_bytes(
            b'{"display": "summarise this \xff\xfe transcript for me"}\n'
            + json.dumps({"display": good}).encode()
            + b"\n"
        )
        monkeypatch.setattr(ClaudeCodeImporter, "HISTORY_PATH", path)

        texts = [m.get("task_input") for m in ClaudeCodeImporter.extract_messages()]

        assert texts == [good], f"a corrupted line must be dropped, got {texts}"


class TestScanningExtractor:
    """Valid output must not be rejected because the prose around it happens to
    contain brackets or braces — the old greedy match spanned from the first
    opener to the last closer, so any stray bracket broke an otherwise good reply."""

    def test_brackets_in_prose_before_fenced_list(self):
        from evolution.core.dataset_builder import _extract_json_list

        text = 'covers [easy] and [hard] cases:\n```json\n[{"a": 1}]\n```'
        assert _extract_json_list(text) == [{"a": 1}]

    def test_leading_bracket_note(self):
        from evolution.core.dataset_builder import _extract_json_list

        assert _extract_json_list('[Note] varied.\n[{"a": 1}]') == [{"a": 1}]

    def test_trailing_bracket(self):
        from evolution.core.dataset_builder import _extract_json_list

        assert _extract_json_list('[{"a": 1}]\n(see [1])') == [{"a": 1}]

    def test_brace_in_prose_before_object(self):
        from evolution.core.dataset_builder import _extract_json_object

        assert _extract_json_object('Use {name} style:\n{"tasks": []}') == {"tasks": []}

    def test_scalar_list_does_not_shadow_real_list(self):
        from evolution.core.dataset_builder import _extract_json_list

        assert _extract_json_list('Example: [1, 2, 3] then [{"a": 1}]') == [{"a": 1}]

    @pytest.mark.parametrize("text", [[], {}, 5, None])
    def test_non_string_input_cannot_parse(self, text):
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError, match="Could not parse"):
            _extract_json_list(text)

    def test_list_inside_noisy_object_is_not_top_level(self):
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError):
            _extract_json_list('Explanation: {"format": "tasks", "payload": [{"a": 1}]}')

    def test_scan_is_bounded_on_long_malformed_text(self, monkeypatch):
        from evolution.core import dataset_builder

        calls = {"n": 0}
        real = json.JSONDecoder.raw_decode

        def counting(self, s, idx=0):
            calls["n"] += 1
            return real(self, s, idx)

        monkeypatch.setattr(json.JSONDecoder, "raw_decode", counting)
        with pytest.raises(ValueError):
            dataset_builder._extract_json_list("{" * 200_000)
        # 256 scan attempts plus the one whole-text parse json.loads makes.
        assert calls["n"] <= 257

    def test_value_after_the_attempt_bound_is_not_found(self):
        """Documents the bound's trade-off: a valid payload behind more than
        256 malformed openers is given up on rather than scanned for."""
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError):
            _extract_json_list("{x " * 257 + '[{"a": 1}]')


def _skip_counts(caplog) -> list[tuple]:
    """(skipped, total) pairs from the extractor's skip warnings."""
    return [
        tuple(r.args) for r in caplog.records
        if r.name == "evolution.core.dataset_builder" and "skipped" in r.msg
    ]


class TestScannerEdgeCases:
    """Shapes found in review: a malformed container hiding a valid nested
    value, an empty-list decoy, nesting too deep to decode, and integer
    literals too long to convert."""

    def test_malformed_closed_container_hides_its_nested_values(self):
        from evolution.core.dataset_builder import _iter_top_level

        assert list(_iter_top_level('{"a": [1, 2], broken}')) == []
        assert list(_iter_top_level('{"a": [1, 2], broken} [{"b": 1}]')) == [[{"b": 1}]]

    def test_stray_unclosed_brace_still_recovers(self):
        from evolution.core.dataset_builder import _iter_top_level

        assert list(_iter_top_level('if (x) { then [{"a": 1}]')) == [[{"a": 1}]]

    def test_empty_list_decoy_does_not_win(self):
        from evolution.core.dataset_builder import _extract_json_list

        text = 'Tags default to [].\n```json\n[{"a": 1}]\n```'
        assert _extract_json_list(text) == [{"a": 1}]

    def test_deep_nesting_is_unparseable_not_a_crash(self, caplog):
        import logging

        from evolution.core.dataset_builder import _extract_json_list
        from evolution.core.external_importers import parse_scoring_json

        caplog.set_level(logging.WARNING, logger="evolution.core.dataset_builder")
        with pytest.raises(ValueError, match="Could not parse"):
            _extract_json_list("[" * 100_000)
        assert parse_scoring_json("[" * 100_000) is None
        assert any("too deeply" in r.getMessage() for r in caplog.records)

    def test_overlong_integer_is_unparseable_not_a_crash(self):
        from evolution.core.dataset_builder import _extract_json_list
        from evolution.core.external_importers import parse_scoring_json

        huge = "1" * 5000
        assert parse_scoring_json('{"relevant": true, "n": ' + huge + "}") is None
        with pytest.raises(ValueError):
            _extract_json_list("[" + huge + "]")

    def test_attempt_cap_is_logged(self, caplog):
        import logging

        from evolution.core.dataset_builder import _extract_json_list

        caplog.set_level(logging.WARNING, logger="evolution.core.dataset_builder")
        with pytest.raises(ValueError):
            _extract_json_list("{x " * 300 + '[{"a": 1}]')
        assert any("decode attempts" in r.getMessage() for r in caplog.records)

    def test_error_messages_say_which_failure(self):
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError, match="parsed as int"):
            _extract_json_list("5")
        with pytest.raises(ValueError, match="not of the expected contents"):
            _extract_json_list("[1, 2, 3]")

    @pytest.mark.parametrize("text", [[], {}, 5, None])
    def test_object_extractor_rejects_non_string_input(self, text):
        from evolution.core.dataset_builder import _extract_json_object

        with pytest.raises(ValueError, match="Could not parse"):
            _extract_json_object(text)


class TestWrapperKeyEdgeCases:
    def test_wrapper_holding_scalars_is_shape_error(self):
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError, match="shape"):
            _extract_json_list('{"test_cases": [1, 2]}', wrapper_key="test_cases")

    def test_scalar_wrapper_then_real_list(self):
        from evolution.core.dataset_builder import _extract_json_list

        text = '{"test_cases": [1, 2]} [{"a": 1}]'
        assert _extract_json_list(text, wrapper_key="test_cases") == [{"a": 1}]

    def test_wrapper_with_non_list_value_raises(self):
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError):
            _extract_json_list('{"test_cases": "x"}', wrapper_key="test_cases")

    def test_empty_wrapped_list_is_empty(self):
        from evolution.core.dataset_builder import _extract_json_list

        assert _extract_json_list('{"test_cases": []}', wrapper_key="test_cases") == []


class TestPartialAndWrappedLists:
    """One bad item, or a wrapper object, must not throw away an otherwise
    usable generation — that call is the run's single expensive one."""

    @pytest.fixture(autouse=True)
    def _warnings(self, caplog):
        import logging

        caplog.set_level(logging.WARNING, logger="evolution.core.dataset_builder")

    def test_null_item_skipped_with_count(self, caplog):
        from evolution.core.dataset_builder import _extract_json_list

        assert _extract_json_list('[{"a": 1}, null]') == [{"a": 1}]
        assert _skip_counts(caplog) == [(1, 2)]

    def test_wrapper_key_unwrapped(self):
        from evolution.core.dataset_builder import _extract_json_list

        assert _extract_json_list(
            '{"test_cases": [{"a": 1}]}', wrapper_key="test_cases",
        ) == [{"a": 1}]

    def test_wrapper_ignored_without_key(self):
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError):
            _extract_json_list('{"test_cases": [{"a": 1}]}')

    def test_wrapped_list_inside_noisy_prose(self):
        from evolution.core.dataset_builder import _extract_json_list

        text = 'see [1]:\n```json\n{"test_cases": [{"a": 1}]}\n```'
        assert _extract_json_list(text, wrapper_key="test_cases") == [{"a": 1}]

    def test_scalar_list_still_shape_error(self):
        from evolution.core.dataset_builder import _extract_json_list

        with pytest.raises(ValueError, match="shape"):
            _extract_json_list("[1, 2, 3]")

    def test_empty_list_unchanged(self):
        from evolution.core.dataset_builder import _extract_json_list

        assert _extract_json_list("[]") == []
