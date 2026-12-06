"""The deletion report lists baseline content the candidate no longer contains."""

import re

import pytest

from evolution.core.deletion_report import (
    PR_MAX_CHARS,
    PR_MAX_ITEM_CHARS,
    PR_MAX_ITEMS,
    _parse,
    _sentences,
    build_deletion_report,
    console_summary,
    has_missing,
    render_section,
)


def _missing(report: dict, kind: str) -> list[str]:
    return report[kind]["not_found"]


def _fence_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if re.fullmatch(r"`{3,}", line)]


class TestParseHeadings:
    def test_atx_heading_with_closing_hashes(self):
        assert _parse("## Lessons learned ##\n").headings == ["Lessons learned"]

    def test_setext_headings(self):
        doc = _parse("Title\n=====\n\nSection\n-------\n")
        assert doc.headings == ["Title", "Section"]
        assert doc.prose == []

    def test_thematic_breaks_are_ignored(self):
        doc = _parse("Intro text here.\n\n---\n\n* * *\n\n- - -\n\n___\n\nOutro text here.\n")
        assert doc.headings == []
        assert doc.prose == ["Intro text here.", "Outro text here."]


class TestParseFences:
    def test_backtick_and_tilde_fences_yield_code_lines(self):
        doc = _parse("```bash\nmake check\n\npytest -q\n```\n\n~~~\nuv sync\n~~~\n")
        assert doc.code == ["make check", "pytest -q", "uv sync"]
        assert doc.prose == []

    def test_fence_content_is_not_parsed_as_markdown(self):
        doc = _parse("```\n## not a heading\n<!-- kept -->\n```\n")
        assert doc.headings == []
        assert doc.code == ["## not a heading", "<!-- kept -->"]

    def test_close_line_with_trailing_text_does_not_close(self):
        doc = _parse("```\nfirst\n``` extra\nsecond\n```\n\nAfter the fence.\n")
        assert doc.code == ["first", "``` extra", "second"]
        assert doc.prose == ["After the fence."]

    def test_longer_run_closes_a_shorter_fence(self):
        doc = _parse("```\ninside\n````\n\nAfter the fence.\n")
        assert doc.code == ["inside"]
        assert doc.prose == ["After the fence."]

    def test_longer_outer_fence_contains_a_shorter_run(self):
        doc = _parse("````\n```\nnested\n```\n````\n")
        assert doc.code == ["```", "nested", "```"]

    def test_fence_nested_under_a_list_item(self):
        doc = _parse(
            "1. Step one\n\n    ```bash\n    make deploy\n    ## not a heading\n    ```\n\nAfter.\n"
        )
        assert doc.code == ["make deploy", "## not a heading"]
        assert doc.headings == []
        assert doc.prose == ["Step one", "After."]

    def test_backtick_opener_with_backticks_after_it_is_not_a_fence(self):
        doc = _parse("```make check``` runs everything.\n\n## Next\n")
        assert doc.headings == ["Next"]
        assert doc.code == ["make check"]

    def test_unclosed_fence_runs_to_end(self):
        assert _parse("```\nmake all\n## still code\n").code == ["make all", "## still code"]


class TestParseInlineCode:
    def test_single_and_double_backtick_spans(self):
        doc = _parse("Run `make check` then ``git log `x` -1`` daily.\n")
        assert doc.code == ["make check", "git log `x` -1"]
        assert doc.prose == ["Run `make check` then ``git log `x` -1`` daily."]

    def test_odd_backslashes_escape_the_opener(self):
        assert _parse("Literal \\`not code` here.\n").code == []

    def test_even_backslashes_do_not_escape_the_opener(self):
        assert _parse("Path \\\\`is code` here.\n").code == ["is code"]

    def test_span_may_cross_a_line_break(self):
        assert _parse("Use `git push\n--force-with-lease` carefully.\n").code == [
            "git push --force-with-lease"
        ]

    def test_unmatched_opener_is_literal(self):
        assert _parse("A lone ` backtick.\n").code == []


class TestParseUnits:
    def test_list_items_are_separate_units_including_nested(self):
        doc = _parse("1. Build it\n   with care.\n2. Test it\n   - nested step\n3. Ship it\n")
        assert doc.prose == ["Build it with care.", "Test it", "nested step", "Ship it"]

    def test_table_rows_are_units_and_separators_ignored(self):
        doc = _parse("| Command | Use |\n|---|:--:|\n| make | build |\n")
        assert doc.prose == ["Command Use", "make build"]

    def test_blockquote_lines_group_into_one_unit(self):
        assert _parse("> First line\n> second line\n").prose == ["First line second line"]

    def test_multiline_html_comment_is_skipped(self):
        doc = _parse("Before.\n\n<!-- hidden\n## also hidden\n-->\nAfter.\n")
        assert doc.headings == []
        assert doc.prose == ["Before.", "After."]

    def test_mid_line_comment_opener_is_text(self):
        doc = _parse(
            "Mark regions with the `<!--` opener sentinel.\n\n## Lessons\n\n"
            "Never force-push the release branch again.\n"
        )
        assert doc.headings == ["Lessons"]
        assert "<!--" in doc.code
        assert doc.prose[-1] == "Never force-push the release branch again."

    def test_closed_comment_inside_a_span_is_code(self):
        assert _parse("Wrap the region with `<!-- BEGIN -->` markers.\n").code == ["<!-- BEGIN -->"]

    def test_unterminated_line_start_comment_is_text(self):
        doc = _parse("# T\n<!-- open\n\ntext after the opener\n")
        assert doc.prose[-1] == "text after the opener"

    def test_crlf_line_endings(self):
        doc = _parse("# Title\r\n\r\nBody text here.\r\n")
        assert doc.headings == ["Title"]
        assert doc.prose == ["Body text here."]


_LESSON_BASELINE = """\
Use this skill when deploying the service.

## Lessons

Never force-push the release branch; a teammate lost two days of commits when history was rewritten.

Rotate the staging credentials after every incident review, because leaked tokens stayed valid for weeks.

Run `git push --force-with-lease` only on personal branches.

```bash
make check
```
"""


class TestBuildDeletionReport:
    def test_gutted_lesson_content_is_listed(self):
        report = build_deletion_report(_LESSON_BASELINE, "Use this skill when deploying the service.\n")
        assert _missing(report, "headings") == ["Lessons"]
        assert len(_missing(report, "prose")) == 3
        assert _missing(report, "code") == ["git push --force-with-lease", "make check"]
        assert report["prose"]["baseline_total"] == 4
        assert has_missing(report)

    def test_equivalent_rewrite_reports_no_headings_or_code(self):
        rewrite = """\
Use this skill whenever deploying the service.

## Lessons

Never force-push the release branch: a teammate once lost two days of commits after history was rewritten.

Rotate staging credentials after each incident review, since leaked tokens stayed valid for weeks.

Only run `git push --force-with-lease` on personal branches.

```bash
make check
```
"""
        report = build_deletion_report(_LESSON_BASELINE, rewrite)
        assert _missing(report, "headings") == []
        assert _missing(report, "code") == []
        assert len(_missing(report, "prose")) <= 1

    def test_pure_addition_reports_nothing(self):
        report = build_deletion_report(_LESSON_BASELINE, _LESSON_BASELINE + "\nAlso check the dashboards.\n")
        assert not has_missing(report)

    def test_merged_paragraphs_are_retained(self):
        baseline = (
            "Always rebuild the search index after schema migrations finish.\n\n"
            "Verify replica lag stays below thirty seconds before failover.\n"
        )
        merged = (
            "Always rebuild the search index after schema migrations finish, and "
            "verify replica lag stays below thirty seconds before failover.\n"
        )
        assert _missing(build_deletion_report(baseline, merged), "prose") == []

    def test_one_dropped_step_in_a_numbered_list(self):
        steps = [
            "Checkout the release branch locally",
            "Install pinned dependencies with the lockfile",
            "Apply database migrations against staging first",
            "Smoke test the dashboard endpoints",
            "Tag the release commit and push tags",
        ]
        baseline = "".join(f"{i}. {s}\n" for i, s in enumerate(steps, 1))
        candidate = "".join(f"{i}. {s}\n" for i, s in enumerate(steps[:2] + steps[3:], 1))
        assert _missing(build_deletion_report(baseline, candidate), "prose") == [steps[2]]

    def test_dropped_table_row(self):
        baseline = "| Command | Purpose |\n|---|---|\n| make lint | style checks |\n| make audit | dependency audit |\n"
        candidate = "| Command | Purpose |\n|---|---|\n| make lint | style checks |\n"
        assert _missing(build_deletion_report(baseline, candidate), "prose") == [
            "make audit dependency audit"
        ]

    def test_short_unit_compared_by_exact_text(self):
        assert _missing(build_deletion_report("- Run tests.\n", "- Run all tests.\n"), "prose") == [
            "Run tests."
        ]
        assert _missing(build_deletion_report("- Run tests.\n", "- run TESTS.\n"), "prose") == []

    def test_stopword_heavy_lesson_compared_by_exact_text(self):
        lesson = "Do not do it before you have it."
        assert _missing(build_deletion_report(f"{lesson}\n", "Something else entirely.\n"), "prose") == [lesson]
        assert _missing(build_deletion_report(f"{lesson}\n", f"{lesson}\n"), "prose") == []

    def test_shared_function_words_do_not_count_as_retention(self):
        lesson = "Never deploy on Fridays when you have doubts about the rollback."
        unrelated = "When you have time, read about the history of the project."
        assert _missing(build_deletion_report(f"{lesson}\n", f"{unrelated}\n"), "prose") == [lesson]

    def test_duplicates_are_counted_once(self):
        report = build_deletion_report("## Notes\n\n## Notes\n", "")
        assert report["headings"] == {"baseline_total": 1, "not_found": ["Notes"]}

    def test_empty_baseline(self):
        report = build_deletion_report("", "Anything.\n")
        assert all(report[k] == {"baseline_total": 0, "not_found": []} for k in ("headings", "prose", "code"))

    def test_empty_candidate_lists_everything(self):
        report = build_deletion_report(_LESSON_BASELINE, "")
        assert all(len(report[k]["not_found"]) == report[k]["baseline_total"] for k in report)


def _report_with(prose: list[str], headings=(), code=()) -> dict:
    return {
        "headings": {"baseline_total": len(headings) + 1, "not_found": list(headings)},
        "prose": {"baseline_total": len(prose) + 1, "not_found": list(prose)},
        "code": {"baseline_total": len(code) + 1, "not_found": list(code)},
    }


class TestConsoleSummary:
    def test_none_when_nothing_missing(self):
        assert console_summary(_report_with([])) is None

    def test_exact_format(self):
        report = _report_with(["p1", "p2"], headings=["h"], code=["c"])
        assert console_summary(report) == (
            "Not found in the candidate: 1/2 headings, 2/3 prose units "
            "(low lexical retention), 1/2 code — see gate_decision.json"
        )


class TestRenderSection:
    def test_empty_when_nothing_missing(self):
        assert render_section(_report_with([]), heading="## X") == []

    def test_items_render_inside_a_fence_longer_than_any_backtick_run(self):
        hostile = ["```bash", "~~~", "`` and ~~~", "<!-- comment"]
        lines = render_section(_report_with(hostile), heading="## X")
        fences = _fence_lines(lines)
        assert len(fences) == 2 and fences[0] == fences[1] == "````"
        opener = lines.index("````")
        assert lines[opener + 1 : opener + 1 + len(hostile)] == hostile

    def test_each_kind_gets_its_own_balanced_fence(self):
        lines = render_section(_report_with(["p"], headings=["h"], code=["c"]), heading="## X")
        assert len(_fence_lines(lines)) == 6
        assert lines[0] == "## X"
        assert "**Headings (1 of 2)**" in lines

    def test_item_and_count_caps(self):
        prose = [f"prose unit number {i} " + "x" * 200 for i in range(25)]
        lines = render_section(
            _report_with(prose), heading="### X",
            max_items=PR_MAX_ITEMS, max_item_chars=PR_MAX_ITEM_CHARS, max_chars=PR_MAX_CHARS,
        )
        shown = [line for line in lines if line.startswith("prose unit number")]
        assert len(shown) == PR_MAX_ITEMS
        assert all(len(line) == PR_MAX_ITEM_CHARS and line.endswith("…") for line in shown)
        assert lines[-1] == "… 15 more not shown — the full list is in the run's gate_decision.json"

    def test_char_cap_stops_on_whole_items_and_never_ends_in_a_fence(self):
        prose = [f"unit {i} " + "y" * 100 for i in range(10)]
        code = [f"cmd {i} " + "z" * 100 for i in range(10)]
        lines = render_section(
            _report_with(prose, code=code), heading="### X",
            max_items=10, max_item_chars=120, max_chars=1500,
        )
        text = "\n".join(lines)
        assert len(text) <= 1500
        assert len(_fence_lines(lines)) % 2 == 0
        shown = sum(1 for line in lines if line.startswith(("unit ", "cmd ")))
        assert lines[-1] == f"… {20 - shown} more not shown — the full list is in the run's gate_decision.json"

    def test_section_never_exceeds_max_chars(self):
        for cap in range(200, 2001):
            for width in (30, 77):
                prose = [f"{i} " + "p" * width for i in range(30)]
                code = [f"{i} " + "c" * (width // 2) for i in range(30)]
                lines = render_section(
                    _report_with(prose, code=code), heading="### X",
                    max_items=PR_MAX_ITEMS, max_item_chars=PR_MAX_ITEM_CHARS, max_chars=cap,
                )
                assert len("\n".join(lines)) <= cap, (cap, width)

    def test_uncapped_shows_everything(self):
        prose = [f"unit {i}" for i in range(25)]
        lines = render_section(_report_with(prose), heading="## X")
        assert sum(1 for line in lines if line.startswith("unit ")) == 25
        assert not lines[-1].startswith("…")


class TestSentenceSplitter:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Read a file. Write it back.", ["Read a file.", "Write it back."]),
            ("Use e.g. API responses here.", ["Use e.g. API responses here."]),
            ("Use i.e. JSON output.", ["Use i.e. JSON output."]),
            ("Pass No. 5 to it.", ["Pass No. 5 to it."]),
            ("Use (the old parser. It is slower) here.", ["Use (the old parser. It is slower) here."]),
            ('Say "Stop." Then go.', ['Say "Stop."', "Then go."]),
            ("Use `foo. Bar` literally.", ["Use `foo. Bar` literally."]),
            ("See https://x.io/a.b for v1.2 in ./foo.py now.", ["See https://x.io/a.b for v1.2 in ./foo.py now."]),
            ("Is it set? Yes! Go.", ["Is it set?", "Yes!", "Go."]),
            ("Note: this is one.", ["Note: this is one."]),
            ("Ends without a period", ["Ends without a period"]),
            ("See [docs.] Next.", ["See [docs.]", "Next."]),
            ("Ask J. Smith first.", ["Ask J. Smith first."]),
            ("Use option a. Then retry.", ["Use option a.", "Then retry."]),
            ("Lists files, dirs etc. and more.", ["Lists files, dirs etc. and more."]),
            ('Say "e.g. foo" here. Bar.', ['Say "e.g. foo" here.', "Bar."]),
        ],
    )
    def test_boundaries(self, text, expected):
        assert _sentences(text) == expected


class TestSentenceUnits:
    def test_drops_one_sentence_of_a_paragraph(self):
        base = "Search files by glob. Results are sorted by modification time. Hidden files are skipped."
        cand = "Search files by glob. Hidden files are skipped."
        report = build_deletion_report(base, cand, prose_units="sentence")
        assert _missing(report, "prose") == ["Results are sorted by modification time."]
        assert report["prose"]["baseline_total"] == 3

    def test_candidate_is_split_too(self):
        base = ("Rotate staging credentials after incident review because leaked tokens "
                "stayed valid for weeks during outages.")
        cand = ("Rotate staging credentials after incident review. Leaked tokens stayed valid "
                "for weeks. During outages notify the owner.")
        assert _missing(build_deletion_report(base, cand, prose_units="sentence"), "prose") == [base]
        assert _missing(build_deletion_report(base, cand), "prose") == []

    def test_list_items_split_and_tables_do_not(self):
        base = "- Retry once. Then escalate to the owner.\n\n| Retry. Escalate. | Keep together. |\n"
        cand = "- Retry once.\n\n| Retry. Escalate. | Keep together. |\n"
        report = build_deletion_report(base, cand, prose_units="sentence")
        assert _missing(report, "prose") == ["Then escalate to the owner."]
        assert report["prose"]["baseline_total"] == 3

    def test_blockquotes_stay_one_unit(self):
        report = build_deletion_report(
            "> First sentence here. Second sentence here.\n", "> First sentence here.\n",
            prose_units="sentence",
        )
        assert _missing(report, "prose") == []
        assert report["prose"]["baseline_total"] == 1

    def test_merged_sentence_retains_both(self):
        report = build_deletion_report(
            "Rotate credentials now. Verify replication lag.",
            "Rotate credentials now and verify replication lag.",
            prose_units="sentence",
        )
        assert _missing(report, "prose") == []

    @pytest.mark.parametrize(
        ("base", "cand"),
        [
            ("Read a file. Write it back.", "Read a file and write it back."),
            ("Returns JSON. Use for search.", "Returns JSON, use for search."),
        ],
    )
    def test_joined_short_sentences_are_retained(self, base, cand):
        assert _missing(build_deletion_report(base, cand, prose_units="sentence"), "prose") == []

    def test_a_dropped_short_sentence_is_still_listed(self):
        report = build_deletion_report("Read a file. Returns JSON.", "Read a file.", prose_units="sentence")
        assert _missing(report, "prose") == ["Returns JSON."]

    def test_long_input_splits_in_linear_time(self):
        import time
        text = "Word here. " * 20000
        start = time.perf_counter()
        assert len(_sentences(text)) == 20000
        assert time.perf_counter() - start < 1.0

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            build_deletion_report("a", "b", prose_units="word")


class TestParagraphModeUnchanged:
    def test_multi_sentence_paragraph_is_one_unit(self):
        report = build_deletion_report(
            "First sentence says alpha. Second sentence says beta.", "First sentence says alpha.",
        )
        assert report["prose"]["baseline_total"] == 1
        assert _missing(report, "prose") == []

    def test_explicit_paragraph_mode_matches_the_default(self):
        cand = "Use this skill when deploying the service.\n\nRun `make check`.\n"
        assert build_deletion_report(_LESSON_BASELINE, cand) == build_deletion_report(
            _LESSON_BASELINE, cand, prose_units="paragraph",
        )
