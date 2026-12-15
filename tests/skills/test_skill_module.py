"""Tests for skill module loading and parsing."""

import dspy
import litellm
import pytest

import evolution.core.lm_timing_callback as ltc
from evolution.core.lm_integrity import LMOutputTruncated, LMOutputUnverified
from evolution.core.lm_timing_callback import COST_LEDGER
from evolution.skills.skill_module import (
    SkillModule,
    load_skill,
    reassemble_skill,
    split_frontmatter,
)
from tests.core.test_lm_cost_seam import _amock_only, _mock_only
from tests.core.test_lm_integrity_seam import _body


SAMPLE_SKILL = """---
name: test-skill
description: A skill for testing things
version: 1.0.0
metadata:
  hermes:
    tags: [testing]
---

# Test Skill — Testing Things

## When to Use
Use this when you need to test things.

## Procedure
1. First, do the thing
2. Then, verify it worked
3. Report results

## Pitfalls
- Don't forget to check edge cases
"""


class TestLoadSkill:
    def test_parses_frontmatter(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        assert skill["name"] == "test-skill"
        assert skill["description"] == "A skill for testing things"
        assert "version: 1.0.0" in skill["frontmatter"]

    def test_parses_body(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        assert "# Test Skill" in skill["body"]
        assert "## Procedure" in skill["body"]
        assert "Don't forget" in skill["body"]

    def test_raw_contains_everything(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        assert skill["raw"] == SAMPLE_SKILL

    def test_path_is_stored(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        assert skill["path"] == skill_file

    def test_a_skill_directory_loads_its_skill_md(self, tmp_path):
        (tmp_path / "SKILL.md").write_text(SAMPLE_SKILL)
        skill = load_skill(tmp_path)
        assert skill["name"] == "test-skill"
        assert skill["path"] == tmp_path / "SKILL.md"

    def test_a_directory_without_skill_md_names_the_path(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="SKILL.md"):
            load_skill(tmp_path)

    def test_a_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="nope.md"):
            load_skill(tmp_path / "nope.md")

    def test_a_symlinked_directory_keeps_the_given_path(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        (real / "SKILL.md").write_text(SAMPLE_SKILL)
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        assert load_skill(link)["path"] == link / "SKILL.md"


class TestSplitFrontmatter:
    @pytest.mark.parametrize(
        "raw",
        [SAMPLE_SKILL, "# No frontmatter\n\nBody.\n", "---\nonly one marker\n", "  ---\nx: 1\n---\nBody\n"],
        ids=["with_frontmatter", "without", "single_marker", "leading_space"],
    )
    def test_matches_load_skill(self, tmp_path, raw):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(raw)
        skill = load_skill(skill_file)
        assert split_frontmatter(raw) == (skill["frontmatter"], skill["body"])

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("---\nname: a\ndescription: x --- y\n---\nBody\n", ("name: a\ndescription: x --- y", "Body")),
            ("---\nname: a\n---\nIntro\n\n---\n\nMore\n", ("name: a", "Intro\n\n---\n\nMore")),
            ("---\nname: a\n---  \nBody\n", ("name: a", "Body")),
            ("---\r\nname: a\r\n---\r\nBody\r\n", ("name: a", "Body")),
            ("---\nname: a\n---", ("name: a", "")),
            ("---\n---\nBody\n", ("", "Body")),
            ("---\ndescription: |\n  ---\n  more\n---\nBody\n", ("description: |\n  ---\n  more", "Body")),
            ("---\ndescription: a ---\nb: c\n---\nBody\n", ("description: a ---\nb: c", "Body")),
            ("  ---\nx: 1\n---\nBody\n", ("x: 1", "Body")),
            ("\n\n---\nname: a\n---\nB", ("name: a", "B")),
        ],
        ids=["dashes_in_value", "body_rules_kept", "closer_trailing_space", "crlf", "closer_at_eof",
             "empty_header", "indented_dashes_in_block_scalar", "unicode_line_separator_in_value",
             "spaces_before_opener", "blank_lines_before_opener"],
    )
    def test_splits_only_on_delimiter_lines(self, raw, expected):
        assert split_frontmatter(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        ["----\nname: a\n----\nBody\n", "---x\nname: a\n---\nBody\n", "---\nname: a\n--- not a closer\n",
         "---\nname: a\n  ---\nBody\n"],
        ids=["four_dash_opener", "text_after_opener", "no_closing_line", "indented_closer"],
    )
    def test_text_without_a_delimited_header_is_all_body(self, raw):
        assert split_frontmatter(raw) == ("", raw)

    def test_inverts_reassemble_skill(self):
        frontmatter = "name: demo\ndescription: d"
        body = "## Steps\n\n1. Do it.\n"
        assert split_frontmatter(reassemble_skill(frontmatter, body)) == (frontmatter, body.strip())


class TestReassembleSkill:
    def test_roundtrip(self, tmp_path):
        skill_file = tmp_path / "SKILL.md"
        skill_file.write_text(SAMPLE_SKILL)
        skill = load_skill(skill_file)

        reassembled = reassemble_skill(skill["frontmatter"], skill["body"])
        assert "---" in reassembled
        assert "name: test-skill" in reassembled
        assert "# Test Skill" in reassembled

    def test_preserves_frontmatter(self):
        frontmatter = "name: my-skill\ndescription: Does stuff"
        body = "# My Skill\nDo the thing."
        result = reassemble_skill(frontmatter, body)

        assert result.startswith("---\n")
        assert "name: my-skill" in result
        assert "# My Skill" in result

    def test_evolved_body_replaces_original(self):
        frontmatter = "name: my-skill\ndescription: Does stuff"
        evolved_body = "# EVOLVED\nNew and improved procedure."
        result = reassemble_skill(frontmatter, evolved_body)

        assert "EVOLVED" in result
        assert "New and improved" in result

    @pytest.mark.parametrize(
        "body",
        [
            "---\nname: gepa-imagined-skill\ndescription: hallucinated\n---\n\n# Real Body\nThe actual evolved content.",
            "---\n\n## Setup\n\nInstall it.\n\n---\n\n## Use\n\nRun it.",
        ],
        ids=["mimicked_header", "leading_rule"],
    )
    def test_keeps_the_evolved_body_verbatim(self, body, caplog):
        frontmatter = "name: my-skill\ndescription: real description"
        with caplog.at_level("WARNING", logger="evolution.skills.skill_module"):
            result = reassemble_skill(frontmatter, body)
        assert result == f"---\n{frontmatter}\n---\n\n{body}\n"
        assert split_frontmatter(result) == (frontmatter, body)
        assert caplog.records == []

    def test_only_leading_whitespace_is_trimmed_from_the_body(self):
        assert reassemble_skill("a: b", "\n  body  \n") == "---\na: b\n---\n\nbody  \n\n"


class TestSkillModuleGEPAContract:
    """Lock the contract that GEPA mutates the same place forward() reads.

    GEPA mutates Predict.signature.instructions, not arbitrary module attributes.
    If skill_text and signature.instructions diverge, GEPA's mutations are silently
    discarded and holdout deltas are meaningless.
    """

    def test_skill_text_is_signature_instructions(self):
        module = SkillModule("HELLO SKILL BODY")

        assert module.skill_text == "HELLO SKILL BODY"
        # ChainOfThought wraps a Predict named `predict`; that's the signature
        # GEPA mutates via named_predictors(). skill_text must point at the
        # same surface or mutations are silently lost.
        assert module.predictor.predict.signature.instructions == "HELLO SKILL BODY"

    def test_skill_text_mutation_round_trip(self):
        module = SkillModule("INITIAL")

        module.predictor.predict.signature = (
            module.predictor.predict.signature.with_instructions("MUTATED")
        )

        assert module.skill_text == "MUTATED"

    def test_named_predictors_exposes_skill_signature(self):
        # GEPA discovers what to mutate via named_predictors(); confirm our
        # skill body is reachable through that traversal.
        module = SkillModule("REACHABLE")

        names_and_instructions = [
            (name, p.signature.instructions) for name, p in module.named_predictors()
        ]
        assert any(
            instructions == "REACHABLE" for _, instructions in names_and_instructions
        ), names_and_instructions


def _mock_lm(finish_reason: str, content: str, **kwargs) -> dspy.LM:
    return dspy.LM(
        "openai/gpt-4.1",
        max_tokens=50,
        api_key="sk-fake",
        cache=False,
        mock_response=_body("gpt-4.1-2025-04-14", finish_reason, content),
        **kwargs,
    )


@pytest.fixture
def lm_seam(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "completion", _mock_only)
    monkeypatch.setattr(litellm, "acompletion", _amock_only)
    monkeypatch.setattr(ltc, "_COST_RECORDING", True)
    monkeypatch.setattr(litellm, "success_callback", list(litellm.success_callback or []))
    COST_LEDGER.reset()
    yield
    COST_LEDGER.reset()


SKILL_CONTENT = "[[ ## reasoning ## ]]\nr\n\n[[ ## output ## ]]\ncut off"


@pytest.mark.usefixtures("lm_seam")
class TestSkillModuleIntegrity:
    def test_truncated_task_output_raises(self):
        module = SkillModule("Do the thing.")
        with dspy.context(lm=_mock_lm("length", SKILL_CONTENT)):
            with pytest.raises(LMOutputTruncated) as excinfo:
                module(task_input="x")
        assert excinfo.value.role == "task"

    def test_content_filter_task_raises_unverified(self):
        module = SkillModule("Do the thing.")
        with dspy.context(lm=_mock_lm("content_filter", SKILL_CONTENT)):
            with pytest.raises(LMOutputUnverified):
                module(task_input="x")

    def test_complete_task_output_returns(self):
        module = SkillModule("Do the thing.")
        with dspy.context(lm=_mock_lm("stop", SKILL_CONTENT)):
            assert module(task_input="x").output == "cut off"
        assert COST_LEDGER.integrity_summary()["by_role"]["task"]["gpt-4.1"]["responses"] == 1

    def test_behavioral_branch_makes_no_lm_call(self):
        module = SkillModule("Do the thing.")
        with dspy.context(lm=_mock_lm("length", SKILL_CONTENT)):
            module(task_input="x", closed_loop_task_id="t")
        assert COST_LEDGER.integrity_summary()["by_role"] == {}
