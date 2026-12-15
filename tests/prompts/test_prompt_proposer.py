"""Tests for PromptSectionProposer — sentinel-preserving GEPA proposal fn."""
from __future__ import annotations

from unittest.mock import MagicMock

import dspy
import pytest
from dspy.utils.exceptions import AdapterParseError

from evolution.core.lm_integrity import LMOutputTruncated, LMOutputUnverified
from evolution.core.lm_timing_callback import COST_LEDGER
from evolution.prompts.prompt_module import (
    _close_sentinel,
    _open_sentinel,
    _render_instructions,
)
from evolution.prompts.prompt_proposer import (
    PromptSectionProposer,
    extract_and_rebuild,
)
from tests.skills.test_budget_aware_proposer import (  # noqa: F401 — fixture used by name
    _cut_reflection_lm,
    _reflection_lm,
    reflection_seam,
)


SECTION = "MEMORY_GUIDANCE"


def _wrapped(body: str) -> str:
    return _render_instructions(SECTION, body)


def test_extract_and_rebuild_round_trips_sentinels():
    candidate = _wrapped("a refined body")
    rebuilt = extract_and_rebuild(candidate, SECTION)
    # The rebuilt instructions still carry intact sentinels around the new body.
    assert _open_sentinel(SECTION) in rebuilt
    assert _close_sentinel(SECTION) in rebuilt
    assert "a refined body" in rebuilt


def test_proposer_only_acts_on_its_component():
    proposer = PromptSectionProposer(
        section_name=SECTION, baseline_chars=100,
    )
    # A request that doesn't include our component returns empty.
    out = proposer(
        candidate={"passthrough.predict": _wrapped("x")},
        reflective_dataset={},
        components_to_update=["something.else"],
    )
    assert out == {}


def test_proposer_rebuilds_sentinel_region(monkeypatch):
    proposer = PromptSectionProposer(section_name=SECTION, baseline_chars=100)

    # Stub the LM proposal: return a full-instructions string with the
    # sentinel region edited.
    fake_pred = MagicMock()
    fake_pred.improved_instruction = _wrapped("LM-revised memory guidance")
    proposer.propose = MagicMock(return_value=fake_pred)

    out = proposer(
        candidate={"passthrough.predict": _wrapped("original")},
        reflective_dataset={"passthrough.predict": [{"Feedback": "be clearer"}]},
        components_to_update=["passthrough.predict"],
    )
    assert "passthrough.predict" in out
    assert "LM-revised memory guidance" in out["passthrough.predict"]
    assert _open_sentinel(SECTION) in out["passthrough.predict"]


def test_proposer_raises_on_sentinel_loss():
    from evolution.prompts.prompt_module import SentinelParseError

    proposer = PromptSectionProposer(section_name=SECTION, baseline_chars=100)
    fake_pred = MagicMock()
    fake_pred.improved_instruction = "the model dropped the sentinels entirely"
    proposer.propose = MagicMock(return_value=fake_pred)

    import pytest
    with pytest.raises(SentinelParseError):
        proposer(
            candidate={"passthrough.predict": _wrapped("original")},
            reflective_dataset={"passthrough.predict": [{"Feedback": "x"}]},
            components_to_update=["passthrough.predict"],
        )
    assert proposer.sentinel_failures == 1


def test_proposer_target_tracks_max_growth():
    from evolution.prompts.prompt_proposer import PromptSectionProposer

    assert PromptSectionProposer("S", baseline_chars=250, max_growth=0.2).target_chars == 275
    assert PromptSectionProposer("S", baseline_chars=250, max_growth=2.0).target_chars == 725


def _call_prompt_proposer(proposer: PromptSectionProposer) -> dict[str, str]:
    return proposer(
        candidate={"passthrough.predict": _wrapped("original")},
        reflective_dataset={"passthrough.predict": [{"Feedback": "f"}]},
        components_to_update=["passthrough.predict"],
    )


@pytest.mark.usefixtures("reflection_seam")
class TestPromptReflectionIntegrity:
    def test_truncated_reflection_raises_and_counts(self):
        """The sentinel region closed before the cut, and the reply is still
        refused: a cut reply is never trusted on its sentinels."""
        proposer = PromptSectionProposer(section_name=SECTION, baseline_chars=100)
        with dspy.context(lm=_reflection_lm("length", _wrapped("revised"))):
            with pytest.raises(LMOutputTruncated) as excinfo:
                _call_prompt_proposer(proposer)
        assert excinfo.value.role == "reflection"
        assert proposer.reflection_counts() == {"attempted": 1, "truncated": 1, "unverified": 0}
        assert proposer.sentinel_failures == 0
        assert COST_LEDGER.summary()["by_model"]["gpt-4.1"]["calls"] == 1

    def test_content_filter_reflection_raises_unverified(self):
        proposer = PromptSectionProposer(section_name=SECTION, baseline_chars=100)
        with dspy.context(lm=_reflection_lm("content_filter", _wrapped("revised"))):
            with pytest.raises(LMOutputUnverified):
                _call_prompt_proposer(proposer)
        assert proposer.reflection_counts() == {"attempted": 1, "truncated": 0, "unverified": 1}
        assert COST_LEDGER.summary()["by_model"]["gpt-4.1"]["calls"] == 1

    def test_unparseable_truncated_reflection_counts(self):
        proposer = PromptSectionProposer(section_name=SECTION, baseline_chars=100)
        with dspy.context(lm=_cut_reflection_lm()):
            with pytest.raises(LMOutputTruncated) as excinfo:
                _call_prompt_proposer(proposer)
        assert isinstance(excinfo.value.__cause__, AdapterParseError)
        assert proposer.reflection_counts() == {"attempted": 1, "truncated": 1, "unverified": 0}
        assert proposer.all_proposals_incomplete() is True

    def test_complete_reflection_unchanged(self):
        proposer = PromptSectionProposer(section_name=SECTION, baseline_chars=100)
        improved = _wrapped("LM-revised memory guidance")
        with dspy.context(lm=_reflection_lm("stop", improved)):
            out = _call_prompt_proposer(proposer)
        assert out == {"passthrough.predict": extract_and_rebuild(improved, SECTION)}
        assert "LM-revised memory guidance" in out["passthrough.predict"]
        assert proposer.reflection_counts() == {"attempted": 1, "truncated": 0, "unverified": 0}
        assert COST_LEDGER.summary()["by_model"]["gpt-4.1"]["calls"] == 1
