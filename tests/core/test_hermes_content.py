import json

import pytest

from evolution.core.hermes_content import (
    HERMES_CONTENT_JSON_PREFIX,
    hermes_content_text,
    mined_turn_text,
)

P = HERMES_CONTENT_JSON_PREFIX


@pytest.mark.parametrize("raw,expected", [
    ("plain", ("plain", False)),
    ('[{"type":"text","text":"literal"}]', ('[{"type":"text","text":"literal"}]', False)),
    (P + json.dumps([{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"},
                     {"type": "output_text", "text": "c"}, " d "]), ("a\nb\nc\nd", False)),
    (P + json.dumps([{"type": "text", "text": "see plot"},
                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]),
     ("see plot", True)),
    (P + json.dumps([{"type": "image_url", "image_url": {"url": "x"}}]), (None, True)),
    (P + json.dumps({"type": "text", "text": "solo"}), ("solo", False)),
    (P + "{not json", (None, False)),
    (None, (None, False)),
    (7, (None, False)),
    ({"type": "text", "text": "x"}, (None, False)),
])
def test_projection(raw, expected):
    assert hermes_content_text(raw) == expected


@pytest.mark.parametrize("part", [
    {"type": "text"}, {"type": "text", "text": 5}, {"type": "output_text", "text": None},
    {"text": "no type"}, None, 3, ["nested"],
])
def test_malformed_parts_are_non_text(part):
    assert hermes_content_text(P + json.dumps([{"type": "text", "text": "ok"}, part])) == ("ok", True)
    assert hermes_content_text(P + json.dumps([part])) == (None, True)


def test_scalar_envelopes():
    assert hermes_content_text(P + json.dumps("hi")) == ("hi", False)
    for scalar in ("42", "null", "true"):
        assert hermes_content_text(P + scalar) == (None, False)


def test_already_decoded_list_is_projected():
    assert hermes_content_text([{"type": "text", "text": "x"}]) == ("x", False)


def test_turn_policy():
    mixed = P + json.dumps([{"type": "text", "text": "see plot"}, {"type": "image_url", "image_url": {}}])
    assert mined_turn_text("user", mixed) == ""
    assert mined_turn_text("assistant", mixed) == "see plot"
    assert mined_turn_text("user", P + "{bad") == ""
    assert mined_turn_text("user", "plain") == "plain"
    assert mined_turn_text("user", 7) is None


def test_deeply_nested_envelope_is_not_text():
    assert hermes_content_text(P + "[" * 200000) == (None, False)
    assert mined_turn_text("user", P + "[" * 200000) == ""


def test_decoded_dict_is_not_text():
    assert mined_turn_text("user", {"type": "text", "text": "x"}) is None
