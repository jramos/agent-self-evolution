import json

import pytest

from evolution.core.strict_json import DuplicateKeyError, loads_unique


class TestLoadsUnique:
    def test_top_level_duplicate(self):
        with pytest.raises(DuplicateKeyError) as e:
            loads_unique('{"a":1,"a":2}')
        assert e.value.key == "a"
        assert str(e.value) == "duplicate key 'a'"

    def test_nested_duplicate(self):
        with pytest.raises(DuplicateKeyError) as e:
            loads_unique('{"a":{"b":1,"b":2}}')
        assert e.value.key == "b"

    def test_distinct_keys_load(self):
        assert loads_unique('{"a":1,"b":[{"c":2}]}') == {"a": 1, "b": [{"c": 2}]}

    def test_bad_json_still_raises_json_decode_error(self):
        with pytest.raises(json.JSONDecodeError):
            loads_unique('{"a":')

    def test_escaped_duplicate_is_a_duplicate(self):
        with pytest.raises(DuplicateKeyError):
            loads_unique('{"split":"a","spl\\u0069t":"b"}')

    def test_case_distinct_keys_are_not_duplicates(self):
        assert loads_unique('{"Split":"a","split":"b"}') == {"Split": "a", "split": "b"}
