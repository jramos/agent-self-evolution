"""The selector surface hashes exactly what the selector prompt varies on."""

from __future__ import annotations

import pytest

from evolution.tools.tool_module import _render_manifest_for_prompt
from evolution.tools.tool_source import (
    ToolEntry,
    ToolManifest,
    selector_surface_sha256,
    selector_surface_text,
)


def _manifest(*tools: tuple[str, str, dict]) -> ToolManifest:
    return ToolManifest(
        tools=tuple(ToolEntry(name=n, description=d, input_schema=s) for n, d, s in tools)
    )


def _render(manifest: ToolManifest, target: str = "a") -> str:
    return _render_manifest_for_prompt(manifest, target, manifest.find_tool(target).description)


_BASE = _manifest(("a", "A.", {}), ("b", "B.", {"type": "object"}))

_CASES = {
    "schema_only": _manifest(("a", "A.", {"x": 1}), ("b", "B.", {})),
    "reorder": _manifest(("b", "B.", {"type": "object"}), ("a", "A.", {})),
    "neighbour_desc": _manifest(("a", "A.", {}), ("b", "B. changed", {"type": "object"})),
    "target_desc": _manifest(("a", "A. changed", {}), ("b", "B.", {"type": "object"})),
    "added_tool": _manifest(("a", "A.", {}), ("b", "B.", {"type": "object"}), ("c", "C.", {})),
    "rename": _manifest(("a", "A.", {}), ("bb", "B.", {"type": "object"})),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_surface_agrees_with_rendered_selector_prompt(case: str):
    other = _CASES[case]
    assert (_render(_BASE) == _render(other)) == (
        selector_surface_sha256(_BASE) == selector_surface_sha256(other)
    )


def test_surface_is_order_and_schema_insensitive():
    for case in ("schema_only", "reorder"):
        assert (selector_surface_sha256(_BASE) == selector_surface_sha256(_CASES[case])) is True


def test_surface_sees_neighbour_descriptions():
    assert (
        selector_surface_sha256(_BASE) == selector_surface_sha256(_CASES["neighbour_desc"])
    ) is False


def test_surface_text_is_sorted_name_description_pairs():
    assert selector_surface_text(_CASES["reorder"]) == '[["a", "A."], ["b", "B."]]'
