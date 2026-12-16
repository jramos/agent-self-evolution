"""ToolSource adapter for tool schemas defined in Python source.

Reads Hermes-Agent-shaped tool descriptions: top-level ``*_SCHEMA`` /
``*_SCHEMAS`` assignments in ``.py`` files. Description extraction is
purely AST-based — no module execution — and tolerates schemas whose
sibling fields use non-literal values (Name refs, function calls,
lists). Schemas whose description itself is not extractable via AST
(e.g., built from a function call) are dropped and surfaced through
``ToolManifest.dropped_tools`` so callers can see what was skipped.

The write primitive (``splice_entry``) splices the evolved description
into the source file's bytes at the AST-derived span, then atomically
replaces the file; ``apply_evolved`` is the deploy entry point, which
re-parses the tools directory and checks it for drift first. The
replacement is always a single-line ``repr()``-quoted literal so it
round-trips byte-equal as a value regardless of embedded newlines,
indent, or quote style. name_ref descriptions
modify the resolved constant's assignment rather than the schema
dict's "description" key.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path

from evolution.core.atomic_write import atomic_write_bytes
from evolution.core.deploy_target import DeployTargetChanged, require_unchanged
from evolution.tools.tool_source import (
    ApplyStatus,
    ToolEntry,
    ToolManifest,
    _plugin_cache_status,
    selector_surface_text,
)

logger = logging.getLogger(__name__)

# Matches Hermes-style schema-variable names. The leading underscore is
# optional (Hermes has ``_STATIC_CORE_SCHEMA`` as a module-private
# canonical form). ``_SCHEMA`` is a single tool; ``_SCHEMAS`` is a list.
_TOOL_NAME_PATTERN = re.compile(r"^_?[A-Z][A-Z0-9_]*_(SCHEMA|SCHEMAS)$")


class HermesToolSource:
    """Reads tool descriptions out of Python source via AST."""

    name = "hermes_source"

    def __init__(self, root: Path):
        self.root = Path(root)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def supports(self, path: Path) -> bool:
        """True iff ``path`` is a directory containing at least one ``.py``
        file with a top-level Assign whose target id matches
        ``_TOOL_NAME_PATTERN``.
        """
        candidate = Path(path)
        if not candidate.is_dir():
            return False
        for py_file in self._iter_py_files(candidate):
            try:
                tree = ast.parse(py_file.read_text())
            except (SyntaxError, OSError):
                continue
            for node in tree.body:
                if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
                    continue
                target = node.targets[0]
                if isinstance(target, ast.Name) and _TOOL_NAME_PATTERN.match(target.id):
                    return True
        return False

    def find_manifest(self, path: Path) -> ToolManifest | None:
        candidate = Path(path)
        if not self.supports(candidate):
            return None

        tools: list[ToolEntry] = []
        dropped: list[tuple[str, str]] = []

        for py_file in sorted(self._iter_py_files(candidate)):
            try:
                source = py_file.read_text()
                tree = ast.parse(source)
            except (SyntaxError, OSError) as exc:
                logger.warning("skipping %s: parse failed: %s", py_file, exc)
                continue

            # Build a one-shot lookup of top-level name -> Constant(str) value
            # for one-hop Name-ref resolution in the description field.
            name_consts = _collect_name_constants(tree)

            for node in tree.body:
                if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
                    continue
                target = node.targets[0]
                if not isinstance(target, ast.Name):
                    continue
                match = _TOOL_NAME_PATTERN.match(target.id)
                if not match:
                    continue

                kind_suffix = match.group(1)  # "SCHEMA" or "SCHEMAS"
                if kind_suffix == "SCHEMA":
                    self._consume_schema_node(
                        py_file=py_file,
                        var_name=target.id,
                        value=node.value,
                        name_consts=name_consts,
                        tools=tools,
                        dropped=dropped,
                    )
                else:  # SCHEMAS
                    if not isinstance(node.value, ast.List):
                        dropped.append(
                            (
                                f"<{target.id}>",
                                f"{py_file.name}: expected list literal for *_SCHEMAS, "
                                f"got {type(node.value).__name__}",
                            )
                        )
                        continue
                    for idx, elt in enumerate(node.value.elts):
                        self._consume_schema_node(
                            py_file=py_file,
                            var_name=f"{target.id}[{idx}]",
                            value=elt,
                            name_consts=name_consts,
                            tools=tools,
                            dropped=dropped,
                        )

        tools.sort(key=lambda t: t.name)
        confusable = _load_sidecar_confusable_neighbors(candidate)
        return ToolManifest(
            tools=tuple(tools),
            confusable_neighbors=confusable,
            dropped_tools=tuple(dropped),
        )

    def apply_evolved(
        self,
        source_path: Path,
        target_tool: str,
        new_description: str,
        *,
        expected_sha256: str,
    ) -> ApplyStatus:
        """Re-parse ``source_path`` (the tools directory) and splice
        ``new_description`` into ``target_tool``'s current location, if the
        manifest's selector surface still hashes to ``expected_sha256``.

        Raises ``DeployTargetChanged`` without writing when the directory no
        longer yields a manifest or the surface changed.
        """
        source_path = Path(source_path)
        skipped = _plugin_cache_status(source_path)
        if skipped is not None:
            return skipped
        try:
            current = self.find_manifest(source_path)
        except ValueError:
            # e.g. the schemas now yield zero tools: no manifest to compare.
            current = None
        found_text = selector_surface_text(current) if current is not None else None
        require_unchanged(
            writer="apply",
            target=str(source_path),
            unit="selector_surface",
            expected_sha256=expected_sha256,
            found_text=found_text,
        )
        try:
            entry = current.find_tool(target_tool)
        except KeyError:
            # The surface matched, so the target was never in the scored manifest.
            raise DeployTargetChanged(
                writer="apply",
                target=str(source_path),
                unit="selector_surface",
                expected_sha256=expected_sha256,
                found_sha256=expected_sha256,
            ) from None
        self.splice_entry(entry, new_description)
        return "applied"

    def splice_entry(self, entry: ToolEntry, new_description: str) -> None:
        """Write ``new_description`` at ``entry.source_location``.

        The location must come from a parse of the file as it is now. Other
        tools' bytes are left verbatim. Refuses to rewrite f-string-described
        tools (the caller must convert the description to a literal first)
        and any splice whose output would not parse as Python.
        """
        if entry.source_kind == "joined_str":
            raise ValueError(
                f"cannot apply evolved description to tool {entry.name!r}: "
                f"its description is an f-string. Rewrite the tool to use a "
                f"literal description and try again."
            )
        if entry.source_location is None:
            raise ValueError(
                f"tool {entry.name!r} has no source_location; adapter cannot write it back"
            )

        file_path, lineno, col_offset, end_lineno, end_col_offset = entry.source_location
        data = file_path.read_bytes()

        # CPython documents ast.col_offset as a byte offset into the UTF-8
        # encoded source. Splicing on raw bytes throughout — rather than on
        # decoded str chars — keeps the boundaries correct when the body
        # contains multi-byte chars (em-dashes, smart quotes, etc.).
        start_offset = _compute_byte_offset(data, lineno, col_offset)
        end_offset = _compute_byte_offset(data, end_lineno, end_col_offset)

        replacement = _format_replacement(new_description).encode("utf-8")
        new_bytes = data[:start_offset] + replacement + data[end_offset:]
        try:
            ast.parse(new_bytes, filename=str(file_path))
        except SyntaxError as exc:
            raise RuntimeError(
                f"Refusing to write {file_path}: spliced output would not parse "
                f"as Python ({exc}). Original file untouched."
            ) from exc

        atomic_write_bytes(file_path, new_bytes)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _iter_py_files(self, root: Path):
        for py_file in root.rglob("*.py"):
            if "__pycache__" in py_file.parts:
                continue
            yield py_file

    def _consume_schema_node(
        self,
        *,
        py_file: Path,
        var_name: str,
        value: ast.AST,
        name_consts: dict[str, ast.Constant],
        tools: list[ToolEntry],
        dropped: list[tuple[str, str]],
    ) -> None:
        """Extract one tool entry from a dict-shaped schema node, or drop."""
        if not isinstance(value, ast.Dict):
            dropped.append(
                (
                    f"<{var_name}>",
                    f"{py_file.name}: schema value is {type(value).__name__}, "
                    "not a dict literal — unreachable via pure AST",
                )
            )
            return

        name_value = _extract_name(value)
        if name_value is None:
            dropped.append(
                (
                    "<unparseable_name>",
                    f"{py_file.name}: {var_name} 'name' field is missing or not a string literal",
                )
            )
            return

        desc_result = _extract_description(value, name_consts)
        if desc_result is None:
            dropped.append(
                (
                    name_value,
                    f"{py_file.name}: {var_name} 'description' field is missing or "
                    "not extractable via pure AST",
                )
            )
            return

        description, source_kind, source_location_node = desc_result
        source_location = (
            py_file,
            source_location_node.lineno,
            source_location_node.col_offset,
            source_location_node.end_lineno,
            source_location_node.end_col_offset,
        )

        tools.append(
            ToolEntry(
                name=name_value,
                description=description,
                input_schema={},
                source_kind=source_kind,
                source_location=source_location,
            )
        )


def _compute_byte_offset(data: bytes, lineno: int, col_offset: int) -> int:
    """Convert AST ``(lineno, col_offset)`` (1-based line, 0-based col) to a
    byte offset into ``data``.

    CPython documents ``ast.AST.col_offset`` as a byte offset into the
    UTF-8-encoded source. This helper operates on the file's raw bytes so
    multi-byte chars (em-dashes, smart quotes, etc.) anywhere in the file
    don't skew the splice boundaries.
    """
    lines = data.splitlines(keepends=True)
    if lineno < 1 or lineno > len(lines):
        raise ValueError(f"lineno {lineno} out of range [1, {len(lines)}]")
    return sum(len(line) for line in lines[: lineno - 1]) + col_offset


def _format_replacement(new_description: str) -> str:
    """Return a Python source representation of ``new_description``.

    Uses ``repr()`` to produce a one-line escaped string literal. This
    guarantees:
      - exactly one parseable Python string literal,
      - byte-equal round-trip of the *value* on re-parse (no content drift
        from formatting tricks like injected indent),
      - safe splicing at any indentation, since the literal contains no
        embedded newlines.

    Multi-line descriptions come out as ``'line 1\\nline 2'`` — less pretty
    than triple-quoted but guaranteed to round-trip correctly.
    """
    return repr(new_description)


def _collect_name_constants(tree: ast.Module) -> dict[str, ast.Constant]:
    """Return {var_name: Constant} for every top-level ``X = "..."`` Assign."""
    out: dict[str, ast.Constant] = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            out[target.id] = node.value
    return out


def _extract_name(dict_node: ast.Dict) -> str | None:
    """Return the literal string value of the dict's ``"name"`` key, or None."""
    for key, val in zip(dict_node.keys, dict_node.values):
        if isinstance(key, ast.Constant) and key.value == "name":
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                return val.value
            return None
    return None


def _extract_description(
    dict_node: ast.Dict,
    name_consts: dict[str, ast.Constant],
) -> tuple[str, str, ast.AST] | None:
    """Return (description, source_kind, location_node) or None if not extractable."""
    for key, val in zip(dict_node.keys, dict_node.values):
        if not (isinstance(key, ast.Constant) and key.value == "description"):
            continue
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            return val.value, "literal", val
        if isinstance(val, ast.Name):
            resolved = name_consts.get(val.id)
            if resolved is not None:
                return resolved.value, "name_ref", resolved
            return None
        if isinstance(val, ast.JoinedStr):
            return ast.unparse(val), "joined_str", val
        # ast.Call, list, etc. — not statically extractable.
        return None
    return None


def _load_sidecar_confusable_neighbors(root: Path) -> dict[str, str]:
    """Load ``<root>/_evolution_metadata.json`` if present and return its
    ``confusable_neighbors`` mapping. Returns an empty dict if the sidecar
    is missing or malformed (and logs a warning).
    """
    sidecar = root / "_evolution_metadata.json"
    if not sidecar.exists():
        return {}
    try:
        data = json.loads(sidecar.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("failed to read sidecar %s: %s", sidecar, exc)
        return {}
    neighbors = data.get("confusable_neighbors", {})
    if not isinstance(neighbors, dict):
        logger.warning(
            "sidecar %s has confusable_neighbors of type %s, expected dict; ignoring",
            sidecar,
            type(neighbors).__name__,
        )
        return {}
    return neighbors
