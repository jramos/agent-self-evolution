"""Tests for evolution.tools.tool_source — manifest loading and mutation."""

import hashlib
import json
import stat
from pathlib import Path

import pytest

from evolution.core.deploy_target import DeployTargetChanged
from evolution.tools.tool_source import (
    MCPManifestSource,
    ManifestShapeError,
    SentinelParseError,
    ToolEntry,
    ToolManifest,
    discover_tool_sources,
    selector_surface_sha256,
    splice_json_description,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "tool_manifests"


class TestToolManifestLoad:
    def test_loads_multiple_tools_fixture(self):
        manifest = ToolManifest.from_json_file(FIXTURES / "multiple_tools.json")
        assert len(manifest.tools) == 7
        names = {t.name for t in manifest.tools}
        assert "search_files" in names

    def test_loads_confusable_neighbors_metadata(self):
        manifest = ToolManifest.from_json_file(FIXTURES / "multiple_tools.json")
        assert manifest.confusable_neighbor_for("search_files") == "grep_in_terminal"
        assert manifest.confusable_neighbor_for("grep_in_terminal") == "search_files"

    def test_returns_none_when_no_neighbor_declared(self):
        manifest = ToolManifest.from_json_file(FIXTURES / "multiple_tools.json")
        assert manifest.confusable_neighbor_for("compute_sha256") is None

    def test_find_tool_returns_entry(self):
        manifest = ToolManifest.from_json_file(FIXTURES / "multiple_tools.json")
        entry = manifest.find_tool("search_files")
        assert isinstance(entry, ToolEntry)
        assert entry.description == "Find things."

    def test_find_tool_raises_with_available_names(self):
        manifest = ToolManifest.from_json_file(FIXTURES / "multiple_tools.json")
        with pytest.raises(KeyError, match="search_files") as excinfo:
            manifest.find_tool("nonexistent_tool")
        assert "search_files" in str(excinfo.value)

    def test_replace_description_returns_new_manifest(self):
        manifest = ToolManifest.from_json_file(FIXTURES / "multiple_tools.json")
        new_manifest = manifest.replace_description("search_files", "New description.")
        assert new_manifest.find_tool("search_files").description == "New description."
        assert manifest.find_tool("search_files").description == "Find things."

    def test_replace_description_preserves_non_target_tools(self):
        manifest = ToolManifest.from_json_file(FIXTURES / "multiple_tools.json")
        new_manifest = manifest.replace_description("search_files", "New description.")
        for name in ("grep_in_terminal", "read_file", "cat_in_terminal", "list_directory", "ls_in_terminal", "compute_sha256"):
            assert new_manifest.find_tool(name).description == manifest.find_tool(name).description
            assert new_manifest.find_tool(name).input_schema == manifest.find_tool(name).input_schema


class TestToolManifestErrorCases:
    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match=str(tmp_path)):
            ToolManifest.from_json_file(tmp_path / "missing.json")

    def test_malformed_json_raises(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("{not valid json")
        with pytest.raises(json.JSONDecodeError):
            ToolManifest.from_json_file(bad)

    def test_zero_tools_raises(self, tmp_path: Path):
        empty = tmp_path / "empty.json"
        empty.write_text(json.dumps({"tools": []}))
        with pytest.raises(ValueError, match="contains no tools"):
            ToolManifest.from_json_file(empty)

    def test_missing_required_field_raises(self, tmp_path: Path):
        bad = tmp_path / "no_description.json"
        bad.write_text(json.dumps({"tools": [{"name": "tool_a"}]}))
        with pytest.raises(ValueError, match="description"):
            ToolManifest.from_json_file(bad)

    def test_tool_name_with_disallowed_chars_raises(self, tmp_path: Path):
        bad = tmp_path / "bad_name.json"
        bad.write_text(json.dumps({"tools": [{"name": "has spaces", "description": "x"}]}))
        with pytest.raises(ValueError, match="characters outside"):
            ToolManifest.from_json_file(bad)

    def test_normalization_collision_raises(self, tmp_path: Path):
        bad = tmp_path / "collision.json"
        bad.write_text(json.dumps({
            "tools": [
                {"name": "read-file", "description": "Reads a file."},
                {"name": "read_file", "description": "Also reads a file."},
            ]
        }))
        with pytest.raises(ValueError, match="collide under normalization"):
            ToolManifest.from_json_file(bad)


class TestMCPManifestSourceDiscovery:
    def test_discover_returns_mcp_source_when_explicit_dir_given(self, tmp_path: Path):
        sources = discover_tool_sources(explicit_dirs=[tmp_path])
        assert len(sources) >= 1
        assert any(isinstance(s, MCPManifestSource) for s in sources)

    def test_discover_returns_both_adapters_per_dir_with_mcp_first(self, tmp_path: Path):
        from evolution.tools.hermes_source import HermesToolSource

        sources = discover_tool_sources(explicit_dirs=[tmp_path])
        assert len(sources) == 2
        # MCP-first ordering: its supports() check is cheaper.
        assert isinstance(sources[0], MCPManifestSource)
        assert isinstance(sources[1], HermesToolSource)

    def test_discover_empty_list_when_no_dirs(self):
        sources = discover_tool_sources(explicit_dirs=[])
        assert sources == []


class TestMCPManifestSourceSupports:
    def test_supports_returns_true_for_existing_json_file(self):
        path = FIXTURES / "multiple_tools.json"
        assert MCPManifestSource(path.parent).supports(path) is True

    def test_supports_returns_false_for_directory(self, tmp_path: Path):
        assert MCPManifestSource(tmp_path).supports(tmp_path) is False

    def test_supports_returns_false_for_non_json_extension(self, tmp_path: Path):
        txt = tmp_path / "notes.txt"
        txt.write_text("not a manifest")
        assert MCPManifestSource(tmp_path).supports(txt) is False

    def test_supports_returns_false_for_missing_file(self, tmp_path: Path):
        missing = tmp_path / "missing.json"
        assert MCPManifestSource(tmp_path).supports(missing) is False


class TestMCPManifestSourceApplyEvolved:
    def test_apply_evolved_replaces_target_description(self, tmp_path: Path):
        # Copy the fixture so we don't pollute the shared one.
        src = FIXTURES / "multiple_tools.json"
        dst = tmp_path / "manifest.json"
        dst.write_text(src.read_text())

        source = MCPManifestSource(tmp_path)
        manifest = source.find_manifest(dst)
        assert source.apply_evolved(
            source_path=dst,
            target_tool="search_files",
            new_description="Fresh description.",
            expected_sha256=selector_surface_sha256(manifest),
        ) == "applied"

        reparsed = json.loads(dst.read_text())
        search_entry = next(t for t in reparsed["tools"] if t["name"] == "search_files")
        assert search_entry["description"] == "Fresh description."

    def test_apply_evolved_preserves_non_target_tools_byte_equivalently(self, tmp_path: Path):
        src = FIXTURES / "multiple_tools.json"
        dst = tmp_path / "manifest.json"
        dst.write_text(src.read_text())

        # Build the pre-write reference: what every non-target tool looks like.
        before = json.loads(dst.read_text())
        before_non_target = {
            t["name"]: t for t in before["tools"] if t["name"] != "search_files"
        }

        source = MCPManifestSource(tmp_path)
        manifest = source.find_manifest(dst)
        assert source.apply_evolved(
            source_path=dst,
            target_tool="search_files",
            new_description="Brand new text.",
            expected_sha256=selector_surface_sha256(manifest),
        ) == "applied"

        after = json.loads(dst.read_text())
        after_non_target = {
            t["name"]: t for t in after["tools"] if t["name"] != "search_files"
        }
        # Every non-target tool dict is byte-for-byte identical.
        assert after_non_target == before_non_target
        # And _evolution_metadata block is preserved verbatim.
        assert after.get("_evolution_metadata") == before.get("_evolution_metadata")

    def test_apply_evolved_writes_atomically_on_failure(self, tmp_path: Path, monkeypatch):
        src = FIXTURES / "multiple_tools.json"
        dst = tmp_path / "manifest.json"
        dst.write_text(src.read_text())
        original_bytes = dst.read_bytes()
        files_before = set(tmp_path.iterdir())

        def boom(src_path, dst_path):
            raise OSError("simulated replace failure")

        monkeypatch.setattr("evolution.core.atomic_write.os.replace", boom)

        source = MCPManifestSource(tmp_path)
        manifest = source.find_manifest(dst)
        with pytest.raises(OSError, match="simulated replace failure"):
            source.apply_evolved(
                source_path=dst,
                target_tool="search_files",
                new_description="never written",
                expected_sha256=selector_surface_sha256(manifest),
            )

        # Original is intact and no temp file leftover.
        assert dst.read_bytes() == original_bytes
        assert set(tmp_path.iterdir()) == files_before

    def test_apply_evolved_preserves_file_permissions(self, tmp_path: Path):
        """The original file's mode must be preserved across apply_evolved.
        mkstemp creates files with 0600; without copymode, os.replace would
        clobber a 0644 source manifest.
        """
        import stat

        src = FIXTURES / "multiple_tools.json"
        dst = tmp_path / "manifest.json"
        dst.write_text(src.read_text())
        dst.chmod(0o644)
        original_mode = stat.S_IMODE(dst.stat().st_mode)
        assert original_mode == 0o644

        source = MCPManifestSource(tmp_path)
        manifest = source.find_manifest(dst)
        assert source.apply_evolved(
            source_path=dst,
            target_tool="search_files",
            new_description="Replacement.",
            expected_sha256=selector_surface_sha256(manifest),
        ) == "applied"

        new_mode = stat.S_IMODE(dst.stat().st_mode)
        assert new_mode == original_mode, (
            f"permissions clobbered: was {oct(original_mode)}, became {oct(new_mode)}"
        )

    @staticmethod
    def _apply_to(dst: Path, root: Path) -> None:
        source = MCPManifestSource(root)
        manifest = source.find_manifest(dst)
        assert source.apply_evolved(
            source_path=dst,
            target_tool="search_files",
            new_description="Replacement.",
            expected_sha256=selector_surface_sha256(manifest),
        ) == "applied"

    @pytest.mark.parametrize("want", [0o644, 0o755])
    def test_apply_evolved_keeps_mode(self, tmp_path: Path, want: int):
        dst = tmp_path / "manifest.json"
        dst.write_text((FIXTURES / "multiple_tools.json").read_text())
        dst.chmod(want)

        self._apply_to(dst, tmp_path)

        assert oct(stat.S_IMODE(dst.stat().st_mode)) == oct(want)

    def test_apply_evolved_keeps_setgid_bit(self, tmp_path: Path):
        dst = tmp_path / "manifest.json"
        dst.write_text((FIXTURES / "multiple_tools.json").read_text())
        dst.chmod(0o2755)
        if stat.S_IMODE(dst.stat().st_mode) != 0o2755:
            pytest.skip("host does not keep the setgid bit")

        self._apply_to(dst, tmp_path)

        assert oct(stat.S_IMODE(dst.stat().st_mode)) == oct(0o2755)

    def test_apply_evolved_through_a_symlinked_manifest(self, tmp_path: Path):
        real = tmp_path / "real" / "manifest.json"
        real.parent.mkdir()
        real.write_text((FIXTURES / "multiple_tools.json").read_text())
        link = tmp_path / "manifest.json"
        link.symlink_to(real)

        self._apply_to(link, tmp_path)

        assert link.is_symlink()
        reparsed = json.loads(real.read_text())
        entry = next(t for t in reparsed["tools"] if t["name"] == "search_files")
        assert entry["description"] == "Replacement."


class TestResolveSourceDispatch:
    def test_resolve_source_picks_mcp_for_json_file(self):
        from evolution.tools.evolve_tool import _resolve_source

        path = FIXTURES / "multiple_tools.json"
        source = _resolve_source(path)
        assert isinstance(source, MCPManifestSource)

    def test_resolve_source_picks_hermes_for_directory_of_py_files(self):
        from evolution.tools.evolve_tool import _resolve_source
        from evolution.tools.hermes_source import HermesToolSource

        hermes_dir = FIXTURES / "hermes_shape"
        source = _resolve_source(hermes_dir)
        assert isinstance(source, HermesToolSource)

    def test_resolve_source_raises_when_nothing_supports(self, tmp_path: Path):
        from evolution.tools.evolve_tool import _resolve_source

        # A directory with no .py schema files and no .json file passed.
        (tmp_path / "notes.txt").write_text("nothing here")
        with pytest.raises(ValueError, match="no ToolSource supports"):
            _resolve_source(tmp_path)


class TestSentinelParseError:
    def test_is_value_error_subclass(self):
        assert issubclass(SentinelParseError, ValueError)


def _rich_manifest(tmp_path: Path) -> Path:
    """``multiple_tools.json`` plus keys the manifest model does not carry."""
    raw = (FIXTURES / "multiple_tools.json").read_text()
    with_server = raw.replace('{\n  "_evolution_metadata"', '{\n  "server": "demo",\n  "_evolution_metadata"', 1)
    rich = with_server.replace(
        '"name": "read_file",', '"name": "read_file",\n      "annotations": {"readOnlyHint": true},', 1
    )
    assert raw != with_server != rich
    dst = tmp_path / "manifest.json"
    dst.write_text(rich)
    return dst


def _apply(dst: Path, expected_sha256: str, new: str = "Fresh description.") -> str:
    return MCPManifestSource(dst.parent).apply_evolved(
        source_path=dst,
        target_tool="search_files",
        new_description=new,
        expected_sha256=expected_sha256,
    )


class TestMCPApplyDriftCheck:
    def _read(self, dst: Path) -> str:
        return selector_surface_sha256(ToolManifest.from_json_file(dst))

    def test_neighbour_description_edit_refuses(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        sha = self._read(dst)
        dst.write_text(dst.read_text().replace("Run grep over", "Run ripgrep over"))
        edited = dst.read_bytes()
        with pytest.raises(DeployTargetChanged):
            _apply(dst, sha)
        assert dst.read_bytes() == edited

    def test_target_description_edit_refuses(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        sha = self._read(dst)
        dst.write_text(dst.read_text().replace('"Find things."', '"Find stuff."'))
        edited = dst.read_bytes()
        with pytest.raises(DeployTargetChanged):
            _apply(dst, sha)
        assert dst.read_bytes() == edited

    def test_removed_target_refuses(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        sha = self._read(dst)
        data = json.loads(dst.read_text())
        data["tools"] = [t for t in data["tools"] if t["name"] != "search_files"]
        dst.write_text(json.dumps(data, indent=2))
        edited = dst.read_bytes()
        with pytest.raises(DeployTargetChanged):
            _apply(dst, sha)
        assert dst.read_bytes() == edited

    def test_input_schema_only_edit_is_applied(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        sha = self._read(dst)
        dst.write_text(dst.read_text().replace('"File name pattern"', '"Glob pattern"'))
        assert _apply(dst, sha) == "applied"
        tool = next(t for t in json.loads(dst.read_text())["tools"] if t["name"] == "search_files")
        assert tool["description"] == "Fresh description."
        assert tool["inputSchema"]["properties"]["pattern"]["description"] == "Glob pattern"

    def test_reorder_is_applied_and_order_kept(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        sha = self._read(dst)
        data = json.loads(dst.read_text())
        data["tools"].reverse()
        reordered = [t["name"] for t in data["tools"]]
        dst.write_text(json.dumps(data, indent=2))
        assert _apply(dst, sha) == "applied"
        after = json.loads(dst.read_text())["tools"]
        assert [t["name"] for t in after] == reordered
        assert next(t for t in after if t["name"] == "search_files")["description"] == "Fresh description."

    def test_evolution_metadata_edit_is_applied(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        sha = self._read(dst)
        dst.write_text(dst.read_text().replace(
            '"search_files": "grep_in_terminal",', '"search_files": "list_directory",'
        ))
        assert _apply(dst, sha) == "applied"
        data = json.loads(dst.read_text())
        assert data["_evolution_metadata"]["confusable_neighbors"]["search_files"] == "list_directory"

    def test_annotations_and_unknown_keys_preserved(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        raw = dst.read_text()
        assert _apply(dst, self._read(dst)) == "applied"
        assert dst.read_text() == raw.replace('"Find things."', '"Fresh description."')
        data = json.loads(dst.read_text())
        assert data["server"] == "demo"
        read_file = next(t for t in data["tools"] if t["name"] == "read_file")
        assert read_file["annotations"] == {"readOnlyHint": True}

    def test_plugin_cache_returns_skipped(self, tmp_path: Path):
        cache_dir = tmp_path / ".claude" / "plugins" / "cache" / "demo"
        cache_dir.mkdir(parents=True)
        dst = cache_dir / "manifest.json"
        dst.write_text((FIXTURES / "multiple_tools.json").read_text())
        before = dst.read_bytes()
        assert _apply(dst, self._read(dst)) == "skipped_plugin_cache"
        assert dst.read_bytes() == before

    def test_deleted_manifest_refuses_absent(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        sha = self._read(dst)
        dst.unlink()
        with pytest.raises(DeployTargetChanged) as excinfo:
            _apply(dst, sha)
        assert excinfo.value.found_sha256 is None
        assert not dst.exists()

    @pytest.mark.parametrize(
        "raw",
        [
            "{not json",
            "[1, 2]",
            '{"tools": {"a": 1}}',
            '{"tools": [1]}',
            '{"tools": [{"name": "search_files", "description": 3}]}',
            '{"_evolution_metadata": [], "tools": [{"name": "search_files", "description": "a"}]}',
            '{"_evolution_metadata": {"confusable_neighbors": []}, '
            '"tools": [{"name": "search_files", "description": "a"}]}',
            '{"_evolution_metadata": {"confusable_neighbors": {"search_files": 1}}, '
            '"tools": [{"name": "search_files", "description": "a"}]}',
        ],
        ids=[
            "invalid_json", "top_level_list", "non_list_tools", "non_object_entry",
            "non_string_description", "non_object_metadata", "non_object_neighbours",
            "non_string_neighbour",
        ],
    )
    def test_malformed_manifest_refuses(self, tmp_path: Path, raw: str):
        dst = _rich_manifest(tmp_path)
        sha = self._read(dst)
        dst.write_text(raw)
        with pytest.raises(DeployTargetChanged) as excinfo:
            _apply(dst, sha)
        assert excinfo.value.found_sha256 == hashlib.sha256(raw.encode()).hexdigest()
        assert dst.read_text() == raw

    def test_unencodable_description_is_not_drift(self, tmp_path: Path):
        dst = _rich_manifest(tmp_path)
        before = dst.read_bytes()
        with pytest.raises(UnicodeEncodeError):
            _apply(dst, self._read(dst), new="lone \ud800 surrogate")
        assert dst.read_bytes() == before


class TestMCPApplyBytePreservation:
    NEW = "Find files by name — fast."

    def _check(self, tmp_path: Path, prefix: str, suffix: str, old: str = '"Find things."') -> None:
        raw = prefix + old + suffix
        dst = tmp_path / "manifest.json"
        dst.write_bytes(raw.encode("utf-8"))
        sha = selector_surface_sha256(ToolManifest.from_json_text(raw))
        assert _apply(dst, sha, self.NEW) == "applied"
        expected = prefix + json.dumps(self.NEW, ensure_ascii=False) + suffix
        assert dst.read_bytes() == expected.encode("utf-8")

    def test_reformatted_manifest_bytes_preserved(self, tmp_path: Path):
        self._check(
            tmp_path,
            '{"tools" :[\n\t{ "description" : ',
            ' , "name" : "search_files"},\n\t{"description":"Other.","name":"other_tool"}]}',
        )

    def test_non_ascii_preserved(self, tmp_path: Path):
        self._check(
            tmp_path,
            '{\n  "server": "d\\u00e9mo",\n  "tools": [\n'
            '    {"name": "read_file", "description": "Lit café."},\n'
            '    {"name": "search_files", "description": ',
            "}\n  ]\n}\n",
        )
        out = (tmp_path / "manifest.json").read_text(encoding="utf-8")
        assert "—" in out and "\\u2014" not in out
        assert "\\u00e9" in out and "café" in out

    def test_whitespace_and_crlf_preserved(self, tmp_path: Path):
        self._check(
            tmp_path,
            '{  \r\n  "tools": [   \r\n    {\r\n      "name": "search_files",  \r\n      "description": ',
            '   \r\n    }\r\n  ]\r\n}\r\n',
        )

    def test_nested_input_schema_description_untouched(self, tmp_path: Path):
        self._check(
            tmp_path,
            '{"tools": [{"name": "search_files", '
            '"inputSchema": {"properties": {"path": {"description": "Find things."}}}, '
            '"description": ',
            "}]}",
        )
        data = json.loads((tmp_path / "manifest.json").read_text())
        assert data["tools"][0]["inputSchema"]["properties"]["path"]["description"] == "Find things."


class TestManifestShape:
    def test_top_level_list_is_shape_error(self):
        with pytest.raises(ManifestShapeError, match="JSON object"):
            ToolManifest.from_json_text("[1, 2]")

    def test_non_list_tools_is_shape_error(self):
        with pytest.raises(ManifestShapeError, match="'tools' must be a list"):
            ToolManifest.from_json_text('{"tools": {"a": 1}}')

    def test_non_object_entry_is_shape_error(self):
        with pytest.raises(ManifestShapeError, match="tool entry 0"):
            ToolManifest.from_json_text('{"tools": [1]}')

    def test_non_string_description_is_shape_error(self):
        with pytest.raises(ManifestShapeError, match="tool entry 0"):
            ToolManifest.from_json_text('{"tools": [{"name": "search_files", "description": 3}]}')

    @pytest.mark.parametrize(
        "metadata",
        ['[]', '{"confusable_neighbors": []}', '{"confusable_neighbors": {"a": 1}}'],
    )
    def test_malformed_evolution_metadata_is_shape_error(self, metadata: str):
        text = '{"_evolution_metadata": ' + metadata + ', "tools": [{"name": "a", "description": "A."}]}'
        with pytest.raises(ManifestShapeError, match="_evolution_metadata"):
            ToolManifest.from_json_text(text)

    def test_valid_fixture_unchanged(self):
        path = FIXTURES / "multiple_tools.json"
        assert ToolManifest.from_json_text(path.read_text()) == ToolManifest.from_json_file(path)


class TestSpliceJsonDescription:
    def test_duplicate_description_in_target_is_shape_error(self):
        text = '{"tools": [{"name": "search_files", "description": "a", "description": "b"}]}'
        with pytest.raises(ManifestShapeError):
            splice_json_description(text, "search_files", "x")

    def test_duplicate_tools_is_shape_error(self):
        text = '{"tools": [], "tools": [{"name": "search_files", "description": "a"}]}'
        with pytest.raises(ManifestShapeError):
            splice_json_description(text, "search_files", "x")

    def test_missing_target_is_shape_error(self):
        text = '{"tools": [{"name": "other_tool", "description": "a"}]}'
        with pytest.raises(ManifestShapeError):
            splice_json_description(text, "search_files", "x")

    def test_trailing_data_is_rejected(self):
        with pytest.raises(ValueError):
            splice_json_description('{"tools": []} {}', "search_files", "x")

    def test_only_the_target_changes(self):
        text = (FIXTURES / "multiple_tools.json").read_text()
        out = splice_json_description(text, "search_files", "New text.")
        expected = json.loads(text)
        next(t for t in expected["tools"] if t["name"] == "search_files")["description"] = "New text."
        assert json.loads(out) == expected
