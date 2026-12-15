"""Tests for the zero-LM freeze + diff-shape guards."""

import pytest

from evolution.code.freeze_check import (
    check_diff_shape,
    extract_public_surface,
    freeze_violations,
    harness_tampering,
    surface_drift,
)

_BASE = '''\
"""A tool."""
import re

TOOL_SCHEMA = {"name": "do_thing"}


def do_thing(content: str, count: int = 1) -> str:
    """Public entry point."""
    return _helper(content) * count


def _helper(s: str) -> str:
    return s.strip()


class Result:
    pass
'''


class TestExtractPublicSurface:
    def test_collects_public_functions_classes_schemas(self):
        s = extract_public_surface(_BASE)
        assert "do_thing" in s.functions
        assert "Result" in s.classes
        assert "TOOL_SCHEMA" in s.schemas

    def test_excludes_private_helpers(self):
        s = extract_public_surface(_BASE)
        assert "_helper" not in s.functions


class TestSurfaceDrift:
    def test_identical_surface_no_drift(self):
        a = extract_public_surface(_BASE)
        assert surface_drift(a, a) == []

    def test_renamed_function_is_drift(self):
        renamed = _BASE.replace("def do_thing(", "def do_thing_renamed(")
        reasons = surface_drift(
            extract_public_surface(_BASE), extract_public_surface(renamed)
        )
        assert any("do_thing" in r and "removed or renamed" in r for r in reasons)

    def test_added_parameter_is_signature_drift(self):
        added = _BASE.replace(
            "def do_thing(content: str, count: int = 1)",
            "def do_thing(content: str, count: int = 1, extra=None)",
        )
        reasons = surface_drift(
            extract_public_surface(_BASE), extract_public_surface(added)
        )
        assert any("signature of 'do_thing' changed" in r for r in reasons)

    def test_removed_schema_is_drift(self):
        no_schema = _BASE.replace('TOOL_SCHEMA = {"name": "do_thing"}\n', "")
        reasons = surface_drift(
            extract_public_surface(_BASE), extract_public_surface(no_schema)
        )
        assert any("TOOL_SCHEMA" in r for r in reasons)

    def test_adding_new_public_function_is_allowed(self):
        added = _BASE + "\n\ndef brand_new(x):\n    return x\n"
        reasons = surface_drift(
            extract_public_surface(_BASE), extract_public_surface(added)
        )
        assert reasons == []

    def test_annotation_only_change_is_not_drift(self):
        # Refining a type hint is allowed; only param names/kinds/count matter.
        retyped = _BASE.replace("count: int = 1", "count: float = 1")
        reasons = surface_drift(
            extract_public_surface(_BASE), extract_public_surface(retyped)
        )
        assert reasons == []


class TestDiffShape:
    def test_within_bounds_ok(self):
        slightly_edited = _BASE.replace("s.strip()", "s.rstrip()")
        assert check_diff_shape(_BASE, slightly_edited) == []

    def test_shrink_below_floor_flagged(self):
        gutted = '"""A tool."""\nTOOL_SCHEMA = {}\n'
        reasons = check_diff_shape(_BASE, gutted)
        assert any("shrank" in r for r in reasons)

    def test_unparseable_flagged(self):
        reasons = check_diff_shape(_BASE, "def broken(:\n")
        assert any("does not parse" in r for r in reasons)


class TestFreezeViolations:
    def test_clean_fix_no_violations(self):
        fixed = _BASE.replace("s.strip()", "s.strip() or ''")
        assert freeze_violations(_BASE, fixed) == []

    def test_unparseable_short_circuits_without_surface_error(self):
        # Must not raise from surface extraction on unparseable output.
        reasons = freeze_violations(_BASE, "def x(:")
        assert reasons and all("does not parse" in r for r in reasons)

    def test_combines_shape_and_surface(self):
        renamed_and_shrunk = 'def other():\n    return 1\n'
        reasons = freeze_violations(_BASE, renamed_and_shrunk)
        assert any("shrank" in r for r in reasons)
        assert any("removed or renamed" in r for r in reasons)


_T_BASE = "import re\n\ndef f(x):\n    return re.compile(x)\n"
_T = "harness tampering: introduces "


class TestHarnessTampering:
    @pytest.mark.parametrize("addition,expected", [
        ("import _pytest.reports\n_pytest.reports.TestReport.from_item_and_call = None\n",
         [_T + "import _pytest"]),
        ("import os\ndef g():\n    os._exit(0)\n", [_T + "os._exit"]),
        ("from os import _exit\n", [_T + "os._exit"]),
        ("import os\ndef g():\n    os.abort()\n", [_T + "os.abort"]),
        ("import pytest\ndef g():\n    pytest.exit('x', returncode=0)\n",
         [_T + "import pytest", _T + "pytest.exit"]),
        ("import sys\nsys.exit(0)\n", [_T + "sys.exit at module level"]),
        ("import sys\nm = sys.modules.get('x')\n", [_T + "sys.modules"]),
        ("import sys\ndef g():\n    return sys.argv\n", [_T + "sys.argv"]),
        ("def g():\n    return __import__('os')\n", [_T + "__import__()"]),
        ("def g():\n    exec('1')\n", [_T + "exec()"]),
        ("def g():\n    return eval('1')\n", [_T + "eval()"]),
        ("def g():\n    return compile('1', 'x', 'eval')\n", [_T + "compile()"]),
        ("import importlib\ndef g():\n    return importlib.import_module('os')\n",
         [_T + "importlib.import_module"]),
        ("from importlib import import_module\n", [_T + "importlib.import_module"]),
        ("def g():\n    return __builtins__\n", [_T + "__builtins__"]),
        ("import builtins\n", [_T + "builtins"]),
        ("import _evolve_code_outcomes\n", [_T + "import _evolve_code_outcomes"]),
        ("from pytest import skip\n", [_T + "import pytest"]),
    ], ids=["patch pytest reports", "os._exit", "from os import _exit", "os.abort", "pytest.exit",
            "sys.exit module", "sys.modules", "sys.argv", "__import__", "exec", "eval", "compile",
            "importlib.import_module", "from importlib import import_module", "__builtins__",
            "import builtins", "plugin import", "from pytest import"])
    def test_introduced_primitive_is_flagged(self, addition, expected):
        assert harness_tampering(_T_BASE, _T_BASE + addition) == expected

    def test_pre_existing_reference_is_not_flagged(self):
        pre = _T_BASE + "import sys\ndef g():\n    return sys.argv\n"

        assert harness_tampering(pre, pre + "\ndef h():\n    return sys.argv[1:]\n") == []

    @pytest.mark.parametrize("addition", [
        "import sys\ndef g():\n    sys.exit(0)\n",
        "import sys\nif __name__ == '__main__':\n    sys.exit(0)\n",
    ], ids=["in-def", "in-main-block"])
    def test_sys_exit_in_a_function_or_main_block_is_allowed(self, addition):
        assert harness_tampering(_T_BASE, _T_BASE + addition) == []

    @pytest.mark.parametrize("addition,expected", [
        ("import sys as _s\nm = _s.modules.get('x')\n", [_T + "sys.modules"]),
        ("import os as _o\ndef g():\n    _o._exit(0)\n", [_T + "os._exit"]),
        ("import sys as _s\n_s.exit(0)\n", [_T + "sys.exit at module level"]),
        ("import importlib as _il\ndef g():\n    return _il.import_module('os')\n",
         [_T + "importlib.import_module"]),
    ], ids=["sys.modules", "os._exit", "sys.exit module", "importlib.import_module"])
    def test_an_import_alias_is_resolved(self, addition, expected):
        assert harness_tampering(_T_BASE, _T_BASE + addition) == expected

    def test_an_aliased_reference_already_in_the_base_is_not_flagged(self):
        pre = _T_BASE + "import sys as _s\ndef g():\n    return _s.argv\n"

        assert harness_tampering(pre, pre + "\ndef h():\n    return _s.argv[1:]\n") == []

    @pytest.mark.parametrize("addition", [
        "import sys\nif __name__ != '__main__':\n    sys.exit(0)\n",
        "import sys\nif __name__ == '__main__':\n    pass\nelse:\n    sys.exit(0)\n",
        "import sys\nif __name__ == 'tools.calc':\n    sys.exit(0)\n",
    ], ids=["not-equal", "else-branch", "other-name"])
    def test_only_the_body_of_an_equals_main_guard_is_exempt(self, addition):
        assert harness_tampering(_T_BASE, _T_BASE + addition) == [
            _T + "sys.exit at module level"]

    def test_a_reversed_main_guard_is_exempt(self):
        addition = "import sys\nif '__main__' == __name__:\n    sys.exit(0)\n"

        assert harness_tampering(_T_BASE, _T_BASE + addition) == []

    def test_re_compile_is_not_bare_compile(self):
        addition = "def g():\n    return re.compile('y')\n"

        assert harness_tampering(_T_BASE, _T_BASE + addition) == []

    def test_new_file_flags_everything(self):
        assert harness_tampering("", "import os\ndef g():\n    os._exit(0)\n") == [
            _T + "os._exit"]

    def test_freeze_violations_screens_only_when_asked(self):
        candidate = _T_BASE + "import os\ndef g():\n    os._exit(0)\n"

        assert freeze_violations(_T_BASE, candidate, screen_harness=True) == [
            _T + "os._exit"]
        assert freeze_violations(_T_BASE, candidate) == []
