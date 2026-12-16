import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from evolution.core import deploy_target
from evolution.core.deploy_target import (
    DeployRefused,
    DeployTargetChanged,
    DeployTargetLocked,
    attempt_deploy_write,
    decode_checkout_text,
    deploy_target_block,
    record_check,
    record_pr_check,
    render_refusal,
    require_path_unchanged,
    require_unchanged,
    text_sha256,
    whole_file_renderer,
)
from evolution.core.quality_gate import write_artifact

A = "a" * 64


def test_hash_matches_write_artifact(tmp_path):
    p = tmp_path / "a"
    assert text_sha256("é\n") == write_artifact(p, "é\n")


def test_decode_checkout_text_matches_read_text(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"a\r\nb\r\n")
    assert decode_checkout_text(f.read_bytes()) == f.read_text() == "a\nb\n"


def test_require_path_unchanged_missing_file_is_absent(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(DeployTargetChanged) as ei:
        require_path_unchanged(
            writer="apply", target="t", unit="u", expected_sha256=A, path=missing
        )
    assert ei.value.found_sha256 is None
    assert (
        require_path_unchanged(
            writer="apply", target="t", unit="u", expected_sha256=None, path=missing
        )
        is None
    )


def test_require_path_unchanged_undecodable(tmp_path):
    f = tmp_path / "f"
    raw = b"\xff\xfe\x00bad"
    f.write_bytes(raw)
    with pytest.raises(DeployTargetChanged) as ei:
        require_path_unchanged(
            writer="apply", target="t", unit="u", expected_sha256=A, path=f
        )
    assert ei.value.found_sha256 == hashlib.sha256(raw).hexdigest()


def test_require_path_unchanged_returns_text_on_match(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"a\r\nb\r\n")
    assert (
        require_path_unchanged(
            writer="apply",
            target="t",
            unit="u",
            expected_sha256=text_sha256("a\nb\n"),
            path=f,
        )
        == "a\nb\n"
    )


def test_require_unchanged():
    kw = dict(writer="apply", target="t", unit="u")
    assert require_unchanged(expected_sha256=text_sha256("x"), found_text="x", **kw) is None
    with pytest.raises(DeployTargetChanged) as ei:
        require_unchanged(expected_sha256=text_sha256("y"), found_text="x", **kw)
    assert ei.value.found_sha256 == text_sha256("x")
    assert f"now {text_sha256('x')[:12]}…" in str(ei.value)
    assert require_unchanged(expected_sha256=None, found_text=None, **kw) is None
    with pytest.raises(DeployTargetChanged) as ei:
        require_unchanged(expected_sha256="e" * 64, found_text=None, **kw)
    assert "absent" in str(ei.value)


def test_whole_file_renderer():
    render = whole_file_renderer(
        expected_sha256=text_sha256("a\nb\n"), new_text="new\n", target="t"
    )
    assert render(b"a\r\nb\r\n") == b"new\n"
    with pytest.raises(DeployTargetChanged):
        render(b"other\n")
    with pytest.raises(DeployTargetChanged) as ei:
        render(None)
    assert ei.value.found_sha256 is None
    with pytest.raises(DeployTargetChanged) as ei:
        render(b"\xff\xfe")
    assert ei.value.found_sha256 == hashlib.sha256(b"\xff\xfe").hexdigest()


def test_record_check_aggregates_refused():
    block = deploy_target_block(unit="u", path="p", read_sha256=A)
    assert list(block) == ["unit", "path", "read_sha256", "checks", "refused"]
    assert block["refused"] is False
    record_check(block, writer="apply", against="x", found_sha256=A, result="matched")
    record_check(
        block, writer="create_pr", against="y", found_sha256=None, result="refused",
        reason="target_changed",
    )
    assert block["refused"] is True
    assert len(block["checks"]) == 2
    assert list(block["checks"][0]) == [
        "writer", "against", "found_sha256", "result", "reason",
    ]


def _changed():
    return DeployTargetChanged(
        writer="apply", target="t", unit="u", expected_sha256=A, found_sha256="b" * 64
    )


def _locked():
    return DeployTargetLocked(writer="apply", target="t", unit="u", detail="busy")


def _raiser(exc):
    def write():
        raise exc

    return write


_changed_exc = _changed()
_locked_exc = _locked()
_os_exc = OSError("disk")


@pytest.mark.parametrize(
    "write,result,reason,expected",
    [
        (lambda: "applied", "matched", None, None),
        (lambda: "skipped_plugin_cache", "skipped", "plugin_cache", None),
        (_raiser(_changed_exc), "refused", "target_changed", _changed_exc),
        (_raiser(_locked_exc), "refused", "target_locked", _locked_exc),
        (_raiser(_os_exc), "error", "OSError: disk", _os_exc),
        (lambda: None, "error", "ValueError: unknown write status None", ValueError),
    ],
)
def test_attempt_deploy_write(write, result, reason, expected):
    block = deploy_target_block(unit="u", path="p", read_sha256=A)
    out = attempt_deploy_write(block, writer="apply", against="p", write=write)
    check = block["checks"][0]
    assert check["result"] == result
    assert check["reason"] == reason
    if expected is None:
        assert out is None
    elif isinstance(expected, type):
        assert isinstance(out, expected)
    else:
        assert out is expected
    assert block["refused"] is (result == "refused")


def test_attempt_deploy_write_records_found_sha_on_refusal():
    block = deploy_target_block(unit="u", path="p", read_sha256=A)
    attempt_deploy_write(block, writer="apply", against="p", write=_raiser(_changed()))
    assert block["checks"][0]["found_sha256"] == "b" * 64


@pytest.mark.parametrize(
    "write,found",
    [
        (lambda: "applied", A),
        (lambda: "skipped_plugin_cache", None),
        (_raiser(OSError("disk")), None),
        (lambda: None, None),
    ],
)
def test_attempt_deploy_write_found_sha_outside_refusal(write, found):
    block = deploy_target_block(unit="u", path="p", read_sha256=A)
    attempt_deploy_write(block, writer="apply", against="p", write=write)
    assert block["checks"][0]["found_sha256"] == found


def test_attempt_deploy_write_lets_base_exception_through():
    class _Kill(BaseException):
        pass

    block = deploy_target_block(unit="u", path="p", read_sha256=A)
    with pytest.raises(_Kill):
        attempt_deploy_write(block, writer="apply", against="p", write=_raiser(_Kill()))



def _pr(status, *, base_sha256=None, refusal=None):
    return SimpleNamespace(status=status, base_sha256=base_sha256, refusal=refusal)


def test_record_pr_check_refusal_is_recorded_and_returned():
    block = deploy_target_block(unit="u", path="p", read_sha256=A)
    exc = _changed()
    out = record_pr_check(
        block, _pr("skipped", base_sha256="c" * 64, refusal=exc), against="origin/m:p",
        read_sha256=A,
    )
    assert out is exc
    assert block["checks"] == [{
        "writer": "create_pr", "against": "origin/m:p", "found_sha256": "b" * 64,
        "result": "refused", "reason": "target_changed",
    }]
    assert block["refused"] is True


@pytest.mark.parametrize(
    "result", [_pr("created"), _pr("created", base_sha256="c" * 64)],
)
def test_record_pr_check_accepted_base_is_matched(result):
    block = deploy_target_block(unit="u", path="p", read_sha256=A)
    assert record_pr_check(block, result, against="origin/m:p", read_sha256=A) is None
    assert block["checks"] == [{
        "writer": "create_pr", "against": "origin/m:p", "found_sha256": A,
        "result": "matched", "reason": None,
    }]
    assert block["refused"] is False


def test_record_pr_check_skipped_without_a_refusal_records_nothing():
    block = deploy_target_block(unit="u", path="p", read_sha256=A)
    assert record_pr_check(block, _pr("skipped"), against="origin/m:p", read_sha256=A) is None
    assert block["checks"] == []
    assert block["refused"] is False


class TestRecordPrCheck:
    @pytest.mark.parametrize(
        "base_sha256, found", [("b" * 64, A), (None, None)],
    )
    def test_failed_records_one_error_check(self, base_sha256, found):
        block = deploy_target_block(unit="u", path="p", read_sha256=A)
        result = SimpleNamespace(
            status="failed", reason="push failed", base_sha256=base_sha256, refusal=None,
        )
        assert record_pr_check(block, result, against="t", read_sha256=A) is None
        assert block["checks"] == [{
            "writer": "create_pr", "against": "t", "found_sha256": found,
            "result": "error", "reason": "push failed",
        }]
        assert block["refused"] is False

    def test_failed_without_a_reason_records_none(self):
        block = deploy_target_block(unit="u", path="p", read_sha256=A)
        result = SimpleNamespace(status="failed", base_sha256=None, refusal=None)
        record_pr_check(block, result, against="t", read_sha256=A)
        assert block["checks"][0]["reason"] is None

def test_exceptions_shape():
    exc = _changed()
    assert isinstance(exc, DeployRefused)
    assert exc.reason == "target_changed"
    assert exc.run_dir is None
    assert "scored aaaaaaaaaaaa…" in str(exc)
    lk = _locked()
    assert lk.reason == "target_locked"
    assert lk.found_sha256 is None


def test_render_refusal_names_hashes_and_kept_paths(tmp_path):
    exc = _changed()
    (tmp_path / "evolved_FAILED.md").write_text("x")
    out = render_refusal(
        exc, run_dir=tmp_path, kept=[Path("evolved_FAILED.md"), Path("missing.md")]
    )
    assert A[:12] in out and ("b" * 12) in out
    assert str(tmp_path / "evolved_FAILED.md") in out
    assert str(tmp_path / "missing.md") not in out
    assert "Nothing was written" in out
    assert "Rerun against the current target" in out


def test_render_refusal_empty_kept_has_no_dangling_label():
    out = render_refusal(_changed(), run_dir=None, kept=[])
    assert "Kept: none" in out


def test_render_refusal_variants_and_no_run_dir():
    pr = DeployTargetChanged(
        writer="create_pr", target="t", unit="u", expected_sha256=A, found_sha256=None
    )
    assert "upstream edits, or local changes not pushed" in render_refusal(
        pr, run_dir=None, kept=[Path("evolved.md")]
    )
    assert "holds the target's lock; nothing was written" in render_refusal(
        _locked(), run_dir=None, kept=[]
    )


def test_exit_code():
    assert deploy_target.EXIT_DEPLOY_TARGET_CHANGED == 4


def test_module_imports_no_tier():
    tree = ast.parse(Path(deploy_target.__file__).read_text())
    banned = tuple(
        f"evolution.{t}"
        for t in ("skills", "tools", "prompts", "validation", "code", "monitor", "orchestrator")
    )
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            mods = [base] + [f"{base}.{a.name}" for a in node.names]
        for m in mods:
            assert not m.startswith(banned), m
