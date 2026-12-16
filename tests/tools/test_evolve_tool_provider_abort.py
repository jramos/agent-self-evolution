"""A provider or Hermes home error keeps the optimized description and records the abort.

Drives the real pre-flight and the real holdout delegate; only the seam that
raises is replaced, so each test reaches the run's handler with the stage the
run had actually reached.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evolution.core import quality_gate, saturation_check
from evolution.core.constraints import ConstraintResult, ConstraintValidator
from evolution.core.hermes_home import HermesHomeError
from evolution.core.hermes_provider import HermesProviderError
from evolution.core.lm_timing_callback import COST_LEDGER, UnpricedModelRefused, _raise_if_aborted
from evolution.core.pr_automation import PRResult
from evolution.tools import evolve_tool
from evolution.tools.tool_source import ToolManifest
from tests.core.test_holdout_eval import failing_rows_scorer
from tests.tools.test_evolve_tool_cl_aware_gate import (
    _EVOLVED_DESCRIPTION,
    _healthy_report,
    _make_fake_gepa,
    _patch_stack,
    _run_evolve,
    temp_manifest,  # noqa: F401 — pytest fixture, used by name
)
from tests.tools.test_evolve_tool_holdout_incomplete import _failed_description, _manifest_bytes
from tests.tools.test_evolve_tool_regression_guard import (
    _HELD,
    _BUILDER,
    _FakeGuardValidator,
    _guarded,
    suite_file,  # noqa: F401 — pytest fixture, used by name
)

_real_preflight = saturation_check.saturation_preflight
_real_delegate = evolve_tool._holdout_evaluate_with_metric

_SIDE_EFFECTS = (
    "create_pr",
    "append_search_telemetry",
    "write_power_diagnostics",
    "build_lineage",
    "write_dossier",
    "_emit_patch",
)

_PROVIDER_ABORT_KEYS = {
    "schema_version", "decision", "reason", "error_type", "stage",
    "cost_summary", "run_inputs", "judge_scores", "lm_integrity", "candidate_preserved",
    "artifact_type", "target_tool",
}


@pytest.fixture(autouse=True)
def _reset_ledger():
    yield
    COST_LEDGER.reset()


def _run(
    manifest_path: Path, run_dir: Path, *, scorer=None,
    evolved_description: str = _EVOLVED_DESCRIPTION, extra_kwargs: dict | None = None,
    patches: tuple = (), gepa=None, fake_guard=None, **stack_kwargs,
):
    """Run evolve() end to end with only the side-effect seams stubbed.

    ``patches`` are entered after the shared stack, so they override it.
    """
    gepa = gepa or MagicMock(side_effect=_make_fake_gepa(evolved_description))
    side_effects = {name: MagicMock(name=name) for name in _SIDE_EFFECTS}
    side_effects["write_power_diagnostics"].return_value = (None, None)
    side_effects["build_lineage"].return_value = None
    side_effects["create_pr"].return_value = PRResult(status="skipped", reason="test")
    side_effects["_emit_patch"].return_value = ""
    scorer = scorer or failing_rows_scorer(lambda t: False, [])

    with _patch_stack(
        sat_report=_healthy_report(), fake_cache=MagicMock() if fake_guard else None,
        evolved_description=evolved_description, **stack_kwargs,
    ), \
            patch.object(evolve_tool, "saturation_preflight", new=_real_preflight), \
            patch.object(evolve_tool, "_holdout_evaluate_with_metric", new=_real_delegate), \
            patch.object(evolve_tool, "score_holdout_rows", new=scorer), \
            patch.object(saturation_check, "score_holdout_rows", new=scorer), \
            patch.object(evolve_tool.dspy, "GEPA", new=gepa), \
            patch.multiple(evolve_tool, **side_effects):
        for p in patches:
            p.start()
        try:
            return _run_evolve(
                manifest_path=manifest_path,
                output_dir=run_dir,
                extra_kwargs={
                    "skip_saturation_check": False,
                    "apply": True,
                    "patch": True,
                    "create_pr_flag": True,
                    **(extra_kwargs or {}),
                },
            )
        finally:
            for p in reversed(patches):
                p.stop()


def _is_evolved(text: str) -> bool:
    return text == _EVOLVED_DESCRIPTION


def _holdout_error(exc_factory):
    return failing_rows_scorer(_is_evolved, [], error=exc_factory)


def _gate(run_dir: Path) -> dict:
    return json.loads((run_dir / "gate_decision.json").read_text())


def _assert_preserved(
    manifest_path: Path, run_dir: Path, payload: dict, stage: str,
    error_type: str = "HermesProviderError",
):
    saved = (run_dir / "evolved_FAILED.json").read_bytes()
    assert saved == _manifest_bytes(manifest_path, _EVOLVED_DESCRIPTION)
    assert (payload["decision"], payload["reason"], payload["error_type"], payload["stage"]) == (
        "aborted", "provider_abort", error_type, stage,
    )
    assert payload["artifact_type"] == "tool_description"
    assert payload["target_tool"] == "search_files"
    assert payload["candidate_preserved"] is True
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()
    assert set(payload) == _PROVIDER_ABORT_KEYS | {"candidate_sha256"}


def test_holdout_provider_error_keeps_the_description(temp_manifest, tmp_path):  # noqa: F811
    run_dir = tmp_path / "run"
    exc = HermesProviderError("boom")

    with pytest.raises(HermesProviderError) as ei:
        _run(temp_manifest, run_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    payload = _gate(run_dir)
    _assert_preserved(temp_manifest, run_dir, payload, "post_optimization")
    assert _failed_description(run_dir) == _EVOLVED_DESCRIPTION
    assert payload["run_inputs"]["quality_gate_preset"] == "non-inferiority"
    assert "boom" not in (run_dir / "gate_decision.json").read_text()


def test_regression_guard_provider_error_keeps_the_description(
    temp_manifest, suite_file, tmp_path,  # noqa: F811
):
    run_dir = tmp_path / "run"
    exc = HermesProviderError("x")
    fake = _FakeGuardValidator(_HELD, _HELD, error=exc)

    with patch(_BUILDER, MagicMock(return_value=fake)), \
            pytest.raises(HermesProviderError) as ei:
        _run(
            temp_manifest, run_dir, fake_guard=fake,
            extra_kwargs={**_guarded(suite_file)},
        )

    assert ei.value is exc
    assert fake.calls
    _assert_preserved(temp_manifest, run_dir, _gate(run_dir), "post_optimization")


def test_preflight_provider_error_writes_a_record_without_a_description(
    temp_manifest, tmp_path,  # noqa: F811
):
    run_dir = tmp_path / "run"
    exc = HermesProviderError("x")
    gepa = MagicMock(side_effect=_make_fake_gepa(_EVOLVED_DESCRIPTION))

    with pytest.raises(HermesProviderError) as ei:
        _run(
            temp_manifest, run_dir, gepa=gepa, extra_kwargs={"skip_preflight": False},
            patches=(patch.object(evolve_tool, "_preflight_lm_credentials", side_effect=exc),),
        )

    assert ei.value is exc
    gepa.assert_not_called()
    payload = _gate(run_dir)
    assert (payload["reason"], payload["error_type"], payload["stage"]) == (
        "provider_abort", "HermesProviderError", "preflight",
    )
    assert payload["candidate_preserved"] is False
    assert set(payload) == _PROVIDER_ABORT_KEYS
    assert not (run_dir / "evolved_FAILED.json").exists()


def test_optimization_provider_error_records_the_stage(temp_manifest, tmp_path):  # noqa: F811
    run_dir = tmp_path / "run"
    exc = HermesProviderError("x")

    gepa = MagicMock(return_value=MagicMock(compile=MagicMock(side_effect=exc)))

    with pytest.raises(HermesProviderError) as ei:
        _run(temp_manifest, run_dir, gepa=gepa)

    assert ei.value is exc
    payload = _gate(run_dir)
    assert (payload["reason"], payload["stage"]) == ("provider_abort", "optimization")
    assert payload["candidate_preserved"] is False
    assert not (run_dir / "evolved_FAILED.json").exists()


def test_unchanged_description_writes_nothing(temp_manifest, tmp_path):  # noqa: F811
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "evolved_FAILED.json").write_text("STALE")
    (baseline,) = [
        t.description for t in ToolManifest.from_json_file(temp_manifest).tools
        if t.name == "search_files"
    ]
    # An unchanged candidate skips the evolved holdout; the error is raised on
    # the unchanged-candidate path once the search has returned.
    stop = patch.object(
        evolve_tool, "print_skipped_output_notices", side_effect=HermesProviderError("x"),
    )

    with pytest.raises(HermesProviderError):
        _run(temp_manifest, run_dir, evolved_description=baseline, patches=(stop,))

    payload = _gate(run_dir)
    assert (payload["reason"], payload["stage"]) == ("provider_abort", "post_optimization")
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert (run_dir / "evolved_FAILED.json").read_text() == "STALE"


def test_stale_failed_file_overwritten_and_stale_gate_replaced(
    temp_manifest, tmp_path,  # noqa: F811
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "evolved_FAILED.json").write_text("STALE")
    (run_dir / "gate_decision.json").write_text(json.dumps({"decision": "deploy"}))

    with pytest.raises(HermesProviderError):
        _run(temp_manifest, run_dir, scorer=_holdout_error(lambda: HermesProviderError("x")))

    payload = _gate(run_dir)
    saved = (run_dir / "evolved_FAILED.json").read_bytes()
    assert saved == _manifest_bytes(temp_manifest, _EVOLVED_DESCRIPTION)
    assert payload["decision"] == "aborted"
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_no_description_run_leaves_a_stale_failed_file_untouched(
    temp_manifest, tmp_path,  # noqa: F811
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "evolved_FAILED.json").write_text("STALE")
    (run_dir / "gate_decision.json").write_text(json.dumps({"decision": "deploy"}))

    with pytest.raises(HermesProviderError):
        _run(
            temp_manifest, run_dir, extra_kwargs={"skip_preflight": False},
            patches=(patch.object(
                evolve_tool, "_preflight_lm_credentials", side_effect=HermesProviderError("x"),
            ),),
        )

    payload = _gate(run_dir)
    assert (run_dir / "evolved_FAILED.json").read_text() == "STALE"
    assert (payload["decision"], payload["stage"]) == ("aborted", "preflight")
    assert payload["candidate_preserved"] is False


def test_credential_in_description_is_redacted(
    temp_manifest, tmp_path, monkeypatch, capsys,  # noqa: F811
):
    run_dir = tmp_path / "run"
    tok = "ghp_" + "A" * 36
    description = f"{_EVOLVED_DESCRIPTION} Token {tok} here."
    scorer = failing_rows_scorer(
        lambda t: t == description, [], error=lambda: HermesProviderError("x"),
    )
    # The static no_new_credentials check would reject this candidate before
    # the holdout, so it is passed here to reach the provider handler.
    monkeypatch.setattr(
        ConstraintValidator, "_check_no_new_credentials",
        lambda self, candidate, baseline: ConstraintResult(
            passed=True, constraint_name="no_new_credentials", message="ok",
        ),
    )

    with pytest.raises(HermesProviderError):
        _run(temp_manifest, run_dir, scorer=scorer, evolved_description=description)

    saved = (run_dir / "evolved_FAILED.json").read_bytes()
    gate = (run_dir / "gate_decision.json").read_text()
    out = capsys.readouterr()
    assert saved == _manifest_bytes(
        temp_manifest, f"{_EVOLVED_DESCRIPTION} Token [REDACTED:github] here.",
    )
    assert tok.encode() not in saved
    assert tok not in gate
    assert tok not in out.out + out.err
    assert json.loads(gate)["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_failed_save_still_raises_the_provider_error(
    temp_manifest, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    run_dir = tmp_path / "run"
    real_write_artifact = evolve_tool.write_artifact

    def write_artifact(path: Path, text: str) -> str:
        if path.name == "evolved_FAILED.json":
            raise OSError("disk full")
        return real_write_artifact(path, text)

    monkeypatch.setattr(evolve_tool, "write_artifact", write_artifact)
    exc = HermesProviderError("x")

    with caplog.at_level("WARNING", logger=evolve_tool.logger.name), \
            pytest.raises(HermesProviderError) as ei:
        _run(temp_manifest, run_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    payload = _gate(run_dir)
    assert (payload["reason"], payload["stage"]) == ("provider_abort", "post_optimization")
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert any(
        r.levelname == "WARNING" and "evolved_FAILED.json" in r.getMessage()
        for r in caplog.records
    )


def test_failed_candidate_preparation_still_raises_the_provider_error(
    temp_manifest, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    run_dir = tmp_path / "run"

    def manifest_text(manifest: ToolManifest) -> str:
        raise ValueError("cannot serialize")

    monkeypatch.setattr(evolve_tool, "_manifest_text", manifest_text)
    exc = HermesProviderError("x")

    with caplog.at_level("WARNING", logger=evolve_tool.logger.name), \
            pytest.raises(HermesProviderError) as ei:
        _run(temp_manifest, run_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    payload = _gate(run_dir)
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert not (run_dir / "evolved_FAILED.json").exists()
    assert any(
        r.levelname == "WARNING" and "evolved_FAILED.json" in r.getMessage()
        and "cannot serialize" in r.getMessage()
        for r in caplog.records
    )


def test_gate_writer_oserror_does_not_replace_the_provider_error(
    temp_manifest, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    run_dir = tmp_path / "run"

    def raise_oserror(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(quality_gate, "write_provider_abort", raise_oserror)
    exc = HermesProviderError("x")

    with caplog.at_level("WARNING"), pytest.raises(HermesProviderError) as ei:
        _run(temp_manifest, run_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    assert not (run_dir / "gate_decision.json").exists()
    assert (run_dir / "evolved_FAILED.json").read_bytes() == _manifest_bytes(
        temp_manifest, _EVOLVED_DESCRIPTION,
    )
    assert any(
        r.levelname == "WARNING" and "gate_decision.json" in r.getMessage()
        for r in caplog.records
    )


def test_handler_runs_with_the_auth_sentinel_armed(temp_manifest, tmp_path):  # noqa: F811
    run_dir = tmp_path / "run"

    def error():
        COST_LEDGER._set_auth_abort("auth probe")
        _raise_if_aborted()

    with pytest.raises(HermesProviderError):
        _run(temp_manifest, run_dir, scorer=_holdout_error(error))

    _assert_preserved(temp_manifest, run_dir, _gate(run_dir), "post_optimization")
    assert "auth probe" not in (run_dir / "gate_decision.json").read_text()


def test_run_inputs_build_failure_keeps_the_error(
    temp_manifest, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    run_dir = tmp_path / "run"
    real_build = evolve_tool.build_run_inputs
    armed: list[bool] = []

    def build_run_inputs(**kwargs):
        if armed:
            raise ValueError("bad inputs")
        return real_build(**kwargs)

    monkeypatch.setattr(evolve_tool, "build_run_inputs", build_run_inputs)
    exc = HermesProviderError("x")

    def preflight(*args, **kwargs):
        armed.append(True)
        raise exc

    with caplog.at_level("WARNING", logger=evolve_tool.logger.name), \
            pytest.raises(HermesProviderError) as ei:
        _run(
            temp_manifest, run_dir, extra_kwargs={"skip_preflight": False},
            patches=(patch.object(evolve_tool, "_preflight_lm_credentials", side_effect=preflight),),
        )

    assert ei.value is exc
    assert not (run_dir / "gate_decision.json").exists()
    assert any(
        r.levelname == "WARNING" and "Could not build run inputs" in r.getMessage()
        for r in caplog.records
    )


def test_run_inputs_build_failure_still_preserves_the_description(
    temp_manifest, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    run_dir = tmp_path / "run"
    real_build = evolve_tool.build_run_inputs
    armed: list[bool] = []

    def build_run_inputs(**kwargs):
        if armed:
            raise ValueError("bad inputs")
        return real_build(**kwargs)

    def static_checks(self, *args, **kwargs):
        # Raised after the search but before run_inputs is built for the
        # deploy path, so the handler has to rebuild them.
        armed.append(True)
        raise exc

    monkeypatch.setattr(evolve_tool, "build_run_inputs", build_run_inputs)
    monkeypatch.setattr(ConstraintValidator, "validate_candidate_static", static_checks)
    exc = HermesProviderError("x")

    with caplog.at_level("WARNING", logger=evolve_tool.logger.name), \
            pytest.raises(HermesProviderError) as ei:
        _run(temp_manifest, run_dir)

    assert ei.value is exc
    assert (run_dir / "evolved_FAILED.json").read_bytes() == _manifest_bytes(
        temp_manifest, _EVOLVED_DESCRIPTION,
    )
    assert not (run_dir / "gate_decision.json").exists()
    assert any(
        r.levelname == "WARNING" and "Could not build run inputs" in r.getMessage()
        for r in caplog.records
    )


def test_hermes_home_error_is_covered_and_named(temp_manifest, tmp_path):  # noqa: F811
    run_dir = tmp_path / "run"
    # HermesHomeError is an ordinary Exception, so a holdout row would absorb
    # it as unscored; the credential probe propagates it instead.
    exc = HermesHomeError("bad profile")

    with pytest.raises(HermesHomeError) as ei:
        _run(
            temp_manifest, run_dir, extra_kwargs={"skip_preflight": False},
            patches=(patch.object(evolve_tool, "_preflight_lm_credentials", side_effect=exc),),
        )

    assert ei.value is exc
    payload = _gate(run_dir)
    assert (payload["reason"], payload["error_type"], payload["stage"]) == (
        "provider_abort", "HermesHomeError", "preflight",
    )
    assert "bad profile" not in (run_dir / "gate_decision.json").read_text()


def test_provider_error_caused_by_a_hermes_home_error_names_the_provider_error(
    temp_manifest, tmp_path,  # noqa: F811
):
    run_dir = tmp_path / "run"
    exc = HermesProviderError("x")
    exc.__cause__ = HermesHomeError("bad profile")

    with pytest.raises(HermesProviderError) as ei:
        _run(temp_manifest, run_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    assert _gate(run_dir)["error_type"] == "HermesProviderError"


def test_unpriced_model_refused_is_not_recorded(temp_manifest, tmp_path):  # noqa: F811
    run_dir = tmp_path / "run"
    exc = UnpricedModelRefused(["m"], 5.0)

    with pytest.raises(UnpricedModelRefused) as ei:
        _run(
            temp_manifest, run_dir,
            patches=(patch.object(evolve_tool, "enforce_unpriced_model_policy", side_effect=exc),),
        )

    assert ei.value is exc
    assert not (run_dir / "gate_decision.json").exists()
