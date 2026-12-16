"""A provider or Hermes home error keeps the optimized candidate and records the abort.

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
from evolution.skills import evolve_skill
from tests.core.test_holdout_eval import failing_scorer
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _BASELINE_BODY,
    _EVOLVED_BODY,
    _SKILL_FRONTMATTER,
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _make_fake_gepa,
    _patch_stack,
    _run_evolve,
    skill_dir,  # noqa: F401 — pytest fixture, used by name
)
from tests.skills.test_evolve_skill_regression_guard import (
    _EVOLVED,
    _HELD,
    _FakeGuardValidator,
    _run_healthy,
    suite_file,  # noqa: F401 — pytest fixture, used by name
)

_real_preflight = saturation_check.saturation_preflight
_real_delegate = evolve_skill._holdout_evaluate_with_metric

_SIDE_EFFECTS = (
    "create_pr",
    "append_search_telemetry",
    "write_power_diagnostics",
    "build_lineage",
    "write_dossier",
    "_apply_in_place",
)

_PROVIDER_ABORT_KEYS = {
    "schema_version", "decision", "reason", "error_type", "stage",
    "cost_summary", "run_inputs", "judge_scores", "lm_integrity", "candidate_preserved",
}


@pytest.fixture(autouse=True)
def _reset_ledger():
    yield
    COST_LEDGER.reset()


def _run(
    skills_root: Path, *, scorer=None, evolved_body: str = _EVOLVED_BODY,
    extra_kwargs: dict | None = None, patches: tuple = (), gepa=None,
):
    """Run evolve() end to end with only the side-effect seams stubbed.

    ``patches`` are entered after the shared stack, so they override it.
    """
    gepa = gepa or MagicMock(side_effect=_make_fake_gepa(evolved_body))
    side_effects = {name: MagicMock(name=name) for name in _SIDE_EFFECTS}
    side_effects["write_power_diagnostics"].return_value = (None, None)
    side_effects["build_lineage"].return_value = None
    side_effects["create_pr"].return_value = PRResult(status="skipped", reason="test")
    scorer = scorer or failing_scorer(lambda t: False, [])

    with _patch_stack(sat_report=_healthy_report(), fake_cache=None), \
            patch.object(evolve_skill, "saturation_preflight", new=_real_preflight), \
            patch.object(evolve_skill, "_holdout_evaluate_with_metric", new=_real_delegate), \
            patch.object(evolve_skill, "score_holdout", new=scorer), \
            patch.object(saturation_check, "score_holdout", new=scorer), \
            patch.object(evolve_skill.dspy, "GEPA", new=gepa), \
            patch.multiple(evolve_skill, **side_effects):
        for p in patches:
            p.start()
        try:
            return _run_evolve(
                skill_dir=skills_root,
                extra_kwargs={
                    "skip_saturation_check": False,
                    "apply_in_place": True,
                    "create_pr_flag": True,
                    **(extra_kwargs or {}),
                },
            )
        finally:
            for p in reversed(patches):
                p.stop()


def _evolved_bytes(body: str = _EVOLVED_BODY) -> bytes:
    return evolve_skill.reassemble_skill(_SKILL_FRONTMATTER, body).encode()


def _assert_preserved(run_dir: Path, payload: dict, stage: str, error_type: str = "HermesProviderError"):
    saved = (run_dir / "evolved_FAILED.md").read_bytes()
    assert saved == _evolved_bytes()
    assert (payload["decision"], payload["reason"], payload["error_type"], payload["stage"]) == (
        "aborted", "provider_abort", error_type, stage,
    )
    assert payload["candidate_preserved"] is True
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()
    assert set(payload) == _PROVIDER_ABORT_KEYS | {"candidate_sha256"}


def _holdout_error(exc_factory):
    return failing_scorer(lambda t: t == _EVOLVED_BODY, [], error=exc_factory)


def test_holdout_provider_error_keeps_the_candidate(skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    exc = HermesProviderError("boom")

    with pytest.raises(HermesProviderError) as ei:
        _run(skill_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    payload = _latest_gate_decision(tmp_path)
    run_dir = _latest_run_dir(tmp_path)
    _assert_preserved(run_dir, payload, "post_optimization")
    assert payload["run_inputs"]["quality_gate_preset"] == "non-inferiority"
    assert "boom" not in (run_dir / "gate_decision.json").read_text()


def test_regression_guard_provider_error_keeps_the_candidate(
    skill_dir, suite_file, tmp_path, monkeypatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    exc = HermesProviderError("x")
    fake = _FakeGuardValidator(_HELD, _HELD, error=exc)

    with pytest.raises(HermesProviderError) as ei:
        _run_healthy(skill_dir, suite_file, fake)

    assert ei.value is exc
    assert fake.calls
    payload = _latest_gate_decision(tmp_path)
    saved = (_latest_run_dir(tmp_path) / "evolved_FAILED.md").read_bytes()
    assert saved == _evolved_bytes(_EVOLVED)
    assert (payload["reason"], payload["error_type"], payload["stage"]) == (
        "provider_abort", "HermesProviderError", "post_optimization",
    )
    assert payload["candidate_preserved"] is True
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_preflight_provider_error_writes_a_record_without_a_candidate(
    skill_dir, tmp_path, monkeypatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    exc = HermesProviderError("x")
    gepa = MagicMock(side_effect=_make_fake_gepa(_EVOLVED_BODY))

    with pytest.raises(HermesProviderError) as ei:
        _run(
            skill_dir, gepa=gepa, extra_kwargs={"skip_preflight": False},
            patches=(patch.object(evolve_skill, "_preflight_lm_credentials", side_effect=exc),),
        )

    assert ei.value is exc
    gepa.assert_not_called()
    payload = _latest_gate_decision(tmp_path)
    assert (payload["reason"], payload["error_type"], payload["stage"]) == (
        "provider_abort", "HermesProviderError", "preflight",
    )
    assert payload["candidate_preserved"] is False
    assert set(payload) == _PROVIDER_ABORT_KEYS
    assert not (_latest_run_dir(tmp_path) / "evolved_FAILED.md").exists()


def test_optimization_provider_error_records_the_stage(skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    exc = HermesProviderError("x")
    mipro = MagicMock()

    with pytest.raises(HermesProviderError) as ei:
        _run(
            skill_dir, gepa=MagicMock(side_effect=exc),
            patches=(patch.object(evolve_skill.dspy, "MIPROv2", new=mipro),),
        )

    assert ei.value is exc
    mipro.assert_not_called()
    payload = _latest_gate_decision(tmp_path)
    assert (payload["reason"], payload["stage"]) == ("provider_abort", "optimization")
    assert payload["candidate_preserved"] is False
    assert not (_latest_run_dir(tmp_path) / "evolved_FAILED.md").exists()


def test_unchanged_candidate_writes_nothing(skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "evolved_FAILED.md").write_text("STALE")
    # An unchanged candidate skips the evolved holdout; the error is raised on
    # the unchanged-candidate path once the search has returned.
    stop = patch.object(
        evolve_skill, "print_skipped_output_notices", side_effect=HermesProviderError("x"),
    )

    with pytest.raises(HermesProviderError):
        _run(skill_dir, evolved_body=_BASELINE_BODY, patches=(stop,),
             extra_kwargs={"output_dir": tmp_path / "run"})

    payload = json.loads((tmp_path / "run" / "gate_decision.json").read_text())
    assert (payload["reason"], payload["stage"]) == ("provider_abort", "post_optimization")
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert (tmp_path / "run" / "evolved_FAILED.md").read_text() == "STALE"


def test_stale_failed_file_overwritten_and_stale_gate_replaced(
    skill_dir, tmp_path, monkeypatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "evolved_FAILED.md").write_text("STALE")
    (run_dir / "gate_decision.json").write_text(json.dumps({"decision": "deploy"}))

    with pytest.raises(HermesProviderError):
        _run(skill_dir, scorer=_holdout_error(lambda: HermesProviderError("x")),
             extra_kwargs={"output_dir": run_dir})

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    saved = (run_dir / "evolved_FAILED.md").read_bytes()
    assert saved == _evolved_bytes()
    assert payload["decision"] == "aborted"
    assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_no_candidate_run_leaves_a_stale_failed_file_untouched(
    skill_dir, tmp_path, monkeypatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "evolved_FAILED.md").write_text("STALE")
    (run_dir / "gate_decision.json").write_text(json.dumps({"decision": "deploy"}))

    with pytest.raises(HermesProviderError):
        _run(
            skill_dir, extra_kwargs={"output_dir": run_dir, "skip_preflight": False},
            patches=(patch.object(
                evolve_skill, "_preflight_lm_credentials", side_effect=HermesProviderError("x"),
            ),),
        )

    payload = json.loads((run_dir / "gate_decision.json").read_text())
    assert (run_dir / "evolved_FAILED.md").read_text() == "STALE"
    assert (payload["decision"], payload["stage"]) == ("aborted", "preflight")
    assert payload["candidate_preserved"] is False


def test_credential_in_candidate_is_redacted(skill_dir, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    tok = "ghp_" + "A" * 36
    body = f"Do X better. Token {tok} here."
    scorer = failing_scorer(lambda t: t == body, [], error=lambda: HermesProviderError("x"))
    # The static no_new_credentials check would reject this candidate before
    # the holdout, so it is passed here to reach the provider handler.
    monkeypatch.setattr(
        ConstraintValidator, "_check_no_new_credentials",
        lambda self, candidate, baseline: ConstraintResult(
            passed=True, constraint_name="no_new_credentials", message="ok",
        ),
    )

    with pytest.raises(HermesProviderError):
        _run(skill_dir, scorer=scorer, evolved_body=body)

    run_dir = _latest_run_dir(tmp_path)
    saved = (run_dir / "evolved_FAILED.md").read_bytes()
    gate = (run_dir / "gate_decision.json").read_text()
    out = capsys.readouterr()
    assert saved == _evolved_bytes("Do X better. Token [REDACTED:github] here.")
    assert tok.encode() not in saved
    assert tok not in gate
    assert tok not in out.out + out.err
    assert json.loads(gate)["candidate_sha256"] == hashlib.sha256(saved).hexdigest()


def test_failed_save_still_raises_the_provider_error(
    skill_dir, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    real_write_artifact = evolve_skill.write_artifact

    def write_artifact(path: Path, text: str) -> str:
        if path.name == "evolved_FAILED.md":
            raise OSError("disk full")
        return real_write_artifact(path, text)

    monkeypatch.setattr(evolve_skill, "write_artifact", write_artifact)
    exc = HermesProviderError("x")

    with caplog.at_level("WARNING", logger=evolve_skill.logger.name), \
            pytest.raises(HermesProviderError) as ei:
        _run(skill_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    payload = _latest_gate_decision(tmp_path)
    assert (payload["reason"], payload["stage"]) == ("provider_abort", "post_optimization")
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert any(
        r.levelname == "WARNING" and "evolved_FAILED.md" in r.getMessage()
        for r in caplog.records
    )


def test_unencodable_candidate_still_raises_the_provider_error(
    skill_dir, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        evolve_skill, "redact_new_credentials", lambda text, baseline: text + "\ud800",
    )
    exc = HermesProviderError("x")

    with caplog.at_level("WARNING", logger=evolve_skill.logger.name), \
            pytest.raises(HermesProviderError) as ei:
        _run(skill_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    payload = _latest_gate_decision(tmp_path)
    assert payload["candidate_preserved"] is False
    assert "candidate_sha256" not in payload
    assert any(
        r.levelname == "WARNING" and "evolved_FAILED.md" in r.getMessage()
        for r in caplog.records
    )


def test_gate_writer_oserror_does_not_replace_the_provider_error(
    skill_dir, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)

    def raise_oserror(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(quality_gate, "write_provider_abort", raise_oserror)
    exc = HermesProviderError("x")

    with caplog.at_level("WARNING"), pytest.raises(HermesProviderError) as ei:
        _run(skill_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    run_dir = _latest_run_dir(tmp_path)
    assert not (run_dir / "gate_decision.json").exists()
    assert (run_dir / "evolved_FAILED.md").read_bytes() == _evolved_bytes()
    assert any(
        r.levelname == "WARNING" and "gate_decision.json" in r.getMessage()
        for r in caplog.records
    )


def test_handler_runs_with_the_auth_sentinel_armed(skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)

    def error():
        COST_LEDGER._set_auth_abort("auth probe")
        _raise_if_aborted()

    with pytest.raises(HermesProviderError):
        _run(skill_dir, scorer=_holdout_error(error))

    run_dir = _latest_run_dir(tmp_path)
    payload = _latest_gate_decision(tmp_path)
    _assert_preserved(run_dir, payload, "post_optimization")
    assert "auth probe" not in (run_dir / "gate_decision.json").read_text()


def test_run_inputs_build_failure_keeps_the_error_and_the_candidate(
    skill_dir, tmp_path, monkeypatch, caplog,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    real_build = evolve_skill.build_run_inputs
    armed: list[bool] = []

    def build_run_inputs(**kwargs):
        if armed:
            raise ValueError("bad inputs")
        return real_build(**kwargs)

    monkeypatch.setattr(evolve_skill, "build_run_inputs", build_run_inputs)
    exc = HermesProviderError("x")

    def error():
        armed.append(True)
        return exc

    with caplog.at_level("WARNING", logger=evolve_skill.logger.name), \
            pytest.raises(HermesProviderError) as ei:
        _run(skill_dir, scorer=_holdout_error(error))

    assert ei.value is exc
    run_dir = _latest_run_dir(tmp_path)
    assert (run_dir / "evolved_FAILED.md").read_bytes() == _evolved_bytes()
    assert not (run_dir / "gate_decision.json").exists()
    assert any(
        r.levelname == "WARNING" and "Could not build run inputs" in r.getMessage()
        for r in caplog.records
    )


def test_hermes_home_error_is_covered_and_named(skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    # HermesHomeError is an ordinary Exception, so a holdout row would absorb
    # it as unscored; the credential probe propagates it instead.
    exc = HermesHomeError("bad profile")

    with pytest.raises(HermesHomeError) as ei:
        _run(
            skill_dir, extra_kwargs={"skip_preflight": False},
            patches=(patch.object(evolve_skill, "_preflight_lm_credentials", side_effect=exc),),
        )

    assert ei.value is exc
    payload = _latest_gate_decision(tmp_path)
    assert (payload["reason"], payload["error_type"], payload["stage"]) == (
        "provider_abort", "HermesHomeError", "preflight",
    )
    assert "bad profile" not in (_latest_run_dir(tmp_path) / "gate_decision.json").read_text()


def test_provider_error_caused_by_a_hermes_home_error_names_the_provider_error(
    skill_dir, tmp_path, monkeypatch,  # noqa: F811
):
    monkeypatch.chdir(tmp_path)
    exc = HermesProviderError("x")
    exc.__cause__ = HermesHomeError("bad profile")

    with pytest.raises(HermesProviderError) as ei:
        _run(skill_dir, scorer=_holdout_error(lambda: exc))

    assert ei.value is exc
    payload = _latest_gate_decision(tmp_path)
    assert payload["error_type"] == "HermesProviderError"


def test_unpriced_model_refused_is_not_recorded(skill_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    exc = UnpricedModelRefused(["m"], 5.0)

    with pytest.raises(UnpricedModelRefused) as ei:
        _run(
            skill_dir,
            patches=(patch.object(evolve_skill, "enforce_unpriced_model_policy", side_effect=exc),),
        )

    assert ei.value is exc
    assert not (_latest_run_dir(tmp_path) / "gate_decision.json").exists()
