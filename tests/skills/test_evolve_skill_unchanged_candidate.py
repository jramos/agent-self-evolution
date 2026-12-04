"""A candidate whose deployable file is identical to the baseline's must be
rejected before any gate scores it.

Without the guard, an unchanged body has zero growth, so the gate reduces to
"holdout mean delta >= 0" (or a non-inferiority bound) — which a zero delta
clears. The run would then record a deploy for an artifact that changes
nothing. Reuses the real ``evolve()`` harness from the CL-aware gate suite.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.skills.test_evolve_skill_cl_aware_gate import (
    _BASELINE_BODY,
    _SKILL_FRONTMATTER,
    _fake_validation_report,
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _patch_stack,
    _run_evolve,
    _weak_signal_report,
    skill_dir,  # noqa: F401 — pytest fixture, used by name
)


def _run_healthy(skills_root: Path, evolved_body: str) -> MagicMock:
    """Healthy band, evolved holdout scores equal to the cached baseline's
    (0.5), so the synthetic gate on its own would pass a zero delta."""
    with _patch_stack(
        sat_report=_healthy_report(),
        fake_cache=MagicMock(),
        evolved_body=evolved_body,
        holdout_evolved_mean=0.5,
    ), patch(
        "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
        return_value=(0.5, [0.5] * 10),
    ) as holdout_eval:
        _run_evolve(skill_dir=skills_root)
    return holdout_eval


class TestUnchangedCandidateRejected:
    @pytest.mark.parametrize(
        "evolved_body",
        [
            pytest.param(_BASELINE_BODY, id="verbatim"),
            pytest.param(f"\n\n{_BASELINE_BODY}\n  \n", id="surrounding_whitespace"),
        ],
    )
    def test_healthy_band_rejects_without_scoring(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch, evolved_body: str,
    ):
        monkeypatch.chdir(tmp_path)
        holdout_eval = _run_healthy(skill_dir, evolved_body)

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "reject"
        assert payload["reason"] == "unchanged_candidate"
        assert payload["schema_version"] == "5"
        holdout_eval.assert_not_called()
        run_dir = _latest_run_dir(tmp_path)
        assert not (run_dir / "evolved_skill.md").exists()

    def test_weak_signal_band_rejects_without_closed_loop_spend(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        fake_cache = MagicMock()
        with _patch_stack(
            sat_report=_weak_signal_report(),
            fake_cache=fake_cache,
            evolved_body=_BASELINE_BODY,
        ):
            _run_evolve(skill_dir=skill_dir)

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "reject"
        assert payload["reason"] == "unchanged_candidate"
        fake_cache.force_run.assert_not_called()

    def test_changed_body_is_still_scored_and_deploys(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Negative control: the same zero-delta setup with a body that
        differs only internally must reach the gate and deploy."""
        monkeypatch.chdir(tmp_path)
        holdout_eval = _run_healthy(skill_dir, "Do  X.")

        payload = _latest_gate_decision(tmp_path)
        assert payload["reason"] != "unchanged_candidate"
        assert payload["decision"] == "deploy"
        holdout_eval.assert_called()


_FLOOR_TEXT = "Test."


def _floor_report(floor_per_example: list[float]):
    return dataclasses.replace(
        _weak_signal_report(), floor_per_example=floor_per_example,
    )


@contextlib.contextmanager
def _compiled_floor():
    """Stub the suite-compiler seams so ``--compile-floor`` yields a known
    floor without reading a real suite file."""
    suite = SimpleNamespace(path="fake_suite.jsonl", sha256="0" * 64, tasks=("t1", "t2"))
    with patch(
        "evolution.validation.task.TaskSuite.from_jsonl", return_value=suite,
    ), patch(
        "evolution.validation.task.split_train_holdout",
        return_value=(["t1"], ["t2"]),
    ), patch(
        "evolution.validation.suite_compiler.compile_suite_floor",
        return_value=_FLOOR_TEXT,
    ), patch(
        "evolution.validation.suite_compiler.assert_no_holdout_leakage",
    ):
        yield


class TestUnchangedCandidateWithCompiledFloor:
    """The compiled floor is documented to deploy even when GEPA produced a
    no-op evolved candidate, so an unchanged candidate must not short-circuit
    the run when a floor exists — it must only be barred from shipping."""

    def test_floor_still_deploys_when_optimizer_returns_seed(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        fake_cache = MagicMock()
        fake_cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True, True, True, True, True, False, False],
            evolved_pass=[True, True, True, True, True, False, False],
        )
        with _patch_stack(
            sat_report=_floor_report([1.0] * 7),
            fake_cache=fake_cache,
            evolved_body=_BASELINE_BODY,
        ), _compiled_floor():
            _run_evolve(skill_dir=skill_dir, extra_kwargs={"compile_floor": True})

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("deploy", "floor_fallback")
        deployed = (_latest_run_dir(tmp_path) / "evolved_skill.md").read_text()
        assert _FLOOR_TEXT in deployed

    def test_unchanged_candidate_cannot_ship_on_a_noisy_gain(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Re-running the baseline's own text can score a closed-loop gain by
        chance; with a floor that does not clear, the run must reject rather
        than ship the copy."""
        monkeypatch.chdir(tmp_path)
        fake_cache = MagicMock()
        fake_cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True, True, True, True, True, False, False],
            evolved_pass=[True] * 7,
        )
        with _patch_stack(
            sat_report=_floor_report([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
            fake_cache=fake_cache,
            evolved_body=_BASELINE_BODY,
        ), _compiled_floor():
            _run_evolve(skill_dir=skill_dir, extra_kwargs={"compile_floor": True})

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("reject", "unchanged_candidate")
        assert not (_latest_run_dir(tmp_path) / "evolved_skill.md").exists()


class TestUnchangedCandidateRecordKeeping:
    def test_search_ledger_records_the_seed_win(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Seed wins are the tied-argmax cases the ledger exists to measure;
        dropping them would bias it, not just thin it."""
        monkeypatch.chdir(tmp_path)
        _run_healthy(skill_dir, _BASELINE_BODY)

        payload = _latest_gate_decision(tmp_path)
        assert payload["val_aggregate_scores"] == [1.0]
        rows = [
            json.loads(line)
            for line in (tmp_path / "output" / "search_ledger.jsonl").read_text().splitlines()
        ]
        assert rows[-1]["decision"] == "reject"

    def test_patch_and_apply_callers_are_told_why(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    ):
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_healthy_report(),
            fake_cache=MagicMock(),
            evolved_body=_BASELINE_BODY,
        ):
            _run_evolve(
                skill_dir=skill_dir,
                extra_kwargs={"apply_in_place": True, "emit_patch": True},
            )

        err = capsys.readouterr().err
        assert "--apply skipped: gate rejected (decision: reject, reason: unchanged_candidate)" in err
        assert "--patch skipped: gate rejected (decision: reject, reason: unchanged_candidate)" in err
        assert _latest_gate_decision(tmp_path)["pr_created"]["status"] == "disabled"

    def test_ordinary_gate_reject_still_tells_patch_and_apply_callers(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    ):
        """The shared notice helper must keep both lines on the normal reject
        path too, not only on the unchanged-candidate early return."""
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_healthy_report(),
            fake_cache=MagicMock(),
            evolved_body="Do  X.",
        ), patch(
            "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
            return_value=(0.0, [0.0] * 10),
        ):
            _run_evolve(
                skill_dir=skill_dir,
                extra_kwargs={"apply_in_place": True, "emit_patch": True},
            )

        assert _latest_gate_decision(tmp_path)["reason"] == "growth_quality_gate"
        err = capsys.readouterr().err
        assert "--apply skipped: gate rejected (decision: reject, reason: growth_quality_gate)" in err
        assert "--patch skipped: gate rejected (decision: reject, reason: growth_quality_gate)" in err


class TestUnchangedCandidateHelper:
    def test_a_body_with_a_mimicked_header_is_a_change(self):
        from evolution.skills.evolve_skill import _is_unchanged_candidate
        from evolution.skills.skill_module import reassemble_skill

        mimic = f"---\n{_SKILL_FRONTMATTER}\n---\n\n{_BASELINE_BODY}"
        assert not _is_unchanged_candidate(
            _SKILL_FRONTMATTER, _BASELINE_BODY, reassemble_skill(_SKILL_FRONTMATTER, mimic)
        )
