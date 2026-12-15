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
from unittest.mock import MagicMock, patch

import pytest

from evolution.core.lm_timing_callback import CostCeilingExceeded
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


def _floor_report(floor_per_example: list[float], **overrides):
    fields = dict(
        floor_per_example=floor_per_example,
        floor_baseline_per_example=(
            _weak_signal_report().closed_loop_per_example[:len(floor_per_example)]
        ),
    )
    fields.update(overrides)
    return dataclasses.replace(_weak_signal_report(), **fields)


@contextlib.contextmanager
def _compiled_floor():
    """Stub the suite-compiler seams so ``--compile-floor`` yields a known
    floor without reading a real suite file. The gate holdout is the seven
    tasks ``_fake_validation_report`` scores."""
    from evolution.validation.task import Task, TaskSuite

    train = [Task(task_id="train_0", user_message="m")]
    holdout = [Task(task_id=f"task_{i}", user_message="m") for i in range(7)]
    suite = TaskSuite(
        path=Path("fake_suite.jsonl"), sha256="0" * 64, tasks=tuple(train + holdout)
    )
    with patch(
        "evolution.validation.task.TaskSuite.from_jsonl", return_value=suite,
    ), patch(
        "evolution.validation.task.split_train_holdout",
        return_value=(train, holdout),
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

    def test_ceiling_trip_in_the_guard_keeps_no_candidate(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        fake_cache = MagicMock()
        fake_cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True, True, True, True, True, False, False],
            evolved_pass=[True, True, True, True, True, False, False],
        )
        guard = MagicMock()
        guard.validate.side_effect = CostCeilingExceeded(5.1, 5.0)
        with _patch_stack(
            sat_report=_floor_report([1.0] * 7),
            fake_cache=fake_cache,
            evolved_body=_BASELINE_BODY,
        ), _compiled_floor(), patch(
            "evolution.skills.evolve_skill._build_closed_loop_validator_skill",
            return_value=guard,
        ):
            _run_evolve(skill_dir=skill_dir, extra_kwargs={
                "compile_floor": True, "regression_guard": True,
            })

        payload = _latest_gate_decision(tmp_path)
        guard.validate.assert_called_once()
        assert (payload["decision"], payload["reason"]) == ("aborted", "cost_ceiling_exceeded")
        assert payload["candidate_preserved"] is False
        assert "candidate_sha256" not in payload
        assert not (_latest_run_dir(tmp_path) / "evolved_FAILED.md").exists()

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


    def _run_floor(self, skills_root: Path, tmp_path: Path, sat_report) -> dict:
        fake_cache = MagicMock()
        fake_cache.is_cached.return_value = True
        fake_cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True, True, True, True, True, False, False],
            evolved_pass=[True, True, True, True, True, False, False],
        )
        with _patch_stack(
            sat_report=sat_report,
            fake_cache=fake_cache,
            evolved_body=_BASELINE_BODY,
        ), _compiled_floor():
            _run_evolve(skill_dir=skills_root, extra_kwargs={"compile_floor": True})
        return _latest_gate_decision(tmp_path)

    def test_floor_judged_against_its_own_baseline(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The floor's draw also scored the baseline 7/7, so its 7/7 is no
        gain, whatever the pre-flight's own baseline draw scored."""
        monkeypatch.chdir(tmp_path)
        payload = self._run_floor(
            skill_dir, tmp_path, _floor_report([1.0] * 7, floor_baseline_per_example=[1.0] * 7),
        )

        assert payload["decision"] == "reject"
        assert "deployed_artifact" not in payload
        assert not (_latest_run_dir(tmp_path) / "evolved_skill.md").exists()
        assert payload["baseline_cl_pairing"] == "gate_paired"
        # The split suite's gate cache never served the search.
        assert payload["evolved_cl_draw_provenance"] == "cache_hit_of_preflight_draw"

    def test_floor_deploy_records_its_own_baseline(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Pre-flight and gate baselines both pass 5/7; the floor's own draw
        scored the baseline 3/7, and that is the count the record carries."""
        monkeypatch.chdir(tmp_path)
        floor_baseline = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        payload = self._run_floor(
            skill_dir, tmp_path,
            _floor_report([1.0] * 7, floor_baseline_per_example=floor_baseline),
        )

        assert payload["deployed_artifact"] == "compiled_floor"
        assert payload["floor_fallback"]["baseline_cl_passes"] == 3
        assert payload["floor_fallback"]["floor_cl_passes"] == 7

    def test_floor_skipped_when_its_baseline_abstained(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    ):
        monkeypatch.chdir(tmp_path)
        payload = self._run_floor(
            skill_dir, tmp_path, _floor_report([1.0] * 7, floor_baseline_abstained=["t1"]),
        )

        assert payload["floor_skipped_reason"] == "baseline_abstained"
        assert payload["floor_baseline_abstained_tasks"] == ["t1"]
        assert "floor fallback skipped: baseline_abstained (t1)" in capsys.readouterr().out
        assert "deployed_artifact" not in payload
        assert payload["decision"] == "reject"

    def test_floor_skipped_without_a_paired_baseline(
        self, skill_dir: Path, tmp_path: Path,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        payload = self._run_floor(
            skill_dir, tmp_path, _floor_report([1.0] * 7, floor_baseline_per_example=None),
        )

        assert payload["floor_skipped_reason"] == "no_paired_baseline"
        assert "floor_baseline_abstained_tasks" not in payload
        assert "deployed_artifact" not in payload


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
