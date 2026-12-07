"""Every main-path skill gate outcome records the deletion report for the
artifact it wrote, and the report never changes the verdict.

Reuses the real ``evolve()`` harness from the CL-aware gate suite with a
skill body rich enough to have headings, list items and code.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evolution.core.deletion_report import build_deletion_report
from evolution.core.pr_automation import PRResult
from evolution.skills.skill_module import split_frontmatter
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _SKILL_FRONTMATTER,
    _fake_validation_report,
    _healthy_report,
    _latest_gate_decision,
    _latest_run_dir,
    _patch_stack,
    _run_evolve,
    _weak_signal_report,
)
from tests.skills.test_evolve_skill_unchanged_candidate import (
    _FLOOR_TEXT,
    _compiled_floor,
    _floor_report,
)

_RICH_BODY = """\
Use this skill when deploying the service.

## Lessons

Never force-push the release branch; a teammate lost two days of commits when history was rewritten.

1. Run `make check` before every deploy.
2. Tag the release commit and push the tags.

```bash
make deploy
```"""

_GUTTED_BODY = "Use this skill when deploying the service."


@pytest.fixture
def rich_skill_dir(tmp_path: Path) -> Path:
    skills_root = tmp_path / "skills"
    skill_path = skills_root / "demo-skill"
    skill_path.mkdir(parents=True)
    (skill_path / "SKILL.md").write_text(f"---\n{_SKILL_FRONTMATTER}\n---\n\n{_RICH_BODY}\n")
    return skills_root


def _run_healthy(skills_root: Path, evolved_body: str, evolved_mean: float = 0.5) -> None:
    with _patch_stack(
        sat_report=_healthy_report(),
        fake_cache=MagicMock(),
        evolved_body=evolved_body,
        holdout_evolved_mean=evolved_mean,
    ), patch(
        "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
        return_value=(evolved_mean, [evolved_mean] * 10),
    ):
        _run_evolve(skill_dir=skills_root)


def _cl_cache(evolved_pass: list[bool]) -> MagicMock:
    cache = MagicMock()
    cache.force_run.return_value = _fake_validation_report(
        baseline_pass=[True, True, True, True, True, False, False],
        evolved_pass=evolved_pass,
    )
    return cache


def _none_missing(report: dict) -> bool:
    return all(not report[kind]["not_found"] for kind in ("headings", "prose", "code"))


class TestDeletionReportOnTheMainPath:
    def test_healthy_deploy_lists_what_the_candidate_dropped(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        _run_healthy(rich_skill_dir, _GUTTED_BODY)

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        report = payload["deletion_report"]
        assert report["headings"]["not_found"] == ["Lessons"]
        assert len(report["prose"]["not_found"]) == 3
        assert report["code"]["not_found"] == ["make check", "make deploy"]

    def test_totals_count_body_units_only(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        _run_healthy(rich_skill_dir, _GUTTED_BODY)

        report = _latest_gate_decision(tmp_path)["deletion_report"]
        totals = {kind: report[kind]["baseline_total"] for kind in ("headings", "prose", "code")}
        assert totals == {"headings": 1, "prose": 4, "code": 2}

    def test_gate_reject_reports_on_the_saved_failed_artifact(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        _run_healthy(rich_skill_dir, _GUTTED_BODY, evolved_mean=0.0)

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("reject", "growth_quality_gate")
        failed = (_latest_run_dir(tmp_path) / "evolved_FAILED.md").read_text()
        assert payload["deletion_report"] == build_deletion_report(
            _RICH_BODY, split_frontmatter(failed)[1]
        )
        assert payload["deletion_report"]["headings"]["not_found"] == ["Lessons"]

    def test_closed_loop_reject_on_the_main_path_carries_the_report(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_weak_signal_report(),
            fake_cache=_cl_cache([True, True, True, True, True, False, False]),
            evolved_body=_GUTTED_BODY,
        ):
            _run_evolve(skill_dir=rich_skill_dir)

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["decision_signal"]) == ("reject", "closed_loop")
        assert payload["deletion_report"]["headings"]["not_found"] == ["Lessons"]


class TestDeletionReportDescribesTheFloorWhenItShips:
    def test_floor_deploy_reports_on_the_floor_not_the_evolved_candidate(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_floor_report([1.0] * 7),
            fake_cache=_cl_cache([True, True, True, True, True, False, False]),
            evolved_body=_GUTTED_BODY,
        ), _compiled_floor():
            _run_evolve(skill_dir=rich_skill_dir, extra_kwargs={"compile_floor": True})

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("deploy", "floor_fallback")
        assert _none_missing(payload["deletion_report"])

    def test_benchmark_demoted_floor_reports_on_the_saved_floor(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_floor_report([1.0] * 7),
            fake_cache=_cl_cache([True, True, True, True, True, False, False]),
            evolved_body=_GUTTED_BODY,
        ), _compiled_floor(), patch(
            "evolution.skills.evolve_skill.run_benchmark_hook",
            return_value={"passed": False, "exit_code": 1},
        ):
            _run_evolve(
                skill_dir=rich_skill_dir,
                extra_kwargs={"compile_floor": True, "benchmark_cmd": "x"},
            )

        payload = _latest_gate_decision(tmp_path)
        assert (payload["decision"], payload["reason"]) == ("reject", "benchmark_failed")
        assert _FLOOR_TEXT in (_latest_run_dir(tmp_path) / "evolved_FAILED.md").read_text()
        assert _none_missing(payload["deletion_report"])


class TestDeletionReportIsVerdictNeutral:
    def test_same_candidate_same_verdict_with_or_without_the_report(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        empty = {k: {"baseline_total": 0, "not_found": []} for k in ("headings", "prose", "code")}
        outcomes = []
        for run, stub in (("real", None), ("stubbed", empty)):
            workdir = tmp_path / run
            workdir.mkdir()
            monkeypatch.chdir(workdir)
            if stub is None:
                _run_healthy(rich_skill_dir, _GUTTED_BODY)
            else:
                with patch(
                    "evolution.skills.evolve_skill.build_deletion_report", return_value=stub,
                ):
                    _run_healthy(rich_skill_dir, _GUTTED_BODY)
            payload = _latest_gate_decision(workdir)
            run_dir = _latest_run_dir(workdir)
            outcomes.append((
                payload["decision"], payload["reason"], payload["failed_constraints"],
                payload["growth_pct"], (run_dir / "evolved_skill.md").read_text(),
                (run_dir / "evolved_FAILED.md").exists(),
            ))
        assert outcomes[0] == outcomes[1]


class TestEarlyReturnsCarryNoReport:
    @pytest.mark.parametrize(
        "evolved_body, reason",
        [
            pytest.param(_RICH_BODY, "unchanged_candidate", id="unchanged"),
            pytest.param("word " * 4000, None, id="static_failure"),
        ],
    )
    def test_no_report_key(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        evolved_body: str, reason: str | None,
    ):
        monkeypatch.chdir(tmp_path)
        _run_healthy(rich_skill_dir, evolved_body)

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "reject"
        if reason is not None:
            assert payload["reason"] == reason
        assert "deletion_report" not in payload


class TestReviewerSurfaces:
    def test_dossier_carries_the_section(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        # The harness's fake GEPA details have no parents, so build_lineage
        # would return None and no dossier would be written.
        lineage = {
            "deployed_idx": 1, "best_idx": 1, "n_candidates": 2,
            "seed_text": _RICH_BODY, "live_baseline_text": _RICH_BODY, "selection": {},
            "candidates": [
                {"idx": 0, "parents": None, "val_aggregate": 0.5, "text": _RICH_BODY},
                {"idx": 1, "parents": [0], "val_aggregate": 0.6, "text": _GUTTED_BODY},
            ],
        }
        monkeypatch.chdir(tmp_path)
        with patch("evolution.skills.evolve_skill.build_lineage", return_value=lineage):
            _run_healthy(rich_skill_dir, _GUTTED_BODY)

        dossier = (_latest_run_dir(tmp_path) / "dossier.md").read_text()
        assert "## Content not found in the candidate" in dossier
        assert "make deploy" in dossier

    def test_pr_automation_receives_the_report(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.chdir(tmp_path)
        with patch(
            "evolution.skills.evolve_skill.create_pr",
            return_value=PRResult(status="skipped", reason="test"),
        ) as create_pr:
            with _patch_stack(
                sat_report=_healthy_report(),
                fake_cache=MagicMock(),
                evolved_body=_GUTTED_BODY,
                holdout_evolved_mean=0.5,
            ), patch(
                "evolution.skills.evolve_skill._holdout_evaluate_with_metric",
                return_value=(0.5, [0.5] * 10),
            ):
                _run_evolve(skill_dir=rich_skill_dir, extra_kwargs={"create_pr_flag": True})

        sent = create_pr.call_args.kwargs["gate_decision"]
        assert sent["deletion_report"]["headings"]["not_found"] == ["Lessons"]


class TestReportFailureDegradesGracefully:
    def test_a_failing_report_still_writes_the_gate_decision(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        monkeypatch.chdir(tmp_path)
        with patch(
            "evolution.skills.evolve_skill.build_deletion_report",
            side_effect=RuntimeError("parser bug"),
        ), caplog.at_level("WARNING"):
            _run_healthy(rich_skill_dir, _GUTTED_BODY)

        payload = _latest_gate_decision(tmp_path)
        assert payload["decision"] == "deploy"
        assert payload["deletion_report"] is None
        assert "deletion report" in caplog.text and "parser bug" in caplog.text


class TestFloorDeployDossier:
    def test_dossier_diff_shows_the_floor_that_shipped(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        lineage = {
            "deployed_idx": 1, "best_idx": 1, "n_candidates": 2,
            "seed_text": _RICH_BODY, "live_baseline_text": _RICH_BODY, "selection": {},
            "candidates": [
                {"idx": 0, "parents": None, "val_aggregate": 0.5, "text": _RICH_BODY},
                {"idx": 1, "parents": [0], "val_aggregate": 0.6, "text": _GUTTED_BODY},
            ],
        }
        monkeypatch.chdir(tmp_path)
        with _patch_stack(
            sat_report=_floor_report([1.0] * 7),
            fake_cache=_cl_cache([True, True, True, True, True, False, False]),
            evolved_body=_GUTTED_BODY,
        ), _compiled_floor(), patch(
            "evolution.skills.evolve_skill.build_lineage", return_value=lineage,
        ):
            _run_evolve(skill_dir=rich_skill_dir, extra_kwargs={"compile_floor": True})

        assert _latest_gate_decision(tmp_path)["reason"] == "floor_fallback"
        dossier = (_latest_run_dir(tmp_path) / "dossier.md").read_text()
        diff = dossier[dossier.index("## Deploy diff"):]
        assert f"+{_FLOOR_TEXT}" in diff
        assert "-## Lessons" not in diff


class TestConsoleLine:
    def test_printed_when_something_is_missing(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture,
    ):
        monkeypatch.chdir(tmp_path)
        _run_healthy(rich_skill_dir, _GUTTED_BODY)
        out = " ".join(capsys.readouterr().out.split())
        assert "Not found in the candidate: 1/1 headings, 3/4 prose units" in out

    def test_silent_when_nothing_is_missing(
        self, rich_skill_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture,
    ):
        monkeypatch.chdir(tmp_path)
        _run_healthy(rich_skill_dir, _RICH_BODY + "\n\nAlso check the dashboards after deploying.")
        assert "Not found in the candidate" not in capsys.readouterr().out


_DOSSIER_LINEAGE = {
    "deployed_idx": 1, "best_idx": 1, "n_candidates": 2,
    "seed_text": _RICH_BODY, "live_baseline_text": _RICH_BODY, "selection": {},
    "candidates": [
        {"idx": 0, "parents": None, "val_aggregate": 0.5, "text": _RICH_BODY},
        {"idx": 1, "parents": [0], "val_aggregate": 0.6, "text": _GUTTED_BODY},
    ],
}


class TestDossierDecision:
    """build_lineage and write_dossier both get the run's real decision, and a
    reject dossier names what was rejected."""

    def _decisions(self, tmp_path, run):
        with patch("evolution.skills.evolve_skill.build_lineage",
                   return_value=_DOSSIER_LINEAGE) as lineage:
            run()
        payload = _latest_gate_decision(tmp_path)
        dossier = (_latest_run_dir(tmp_path) / "dossier.md").read_text()
        return payload, lineage.call_args.kwargs["decision"], dossier

    def test_deploy(self, rich_skill_dir, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        payload, lineage_decision, dossier = self._decisions(
            tmp_path, lambda: _run_healthy(rich_skill_dir, _GUTTED_BODY))
        assert payload["decision"] == lineage_decision == "deploy"
        assert "## Deploy diff" in dossier and "**Decision: reject" not in dossier

    def test_growth_gate_reject(self, rich_skill_dir, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        payload, lineage_decision, dossier = self._decisions(
            tmp_path, lambda: _run_healthy(rich_skill_dir, _GUTTED_BODY, evolved_mean=0.0))
        assert payload["decision"] == lineage_decision == "reject"
        assert "## Diff (live baseline → rejected candidate)" in dossier

    def test_lineage_records_the_suite_hash_the_cache_loaded(self, rich_skill_dir, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cache = MagicMock()
        cache.suite_sha256 = "abc123"
        with _patch_stack(sat_report=_healthy_report(), fake_cache=cache,
                          evolved_body=_GUTTED_BODY, holdout_evolved_mean=0.5), \
                patch("evolution.skills.evolve_skill._holdout_evaluate_with_metric",
                      return_value=(0.5, [0.5] * 10)), \
                patch("evolution.skills.evolve_skill.build_lineage",
                      return_value=_DOSSIER_LINEAGE) as lineage:
            _run_evolve(skill_dir=rich_skill_dir)
        assert lineage.call_args.kwargs["suite_sha256"] == "abc123"

    def test_floor_rejected_by_the_benchmark(self, rich_skill_dir, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        def run():
            with _patch_stack(
                sat_report=_floor_report([1.0] * 7),
                fake_cache=_cl_cache([True, True, True, True, True, False, False]),
                evolved_body=_GUTTED_BODY,
            ), _compiled_floor():
                _run_evolve(skill_dir=rich_skill_dir,
                            extra_kwargs={"compile_floor": True, "benchmark_cmd": "false"})

        payload, lineage_decision, dossier = self._decisions(tmp_path, run)
        assert payload["decision"] == lineage_decision == "reject"
        assert payload["reason"] == "benchmark_failed"
        assert "## Diff (live baseline → rejected compiled floor)" in dossier
        assert f"+{_FLOOR_TEXT}" in dossier
