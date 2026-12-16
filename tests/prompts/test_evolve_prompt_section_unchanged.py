"""A prompt section the optimizer returned unchanged must never deploy, and
must not spend a deploy-gate run when no compiled floor could win instead.

The closed-loop gate is no-regression: an identical section ties 0/0 and
passes as deployable, and one noisy flip can even record it as an
improvement. These tests drive the real ``evolve_prompt_section`` with the
real Hermes/Claude sources; only the optimizer, LM setup, judge and the
closed-loop validator are stubbed.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import pytest

from evolution.core.lm_timing_callback import CostCeilingExceeded
from evolution.core.search_telemetry import LEDGER_NAME, resolve_ledger_root
from evolution.prompts import evolve_prompt_section as evolve_prompt_section_module
from evolution.prompts.evolve_prompt_section import evolve_prompt_section
from evolution.prompts.hermes_prompt_source import HermesPromptSource
from evolution.prompts.prompt_module import _render_instructions
from evolution.prompts.prompt_proposer import PromptSectionProposer
from tests.prompts.test_evolve_prompt_section import _fake_repo, _suite

_SECTION = "MEMORY_GUIDANCE"
_BASELINE = "Save durable facts about the user."
_MOD = "evolution.prompts.evolve_prompt_section"


def _report(
    decision: str, *, wins: int = 0, losses: int = 0,
    baseline_tasks=(), evolved_tasks=(),
) -> SimpleNamespace:
    return SimpleNamespace(
        decision=decision,
        decision_reasons=[],
        baseline=SimpleNamespace(pass_rate=0.5, tasks=list(baseline_tasks)),
        evolved=SimpleNamespace(pass_rate=0.5, tasks=list(evolved_tasks)),
        delta=SimpleNamespace(n_wins=wins, n_losses=losses, n_ties=0),
    )


class _FakeValidator:
    """Records every closed-loop run and returns scripted reports in order."""

    calls: list[str] = []
    reports: list[SimpleNamespace] = []

    def __init__(self, **kwargs):
        pass

    def validate(self, inputs):
        _FakeValidator.calls.append(Path(inputs.evolved_artifact).read_text())
        r = _FakeValidator.reports.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


def _fake_gepa(section: str, evolved: str):
    class _GEPA:
        def __init__(self, **kwargs):
            pass

        def compile(self, student, *, trainset, valset):
            return SimpleNamespace(detailed_results=SimpleNamespace(
                candidates=[{"passthrough.predict": _render_instructions(section, evolved)}],
                val_aggregate_scores=[1.0],
                best_idx=0,
            ))

    return _GEPA


@contextlib.contextmanager
def _stubs(section: str, evolved: str, reports: list, floor_text: Optional[str] = None):
    _FakeValidator.calls = []
    _FakeValidator.reports = list(reports)
    with contextlib.ExitStack() as stack:
        for name in (
            "register_litellm_failure_callback", "register_litellm_cost_callback",
            "instantiate_lm", "resolve_default_lm", "SaveCallJudge",
            "enforce_unpriced_model_policy",
        ):
            stack.enter_context(patch(f"{_MOD}.{name}"))
        stack.enter_context(patch(f"{_MOD}.dspy.configure"))
        stack.enter_context(patch(f"{_MOD}.dspy.GEPA", new=_fake_gepa(section, evolved)))
        stack.enter_context(patch(f"{_MOD}.ClosedLoopValidator", new=_FakeValidator))
        if floor_text is not None:
            stack.enter_context(patch(
                "evolution.validation.suite_compiler.compile_suite_floor",
                return_value=floor_text,
            ))
            stack.enter_context(patch(
                "evolution.validation.suite_compiler.assert_no_holdout_leakage",
            ))
        yield


def _gate(out: Path) -> dict:
    return json.loads((out / "gate_decision.json").read_text())


def _run_hermes(tmp_path: Path, evolved: str, reports: list, *,
                out: Optional[Path] = None, **kwargs):
    repo = _fake_repo(tmp_path)
    suite = _suite(tmp_path)
    out = out if out is not None else tmp_path / "out"
    builder = repo / "agent" / "prompt_builder.py"
    before = builder.read_bytes()
    floor_text = kwargs.pop("floor_text", None)
    with _stubs(_SECTION, evolved, reports, floor_text=floor_text):
        result = evolve_prompt_section(
            section_name=_SECTION, hermes_repo=repo, tasks_path=suite,
            output_dir=out, skip_saturation_check=True, iterations=1,
            compile_floor=floor_text is not None, **kwargs,
        )
    return result, _gate(out), builder, before


_POLICY = "When the request fits an installed skill, invoke it first."


def _routing_report():
    from evolution.validation.report import (
        TaskResult,
        ValidationReport,
        compute_win_loss,
        decide,
        summarize_phase,
    )

    def tr(task_id, passed):
        return TaskResult(task_id=task_id, passed=passed >= 3, abstained=False,
                          tool_calls_seq=[], duration_seconds=0.0, pass_rate=passed / 5,
                          n_passed=passed, n_scored=5, n_abstained=0,
                          skill_calls_per_rep=[[] for _ in range(5)])

    b = summarize_phase([tr("p1", 1), tr("n1", 5)])
    e = summarize_phase([tr("p1", 5), tr("n1", 5)])
    wl = compute_win_loss(b, e)
    decision, reasons = decide(b, e, wl)
    return ValidationReport(schema_version="1", tool="POLICY", task_suite_path="s",
                            task_suite_sha256="0", baseline=b, evolved=e, delta=wl,
                            decision=decision, decision_reasons=reasons)


def write_routing_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A one-skill catalog, a pinned skill_select suite and a policy baseline file."""
    catalog = tmp_path / "catalog"
    (catalog / "a").mkdir(parents=True)
    (catalog / "a" / "SKILL.md").write_text("---\nname: a\ndescription: d\n---\nbody\n")
    rows = [
        {"task_id": "t1", "user_message": "x", "split": "train"},
        {"task_id": "p1", "user_message": "y", "split": "holdout"},
        {"task_id": "n1", "user_message": "z", "split": "holdout", "acceptable_skills": []},
    ]
    suite = tmp_path / "routing.jsonl"
    suite.write_text("".join(
        json.dumps({"expected_action": "skill_select", "acceptable_skills": ["a"], **r}) + "\n"
        for r in rows
    ))
    policy = tmp_path / "policy.txt"
    policy.write_text(_POLICY)
    return catalog, suite, policy


class _OkRunner:
    """Stands in for ``claude -p``: every run succeeds and invokes no skill."""

    supports_skill_routing = True
    model = "sonnet"

    def run(self, ctx):
        from evolution.validation.agent_runner import AgentRunResult

        return AgentRunResult(tool_calls_seq=[], final_text_tail="ok", duration_seconds=0.0)


def _run_claude_routing(tmp_path: Path, reports: Optional[list] = None, *,
                        evolved: Optional[str] = None, gepa=None, runner=None,
                        out: Optional[Path] = None, **kwargs):
    import dataclasses

    import evolution.prompts.evolve_prompt_section as eps

    catalog, suite, policy = write_routing_fixture(tmp_path)
    out = out if out is not None else tmp_path / "out"
    real_build = eps.build_backend
    stub = runner if runner is not None else _OkRunner()

    def build(target, **kw):
        return dataclasses.replace(real_build(target, **kw), runner=stub)

    with _stubs("POLICY", evolved or _POLICY + " Always.", reports or [_routing_report()]), \
            patch(f"{_MOD}.build_backend", new=build), \
            (patch(f"{_MOD}.dspy.GEPA", new=gepa) if gepa else contextlib.nullcontext()):
        evolve_prompt_section(
            section_name="POLICY", hermes_repo=None, tasks_path=suite, target="claude",
            claude_md=tmp_path / "CLAUDE.md", baseline_override_file=policy,
            skills_src=catalog, output_dir=out,
            skip_saturation_check=kwargs.pop("skip_saturation_check", True), iterations=1,
            **kwargs,
        )
    return out, _gate(out)


class TestUnchangedPromptSectionWithoutFloor:
    def test_no_floor_rejects_before_the_gate(self, tmp_path, capsys):
        result, gate, builder, before = _run_hermes(tmp_path, _BASELINE, [], apply=True)

        assert result == {"decision": "reject", "reason": "unchanged_candidate"}
        assert gate["decision"] == "reject"
        assert gate["reason"] == "unchanged_candidate"
        assert gate["decision_signal"] == "closed_loop"
        assert "lm_integrity" in gate
        assert gate["val_aggregate_scores"] == [1.0]
        assert _FakeValidator.calls == []
        assert builder.read_bytes() == before
        assert (
            "--apply skipped: gate rejected (decision: reject, reason: unchanged_candidate)"
            in capsys.readouterr().err
        )

    def test_hermes_whitespace_only_is_unchanged(self, tmp_path):
        _, gate, _, _ = _run_hermes(tmp_path, _BASELINE + "\n", [])
        assert gate["reason"] == "unchanged_candidate"
        assert _FakeValidator.calls == []

    def test_claude_region_whitespace_only_is_unchanged(self, tmp_path):
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text("# Project\n<!-- evolve:CONV start -->\nUse uv.\n<!-- evolve:CONV end -->\n")
        before = claude_md.read_bytes()
        suite = tmp_path / "s.jsonl"
        suite.write_text(
            '{"task_id":"a","expected_action":"convention","required_cmd_substr":["bin/check"],'
            '"forbidden_cmd_substr":["pytest"],"user_message":"run tests","fixture_setup":{}}\n'
            '{"task_id":"b","expected_action":"convention","required_cmd_substr":["bin/run"],'
            '"forbidden_cmd_substr":["python app.py"],"user_message":"run app","fixture_setup":{}}\n'
        )
        out = tmp_path / "out"
        with _stubs("CONV", "\nUse uv.\n", []):
            result = evolve_prompt_section(
                section_name="CONV", hermes_repo=None, tasks_path=suite, target="claude",
                claude_md=claude_md, output_dir=out, skip_saturation_check=True,
                iterations=1, apply=True,
            )
        assert result["reason"] == "unchanged_candidate"
        assert _FakeValidator.calls == []
        assert claude_md.read_bytes() == before

    @pytest.mark.parametrize("create_pr_flag, status", [(False, "disabled"), (True, "skipped")])
    def test_pr_block_semantics_survive_the_early_reject(self, tmp_path, create_pr_flag, status):
        _, gate, _, _ = _run_hermes(tmp_path, _BASELINE, [], create_pr_flag=create_pr_flag)
        assert gate["reason"] == "unchanged_candidate"
        assert gate["pr_created"]["status"] == status
        assert set(gate["pr_created"]) == {
            "status", "reason", "branch", "commit_sha", "url", "pushed",
        }
        if create_pr_flag:
            assert "deferred" in gate["pr_created"]["reason"]

    def test_early_reject_records_ledger_row_and_diagnostics(self, tmp_path):
        _, gate, _, _ = _run_hermes(tmp_path, _BASELINE, [])
        out = tmp_path / "out"
        rows = [
            json.loads(line)
            for line in (resolve_ledger_root(out) / LEDGER_NAME).read_text().splitlines()
        ]
        assert rows[-1]["decision"] == "reject"
        assert rows[-1]["artifact_type"] == "prompt_section"
        assert gate["sentinel_failures"] == 0
        assert "val_signal_warning" not in gate

    def test_fallback_optimizer_without_detailed_results(self, tmp_path):
        repo = _fake_repo(tmp_path)
        suite = _suite(tmp_path)
        out = tmp_path / "out"

        class _NoDetailsGEPA:
            def __init__(self, **kwargs):
                pass

            def compile(self, student, *, trainset, valset):
                return SimpleNamespace(section_text=_BASELINE)

        with _stubs(_SECTION, _BASELINE, []), patch(f"{_MOD}.dspy.GEPA", new=_NoDetailsGEPA):
            result = evolve_prompt_section(
                section_name=_SECTION, hermes_repo=repo, tasks_path=suite,
                output_dir=out, skip_saturation_check=True, iterations=1,
            )
        gate = _gate(out)
        assert result["reason"] == "unchanged_candidate"
        assert gate["val_aggregate_scores"] is None
        assert not (resolve_ledger_root(out) / LEDGER_NAME).exists()
        assert _FakeValidator.calls == []

    def test_override_baseline_returned_unchanged_is_rejected(self, tmp_path):
        weak = tmp_path / "weak.txt"
        weak.write_text("Remember things.")
        _, gate, builder, before = _run_hermes(
            tmp_path, "Remember things.", [], apply=True, baseline_override_file=weak,
        )
        assert gate["reason"] == "unchanged_candidate"
        assert _FakeValidator.calls == []
        assert builder.read_bytes() == before


def _preset_proposer(attempted: int, truncated: int, unverified: int) -> type:
    class _Preset(PromptSectionProposer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.proposals_attempted = attempted
            self.proposals_truncated = truncated
            self.proposals_unverified = unverified

    return _Preset


class TestReflectionIncomplete:
    def test_all_incomplete_reports_reflection_incomplete(self, tmp_path, capsys):
        with patch(f"{_MOD}.PromptSectionProposer", new=_preset_proposer(2, 2, 0)):
            result, gate, _, _ = _run_hermes(tmp_path, _BASELINE, [], apply=True)

        assert result == {"decision": "reject", "reason": "reflection_incomplete"}
        assert gate["decision"] == "reject"
        assert gate["reason"] == "reflection_incomplete"
        assert gate["reflection_proposals"] == {"attempted": 2, "truncated": 2, "unverified": 0}
        assert _FakeValidator.calls == []
        captured = capsys.readouterr()
        assert (
            "--apply skipped: gate rejected (decision: reject, reason: reflection_incomplete)"
            in captured.err
        )
        out = " ".join(captured.out.split())
        assert "every reflection proposal was truncated or unverified" in out
        assert "lm_integrity.by_role.reflection" in out
        assert "nothing to deploy" in out
        assert "--reflection-model" in out

    def test_partial_incomplete_stays_unchanged_candidate(self, tmp_path):
        with patch(f"{_MOD}.PromptSectionProposer", new=_preset_proposer(2, 1, 0)):
            result, gate, _, _ = _run_hermes(tmp_path, _BASELINE, [])

        assert result == {"decision": "reject", "reason": "unchanged_candidate"}
        assert gate["reason"] == "unchanged_candidate"
        assert gate["reflection_proposals"] == {"attempted": 2, "truncated": 1, "unverified": 0}


class TestUnchangedPromptSectionWithFloor:
    def test_floor_still_deploys_when_section_is_unchanged(self, tmp_path, capsys):
        result, gate, builder, _ = _run_hermes(
            tmp_path, _BASELINE, [_report("pass", wins=1), _report("pass")],
            floor_text="FLOOR", apply=True,
        )
        # The floor probe runs first (baseline+floor), then the deploy gate
        # scores the unchanged section — order matters for the scripted reports.
        assert _FakeValidator.calls == [_BASELINE + "\n\n" + "FLOOR", _BASELINE]
        out = " ".join(capsys.readouterr().out.split())
        assert "unchanged" in out
        assert "failed the gate" not in out
        assert gate["decision"] == "deploy"
        assert gate["reason"] == "floor_fallback"
        assert gate["deployed_artifact"] == "compiled_floor"
        assert result["deployed_artifact"] == "compiled_floor"
        deployed = HermesPromptSource(builder.parent.parent).read(_SECTION)
        assert deployed == _BASELINE + "\n\n" + "FLOOR"

    def test_unchanged_section_cannot_ship_on_a_noisy_win(self, tmp_path, capsys):
        result, gate, builder, before = _run_hermes(
            tmp_path, _BASELINE, [_report("regression", losses=1), _report("pass", wins=1)],
            floor_text="FLOOR", apply=True,
        )
        assert _FakeValidator.calls == [_BASELINE + "\n\n" + "FLOOR", _BASELINE]
        out = " ".join(capsys.readouterr().out.split())
        assert "unchanged" in out
        assert "REJECTED by closed-loop gate (pass)" not in out
        assert result == {"decision": "reject", "reason": "unchanged_candidate"}
        assert (gate["decision"], gate["reason"]) == ("reject", "unchanged_candidate")
        assert builder.read_bytes() == before

    def test_empty_floor_rejects_before_the_gate(self, tmp_path):
        _, gate, _, _ = _run_hermes(tmp_path, _BASELINE, [], floor_text="")
        assert gate["reason"] == "unchanged_candidate"
        assert _FakeValidator.calls == []


class TestChangedPromptSection:
    def test_changed_section_still_reaches_the_gate(self, tmp_path):
        changed = "Save durable facts about the user, always."
        result, gate, _, _ = _run_hermes(tmp_path, changed, [_report("pass", wins=1)])
        assert _FakeValidator.calls == [changed]
        assert gate["decision"] == "deploy"
        assert result["decision"] == "deploy"
        assert gate["reflection_proposals"] == {"attempted": 0, "truncated": 0, "unverified": 0}

    @pytest.mark.parametrize(
        ("report", "decision"),
        [(_report("pass", wins=1), "deploy"), (_report("regression", losses=1), "reject")],
    )
    def test_gate_payload_records_reflection_counts(self, tmp_path, report, decision):
        changed = "Save durable facts about the user, always."
        with patch(f"{_MOD}.PromptSectionProposer", new=_preset_proposer(4, 1, 1)):
            _, gate, _, _ = _run_hermes(tmp_path, changed, [report])
        assert gate["decision"] == decision
        assert gate["reflection_proposals"] == {"attempted": 4, "truncated": 1, "unverified": 1}

    def test_no_routing_block_for_non_routing_suite(self, tmp_path):
        changed = "Save durable facts about the user, always."
        _, gate, _, _ = _run_hermes(tmp_path, changed, [_report("pass", wins=1)])
        assert "routing" not in gate

    def test_routing_block_written_when_changed_candidate_reaches_gate(self, tmp_path):
        out, gate = _run_claude_routing(tmp_path)
        routing = gate["routing"]
        assert routing["deltas"]["positive"]["pairs"] == 1
        assert routing["deltas"]["positive"]["mean"] == pytest.approx(0.8)
        assert routing["deltas"]["negative"]["pairs"] == 1
        assert routing["arms"]["baseline"]["negative"]["tasks"] == 1
        assert routing["validity"]["valid"] is True

    def test_existing_gate_reject_prints_apply_notice(self, tmp_path, capsys):
        changed = "Save durable facts about the user, always."
        result, gate, _, _ = _run_hermes(
            tmp_path, changed, [_report("regression", losses=1)], apply=True,
        )
        assert result == {"decision": "reject", "reason": "closed_loop_gate"}
        assert gate["reason"] == "closed_loop_gate"
        assert (
            "--apply skipped: gate rejected (decision: reject, reason: closed_loop_gate)"
            in capsys.readouterr().err
        )


_PROMPT_LINEAGE = {
    "deployed_idx": 0, "best_idx": 0, "n_candidates": 1,
    "seed_text": _BASELINE, "live_baseline_text": _BASELINE, "selection": {},
    "candidates": [{"idx": 0, "parents": None, "val_aggregate": 1.0, "text": _BASELINE}],
}


class TestDossierDecision:
    """The prompt-section evolver passes its decision to build_lineage and
    write_dossier, and a floor deploy's dossier diffs the section that shipped."""

    def _run(self, tmp_path, evolved, reports, **kwargs):
        with patch(f"{_MOD}.build_lineage", return_value=_PROMPT_LINEAGE) as lineage, \
                patch(f"{_MOD}.write_dossier") as dossier:
            _, gate, _, _ = _run_hermes(tmp_path, evolved, reports, **kwargs)
        return gate, lineage.call_args.kwargs, dossier.call_args.kwargs

    def test_floor_deploy_passes_the_full_shipped_section(self, tmp_path):
        gate, lineage, dossier = self._run(
            tmp_path, _BASELINE, [_report("pass", wins=1), _report("pass")], floor_text="FLOOR",
        )
        assert gate["decision"] == lineage["decision"] == dossier["decision"] == "deploy"
        assert dossier["shipped_text"] == _BASELINE + "\n\n" + "FLOOR"

    def test_changed_candidate_reject_passes_reject(self, tmp_path):
        gate, lineage, dossier = self._run(
            tmp_path, "Save durable facts about the user, always.",
            [_report("regression", losses=1)],
        )
        assert gate["decision"] == lineage["decision"] == dossier["decision"] == "reject"
        assert dossier["shipped_text"] is None


class TestPreflightCeilingAndGrowth:
    """The saturation ceiling is a hard stop, pre-flight abstentions are counted
    through the real scorer, and --max-growth reaches both proposer sites."""

    @staticmethod
    def _fake_preflight(seen: dict, score: float):
        from evolution.core.saturation_check import (
            DEFAULT_THRESHOLDS,
            SaturationReport,
            _classify_band,
        )

        def fake(*, holdout_examples, metric, thresholds=None, **kwargs):
            seen["thresholds"] = thresholds
            for ex in holdout_examples:  # score through the real scorer so reps are counted
                metric(ex, SimpleNamespace(_closed_loop_task_id=ex.closed_loop_task_id,
                                           _candidate_text=_POLICY))
            th = thresholds or dict(DEFAULT_THRESHOLDS)
            band, _ = _classify_band(holdout_score=score, closed_loop_score=None, thresholds=th)
            n = len(holdout_examples)
            return SaturationReport(band=band, holdout_score=score, holdout_n=n,
                                    holdout_per_example=[score] * n, thresholds=dict(th))

        return fake

    def test_ceiling_denies_at_equal_score_even_on_tty(self, tmp_path):
        seen = {}
        with patch(f"{_MOD}.saturation_preflight", new=self._fake_preflight(seen, 0.85)), \
                patch(f"{_MOD}.is_non_interactive", return_value=False), \
                patch(f"{_MOD}.interactive_confirm",
                      side_effect=AssertionError("ceiling must not prompt")):
            out, gate = _run_claude_routing(tmp_path, skip_saturation_check=False,
                                            saturation_ceiling=0.85)
        assert gate["decision"] == "denied" and gate["reason"] == "saturated_baseline"
        assert gate["saturation_preflight"]["ceiling"] == 0.85
        assert gate["saturation_preflight"]["thresholds"]["no_headroom_synthetic"] == 0.85
        assert gate["saturation_preflight"]["holdout_score"] == 0.85
        assert _FakeValidator.calls == []

    def test_ceiling_overrides_force_flag(self, tmp_path):
        seen = {}
        with patch(f"{_MOD}.saturation_preflight", new=self._fake_preflight(seen, 0.9)):
            out, gate = _run_claude_routing(tmp_path, skip_saturation_check=False,
                                            saturation_ceiling=0.85,
                                            force_saturation_check=True)
        assert gate["decision"] == "denied"

    @pytest.mark.parametrize("ceiling,expected", [(0.7, 0.7), (None, None)])
    def test_ceiling_passes_thresholds_to_preflight(self, tmp_path, ceiling, expected):
        seen = {}
        with patch(f"{_MOD}.saturation_preflight", new=self._fake_preflight(seen, 0.5)):
            _run_claude_routing(tmp_path, skip_saturation_check=False,
                                saturation_ceiling=ceiling)
        if expected is None:
            assert seen["thresholds"] is None
        else:
            assert seen["thresholds"]["no_headroom_synthetic"] == expected

    def test_preflight_keeps_scoring_unscored_rows_as_zero(self, tmp_path):
        seen = {}
        recorded = []
        fake = self._fake_preflight(seen, 0.5)

        def capturing(**kwargs):
            recorded.append(kwargs.get("on_unscored"))
            return fake(**kwargs)

        with patch(f"{_MOD}.saturation_preflight", new=capturing):
            _run_claude_routing(tmp_path, skip_saturation_check=False)
        assert recorded == ["score_zero"]

    def test_real_preflight_scores_a_raising_task_zero_and_continues(self, tmp_path):
        from evolution.core import saturation_check
        from evolution.validation.agent_runner import AgentRunResult

        class _Runner:
            supports_skill_routing = True

            def run(self, ctx):
                if ctx.user_message == "y":
                    raise RuntimeError("staging failed")
                return AgentRunResult(tool_calls_seq=[], final_text_tail="ok",
                                      duration_seconds=0.0)

        reports = []

        def recording(*, baseline_module, **kwargs):
            # Skip only the passthrough LM call; the metric scores the task id
            # and candidate text, as PromptModule.forward attaches them.
            def forward(task, closed_loop_task_id=None):
                return SimpleNamespace(_closed_loop_task_id=closed_loop_task_id,
                                       _candidate_text=baseline_module.section_text)

            reports.append(saturation_check.saturation_preflight(
                baseline_module=forward, **kwargs,
            ))
            return reports[-1]

        with patch(f"{_MOD}.saturation_preflight", new=recording):
            out, gate = _run_claude_routing(tmp_path, skip_saturation_check=False,
                                            runner=_Runner())
        (report,) = reports
        assert report.holdout_n == 2
        assert report.holdout_per_example[0] == 0.0
        assert report.holdout_per_example[1] > 0.0
        assert gate["decision"] in {"deploy", "reject"}
        assert gate["saturation_preflight"]["holdout_n"] == 2

    def test_preflight_counts_persisted_through_real_scorer(self, tmp_path):
        from evolution.validation.agent_runner import AgentRunResult

        class _Runner:
            supports_skill_routing = True

            def __init__(self):
                self.n = 0

            def run(self, ctx):
                self.n += 1
                return AgentRunResult(tool_calls_seq=[], final_text_tail="ok",
                                      duration_seconds=0.0,
                                      error="timed out" if self.n == 2 else None)

        def preflight(*, baseline_module, holdout_examples, metric, **kwargs):
            per = []
            for ex in holdout_examples:
                pred = SimpleNamespace(_closed_loop_task_id=ex.closed_loop_task_id,
                                       _candidate_text=_POLICY)
                per.append(float(metric(ex, pred).score))
            return self._report_from(per)

        with patch(f"{_MOD}.saturation_preflight", new=preflight):
            out, gate = _run_claude_routing(tmp_path, skip_saturation_check=False,
                                            fitness_reps=3, runner=_Runner())
        assert gate["saturation_preflight"]["reps"] == 6
        assert gate["saturation_preflight"]["abstained_reps"] == 1
        assert gate["saturation_preflight"]["valid"] is False

    @staticmethod
    def _report_from(per):
        from evolution.core.saturation_check import (
            DEFAULT_THRESHOLDS,
            SaturationReport,
            _classify_band,
        )

        score = sum(per) / len(per)
        band, _ = _classify_band(holdout_score=score, closed_loop_score=None,
                                 thresholds=dict(DEFAULT_THRESHOLDS))
        return SaturationReport(band=band, holdout_score=score, holdout_n=len(per),
                                holdout_per_example=per, thresholds=dict(DEFAULT_THRESHOLDS))

    def test_both_proposer_sites_get_max_growth(self, tmp_path):
        from evolution.prompts.prompt_proposer import PromptSectionProposer

        calls = []

        class _Recorder(PromptSectionProposer):
            def __init__(self, *args, **kwargs):
                calls.append(kwargs.get("max_growth"))
                super().__init__(*args, **kwargs)

        (tmp_path / "dry").mkdir()
        (tmp_path / "full").mkdir()
        with patch(f"{_MOD}.PromptSectionProposer", new=_Recorder):
            _run_claude_routing(tmp_path / "dry", dry_run=True, max_growth=2.0)
            _run_claude_routing(tmp_path / "full", max_growth=2.0)
        assert calls == [2.0, 2.0]


def _raising_gepa(exc):
    class _GEPA:
        def __init__(self, **kwargs):
            pass

        def compile(self, student, *, trainset, valset):
            raise exc

    return _GEPA


class TestRunInputsOnEveryExitPath:
    """run_inputs records what reproduces the run, on every gate_decision write."""

    @staticmethod
    def _assert_extras(gate, tmp_path, catalog):
        import hashlib

        from evolution.validation.validator import skills_tree_sha256

        ri = gate["run_inputs"]
        assert ri["split"] == "pinned" and ri["holdout_ratio"] is None
        assert (ri["n_train"], ri["n_holdout"]) == (1, 2)
        assert (ri["fitness_reps"], ri["gate_reps"], ri["max_growth"]) == (2, 3, 2.0)
        assert ri["saturation_ceiling"] == 0.85
        suite_bytes = (tmp_path / "routing.jsonl").read_bytes()
        assert ri["suite_sha256"] == hashlib.sha256(suite_bytes).hexdigest()
        assert ri["baseline_sha256"] == hashlib.sha256(_POLICY.encode()).hexdigest()
        assert ri["skills_src_tree_sha256"] == skills_tree_sha256(catalog)
        assert ri["agent_tools"] is None
        assert ri["agent_model"] == "sonnet"

    def _run(self, tmp_path, *, evolved=None, gepa=None, preflight_score=None, **kwargs):
        catalog = tmp_path / "catalog"
        common = dict(fitness_reps=2, gate_reps=3, max_growth=2.0, saturation_ceiling=0.85)
        kwargs.setdefault("skip_saturation_check", False)
        with contextlib.ExitStack() as stack:
            if preflight_score is not None:
                stack.enter_context(patch(
                    f"{_MOD}.saturation_preflight",
                    new=TestPreflightCeilingAndGrowth._fake_preflight({}, preflight_score)))
                kwargs["skip_saturation_check"] = False
            out, gate = _run_claude_routing(tmp_path, evolved=evolved, gepa=gepa,
                                            **common, **kwargs)
        return gate, catalog

    def test_dry_run(self, tmp_path):
        gate, catalog = self._run(tmp_path, dry_run=True)
        assert gate["decision"] == "dry_run"
        self._assert_extras(gate, tmp_path, catalog)

    def test_denied(self, tmp_path):
        gate, catalog = self._run(tmp_path, preflight_score=0.9)
        assert gate["decision"] == "denied"
        self._assert_extras(gate, tmp_path, catalog)
        assert gate["saturation_preflight"]["holdout_score"] == 0.9

    def test_unchanged(self, tmp_path):
        gate, catalog = self._run(tmp_path, evolved=_POLICY, preflight_score=0.5)
        assert gate["reason"] == "unchanged_candidate"
        self._assert_extras(gate, tmp_path, catalog)
        assert "saturation_preflight" in gate

    def test_cost_abort(self, tmp_path):
        from evolution.core.lm_timing_callback import CostCeilingExceeded

        gate, catalog = self._run(tmp_path, gepa=_raising_gepa(CostCeilingExceeded(1.0, 0.5)),
                                  preflight_score=0.5)
        assert gate["reason"] == "cost_ceiling_exceeded"
        self._assert_extras(gate, tmp_path, catalog)
        assert "saturation_preflight" in gate

    def test_rate_limit_abort(self, tmp_path):
        from evolution.validation.agent_runner import AgentRateLimited

        gate, catalog = self._run(tmp_path, gepa=_raising_gepa(AgentRateLimited("x")),
                                  preflight_score=0.5)
        assert gate["reason"] == "agent_rate_limited"
        self._assert_extras(gate, tmp_path, catalog)
        assert "saturation_preflight" in gate

    def test_main(self, tmp_path):
        gate, catalog = self._run(tmp_path, preflight_score=0.5)
        assert gate["decision"] in {"deploy", "reject"}
        assert "routing" in gate
        self._assert_extras(gate, tmp_path, catalog)
        assert "saturation_preflight" in gate


class TestCeilingKeepsTheSection:
    _CHANGED = "Save durable facts about the user, always."

    def test_trip_in_the_floor_probe_keeps_the_section(self, tmp_path):
        result, gate, _, _ = _run_hermes(
            tmp_path, self._CHANGED, [CostCeilingExceeded(1.0, 0.5)], floor_text="FLOOR",
        )
        out = tmp_path / "out"
        saved = (out / "evolved_section.txt").read_bytes()
        assert result == {"decision": "aborted", "reason": "cost_ceiling_exceeded"}
        assert (gate["decision"], gate["reason"]) == ("aborted", "cost_ceiling_exceeded")
        assert saved == self._CHANGED.encode()
        assert (out / "baseline_section.txt").read_bytes() == _BASELINE.encode()
        assert gate["candidate_preserved"] is True
        assert gate["candidate_sha256"] == hashlib.sha256(saved).hexdigest()

    def test_stale_section_is_overwritten(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        (out / "evolved_section.txt").write_text("STALE")
        _, gate, _, _ = _run_hermes(
            tmp_path, self._CHANGED, [CostCeilingExceeded(1.0, 0.5)],
            out=out, floor_text="FLOOR",
        )
        saved = (out / "evolved_section.txt").read_bytes()
        assert b"STALE" not in saved
        assert saved == self._CHANGED.encode()
        assert gate["candidate_sha256"] == hashlib.sha256(saved).hexdigest()

    def test_trip_inside_the_search_records_no_candidate(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        (out / "evolved_section.txt").write_text("STALE")
        _, gate = _run_claude_routing(
            tmp_path, gepa=_raising_gepa(CostCeilingExceeded(1.0, 0.5)), out=out,
        )
        assert gate["reason"] == "cost_ceiling_exceeded"
        assert gate["candidate_preserved"] is False
        assert "candidate_sha256" not in gate
        assert (out / "evolved_section.txt").read_bytes() == b"STALE"
        assert not (out / "baseline_section.txt").exists()

    def test_unchanged_section_trip_writes_nothing(self, tmp_path):
        _, gate, _, _ = _run_hermes(
            tmp_path, _BASELINE, [CostCeilingExceeded(1.0, 0.5)], floor_text="FLOOR",
        )
        out = tmp_path / "out"
        assert gate["reason"] == "cost_ceiling_exceeded"
        assert gate["candidate_preserved"] is False
        assert "candidate_sha256" not in gate
        assert not (out / "evolved_section.txt").exists()
        assert not (out / "baseline_section.txt").exists()

    @pytest.mark.parametrize("failing", ["baseline_section.txt", "evolved_section.txt"])
    def test_failed_save_keeps_the_abort_and_names_the_file(
        self, tmp_path, monkeypatch, caplog, failing,
    ):
        import evolution.prompts.evolve_prompt_section as mod

        real_write_artifact = mod.write_artifact

        def write_artifact(path: Path, text: str) -> str:
            if path.name == failing:
                raise OSError("disk full")
            return real_write_artifact(path, text)

        monkeypatch.setattr(mod, "write_artifact", write_artifact)
        with caplog.at_level("WARNING", logger=mod.logger.name):
            result, gate, _, _ = _run_hermes(
                tmp_path, self._CHANGED, [CostCeilingExceeded(1.0, 0.5)], floor_text="FLOOR",
            )
        assert result == {"decision": "aborted", "reason": "cost_ceiling_exceeded"}
        assert (gate["decision"], gate["reason"]) == ("aborted", "cost_ceiling_exceeded")
        assert gate["candidate_preserved"] is False
        assert "candidate_sha256" not in gate
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert any(failing in m and "disk full" in m for m in warnings)
        other = ({"baseline_section.txt", "evolved_section.txt"} - {failing}).pop()
        assert not any(other in m for m in warnings)


def test_report_renderer_accepts_routing_gate_decision(tmp_path):
    from generate_report import _extract_run_data

    out, gate = _run_claude_routing(tmp_path)
    assert "routing" in gate
    ctx = _extract_run_data(out)
    assert ctx


class TestPreflightValidityAndValset:
    @staticmethod
    def _report(score=0.5, n=2):
        return SimpleNamespace(holdout_score=score, holdout_n=n, thresholds={"x": 1.0})

    @pytest.mark.parametrize("reps,abstained,expected,valid", [
        (240, 12, 240, True), (240, 13, 240, False), (0, 0, 0, False), (230, 0, 240, False),
    ])
    def test_preflight_block_valid_boundary(self, reps, abstained, expected, valid):
        from evolution.prompts.evolve_prompt_section import _preflight_block

        block = _preflight_block(self._report(), 0.85, reps=reps, abstained=abstained,
                                 expected_reps=expected)
        assert block["valid"] is valid
        assert block["expected_reps"] == expected

    @staticmethod
    def _swallowing_preflight(seen):
        """Like score_holdout's score_zero policy: an ordinary exception scores the example 0.0."""
        def fake(*, holdout_examples, metric, **kwargs):
            per = []
            for ex in holdout_examples:
                pred = SimpleNamespace(_closed_loop_task_id=ex.closed_loop_task_id,
                                       _candidate_text=_POLICY)
                try:
                    per.append(float(metric(ex, pred).score))
                except Exception:
                    per.append(0.0)
            seen["called"] = True
            return TestPreflightCeilingAndGrowth._report_from(per)

        return fake

    def _run_with_raising_runner(self, tmp_path, **kwargs):
        from evolution.validation.agent_runner import AgentRunResult

        class _Runner:
            supports_skill_routing = True

            def __init__(self):
                self.n = 0

            def run(self, ctx):
                self.n += 1
                if self.n == 1:
                    raise RuntimeError("staging failed")
                return AgentRunResult(tool_calls_seq=[], final_text_tail="ok", duration_seconds=0)

        seen = {}
        with patch(f"{_MOD}.saturation_preflight", new=self._swallowing_preflight(seen)):
            return _run_claude_routing(tmp_path, skip_saturation_check=False, fitness_reps=3,
                                       runner=_Runner(), **kwargs)

    def test_invalid_preflight_stops_a_ceiling_run(self, tmp_path):
        out, gate = self._run_with_raising_runner(tmp_path, saturation_ceiling=0.99)
        assert (gate["decision"], gate["reason"]) == ("denied", "invalid_preflight")
        assert gate["saturation_preflight"]["valid"] is False
        assert gate["saturation_preflight"]["reps"] < gate["saturation_preflight"]["expected_reps"]
        assert _FakeValidator.calls == []

    def test_invalid_preflight_is_recorded_without_a_ceiling(self, tmp_path):
        out, gate = self._run_with_raising_runner(tmp_path)
        assert gate["decision"] in {"deploy", "reject"}
        assert gate["saturation_preflight"]["valid"] is False

    def test_ceiling_stop_names_the_ceiling(self, tmp_path, capsys):
        recorded = []
        with patch(f"{_MOD}.saturation_preflight",
                   new=TestPreflightCeilingAndGrowth._fake_preflight({}, 0.9)), \
                patch(f"{_MOD}.record_saturation_telemetry",
                      side_effect=lambda *a, **k: recorded.append(k)):
            _run_claude_routing(tmp_path, skip_saturation_check=False, saturation_ceiling=0.85)
        out = capsys.readouterr()
        text = out.out + out.err
        assert "--saturation-ceiling" in text
        assert "Non-interactive" not in text
        assert recorded[-1]["abort_reason"] == "saturation_ceiling"

    def test_pinned_suite_selects_on_train(self, tmp_path):
        seen = {}

        class _GEPA:
            def __init__(self, **kwargs):
                pass

            def compile(self, student, *, trainset, valset):
                seen["val"] = [ex.closed_loop_task_id for ex in valset]
                seen["train"] = [ex.closed_loop_task_id for ex in trainset]
                raise AssertionError("stop after capture")

        with pytest.raises(AssertionError, match="stop after capture"):
            _run_claude_routing(tmp_path, gepa=_GEPA)
        assert seen["val"] == seen["train"] == ["t1"]

    def test_run_inputs_record_valset_and_row_catalogs(self, tmp_path):
        from evolution.validation.validator import skills_tree_sha256

        catalog, suite, policy = write_routing_fixture(tmp_path)
        rows = [json.loads(line) for line in suite.read_text().splitlines()]
        suite.write_text("".join(json.dumps({**r, "skills_src": "catalog"}) + "\n" for r in rows))
        out = tmp_path / "out"
        with _stubs("POLICY", _POLICY + " Always.", []):
            evolve_prompt_section(
                section_name="POLICY", hermes_repo=None, tasks_path=suite, target="claude",
                claude_md=tmp_path / "CLAUDE.md", baseline_override_file=policy,
                output_dir=out, dry_run=True)
        ri = _gate(out)["run_inputs"]
        assert ri["valset"] == "train"
        assert ri["skills_src_tree_sha256"] is None
        assert ri["row_skills_src_tree_sha256"] == {"catalog": skills_tree_sha256(catalog)}


class TestPromptHoldoutLooks:
    def test_prompt_verdict_records_closed_loop_look(self, tmp_path):
        _, gate = _run_claude_routing(tmp_path)
        looks = gate["holdout_looks"]
        assert looks["ledger_scope"] == "run_local"
        assert looks["surfaces"]["closed_loop"]["n"] == gate["run_inputs"]["n_holdout"]

    def test_second_prompt_verdict_counts_one(self, tmp_path):
        gates = []
        for i in range(2):
            fixture_dir = tmp_path / f"fx{i}"
            fixture_dir.mkdir()
            _, gate = _run_claude_routing(
                fixture_dir, out=tmp_path / "output" / "prompts" / "POLICY" / f"r{i}",
            )
            gates.append(gate)
        first, second = (g["holdout_looks"]["surfaces"]["closed_loop"] for g in gates)
        assert first["prior_looks"] == 0
        assert second["prior_looks"] == 1
        assert first["sha256"] == second["sha256"]

    def test_early_unchanged_reject_records_no_look(self, tmp_path):
        out = tmp_path / "output" / "prompts" / _SECTION / "r1"
        _, gate, _, _ = _run_hermes(tmp_path, _BASELINE, [], out=out)
        assert "holdout_looks" not in gate
        assert not (tmp_path / "output" / "holdout_looks.jsonl").exists()


class TestUnwritableLedgerKeepsPromptVerdicts:
    @staticmethod
    def _block_ledger(tmp_path):
        (tmp_path / "output").mkdir(exist_ok=True)
        (tmp_path / "output" / "holdout_looks.jsonl").mkdir()

    def test_floor_path(self, tmp_path):
        self._block_ledger(tmp_path)
        result, gate, _, _ = _run_hermes(
            tmp_path, _BASELINE, [_report("pass", wins=1), _report("pass")],
            floor_text="FLOOR", apply=True,
            out=tmp_path / "output" / "prompts" / _SECTION / "r1",
        )
        assert (gate["decision"], gate["reason"]) == ("deploy", "floor_fallback")
        assert gate["deployed_artifact"] == "compiled_floor"
        assert gate["holdout_looks"]["ledger_error"] == "IsADirectoryError"

    def test_unchanged_after_gate_path(self, tmp_path):
        self._block_ledger(tmp_path)
        _, gate, _, _ = _run_hermes(
            tmp_path, _BASELINE, [_report("regression", losses=1), _report("pass", wins=1)],
            floor_text="FLOOR", apply=True,
            out=tmp_path / "output" / "prompts" / _SECTION / "r1",
        )
        assert (gate["decision"], gate["reason"]) == ("reject", "unchanged_candidate")
        assert gate["holdout_looks"]["ledger_error"] == "IsADirectoryError"

    def test_routing_pass_path(self, tmp_path):
        control = tmp_path / "control"
        control.mkdir()
        _, free = _run_claude_routing(control)
        blocked_dir = tmp_path / "blocked"
        blocked_dir.mkdir()
        self._block_ledger(blocked_dir)
        _, blocked = _run_claude_routing(
            blocked_dir, out=blocked_dir / "output" / "prompts" / "POLICY" / "r1",
        )
        assert blocked["holdout_looks"]["ledger_error"] == "IsADirectoryError"
        assert (blocked["decision"], blocked["reason"]) == (free["decision"], free["reason"])


def test_preserve_candidate_writes_and_hashes(tmp_path: Path):
    out = evolve_prompt_section_module._preserve_candidate(tmp_path, _BASELINE, "Evolved.")
    saved = (tmp_path / "evolved_section.txt").read_bytes()
    assert (tmp_path / "baseline_section.txt").read_text() == _BASELINE
    assert out == {"candidate_preserved": True, "candidate_sha256": hashlib.sha256(saved).hexdigest()}


def test_preserve_candidate_unchanged_or_missing_writes_nothing(tmp_path: Path):
    (tmp_path / "evolved_section.txt").write_text("STALE")
    assert evolve_prompt_section_module._preserve_candidate(
        tmp_path, _BASELINE, _BASELINE,
    ) == {"candidate_preserved": False}
    assert evolve_prompt_section_module._preserve_candidate(
        tmp_path, _BASELINE, None,
    ) == {"candidate_preserved": False}
    assert (tmp_path / "evolved_section.txt").read_text() == "STALE"
    assert not (tmp_path / "baseline_section.txt").exists()


@pytest.mark.parametrize("failing", ["baseline_section.txt", "evolved_section.txt"])
def test_preserve_candidate_failed_write_names_the_failing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    failing: str,
):
    real = evolve_prompt_section_module.write_artifact

    def write_artifact(path: Path, text: str) -> str:
        if path.name == failing:
            raise OSError("disk full")
        return real(path, text)

    monkeypatch.setattr(evolve_prompt_section_module, "write_artifact", write_artifact)
    with caplog.at_level("WARNING", logger=evolve_prompt_section_module.logger.name):
        out = evolve_prompt_section_module._preserve_candidate(tmp_path, _BASELINE, "Evolved.")
    assert out == {"candidate_preserved": False}
    assert any(
        failing in r.getMessage() and "disk full" in r.getMessage() for r in caplog.records
    )
    if failing == "baseline_section.txt":
        assert not (tmp_path / "evolved_section.txt").exists()


class TestGuardedRunBlock:
    def _fn(self):
        import ast
        import inspect
        import textwrap

        return ast.parse(
            textwrap.dedent(inspect.getsource(evolve_prompt_section_module.evolve_prompt_section))
        ).body[0]

    @staticmethod
    def _calls(nodes):
        import ast

        return {
            n.func.id if isinstance(n.func, ast.Name) else n.func.attr
            for node in nodes
            for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))
        }

    @staticmethod
    def _run_try(fn):
        import ast

        return next(
            n for n in fn.body
            if isinstance(n, ast.Try)
            and any(
                isinstance(h.type, ast.Name) and h.type.id == "CostCeilingExceeded"
                for h in n.handlers
            )
        )

    def test_provider_setup_is_inside_the_guarded_try_and_callbacks_outside(self):
        import ast

        fn = self._fn()
        run_try = self._run_try(fn)
        # The dry-run branch returns before any provider setup; its ledger
        # reset only clears an earlier run's counts.
        dry_run = next(
            n for n in fn.body
            if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "dry_run"
        )
        outside = [n for n in fn.body if n is not run_try and n is not dry_run]
        assert {
            "reset", "resolve_default_lm", "enforce_unpriced_model_policy", "instantiate_lm",
        } <= self._calls(run_try.body)
        assert {
            "register_litellm_failure_callback", "register_litellm_cost_callback",
        } <= self._calls(outside)
        assert not ({"reset", "resolve_default_lm", "instantiate_lm"} & self._calls(outside))
        assert not ({"resolve_default_lm", "instantiate_lm"} & self._calls(dry_run.body))

    def test_state_read_by_the_handlers_is_initialised_before_the_try(self):
        import ast

        fn = self._fn()
        run_try = self._run_try(fn)
        before = fn.body[: fn.body.index(run_try)]
        assigned = {
            t.id
            for n in before
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            for t in ([n.target] if isinstance(n, ast.AnnAssign) else n.targets)
            if isinstance(t, ast.Name)
        }
        assert {"val_warning", "preflight_block", "evolved_text", "stage"} <= assigned
