"""A tool-description candidate that would deploy is rejected when it fails
every rep of a closed-loop task the baseline passes every rep. Reuses the real
``evolve()`` harness; the guard's validator is replaced with a fake that
returns chosen per-task rep counts, except in ``TestRealInstaller``, which
drives the real validator and Hermes installer against a temp repo.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from evolution.core.lm_timing_callback import COST_LEDGER, CostCeilingExceeded
from evolution.core.closed_loop_feedback import make_tool_manifest_writer
from evolution.core.regression_guard import run_regression_guard
from evolution.tools.evolve_tool import (
    _build_closed_loop_validator_tool,
    _manifest_to_dict,
    _maybe_build_closed_loop_cache,
    main,
)
from evolution.tools.tool_source import ToolManifest
from evolution.validation.agent_runner import AgentRunResult
from evolution.validation.report import PhaseResult, TaskResult, ValidationReport, WinLoss
from evolution.validation.task import TaskSuite
from tests.tools.test_evolve_tool_cl_aware_gate import (
    _EVOLVED_DESCRIPTION,
    _LOW_GROWTH_EVOLVED,
    FIXTURES,
    _fake_validation_report,
    _healthy_report,
    _patch_stack,
    _run_evolve,
    _weak_signal_report,
)

_BUILDER = "evolution.tools.evolve_tool._build_closed_loop_validator_tool"
_HELD = {"t1": (3, 3)}
_LOST = {"t1": (0, 3)}


def _phase(counts: dict[str, tuple[int, int]]) -> PhaseResult:
    tasks = [
        TaskResult(task_id=tid, passed=s > 0 and p / s >= 0.5, abstained=s == 0,
                   tool_calls_seq=[], duration_seconds=0.1,
                   pass_rate=(p / s) if s else 0.0, n_passed=p, n_scored=s)
        for tid, (p, s) in counts.items()
    ]
    passed = sum(1 for t in tasks if t.passed)
    return PhaseResult(pass_rate=passed / max(1, len(tasks)), n_passed=passed,
                       n_failed=len(tasks) - passed, n_abstained=0, tasks=tasks)


class _FakeGuardValidator:
    def __init__(self, baseline: dict, candidate: dict, error: Optional[BaseException] = None,
                 agent_cost: float = 0.0):
        self.baseline, self.candidate, self.error = baseline, candidate, error
        self.agent_cost = agent_cost
        self.calls: list[dict] = []

    def validate(self, inputs):
        self.calls.append({
            "baseline": inputs.baseline_artifact.read_text(),
            "candidate": inputs.evolved_artifact.read_text(),
            "suffix": inputs.evolved_artifact.suffix,
            "n_tasks": len(inputs.suite.tasks),
        })
        if self.agent_cost:
            COST_LEDGER.record_agent_cost(self.agent_cost)
        if self.error is not None:
            raise self.error
        return ValidationReport(
            schema_version="1", tool="t", task_suite_path="s", task_suite_sha256="sha",
            baseline=_phase(self.baseline), evolved=_phase(self.candidate),
            delta=WinLoss(0, 0, 0, 0.0), decision="pass", decision_reasons=[],
        )


@pytest.fixture
def temp_manifest(tmp_path: Path) -> Path:
    dst = tmp_path / "manifest.json"
    dst.write_text((FIXTURES / "multiple_tools.json").read_text())
    return dst


@pytest.fixture
def suite_file(tmp_path: Path) -> Path:
    path = tmp_path / "suite.jsonl"
    path.write_text("\n".join(json.dumps({
        "task_id": tid, "user_message": "find it", "expected_tools": ["search_files"],
    }) for tid in ("t1", "t2", "t3")) + "\n")
    return path


def _guarded(suite_file: Path, **extra) -> dict:
    return {"closed_loop_suite_path": suite_file, "regression_guard": True, **extra}


def _gate(run_dir: Path) -> dict:
    return json.loads((run_dir / "gate_decision.json").read_text())


def _run_result(temp_manifest: Path, run_dir: Path, fake, *, sat_report=None, extra=None,
                omit=(), **stack_kwargs):
    builder = MagicMock(return_value=fake)
    with _patch_stack(sat_report=sat_report or _healthy_report(), fake_cache=MagicMock(),
                      **stack_kwargs), \
            patch(_BUILDER, builder):
        return _run_evolve(manifest_path=temp_manifest, output_dir=run_dir,
                           extra_kwargs=extra, omit=omit)


def _run(temp_manifest: Path, run_dir: Path, fake, *, sat_report=None, extra=None,
         omit=(), **stack_kwargs) -> MagicMock:
    builder = MagicMock(return_value=fake)
    with _patch_stack(sat_report=sat_report or _healthy_report(), fake_cache=MagicMock(),
                      **stack_kwargs), \
            patch(_BUILDER, builder):
        _run_evolve(manifest_path=temp_manifest, output_dir=run_dir,
                    extra_kwargs=extra, omit=omit)
    return builder


class TestHealthyBand:
    def test_losing_a_guard_rejects(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _LOST), extra=_guarded(suite_file))
        payload = _gate(run_dir)
        assert payload["decision"] == "reject"
        assert payload["reason"] == "regression_guard"
        assert payload["regression_guard"]["vetoing"] == ["t1"]
        assert (run_dir / "evolved_FAILED.json").exists()
        assert not (run_dir / "evolved_manifest.json").exists()
        assert not (run_dir / "metrics.json").exists()

    def test_arms_are_single_tool_manifests(self, temp_manifest, tmp_path, suite_file):
        fake = _FakeGuardValidator(_HELD, _HELD)
        _run(temp_manifest, tmp_path / "run", fake, extra=_guarded(suite_file))
        call = fake.calls[0]
        assert call["suffix"] == ".json"
        baseline, candidate = json.loads(call["baseline"]), json.loads(call["candidate"])
        assert len(baseline["tools"]) == 1 and len(candidate["tools"]) == 1
        assert baseline["tools"][0]["name"] == candidate["tools"][0]["name"] == "search_files"
        assert baseline["tools"][0]["description"] == "Find things."
        assert candidate["tools"][0]["description"] == _EVOLVED_DESCRIPTION
        assert call["n_tasks"] == 3

    def test_validator_gets_reps_model_timeout(self, temp_manifest, tmp_path, suite_file):
        builder = _run(
            temp_manifest, tmp_path / "run", _FakeGuardValidator(_HELD, _HELD),
            extra=_guarded(suite_file, closed_loop_task_timeout_seconds=120,
                           regression_guard_reps=4),
        )
        builder.assert_called_once_with(
            tool_name="search_files", hermes_repo=Path("/fake/hermes"),
            agent_model="openai/gpt-5-mini", agent_timeout_seconds=120, reps=4,
        )

    def test_held_guards_deploy(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _HELD), extra=_guarded(suite_file))
        payload = _gate(run_dir)
        block = payload["regression_guard"]
        assert payload["decision"] == "deploy"
        assert block["ran"] is True and block["guards"] == ["t1"] and block["vetoing"] == []
        assert block["artifact"] == "evolved"
        assert isinstance(block["cost_usd"], (int, float))
        assert block["suite_sha256"] == TaskSuite.from_jsonl(suite_file).sha256

    def test_partial_drop_deploys_and_is_reported(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, {"t1": (1, 3)}),
             extra=_guarded(suite_file))
        payload = _gate(run_dir)
        assert payload["decision"] == "deploy"
        assert payload["regression_guard"]["partial_drops"] == ["t1"]

    def test_undecided_guard_aborts(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        result = _run_result(temp_manifest, run_dir, _FakeGuardValidator(_HELD, {"t1": (0, 2)}),
                             extra=_guarded(suite_file))
        payload = _gate(run_dir)
        assert result == {"decision": "aborted", "reason": "regression_guard_incomplete"}
        assert (payload["decision"], payload["reason"], payload["decision_signal"]) == (
            "aborted", "regression_guard_incomplete", "synthetic",
        )
        assert payload["regression_guard"]["undecided"] == ["t1"]
        assert payload["regression_guard"]["artifact"] == "evolved"
        assert "run_inputs" in payload
        assert (run_dir / "evolved_FAILED.json").exists()
        assert not (run_dir / "evolved_manifest.json").exists()
        assert not (run_dir / "metrics.json").exists()

    def test_fully_abstained_candidate_aborts(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        result = _run_result(temp_manifest, run_dir, _FakeGuardValidator(_HELD, {"t1": (0, 0)}),
                             extra=_guarded(suite_file))
        assert result == {"decision": "aborted", "reason": "regression_guard_incomplete"}
        assert _gate(run_dir)["regression_guard"]["undecided"] == ["t1"]

    def test_undecided_guard_does_not_apply(self, temp_manifest, tmp_path, suite_file,
                                            capsys, caplog):
        before = temp_manifest.read_bytes()
        run_dir = tmp_path / "run"
        with caplog.at_level(logging.ERROR, logger="evolution.tools.evolve_tool"):
            _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, {"t1": (0, 2)}),
                 extra=_guarded(suite_file, apply=True))
        assert _gate(run_dir)["reason"] == "regression_guard_incomplete"
        assert temp_manifest.read_bytes() == before
        assert (
            "--apply skipped: no gate verdict (decision: aborted, "
            "reason: regression_guard_incomplete)"
        ) in capsys.readouterr().err
        assert (
            "Run aborted: regression_guard_incomplete: abstained reps leave a veto open "
            "on 1 task(s): t1"
        ) in [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]

    def test_veto_outranks_undecided(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        held = {"t1": (3, 3), "t2": (3, 3)}
        _run(temp_manifest, run_dir, _FakeGuardValidator(held, {"t1": (0, 3), "t2": (0, 2)}),
             extra=_guarded(suite_file))
        payload = _gate(run_dir)
        assert (payload["decision"], payload["reason"]) == ("reject", "regression_guard")
        assert payload["regression_guard"]["vetoing"] == ["t1"]
        assert payload["regression_guard"]["undecided"] == ["t2"]

    def test_scored_pass_with_abstention_still_deploys(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        held = {"t1": (3, 3), "t2": (3, 3)}
        _run(temp_manifest, run_dir, _FakeGuardValidator(held, {"t1": (2, 2), "t2": (3, 3)}),
             extra=_guarded(suite_file))
        payload = _gate(run_dir)
        assert payload["decision"] == "deploy"
        assert payload["regression_guard"]["inconclusive"] == ["t1"]

    def test_no_guards_warns_and_deploys(self, temp_manifest, tmp_path, suite_file, capsys):
        run_dir = tmp_path / "run"
        _run(temp_manifest, run_dir, _FakeGuardValidator({"t1": (2, 3)}, _LOST),
             extra=_guarded(suite_file))
        assert _gate(run_dir)["decision"] == "deploy"
        assert "did not test this candidate" in capsys.readouterr().out

    def test_crash_aborts(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _HELD, error=RuntimeError("boom")),
             extra=_guarded(suite_file))
        payload = _gate(run_dir)
        assert payload["decision"] == "aborted"
        assert payload["reason"] == "regression_guard_failed"
        assert payload["regression_guard_exception"] == "RuntimeError: boom"
        block = payload["regression_guard"]
        assert block["ran"] is False and block["reps"] == 3
        assert block["artifact"] == "evolved"
        assert isinstance(block["cost_usd"], (int, float))
        assert payload["run_inputs"]["regression_guard"] is True
        assert (run_dir / "evolved_FAILED.json").exists()
        assert not (run_dir / "evolved_manifest.json").exists()

    def test_guard_cost_includes_agent_spend(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _HELD, agent_cost=0.40),
             extra=_guarded(suite_file))
        assert _gate(run_dir)["regression_guard"]["cost_usd"] == pytest.approx(0.40)

    def test_failed_guard_cost_includes_agent_spend(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        _run(temp_manifest, run_dir,
             _FakeGuardValidator(_HELD, _HELD, error=RuntimeError("boom"), agent_cost=0.40),
             extra=_guarded(suite_file))
        payload = _gate(run_dir)
        assert payload["decision"] == "aborted"
        assert payload["regression_guard"]["cost_usd"] == pytest.approx(0.40)

    def test_cost_ceiling_during_guard_aborts(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        _run(temp_manifest, run_dir,
             _FakeGuardValidator(_HELD, _HELD, error=CostCeilingExceeded(5.1, 5.0)),
             extra=_guarded(suite_file))
        payload = _gate(run_dir)
        assert payload["decision"] == "aborted"
        assert payload["reason"] == "cost_ceiling_exceeded"
        assert "regression_guard" not in payload
        assert payload["run_inputs"]["regression_guard"] is True
        saved = (run_dir / "evolved_FAILED.json").read_bytes()
        assert saved == (json.dumps(_manifest_to_dict(
            ToolManifest.from_json_file(temp_manifest).replace_description(
                "search_files", _EVOLVED_DESCRIPTION,
            )
        ), indent=2) + "\n").encode()
        assert payload["candidate_preserved"] is True
        assert payload["candidate_sha256"] == hashlib.sha256(saved).hexdigest()

    def test_rejected_candidate_spends_nothing(self, temp_manifest, tmp_path, suite_file):
        long_evolved = (
            "Find files in the repository by name pattern or glob; "
            "returns matching file paths from anywhere under the project root. "
        ) * 4
        run_dir = tmp_path / "run"
        builder = _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _LOST),
                       extra=_guarded(suite_file, max_absolute_chars=50),
                       evolved_description=long_evolved)
        payload = _gate(run_dir)
        assert payload["reason"] == "growth_quality_gate"
        assert payload["regression_guard"] == {"ran": False, "reps": 3}
        builder.assert_not_called()

    def test_veto_skips_benchmark(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        with patch("evolution.tools.evolve_tool.run_benchmark_hook") as hook:
            _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _LOST),
                 extra=_guarded(suite_file, benchmark_cmd="true"))
        hook.assert_not_called()
        payload = _gate(run_dir)
        assert payload["reason"] == "regression_guard"
        assert payload.get("benchmark") is None

    def test_console_names_vetoing_tasks(self, temp_manifest, tmp_path, suite_file, capsys):
        _run(temp_manifest, tmp_path / "run", _FakeGuardValidator(_HELD, _LOST),
             extra=_guarded(suite_file))
        out = capsys.readouterr().out
        assert "failed every rep" in out and "t1" in out


class TestClosedLoopPrimary:
    def test_net_gain_cannot_hide_a_lost_guard(self, temp_manifest, tmp_path, suite_file, capsys):
        fake_cache = MagicMock()
        fake_cache.force_run.return_value = _fake_validation_report(
            baseline_pass=[True, True, True, True, True, False, False],
            evolved_pass=[True, True, True, True, True, True, True],
        )
        run_dir = tmp_path / "run"
        builder = MagicMock(return_value=_FakeGuardValidator(_HELD, _LOST))
        with _patch_stack(sat_report=_weak_signal_report(), fake_cache=fake_cache,
                          evolved_description=_LOW_GROWTH_EVOLVED), patch(_BUILDER, builder):
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir,
                        extra_kwargs=_guarded(suite_file))
        payload = _gate(run_dir)
        assert payload["decision_signal"] == "closed_loop"
        assert payload["cl_tasks_gained"] == 2
        assert payload["decision"] == "reject"
        assert payload["reason"] == "regression_guard"
        assert (run_dir / "evolved_FAILED.json").exists()
        assert not (run_dir / "evolved_manifest.json").exists()
        assert not (run_dir / "metrics.json").exists()
        # The closed-loop gate passed; its "gain < required" reject line would be false.
        assert "Evolution rejected: CL gain" not in capsys.readouterr().out


class TestDefaultAndRecords:
    def test_on_by_default_with_a_suite(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        builder = _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _HELD),
                       extra={"closed_loop_suite_path": suite_file}, omit=("regression_guard",))
        builder.assert_called_once()
        run_inputs = _gate(run_dir)["run_inputs"]
        assert run_inputs["regression_guard"] is True
        assert run_inputs["regression_guard_reps"] == 3

    def test_off_without_a_suite(self, temp_manifest, tmp_path):
        run_dir = tmp_path / "run"
        builder = _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _LOST),
                       extra={"closed_loop_suite_path": None}, omit=("regression_guard",))
        builder.assert_not_called()
        payload = _gate(run_dir)
        assert "regression_guard" not in payload
        assert "regression_guard" not in payload["run_inputs"]

    def test_opt_out_runs_nothing_and_records_false(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        builder = _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _LOST),
                       extra={"closed_loop_suite_path": suite_file, "regression_guard": False})
        builder.assert_not_called()
        payload = _gate(run_dir)
        assert payload["decision"] == "deploy"
        assert "regression_guard" not in payload
        assert payload["run_inputs"]["regression_guard"] is False
        assert "regression_guard_reps" not in payload["run_inputs"]

    def test_unchanged_candidate_records_the_guard(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        builder = _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _LOST),
                       extra=_guarded(suite_file), evolved_description="Find things.")
        builder.assert_not_called()
        payload = _gate(run_dir)
        assert payload["reason"] == "unchanged_candidate"
        assert payload["run_inputs"]["regression_guard"] is True
        assert payload["run_inputs"]["regression_guard_reps"] == 3

    def test_static_failure_records_the_guard(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        builder = _run(temp_manifest, run_dir, _FakeGuardValidator(_HELD, _LOST),
                       extra=_guarded(suite_file), evolved_description="")
        builder.assert_not_called()
        payload = _gate(run_dir)
        assert payload["reason"] == "static_constraint_failure"
        assert payload["run_inputs"]["regression_guard"] is True
        assert payload["run_inputs"]["regression_guard_reps"] == 3

    def test_cost_abort_before_the_guard_records_it(self, temp_manifest, tmp_path, suite_file):
        run_dir = tmp_path / "run"
        builder = MagicMock(return_value=_FakeGuardValidator(_HELD, _LOST))
        with _patch_stack(sat_report=_healthy_report(), fake_cache=MagicMock()), \
                patch(_BUILDER, builder), \
                patch("evolution.tools.evolve_tool._candidate_description",
                      side_effect=CostCeilingExceeded(5.1, 5.0)):
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir,
                        extra_kwargs=_guarded(suite_file))
        builder.assert_not_called()
        payload = _gate(run_dir)
        assert payload["reason"] == "cost_ceiling_exceeded"
        assert payload["run_inputs"]["regression_guard"] is True
        assert payload["run_inputs"]["regression_guard_reps"] == 3


class TestMisuse:
    def test_evolve_raises_without_suite(self, temp_manifest, tmp_path):
        with pytest.raises(ValueError, match="requires closed_loop_suite_path"):
            _run(temp_manifest, tmp_path / "run", _FakeGuardValidator(_HELD, _HELD),
                 extra={"closed_loop_suite_path": None, "regression_guard": True})

    def test_evolve_rejects_zero_reps(self, temp_manifest, tmp_path, suite_file):
        builder = MagicMock()
        with pytest.raises(ValueError, match="regression_guard_reps"):
            with patch(_BUILDER, builder):
                _run_evolve(manifest_path=temp_manifest, output_dir=tmp_path / "run",
                            extra_kwargs=_guarded(suite_file, regression_guard_reps=0))
        builder.assert_not_called()

    def _cli(self, tmp_path: Path, *args: str):
        manifest = tmp_path / "m.json"
        manifest.write_text("{}")
        with patch("evolution.tools.evolve_tool.evolve") as fake_evolve:
            fake_evolve.return_value = {"ok": True}
            result = CliRunner().invoke(main, ["--tool", "search_files",
                                               "--manifest", str(manifest), *args])
        return result, fake_evolve

    def test_cli_requires_suite(self, tmp_path):
        result, fake_evolve = self._cli(tmp_path, "--closed-loop-regression-guard")
        assert result.exit_code == 2
        assert "--closed-loop-during-evolution" in result.output
        fake_evolve.assert_not_called()

    def test_cli_default_passes_none_and_opt_out_false(self, tmp_path, suite_file):
        suite = ["--closed-loop-during-evolution", str(suite_file),
                 "--closed-loop-hermes-repo", str(tmp_path)]
        result, fake_evolve = self._cli(tmp_path, *suite)
        assert result.exit_code == 0, result.output
        assert fake_evolve.call_args.kwargs["regression_guard"] is None
        assert fake_evolve.call_args.kwargs["regression_guard_reps"] == 3
        result, fake_evolve = self._cli(tmp_path, *suite, "--no-closed-loop-regression-guard")
        assert fake_evolve.call_args.kwargs["regression_guard"] is False
        result, fake_evolve = self._cli(tmp_path, *suite, "--regression-guard-reps", "5")
        assert fake_evolve.call_args.kwargs["regression_guard_reps"] == 5

    def test_cli_rejects_zero_reps(self, tmp_path):
        result, _ = self._cli(tmp_path, "--regression-guard-reps", "0")
        assert result.exit_code == 2


class TestValidatorBuilder:
    @pytest.mark.parametrize(("model", "timeout", "expected"), [
        (None, None, {"model": None}),
        ("m", 90, {"model": "m", "timeout_seconds": 90}),
    ])
    def test_builds_n_rep_hermes_validator(self, tmp_path, model, timeout, expected):
        with patch("evolution.validation.artifact_installer.HermesToolDescriptionInstaller") as inst, \
                patch("evolution.validation.hermes_runner.HermesAgentRunner") as runner:
            validator = _build_closed_loop_validator_tool(
                tool_name="search_files", hermes_repo=tmp_path, agent_model=model,
                agent_timeout_seconds=timeout, reps=3,
            )
        assert validator.reps == 3
        inst.assert_called_once_with(hermes_repo=tmp_path, tool_name="search_files")
        runner.assert_called_once_with(**expected)

    def test_cache_validator_stays_single_rep(self, tmp_path, suite_file):
        with patch("evolution.validation.artifact_installer.HermesToolDescriptionInstaller"), \
                patch("evolution.validation.hermes_runner.HermesAgentRunner"):
            cache = _maybe_build_closed_loop_cache(
                tool_name="search_files", baseline_description="Find things.",
                suite_path=suite_file, hermes_repo=tmp_path,
                saturation_threshold=0.95, min_iters=3, window_size=8,
            )
        assert cache._validator.reps == 1


_REGISTRY = (
    "class _Registry:\n"
    "    def register(self, schema, handler):\n"
    "        pass\n"
    "registry = _Registry()\n"
)

_TWO_STATIC = '''\
"""Stub tool module."""

from tools.registry import registry

SEARCH_FILES_SCHEMA = {
    "name": "search_files",
    "description": "Find things.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}

OTHER_SCHEMA = {
    "name": "other",
    "description": "Something else entirely.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}

registry.register(SEARCH_FILES_SCHEMA, lambda **kw: None)
registry.register(OTHER_SCHEMA, lambda **kw: None)
'''

_FUNCTION_BUILT = '''\
"""Stub tool module whose schema is built by a call."""

from tools.registry import registry


def _schema():
    return {
        "name": "search_files",
        "description": "Find things.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }


SEARCH_FILES_SCHEMA = _schema()

registry.register(SEARCH_FILES_SCHEMA, lambda **kw: None)
'''


def _hermes_repo(tmp_path: Path, module_source: str) -> tuple[Path, Path]:
    repo = tmp_path / "hermes-agent"
    tools = repo / "tools"
    tools.mkdir(parents=True)
    (tools / "__init__.py").write_text("")
    (tools / "registry.py").write_text(_REGISTRY)
    module = tools / "search_tools.py"
    module.write_text(module_source)
    return repo, module


def _descriptions(module: Path) -> dict[str, str]:
    import ast
    found = {}
    for node in ast.walk(ast.parse(module.read_text())):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            if "name" in keys and "description" in keys:
                d = {k.value: v.value for k, v in zip(node.keys, node.values)
                     if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)}
                found[d["name"]] = d["description"]
    return found


class _ArmCheckingRunner:
    """Passes a rep iff the live module carries ``expected`` for search_files
    and leaves ``other`` untouched; records what each rep saw."""

    def __init__(self, module: Path, crash_on: Optional[str] = None):
        self.module, self.crash_on = module, crash_on
        self.expected: Optional[str] = None
        self.seen: list[dict[str, str]] = []

    def run(self, ctx):
        descs = _descriptions(self.module)
        self.seen.append(descs)
        if self.crash_on is not None and descs.get("search_files") == self.crash_on:
            raise RuntimeError("agent crashed")
        ok = descs.get("other") == "Something else entirely."
        return AgentRunResult(tool_calls_seq=["search_files"] if ok else [],
                              final_text_tail="", duration_seconds=0.0)


class TestRealInstaller:
    def _guard(self, repo: Path, runner, suite_file: Path, candidate: str) -> dict:
        with patch("evolution.validation.hermes_runner.HermesAgentRunner", return_value=runner):
            validator = _build_closed_loop_validator_tool(
                tool_name="search_files", hermes_repo=repo, agent_model=None,
                agent_timeout_seconds=None, reps=3,
            )
        return run_regression_guard(
            validator=validator, suite_path=suite_file, artifact_name="search_files",
            baseline_text="Find things.", candidate_text=candidate, reps=3,
            artifact_writer=make_tool_manifest_writer("search_files"), artifact_suffix=".json",
        )

    def test_each_arm_reaches_the_live_file_and_is_restored(self, tmp_path, suite_file):
        repo, module = _hermes_repo(tmp_path, _TWO_STATIC)
        before = module.read_bytes()
        runner = _ArmCheckingRunner(module)
        block = self._guard(repo, runner, suite_file, "Locate files by glob.")
        seen_targets = [d["search_files"] for d in runner.seen]
        assert seen_targets.count("Find things.") == 9          # 3 tasks × 3 reps
        assert seen_targets.count("Locate files by glob.") == 9
        assert all(d["other"] == "Something else entirely." for d in runner.seen)
        assert block["per_task"]["t1"] == {"baseline": [3, 3], "candidate": [3, 3]}
        assert module.read_bytes() == before
        assert not list(module.parent.glob("*.cl_backup"))

    def test_runner_crash_restores_the_live_file(self, tmp_path, suite_file):
        repo, module = _hermes_repo(tmp_path, _TWO_STATIC)
        before = module.read_bytes()
        runner = _ArmCheckingRunner(module, crash_on="Locate files by glob.")
        with pytest.raises(RuntimeError, match="agent crashed"):
            self._guard(repo, runner, suite_file, "Locate files by glob.")
        assert module.read_bytes() == before
        assert not list(module.parent.glob("*.cl_backup"))

    def _evolve_with_real_builder(self, temp_manifest, tmp_path, suite_file, repo, runner):
        run_dir = tmp_path / "run"
        with _patch_stack(sat_report=_healthy_report(), fake_cache=MagicMock()), \
                patch("evolution.validation.hermes_runner.HermesAgentRunner",
                      return_value=runner):
            _run_evolve(manifest_path=temp_manifest, output_dir=run_dir,
                        extra_kwargs=_guarded(suite_file, closed_loop_hermes_repo=repo))
        return _gate(run_dir)

    def test_stale_backup_aborts_the_guard(self, temp_manifest, tmp_path, suite_file):
        repo, module = _hermes_repo(tmp_path, _TWO_STATIC)
        stale = module.with_name(module.name + ".cl_backup")
        stale.write_text(_TWO_STATIC)
        before = module.read_bytes()
        runner = _ArmCheckingRunner(module)
        payload = self._evolve_with_real_builder(temp_manifest, tmp_path, suite_file, repo, runner)
        assert payload["reason"] == "regression_guard_failed"
        assert "StaleBackupError" in payload["regression_guard_exception"]
        assert runner.seen == []
        assert module.read_bytes() == before

    def test_function_built_schema_aborts_the_guard(self, temp_manifest, tmp_path, suite_file):
        repo, module = _hermes_repo(tmp_path, _FUNCTION_BUILT)
        before = module.read_bytes()
        runner = _ArmCheckingRunner(module)
        payload = self._evolve_with_real_builder(temp_manifest, tmp_path, suite_file, repo, runner)
        assert payload["reason"] == "regression_guard_failed"
        assert runner.seen == []
        assert module.read_bytes() == before
