"""``evolve_code`` gate decisions carry the LM output integrity block."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from evolution.code import worktree
from evolution.code.evolve_code import main
from evolution.code.repair import RepairResult
from evolution.core.hermes_provider import ResolvedLM
from tests.code.conftest import make_outcomes

_PRICED = ResolvedLM(model="openai/gpt-4o-mini", lm_kwargs={}, source="test")


def _reject_gate(*_args, **_kwargs):
    return SimpleNamespace(
        deploy=False, reason="r", decision={"schema_version": "1", "decision": "reject"}
    )


def test_gate_decision_ends_with_integrity_block(tmp_path):
    env = MagicMock(unsafe=True)
    env.run_test.return_value = worktree.TestRun(
        passed=False, output="1 failed", duration_seconds=0.1, exit_code=1,
        outcomes=make_outcomes(1, {"tests/test_t.py::test_x": "failed"}),
    )
    with patch("evolution.code.evolve_code.WorktreeEnv.create", return_value=env), \
         patch("evolution.code.evolve_code.resolve_default_lm", return_value=_PRICED), \
         patch("evolution.code.evolve_code.RepairEngine") as engine, \
         patch("evolution.code.evolve_code.run_code_gate", side_effect=_reject_gate), \
         patch("evolution.code.evolve_code.build_repair_trace"), \
         patch("evolution.code.evolve_code.write_repair_trace"):
        engine.return_value.repair.return_value = RepairResult(
            fixed=False, fixed_round=None, final_source=None, rounds=[]
        )
        res = CliRunner().invoke(main, [
            "--repo", str(tmp_path), "--tool", "tools/t.py",
            "--visible-test", "tests/test_t.py", "--holdout-test", "tests/test_h.py",
            "--output-dir", str(tmp_path / "out"),
        ], env={"COLUMNS": "200"})

    assert res.exit_code == 1, res.output
    gate = json.loads((tmp_path / "out" / "gate_decision.json").read_text())
    assert list(gate)[-1] == "lm_integrity"
    assert {
        "n_truncated", "n_unknown_completion", "n_served_model_mismatch", "by_role"
    } <= set(gate["lm_integrity"])
