import pytest

from evolution.code.swebench.loader import SWEInstance
from evolution.code.swebench.campaign import instances_to_candidates, _arm_cost_ledger
from evolution.code.campaign import run_campaign
from evolution.code.campaign_report import OrganismResult

def _inst(i):
    return SWEInstance(instance_id=f"i{i}", repo="pallets/flask", base_commit="b", version="2.0",
        gold_patch="diff --git a/app.py b/app.py\n+++ b/app.py\n", test_patch="", gold_file="app.py",
        fail_to_pass=("t::a",), pass_to_pass=(), raw={})

def test_candidate_has_fix_sha_and_repo_cluster():
    c = instances_to_candidates([_inst(0)])[0]
    assert c.fix_sha == "i0" and c.tool_path == "pallets/flask"

def test_campaign_runs_with_injected_runner(tmp_path):
    cands = instances_to_candidates([_inst(i) for i in range(3)])
    def fake_runner(c):
        return OrganismResult(tool=c.tool_path, fix_sha=c.fix_sha, seeds=[c.fix_sha != "i2"])
    report = run_campaign(tmp_path, output_dir=tmp_path, max_organisms=3, stages=(3,),
                          candidates=cands, organism_runner=fake_runner)
    assert report["deploy_reachable"]["n"] == 3

def test_arm_cost_ledger_sets_ceiling(monkeypatch):
    import evolution.core.lm_timing_callback as lt
    seen = {}
    monkeypatch.setattr(lt.COST_LEDGER, "set_ceiling", lambda x: seen.setdefault("ceiling", x))
    _arm_cost_ledger(5.0)
    assert seen["ceiling"] == 5.0


def _build_unpriced(**kwargs):
    from unittest.mock import patch

    from evolution.code.swebench.campaign import build_swebench_runner
    from evolution.core.hermes_provider import ResolvedLM

    unpriced = ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="t")
    with patch("evolution.code.swebench.campaign.resolve_default_lm", return_value=unpriced):
        return build_swebench_runner(seeds=1, max_rounds=1, proposer_model=None,
                                     characterization=[], max_cost_usd=5.0, **kwargs)


def test_build_runner_refuses_unpriced_model_under_ceiling():
    import pytest

    from evolution.core.lm_timing_callback import UnpricedModelRefused

    with pytest.raises(UnpricedModelRefused):
        _build_unpriced()


def _build_probe(probe):
    from unittest.mock import patch

    from evolution.code.swebench.campaign import build_swebench_runner

    with patch("evolution.code.swebench.campaign.resolve_default_lm", side_effect=probe.resolve):
        return build_swebench_runner(seeds=1, max_rounds=1, proposer_model="openai/gpt-4.1-mini",
                                     characterization=[], max_cost_usd=5.0)


def test_build_runner_refused_model_is_never_built(monkeypatch):
    from evolution.core.lm_timing_callback import UnpricedModelRefused
    from tests.code.conftest import ProposerProbe

    probe = ProposerProbe("openai/qwen3-8b").spy_raw_lm(monkeypatch)
    with pytest.raises(UnpricedModelRefused):
        _build_probe(probe)
    assert probe.built == [] and probe.raw_lms == []


def test_build_runner_builds_the_proposer_through_the_factory():
    from evolution.core.lm_timing_callback import COST_LEDGER
    from tests.code.conftest import ProposerProbe

    probe = ProposerProbe("openai/gpt-4.1-mini")
    _build_probe(probe)
    assert probe.resolve_calls == [{"role": "optimizer", "explicit_model": "openai/gpt-4.1-mini"}]
    assert [lm.copies for lm in probe.built] == [[dict(temperature=0.7, max_tokens=32000)]]
    assert COST_LEDGER._allow_unpriced is False


@pytest.mark.parametrize("cause,title", [(None, "Authentication:"), ("home", "Hermes home:")])
def test_cli_provider_error_exits_two(tmp_path, cause, title):
    from unittest.mock import patch

    from click.testing import CliRunner

    from evolution.code.swebench.campaign import main
    from evolution.core.hermes_home import HermesHomeError
    from evolution.core.hermes_provider import HermesProviderError
    from tests.code.conftest import ProposerProbe

    error = HermesProviderError("Nous Portal agent key mint failed")
    if cause:
        error.__cause__ = HermesHomeError("profile 'x' does not exist")
    probe = ProposerProbe("openai/gpt-4.1-mini", factory_error=error)
    with patch("evolution.code.swebench.campaign.load_single_file_lite",
               return_value=[_inst(0)]), \
         patch("evolution.code.swebench.campaign.resolve_default_lm", side_effect=probe.resolve), \
         patch("evolution.code.swebench.campaign.run_campaign") as campaign:
        res = CliRunner().invoke(main, [
            "--max-cost-usd", "5", "--output-dir", str(tmp_path / "out"),
        ])
    assert res.exit_code == 2, res.output
    out = " ".join(res.output.split())
    assert title in out and "mint failed" in out
    campaign.assert_not_called()


def test_cli_provider_error_during_the_run_exits_two(tmp_path):
    from unittest.mock import patch

    from click.testing import CliRunner

    from evolution.code.swebench.campaign import main
    from evolution.core.hermes_provider import HermesProviderError
    from tests.code.conftest import ProposerProbe

    probe = ProposerProbe("openai/gpt-4.1-mini")
    with patch("evolution.code.swebench.campaign.load_single_file_lite",
               return_value=[_inst(0)]), \
         patch("evolution.code.swebench.campaign.resolve_default_lm", side_effect=probe.resolve), \
         patch("evolution.code.swebench.campaign.run_campaign",
               side_effect=HermesProviderError("Nous Portal agent key mint failed")):
        res = CliRunner().invoke(main, [
            "--max-cost-usd", "5", "--output-dir", str(tmp_path / "out"),
        ])
    assert res.exit_code == 2, res.output
    assert isinstance(res.exception, SystemExit)
    out = " ".join(res.output.split())
    assert "Authentication:" in out and "mint failed" in out


def test_build_runner_opt_out_returns_runner():
    assert callable(_build_unpriced(allow_unpriced_models=True))


def test_cli_refusal_exits_two(tmp_path):
    from unittest.mock import patch

    from click.testing import CliRunner

    from evolution.code.swebench.campaign import main
    from evolution.core.hermes_provider import ResolvedLM

    unpriced = ResolvedLM(model="openai/qwen3-8b", lm_kwargs={}, source="t")
    with patch("evolution.code.swebench.campaign.load_single_file_lite",
               return_value=[_inst(0)]), \
         patch("evolution.code.swebench.campaign.resolve_default_lm", return_value=unpriced), \
         patch("evolution.code.swebench.campaign.run_campaign") as campaign:
        res = CliRunner().invoke(main, [
            "--max-cost-usd", "5", "--output-dir", str(tmp_path / "out"),
        ], env={"COLUMNS": "200"})
    campaign.assert_not_called()
    assert res.exit_code == 2, res.output
    assert "Unpriced model" in res.output
    assert "--allow-unpriced-models" in res.output
    assert isinstance(res.exception, SystemExit)
    assert list((tmp_path / "out").iterdir()) == []


def test_cli_legacy_ledger_exits_two_before_any_runner(tmp_path):
    import json
    from unittest.mock import MagicMock, patch

    from click.testing import CliRunner

    from evolution.code.swebench.campaign import main

    out = tmp_path / "out"
    out.mkdir()
    (out / "campaign_ledger.jsonl").write_text(json.dumps(
        {"fix_sha": "sha000", "tool": "tools/t.py", "status": "not_valid"}) + "\n")
    mocks = {name: MagicMock() for name in (
        "load_single_file_lite", "build_swebench_runner", "resolve_default_lm",
        "run_campaign")}
    with patch.multiple("evolution.code.swebench.campaign", **mocks):
        res = CliRunner().invoke(main, ["--max-cost-usd", "5", "--output-dir", str(out)],
                                 env={"COLUMNS": "200"})
    assert res.exit_code == 2, res.output
    assert "gate schema 1" in " ".join(res.output.split())
    for m in mocks.values():
        m.assert_not_called()
