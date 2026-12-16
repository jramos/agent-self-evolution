"""The judge and dataset-generation LMs are built by the resolved provider's
factory, so a Codex or Nous Portal resolution reaches its own endpoint with its
own credentials, metered and scoped like any other LM."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import dspy
import httpx
import litellm
import pytest
from litellm.types.llms.openai import ResponsesAPIResponse

import evolution.core.lm_timing_callback as ltc
from evolution.core import codex_lm, nous_lm
from evolution.core.codex_lm import CodexLM
from evolution.core.config import EvolutionConfig
from evolution.core.dataset_builder import SyntheticDatasetBuilder
from evolution.core.fitness import LLMJudge
from evolution.core.hermes_provider import HermesProviderError, ResolvedLM
from evolution.core.lm_timing_callback import COST_LEDGER, CostCeilingExceeded
from evolution.core.nous_lm import NousLM
from evolution.tools.tool_source import ToolManifest
from tests.conftest import _ORIGINAL_LM_APIS
from tests.core.test_codex_lm import _jwt_with_account, _mock_refresh_response
from tests.core.test_synthetic_tool_selection import FIXTURES

CODEX_BASE = "https://chatgpt.com/backend-api/codex"
NOUS_BASE = "https://inference-api.nousresearch.com/v1"
JUDGE_CONTENT = (
    "[[ ## reasoning ## ]]\nr\n\n[[ ## correctness ## ]]\n0.9\n\n"
    "[[ ## procedure_following ## ]]\n0.8\n\n[[ ## conciseness ## ]]\n0.7\n\n"
    "[[ ## feedback ## ]]\nok"
)
JUDGE_ROLE_KWARGS = dict(temperature=0.0, max_tokens=4000, request_timeout=60, num_retries=5)
DATASET_ROLE_KWARGS = dict(temperature=0.7, max_tokens=16000, request_timeout=120, num_retries=5)


class FakeLM:
    """Records what a site does with a factory-built LM."""

    def __init__(self):
        self.copies: list[dict] = []
        self.prompts: list[str] = []

    def copy(self, **kwargs):
        self.copies.append(kwargs)
        return self

    def __call__(self, prompt=None, **kwargs):
        self.prompts.append(prompt)
        return ['{"tasks": []}']


def recording_config(lm: FakeLM) -> tuple[EvolutionConfig, list[str], list[int]]:
    """A config whose every role resolves to a factory returning ``lm``; returns
    the config, the roles asked for, and one entry per factory call."""
    roles: list[str] = []
    built: list[int] = []
    config = EvolutionConfig()

    def get_lm(role):
        roles.append(role)
        return ResolvedLM("openai/gpt-4.1", {}, "test", lm_factory=lambda: built.append(1) or lm)

    config.get_lm = get_lm
    return config, roles, built


@pytest.fixture(autouse=True)
def _clean_oauth_state():
    codex_lm._reset_state_for_tests()
    nous_lm._reset_state_for_tests()
    yield
    codex_lm._reset_state_for_tests()
    nous_lm._reset_state_for_tests()


@pytest.fixture(autouse=True)
def _fresh_memory_cache():
    # The default disk cache outlives the run, so a mocked reply stored by one
    # run would be replayed in the next and the patched wire never reached.
    before = dspy.cache
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
    yield
    dspy.cache = before


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network touched")

    monkeypatch.setattr(httpx, "Client", refuse)


@pytest.fixture
def seam(monkeypatch):
    monkeypatch.setattr(ltc, "_COST_RECORDING", True)
    monkeypatch.setattr(litellm, "success_callback", list(litellm.success_callback or []))
    COST_LEDGER.reset()
    yield
    COST_LEDGER.reset()


def _responses_body(text: str) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(**{
        "id": "r", "object": "response", "created_at": 1, "model": "gpt-5-codex", "status": "completed",
        "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]}],
        "usage": {"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000},
    })


def _record_responses(monkeypatch) -> list[dict]:
    sent: list[dict] = []
    monkeypatch.setattr(litellm, "responses", lambda **kw: sent.append(kw) or _responses_body(JUDGE_CONTENT))
    return sent


def _record_completion(monkeypatch) -> list[dict]:
    sent: list[dict] = []

    def completion(**kw):
        sent.append(kw)
        return _ORIGINAL_LM_APIS["completion"](
            model=kw["model"], messages=kw["messages"], api_key="sk-fake", mock_response=JUDGE_CONTENT)

    monkeypatch.setattr(litellm, "completion", completion)
    return sent


def _config(get_lm) -> EvolutionConfig:
    config = EvolutionConfig()
    config.get_lm = get_lm
    return config


def codex_resolution() -> ResolvedLM:
    token = _jwt_with_account("acct-1")
    return ResolvedLM(
        "openai/gpt-5-codex", {}, "test", provider_hint="openai-codex", endpoint=CODEX_BASE,
        lm_factory=lambda: CodexLM(model="openai/gpt-5-codex", access_token=token, refresh_token="rt-1",
                                   expires_at=time.time() + 3600, base_url=CODEX_BASE))


def nous_resolution() -> ResolvedLM:
    return ResolvedLM(
        "openai/Hermes-4-405B", {}, "test", provider_hint="nous", endpoint=NOUS_BASE,
        lm_factory=lambda: NousLM(model="openai/Hermes-4-405B", access_token="at", refresh_token="nrt-1",
                                  agent_key="agent-key-1", agent_key_expires_at=time.time() + 3600,
                                  inference_base_url=NOUS_BASE))


def _recording_judge(config: EvolutionConfig, seen: list) -> LLMJudge:
    judge = LLMJudge(config)
    judge.judge = lambda **kw: seen.append(dspy.settings.lm) or SimpleNamespace(
        correctness="1", procedure_following="1", conciseness="1", feedback="")
    return judge


class TestJudgeAndDatasetSites:
    def test_llm_judge_builds_through_the_factory(self):
        fake = FakeLM()
        config, roles, built = recording_config(fake)
        seen: list = []
        judge = _recording_judge(config, seen)
        judge.score("t", "e", "o")
        judge.score("t", "e", "o")
        assert roles == ["eval", "eval"]
        assert built == [1, 1]
        assert seen == [fake, fake]
        assert fake.copies == [JUDGE_ROLE_KWARGS] * 2

    def test_dataset_generate_builds_through_the_factory(self):
        fake = FakeLM()
        config, roles, built = recording_config(fake)
        builder = SyntheticDatasetBuilder(config)
        seen: list = []
        builder.generator = lambda **kw: seen.append(dspy.settings.lm) or SimpleNamespace(
            test_cases='[{"task_input": "x", "expected_behavior": "y"}]')
        builder.generate(artifact_text="skill", artifact_type="skill", num_cases=1)
        assert roles == ["judge"] and built == [1] and seen == [fake]
        assert fake.copies == [DATASET_ROLE_KWARGS]

    def test_tool_bucket_generation_builds_through_the_factory(self):
        fake = FakeLM()
        config, roles, built = recording_config(fake)
        builder = SyntheticDatasetBuilder(config=config)
        builder._call_lm_for_bucket(
            manifest=ToolManifest.from_json_file(FIXTURES / "multiple_tools.json"),
            target_tool="search_files", bucket="target_correct", count=3,
            previously_generated=[], with_reminder=False)
        assert roles == ["judge"] and built == [1] and len(fake.prompts) == 1
        assert fake.copies == [DATASET_ROLE_KWARGS]


@pytest.mark.usefixtures("seam", "no_network")
class TestProviderEndToEnd:
    def test_codex_judge_reaches_the_codex_endpoint_and_is_metered(self, monkeypatch):
        sent = _record_responses(monkeypatch)
        score = LLMJudge(_config(lambda role: codex_resolution())).score("t", "e", "o")
        assert score.correctness == 0.9
        (req,) = sent
        assert req["api_base"] == CODEX_BASE
        assert req["api_key"] == _jwt_with_account("acct-1")
        assert req["extra_headers"]["ChatGPT-Account-ID"] == "acct-1"
        assert req["temperature"] == 1.0
        assert req["num_retries"] == 5
        row = COST_LEDGER.summary()["by_model"]["gpt-5-codex"]
        assert row["calls"] == 1 and row["cost_usd"] > 0
        assert COST_LEDGER.integrity_summary()["by_role"]["judge"]["gpt-5-codex"]["served_models"] == {
            "gpt-5-codex": 1}

    def test_nous_judge_reaches_the_nous_endpoint_and_trips_the_unpriced_abort(self, monkeypatch):
        sent = _record_completion(monkeypatch)
        config = _config(lambda role: nous_resolution())
        LLMJudge(config).score("t", "e", "o")
        (req,) = sent
        assert req["api_base"] == NOUS_BASE and req["api_key"] == "agent-key-1"
        assert (req["temperature"], req["max_tokens"], req["request_timeout"], req["num_retries"]) == (
            0.0, 4000, 60, 5)
        COST_LEDGER.set_ceiling(10.0)
        COST_LEDGER.set_allow_unpriced(False)
        LLMJudge(config).score("t2", "e", "o")
        with pytest.raises(CostCeilingExceeded) as excinfo:
            LLMJudge(config).score("t3", "e", "o")
        assert excinfo.value.reason == "unpriced_model"


@pytest.mark.usefixtures("no_network")
class TestPerCallJudgeCache:
    def test_per_call_judges_share_oauth_state_and_cache(self, monkeypatch):
        sent = _record_responses(monkeypatch)
        built: list = []
        factory = codex_resolution().lm_factory
        config = _config(lambda role: ResolvedLM(
            "openai/gpt-5-codex", {}, "test", endpoint=CODEX_BASE,
            lm_factory=lambda: built.append(factory()) or built[-1]))
        LLMJudge(config).score("t", "e", "o")
        LLMJudge(config).score("t", "e", "o")
        assert len(built) == 2 and built[0] is not built[1]
        assert built[0]._shared_state is built[1]._shared_state
        assert len(sent) == 1

    @pytest.mark.parametrize("a,b,wire_calls", [
        (("acct-1", True), ("acct-2", True), 2),
        (("acct-1", False), ("acct-2", False), 1),
    ], ids=["account-claims-isolated", "opaque-tokens-shared"])
    def test_codex_cache_isolation_follows_the_account_claim(self, monkeypatch, a, b, wire_calls):
        sent = _record_responses(monkeypatch)

        def resolution(acct, claim):
            token = _jwt_with_account(acct) if claim else f"opaque-{acct}"
            return ResolvedLM("openai/gpt-5-codex", {}, "test", endpoint=CODEX_BASE, lm_factory=lambda: CodexLM(
                model="openai/gpt-5-codex", access_token=token, refresh_token=f"rt-{acct}",
                expires_at=time.time() + 3600))

        for acct, claim in (a, b):
            LLMJudge(_config(lambda role, acct=acct, claim=claim: resolution(acct, claim))).score("t", "e", "o")
        assert len(sent) == wire_calls

    def test_nous_accounts_share_a_cache_entry(self, monkeypatch):
        sent = _record_completion(monkeypatch)
        for account in ("1", "2"):
            config = _config(lambda role, account=account: ResolvedLM(
                "openai/Hermes-4-405B", {}, "test", endpoint=NOUS_BASE, lm_factory=lambda: NousLM(
                    model="openai/Hermes-4-405B", access_token=f"at-{account}", refresh_token=f"nrt-{account}",
                    agent_key=f"agent-key-{account}", agent_key_expires_at=time.time() + 3600,
                    inference_base_url=NOUS_BASE)))
            LLMJudge(config).score("t", "e", "o")
        assert len(sent) == 1
        assert sent[0]["api_base"] == NOUS_BASE
        assert sent[0]["api_key"] == "agent-key-1"


class TestReviewFocus:
    def test_reasoning_judge_on_the_stock_branch_keeps_the_reasoning_rule(self):
        seen: list = []
        judge = _recording_judge(
            _config(lambda role: ResolvedLM("openai/gpt-5-mini", {"api_key": "sk-fake"}, "test")), seen)
        judge.score("t", "e", "o")
        (lm,) = seen
        assert type(lm) is dspy.LM
        assert lm.kwargs["temperature"] is None
        assert lm.kwargs["max_completion_tokens"] == 16000
        assert (lm.kwargs["request_timeout"], lm.num_retries) == (60, 5)

    def test_a_factory_error_propagates_from_the_judge(self):
        def refuse():
            raise HermesProviderError("Nous Portal agent key mint failed")

        config = _config(lambda role: ResolvedLM("openai/Hermes-4-405B", {}, "test", lm_factory=refuse))
        with pytest.raises(HermesProviderError, match="mint failed"):
            LLMJudge(config).score("t", "e", "o")

    @pytest.mark.usefixtures("no_network")
    def test_a_token_refreshed_by_one_per_call_judge_is_sent_by_the_next(self, monkeypatch):
        sent = _record_responses(monkeypatch)
        new_token = _jwt_with_account("acct-1b")
        config = _config(lambda role: ResolvedLM(
            "openai/gpt-5-codex", {}, "test", endpoint=CODEX_BASE, lm_factory=lambda: CodexLM(
                model="openai/gpt-5-codex", access_token=_jwt_with_account("acct-1"), refresh_token="rt-1",
                expires_at=time.time() - 60, base_url=CODEX_BASE)))
        with patch("evolution.core.codex_lm.httpx.Client") as client_cls:
            client = MagicMock()
            client.__enter__.return_value = client
            client_cls.return_value = client
            client.post.return_value = _mock_refresh_response(
                json_body={"access_token": new_token, "expires_in": 3600})
            LLMJudge(config).score("t1", "e", "o")
            LLMJudge(config).score("t2", "e", "o")
        assert client.post.call_count == 1
        assert [r["api_key"] for r in sent] == [new_token, new_token]
