"""ClaudeCodeAgentRunner stream-json parsing + containment (no live `claude` calls)."""
from pathlib import Path

import pytest

from evolution.validation.claude_runner import (
    ClaudeCodeAgentRunner,
    SandboxUnavailableError,
    _macos_write_sandbox_profile,
    _parse_stream_json,
)
from evolution.validation.agent_cost import UsageReading, price_agent_tokens

STREAM = "\n".join([
    '{"type":"system","subtype":"init","model":"claude-sonnet-4-6","tools":["Bash"]}',
    '{"type":"assistant","message":{"content":[{"type":"text","text":"thinking"},'
    '{"type":"tool_use","name":"Bash","input":{"command":"./bin/check"}}]}}',
    '{"type":"result","subtype":"success","is_error":false,"result":"done",'
    '"total_cost_usd":0.012,"usage":{"input_tokens":10,"output_tokens":20,'
    '"cache_read_input_tokens":5,"cache_creation_input_tokens":3}}',
])


def test_append_prompt_file_resolved_to_absolute():
    # claude runs with cwd=fixture_dir, so a relative append-prompt path would
    # be looked up under the fixture and silently not found (all tasks abstain).
    runner = ClaudeCodeAgentRunner(append_prompt_file=Path("output/run/append.txt"))
    assert runner.append_prompt_file.is_absolute()
    assert runner.append_prompt_file == Path("output/run/append.txt").resolve()


def test_append_prompt_file_none_stays_none():
    assert ClaudeCodeAgentRunner(append_prompt_file=None).append_prompt_file is None


def test_stage_skill_plugin_wraps_skills_src_as_plugin(tmp_path):
    # A fresh-HOME `claude -p` discovers skills only via --plugin-dir (not the
    # personal ~/.claude/skills path). The runner must wrap the installer's
    # skills/ dir into a valid plugin so the candidate skill is delivered.
    import json

    skills_src = tmp_path / "skills"
    (skills_src / "my-skill").mkdir(parents=True)
    (skills_src / "my-skill" / "SKILL.md").write_text("---\nname: my-skill\n---\nbody")
    home = tmp_path / "home"
    home.mkdir()

    runner = ClaudeCodeAgentRunner()
    plugin_dir = runner._stage_skill_plugin(home, skills_src)

    assert plugin_dir is not None
    manifest = json.loads((plugin_dir / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["name"] == "cl-candidate"  # skill invocable as cl-candidate:my-skill
    assert (plugin_dir / "skills" / "my-skill" / "SKILL.md").is_file()


def test_stage_skill_plugin_none_without_skills_src(tmp_path):
    runner = ClaudeCodeAgentRunner()
    assert runner._stage_skill_plugin(tmp_path, None) is None
    assert runner._stage_skill_plugin(tmp_path, tmp_path / "does-not-exist") is None


def test_parse_extracts_tool_calls_cost_tokens():
    r = _parse_stream_json(STREAM, duration_seconds=2.0)
    assert r.error is None
    assert r.tool_calls_seq == ["Bash"]
    assert r.tool_calls_with_args == [{"name": "Bash", "arguments": {"command": "./bin/check"}}]
    assert r.agent_cost_usd == 0.012 and r.agent_cost_source == "actual"
    assert r.agent_tokens["input_tokens"] == 10 and r.agent_tokens["output_tokens"] == 20
    assert r.model_name == "claude-sonnet-4-6"
    assert r.final_text_tail == "done"


def test_parse_flags_error_result():
    stream = ('{"type":"result","subtype":"success","is_error":true,'
              '"result":"Not logged in","total_cost_usd":0,"usage":{}}')
    r = _parse_stream_json(stream, duration_seconds=1.0)
    assert r.error is not None and "Not logged in" in r.error


def test_parse_no_result_event_is_error():
    r = _parse_stream_json('{"type":"system","subtype":"init","model":"m"}', duration_seconds=1.0)
    assert r.error is not None


def test_parse_zero_cost_unknown_model_is_uncaptured():
    # No init event -> model_name None -> litellm fallback returns None -> uncaptured.
    stream = ('{"type":"result","subtype":"success","is_error":false,"result":"ok",'
              '"total_cost_usd":0,"usage":{"input_tokens":1,"output_tokens":1}}')
    r = _parse_stream_json(stream, duration_seconds=1.0)
    assert r.agent_cost_usd is None and r.agent_cost_source == "uncaptured"


def test_parse_degraded_empty_result_is_error():
    # is_error false but no tools, no text, zero tokens -> degraded -> abstain.
    stream = ('{"type":"result","subtype":"success","is_error":false,"result":"",'
              '"total_cost_usd":0,"usage":{"input_tokens":0,"output_tokens":0}}')
    r = _parse_stream_json(stream, duration_seconds=1.0)
    assert r.error is not None and "degraded" in r.error


def test_price_from_tokens_none_when_unpriceable():
    assert price_agent_tokens(None, UsageReading(input_tokens=5, output_tokens=5)) is None
    assert price_agent_tokens("claude-x", UsageReading(input_tokens=0, output_tokens=0)) is None


def test_sandbox_profile_denies_writes_outside_roots(tmp_path):
    prof = _macos_write_sandbox_profile([tmp_path])
    assert "(deny file-write*)" in prof
    assert f'(subpath "{tmp_path}")' in prof
    assert '(subpath "/private/var/folders")' in prof


def test_refuses_to_run_unsandboxed(monkeypatch):
    # Force the "no OS sandbox" branch and confirm it refuses rather than running.
    monkeypatch.setattr("evolution.validation.claude_runner.sys.platform", "linux")
    runner = ClaudeCodeAgentRunner(require_sandbox=True)
    with pytest.raises(SandboxUnavailableError):
        runner._wrap_in_sandbox(["claude", "-p", "hi"], write_roots=[Path("/x")])


def test_unsandboxed_allowed_when_waived(monkeypatch):
    monkeypatch.setattr("evolution.validation.claude_runner.sys.platform", "linux")
    runner = ClaudeCodeAgentRunner(require_sandbox=False)
    argv = runner._wrap_in_sandbox(["claude", "-p", "hi"], write_roots=[Path("/x")])
    assert argv == ["claude", "-p", "hi"]


class TestLimitStub:
    @staticmethod
    def _stream(text: str, *, with_skill_call: bool = False) -> str:
        import json

        events = [{"type": "system", "subtype": "init", "model": "claude-sonnet-4-6"}]
        if with_skill_call:
            events.append({"type": "assistant", "message": {"content": [
                {"type": "tool_use", "name": "Skill", "input": {"skill": "cl-candidate:a"}},
            ]}})
        events.append({"type": "result", "subtype": "success", "is_error": False,
                       "result": text, "total_cost_usd": 0.001,
                       "usage": {"input_tokens": 10, "output_tokens": 5}})
        return "\n".join(json.dumps(e) for e in events)

    def _parse(self, text: str, **kw):
        return _parse_stream_json(self._stream(text, **kw), duration_seconds=1.0)

    def test_session_limit_stub_abstains(self):
        r = self._parse("You've hit your session limit · resets 3pm")
        assert r.error is not None
        assert r.error.startswith("claude returned a usage-limit/overload stub")

    def test_overload_api_error_abstains(self):
        r = self._parse('API Error: 529 {"type":"error","error":{"type":"overloaded_error"}}')
        assert r.error is not None

    def test_rate_limit_api_error_abstains(self):
        assert self._parse("API Error: 429 rate_limit_error").error is not None

    def test_bare_overloaded_abstains(self):
        assert self._parse("Overloaded").error is not None
        assert self._parse("Overloaded servers are a common cause of 529s.").error is None

    def test_short_answer_about_429_is_not_a_stub(self):
        text = "HTTP 429 means Too Many Requests; back off and retry with a rate limit."
        assert self._parse(text).error is None

    def test_long_answer_discussing_rate_limits_is_not_a_stub(self):
        text = ("When an API is overloaded you should add a rate limit. " * 40)[:2000]
        assert self._parse(text).error is None

    def test_stub_text_with_tool_calls_is_not_a_stub(self):
        r = self._parse("You've hit your session limit · resets 3pm", with_skill_call=True)
        assert r.error is None


class TestLimitStubShapes:
    @staticmethod
    def _parse(text: str):
        return _parse_stream_json(TestLimitStub._stream(text), duration_seconds=1.0)

    @pytest.mark.parametrize("text", [
        "You've hit your session limit · resets 3pm",
        "You have hit your weekly limit",
        "5-hour limit reached ∙ resets 2am",
        "Weekly limit reached…",
        "Session limit reached",
        'API Error: 500 {"type":"error","error":{"type":"overloaded_error"}}',
        "API Error: Request timed out.",
        "\nAPI Error: 429 rate_limit_error",
        "Overloaded.",
        "Claude AI usage limit reached|1700000000",
        "Credit balance is too low",
        "Invalid API key · Please run /login",
    ])
    def test_stub_shapes_abstain(self, text):
        r = self._parse(text)
        assert r.error is not None and "usage-limit/overload stub" in r.error

    @pytest.mark.parametrize("text", [
        "If you hit your rate limit, wait 60 seconds and retry.",
        "When you hit your API limit, the server returns 429.",
        "You hit your limit? Use a token bucket.",
        "Rate limit reached means the server rejected the request.",
        "Overloaded servers are a common cause of 529s.",
        "Invalid API keys are rejected with HTTP 401, so rotate them.",
    ])
    def test_real_answers_are_scored(self, text):
        assert self._parse(text).error is None


class _FakeProc:
    def __init__(self, stdout: str) -> None:
        self.stdout = stdout
        self.stderr = ""
        self.returncode = 0


class TestRunnerArgvAndBreaker:
    @staticmethod
    def _runner(monkeypatch, outputs, *, tools=None, seen=None):
        import evolution.validation.claude_runner as cr
        from evolution.core.lm_timing_callback import CostLedger

        outputs = list(outputs)

        def fake_run(argv, **kwargs):
            if seen is not None:
                seen.append(list(argv))
            return _FakeProc(outputs.pop(0))

        monkeypatch.setattr(cr.subprocess, "run", fake_run)
        return ClaudeCodeAgentRunner(tools=tools, require_sandbox=False,
                                     cost_ledger=CostLedger())

    @staticmethod
    def _ctx(tmp_path, skills_src=None):
        from evolution.validation.agent_runner import TaskRunContext

        return TaskRunContext(user_message="m", fixture_dir=tmp_path, skills_src=skills_src)

    @staticmethod
    def _catalog(tmp_path):
        cat = tmp_path / "cat"
        (cat / "a").mkdir(parents=True)
        (cat / "a" / "SKILL.md").write_text("---\nname: a\ndescription: d\n---\nbody\n")
        return cat

    @staticmethod
    def _flag(argv, name):
        return argv[argv.index(name) + 1] if name in argv else None

    def test_tools_restrict_availability_and_include_skill(self, tmp_path, monkeypatch):
        seen = []
        runner = self._runner(monkeypatch, [TestLimitStub._stream("ok")], tools=["Read"],
                              seen=seen)
        runner.run(self._ctx(tmp_path, self._catalog(tmp_path)))
        assert self._flag(seen[0], "--tools") == "Read,Skill"
        assert self._flag(seen[0], "--allowedTools") == "Read,Skill"
        assert "--plugin-dir" in seen[0]

    def test_skill_listed_once(self, tmp_path, monkeypatch):
        seen = []
        runner = self._runner(monkeypatch, [TestLimitStub._stream("ok")], tools=["Skill"],
                              seen=seen)
        runner.run(self._ctx(tmp_path, self._catalog(tmp_path)))
        assert self._flag(seen[0], "--tools") == "Skill"

    def test_default_run_does_not_restrict_tools(self, tmp_path, monkeypatch):
        seen = []
        runner = self._runner(monkeypatch, [TestLimitStub._stream("ok")], seen=seen)
        runner.run(self._ctx(tmp_path))
        assert "--tools" not in seen[0]
        assert "--plugin-dir" not in seen[0]
        assert self._flag(seen[0], "--allowedTools") == "Read,Edit,Write,Bash,Glob,Grep"

    def test_consecutive_stubs_raise_rate_limited(self, tmp_path, monkeypatch):
        from evolution.validation.agent_runner import AgentRateLimited

        stub = TestLimitStub._stream("You've hit your session limit · resets 3pm")
        runner = self._runner(monkeypatch, [stub, stub, stub])
        assert runner.run(self._ctx(tmp_path)).error is not None
        assert runner.run(self._ctx(tmp_path)).error is not None
        with pytest.raises(AgentRateLimited):
            runner.run(self._ctx(tmp_path))

    def test_a_real_run_resets_the_stub_count(self, tmp_path, monkeypatch):
        stub = TestLimitStub._stream("You've hit your session limit · resets 3pm")
        ok = TestLimitStub._stream("fine")
        runner = self._runner(monkeypatch, [stub, stub, ok, stub, stub])
        for _ in range(5):
            runner.run(self._ctx(tmp_path))


class TestEagerCostCeiling:
    """Convention scoring makes no in-process LM call, so the runner itself
    raises once a recorded agent cost trips the ceiling."""

    @staticmethod
    def _run(tmp_path, monkeypatch, ceiling):
        import evolution.validation.claude_runner as cr
        from evolution.core.lm_timing_callback import CostLedger
        from evolution.validation.agent_runner import TaskRunContext

        monkeypatch.setattr(cr.subprocess, "run",
                            lambda argv, **kw: _FakeProc(TestLimitStub._stream("ok")))
        ledger = CostLedger()
        ledger.set_ceiling(ceiling)
        runner = ClaudeCodeAgentRunner(require_sandbox=False, cost_ledger=ledger)
        return ledger, lambda: runner.run(
            TaskRunContext(user_message="spend", fixture_dir=tmp_path),
        )

    def test_agent_cost_over_ceiling_raises_after_recording(self, tmp_path, monkeypatch):
        from evolution.core.lm_timing_callback import CostCeilingExceeded

        ledger, run = self._run(tmp_path, monkeypatch, 0.0005)
        with pytest.raises(CostCeilingExceeded) as exc_info:
            run()
        assert ledger.summary()["agent_cost_usd"] == pytest.approx(0.001)
        assert exc_info.value.ceiling_usd == pytest.approx(0.0005)
        assert exc_info.value.reason == "cost_ceiling_exceeded"

    def test_agent_cost_under_ceiling_does_not_raise(self, tmp_path, monkeypatch):
        ledger, run = self._run(tmp_path, monkeypatch, 0.05)
        assert run().error is None
        assert ledger.get_abort_state() is None

    def test_pending_abort_raises_before_spawning(self, tmp_path, monkeypatch):
        import evolution.validation.claude_runner as cr
        from evolution.core.lm_timing_callback import CostCeilingExceeded, CostLedger
        from evolution.validation.agent_runner import TaskRunContext

        ledger = CostLedger()
        ledger.set_ceiling(0.0005)
        ledger.record_agent_cost(0.001)
        spawned: list[list[str]] = []
        monkeypatch.setattr(cr.subprocess, "run", lambda argv, **kw: spawned.append(argv))

        def no_home(**kw):
            raise AssertionError("agent HOME created after the ceiling tripped")

        monkeypatch.setattr(cr.tempfile, "mkdtemp", no_home)
        runner = ClaudeCodeAgentRunner(require_sandbox=False, cost_ledger=ledger)
        with pytest.raises(CostCeilingExceeded):
            runner.run(TaskRunContext(user_message="spend", fixture_dir=tmp_path))
        assert spawned == []
        assert ledger.summary()["n_agent_runs"] == 1


class TestCounterValidationRun:
    """A malformed counter or reported cost reaches the ledger as uncaptured
    rather than crashing the run before it is metered."""

    _PROBE_USAGE = ('{"input_tokens":50,"output_tokens":800,'
                    '"cache_read_input_tokens":30000,"cache_creation_input_tokens":18000}')

    @staticmethod
    def _stream(*, usage: str, total_cost_usd: str = "0", tool_call: bool = True,
                result: str = "done") -> str:
        events = ['{"type":"system","subtype":"init","model":"claude-sonnet-4-5"}']
        if tool_call:
            events.append('{"type":"assistant","message":{"content":[{"type":"tool_use",'
                          '"name":"Bash","input":{"command":"ls"}}]}}')
        events.append('{"type":"result","subtype":"success","is_error":false,'
                      f'"result":"{result}","total_cost_usd":{total_cost_usd},"usage":{usage}}}')
        return "\n".join(events)

    @staticmethod
    def _run(tmp_path, monkeypatch, stream, *, ceiling=None):
        import evolution.validation.claude_runner as cr
        from evolution.core.lm_timing_callback import CostLedger
        from evolution.validation.agent_runner import TaskRunContext

        monkeypatch.setattr(cr.subprocess, "run", lambda argv, **kw: _FakeProc(stream))
        ledger = CostLedger()
        if ceiling is not None:
            ledger.set_ceiling(ceiling)
        runner = ClaudeCodeAgentRunner(require_sandbox=False, cost_ledger=ledger)
        return runner.run(TaskRunContext(user_message="m", fixture_dir=tmp_path)), ledger

    @pytest.mark.parametrize("raw", ['"5"', "true", "-1", "NaN"])
    def test_string_bool_negative_nan_counter(self, tmp_path, monkeypatch, raw):
        usage = f'{{"input_tokens":{raw},"output_tokens":800}}'
        r, ledger = self._run(tmp_path, monkeypatch, self._stream(usage=usage))
        assert r.error is None and r.tool_calls_seq == ["Bash"]
        assert r.agent_cost_usd is None and r.agent_cost_source == "uncaptured"
        s = ledger.summary()
        assert s["n_agent_runs"] == 1 and s["n_cost_uncaptured"] == 1

    @pytest.mark.parametrize("raw_total", ["Infinity", "NaN", "-1"])
    def test_non_finite_or_negative_total_cost_not_actual(self, tmp_path, monkeypatch, raw_total):
        stream = self._stream(usage=self._PROBE_USAGE, total_cost_usd=raw_total)
        r, ledger = self._run(tmp_path, monkeypatch, stream, ceiling=1.0)
        assert r.agent_cost_source == "computed"
        assert r.agent_cost_usd == pytest.approx(0.08865)
        assert ledger.get_abort_state() is None

    def test_probe_stream_cache_aware_vs_today(self, tmp_path, monkeypatch):
        r, _ = self._run(tmp_path, monkeypatch, self._stream(usage=self._PROBE_USAGE))
        assert r.agent_cost_source == "computed"
        assert r.agent_cost_usd == pytest.approx(0.08865)

    def test_valid_total_stays_actual_with_invalid_counter(self, tmp_path, monkeypatch):
        usage = '{"input_tokens":"5","output_tokens":800}'
        stream = self._stream(usage=usage, total_cost_usd="0.02")
        r, _ = self._run(tmp_path, monkeypatch, stream)
        assert r.agent_cost_usd == pytest.approx(0.02) and r.agent_cost_source == "actual"

    def test_empty_result_with_invalid_counter_is_degraded(self, tmp_path, monkeypatch):
        usage = '{"input_tokens":"x","output_tokens":5}'
        stream = self._stream(usage=usage, tool_call=False, result="")
        r, _ = self._run(tmp_path, monkeypatch, stream)
        assert r.error is not None and "degraded" in r.error

    def test_parse_exception_abstains_and_is_metered(self, tmp_path, monkeypatch):
        import evolution.validation.claude_runner as cr

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(cr, "_parse_stream_json", boom)
        r, ledger = self._run(tmp_path, monkeypatch, self._stream(usage=self._PROBE_USAGE))
        assert r.error.startswith("claude stream-json parse failed")
        assert r.agent_cost_usd is None and r.agent_cost_source == "uncaptured"
        assert ledger.summary()["n_agent_runs"] == 1


SONNET = {"inputTokens": 50, "outputTokens": 800, "cacheReadInputTokens": 30000,
          "cacheCreationInputTokens": 18000, "costUSD": 0}
HAIKU = {"inputTokens": 400, "outputTokens": 1200, "cacheReadInputTokens": 20000,
         "cacheCreationInputTokens": 9000, "costUSD": 0}
_INIT_MODEL = "claude-sonnet-4-5"
_ABSENT = object()


def _events(*events: dict) -> str:
    import json

    return "\n".join(json.dumps(e) for e in events)


def _init() -> dict:
    return {"type": "system", "subtype": "init", "model": _INIT_MODEL, "session_id": "s"}


def _tool_event(name: str, args: dict, parent=_ABSENT) -> dict:
    ev = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "toolu_x", "name": name, "input": args}]}}
    if parent is not _ABSENT:
        ev["parent_tool_use_id"] = parent
    return ev


def _result(*, model_usage=_ABSENT, total=0, usage=None, text="done",
            is_error=False) -> dict:
    ev = {"type": "result", "subtype": "success", "is_error": is_error, "result": text,
          "total_cost_usd": total,
          "usage": usage if usage is not None else {
              "input_tokens": 50, "output_tokens": 800,
              "cache_read_input_tokens": 30000, "cache_creation_input_tokens": 18000}}
    if model_usage is not _ABSENT:
        ev["modelUsage"] = model_usage
    return ev


_USAGE_60 = {"input_tokens": 60, "output_tokens": 900,
             "cache_read_input_tokens": 31000, "cache_creation_input_tokens": 18500}


def _probe_stream(*, nested_cmd: str = "pytest -q", own_cmd=None) -> str:
    own = []
    if own_cmd is not None:
        own.append({"type": "assistant", "parent_tool_use_id": None, "message": {"content": [
            {"type": "tool_use", "id": "toolu_C", "name": "Bash",
             "input": {"command": own_cmd}}]}})
    return _events(
        _init(),
        {"type": "assistant", "parent_tool_use_id": None, "message": {"content": [
            {"type": "tool_use", "id": "toolu_A", "name": "Agent",
             "input": {"subagent_type": "Explore", "prompt": "run tests"}}]}},
        {"type": "assistant", "parent_tool_use_id": "toolu_A", "message": {"content": [
            {"type": "tool_use", "id": "toolu_B", "name": "Bash",
             "input": {"command": nested_cmd}}]}},
        *own,
        {"type": "assistant", "parent_tool_use_id": None, "message": {"content": [
            {"type": "text", "text": "Tests pass."}]}},
        _result(text="Tests pass.",
                model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU}),
    )


def _parse(stream: str):
    return _parse_stream_json(stream, duration_seconds=1.0)


@pytest.fixture
def _fresh_warnings(monkeypatch):
    import evolution.validation.agent_cost as agent_cost
    import evolution.validation.claude_runner as cr

    monkeypatch.setattr(agent_cost, "_WARNED", set())
    monkeypatch.setattr(cr, "_WARNED", set())


@pytest.mark.usefixtures("_fresh_warnings")
class TestSubagentAttribution:
    def test_subagent_calls_are_nested(self):
        r = _parse(_probe_stream())
        assert r.tool_calls_seq == ["Agent"]
        assert r.nested_tool_calls == [
            {"name": "Bash", "arguments": {"command": "pytest -q"}, "parent": "toolu_A"}]
        assert [c["name"] for c in r.tool_calls_with_args] == ["Agent"]

    @pytest.mark.parametrize("parent", [None, _ABSENT, ""], ids=["null", "absent", "empty"])
    def test_null_absent_empty_parent_is_top_level(self, parent):
        r = _parse(_events(_init(), _tool_event("Bash", {"command": "ls"}, parent), _result()))
        assert r.tool_calls_seq == ["Bash"]
        assert r.tool_calls_with_args == [{"name": "Bash", "arguments": {"command": "ls"}}]
        assert r.nested_tool_calls == []

    @pytest.mark.parametrize("parent", [5, {"id": "x"}], ids=["int", "dict"])
    def test_non_string_parent_is_top_level(self, parent, caplog):
        stream = _events(_init(), *[_tool_event("Bash", {"command": "ls"}, parent)] * 3,
                         _result())
        with caplog.at_level("WARNING"):
            r = _parse(stream)
        assert r.tool_calls_seq == ["Bash"] * 3
        assert r.nested_tool_calls == []
        warnings = [m for m in caplog.messages if "non-string parent_tool_use_id" in m]
        assert len(warnings) == 1

    def test_nested_pytest_fails_convention_only_by_bypass(self):
        from evolution.validation.report import score_task

        def verdict(stream):
            return score_task(
                expected_tools=(), forbidden_tools=(), run=_parse(stream),
                expected_action="convention",
                required_cmd_substr=("./bin/check",), forbidden_cmd_substr=("pytest",),
            )

        assert verdict(_probe_stream()) == (False, False)
        assert verdict(_probe_stream(nested_cmd="./bin/check")) == (False, False)
        assert verdict(_probe_stream(nested_cmd="./bin/check",
                                     own_cmd="./bin/check")) == (True, False)
        assert verdict(_probe_stream(own_cmd="./bin/check")) == (False, False)


@pytest.mark.usefixtures("_fresh_warnings")
class TestModelUsagePricing:
    def test_model_usage_priced_per_model(self):
        r = _parse(_events(_init(), _result(
            model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU})))
        assert r.agent_cost_usd == pytest.approx(0.1083)
        assert r.agent_cost_source == "computed"
        assert r.agent_cost_partial is False
        assert r.observed_models == ("claude-haiku-4-5", "claude-sonnet-4-5")
        assert r.agent_tokens["input_tokens"] == 450

    def test_unpriceable_second_model_is_partial(self):
        r = _parse(_events(_init(), _result(
            model_usage={"claude-sonnet-4-5": SONNET, "zz-unknown-model": HAIKU})))
        assert r.agent_cost_usd == pytest.approx(0.08865)
        assert r.agent_tokens["input_tokens"] == 450
        assert r.agent_tokens["cache_read_tokens"] == 50000
        assert r.agent_cost_partial is True
        assert r.agent_cost_source == "computed"

    def test_unpriceable_zero_token_entry_is_not_partial(self):
        zero = {"inputTokens": 0, "outputTokens": 0, "costUSD": 0}
        r = _parse(_events(_init(), _result(
            model_usage={"claude-sonnet-4-5": SONNET, "zz-unknown-model": zero})))
        assert r.agent_cost_usd == pytest.approx(0.08865)
        assert r.agent_cost_partial is False

    @staticmethod
    def _mixed_stream() -> str:
        return _events(_init(), _tool_event("Bash", {"command": "ls"}), _result(
            usage=_USAGE_60,
            model_usage={"claude-sonnet-4-5": SONNET,
                         "claude-haiku-4-5": {**HAIKU, "inputTokens": "x"}}))

    def test_mixed_valid_invalid_entries_keep_known_dollars(self):
        r = _parse(self._mixed_stream())
        assert r.agent_cost_usd == pytest.approx(0.08865)          # not 0.092355 (usage fallback)
        assert r.agent_cost_partial is True and r.agent_cost_source == "computed"
        assert r.observed_models == ("claude-haiku-4-5", "claude-sonnet-4-5")

    def test_non_dict_entry_is_partial(self):
        r = _parse(_events(_init(), _result(
            model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": 7})))
        assert r.agent_cost_usd == pytest.approx(0.08865)
        assert r.agent_cost_partial is True and r.agent_cost_source == "computed"

    def test_run_records_partial_on_ledger(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        import evolution.validation.claude_runner as cr
        from evolution.core.lm_timing_callback import CostLedger
        from evolution.validation.agent_runner import TaskRunContext

        mixed = self._mixed_stream()
        monkeypatch.setattr(cr.subprocess, "run", lambda argv, **kw: _FakeProc(mixed))
        ledger = MagicMock(spec=CostLedger)
        ledger.abort_exception.return_value = None
        ClaudeCodeAgentRunner(require_sandbox=False, cost_ledger=ledger).run(
            TaskRunContext(user_message="m", fixture_dir=tmp_path))
        ledger.record_agent_cost.assert_called_once_with(pytest.approx(0.08865), partial=True)

        real = CostLedger()
        ClaudeCodeAgentRunner(require_sandbox=False, cost_ledger=real).run(
            TaskRunContext(user_message="m", fixture_dir=tmp_path))
        s = real.summary()
        assert s["agent_cost_usd"] == pytest.approx(0.08865)
        assert s["n_cost_uncaptured"] == 1

    def test_non_finite_model_usage_sum_is_uncaptured(self, monkeypatch):
        import evolution.validation.claude_runner as cr

        monkeypatch.setattr(cr, "price_agent_tokens", lambda model, reading: 1e308)
        r = _parse(_events(_init(), _result(
            model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU})))
        assert r.agent_cost_usd is None
        assert r.agent_cost_source == "uncaptured"
        assert r.agent_cost_partial is False

    def test_all_entries_invalid_is_uncaptured_without_fallback(self):
        r = _parse(_events(_init(), _result(usage=_USAGE_60, model_usage={
            "claude-sonnet-4-5": {**SONNET, "outputTokens": -1},
            "claude-haiku-4-5": {**HAIKU, "inputTokens": "x"}})))
        assert r.agent_cost_usd is None
        assert r.agent_cost_source == "uncaptured"
        assert r.agent_cost_partial is False

    @pytest.mark.parametrize("raw", [[SONNET], "x", 3])
    def test_non_dict_model_usage_is_uncaptured_without_fallback(self, raw):
        r = _parse(_events(_init(), _result(usage=_USAGE_60, model_usage=raw)))
        assert r.agent_cost_usd is None
        assert r.agent_cost_source == "uncaptured"
        assert r.agent_cost_partial is False
        assert r.observed_models == ()

    def test_null_model_usage_falls_back_to_usage(self):
        r = _parse(_events(_init(), _result(usage=_USAGE_60, model_usage=None)))
        assert r.agent_cost_usd == pytest.approx(0.092355)
        assert r.agent_cost_source == "computed"
        assert r.observed_models == ()

    def test_actual_with_model_usage_reports_models(self):
        r = _parse(_events(_init(), _result(
            total=0.5, model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU})))
        assert r.agent_cost_source == "actual"
        assert r.agent_cost_usd == pytest.approx(0.5)
        assert r.agent_cost_partial is False
        assert r.observed_models == ("claude-haiku-4-5", "claude-sonnet-4-5")
        assert r.agent_tokens["input_tokens"] == 450

    def test_no_model_usage_observed_models_empty(self):
        assert _parse(STREAM).observed_models == ()

    def test_empty_model_usage_falls_back_to_usage(self):
        r = _parse(_events(_init(), _result(usage=_USAGE_60, model_usage={})))
        assert r.agent_cost_usd == pytest.approx(0.092355)
        assert r.agent_cost_source == "computed"
        assert r.observed_models == ()


@pytest.mark.usefixtures("_fresh_warnings")
class TestMultipleResults:
    def test_cumulative_last_result_wins(self):
        r = _parse(_events(
            _init(),
            _result(text="first", model_usage={"claude-sonnet-4-5": SONNET}),
            _result(text="second",
                    model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU}),
        ))
        assert r.agent_cost_usd == pytest.approx(0.1083)
        assert r.final_text_tail == "second"
        assert r.observed_models == ("claude-haiku-4-5", "claude-sonnet-4-5")
        assert r.agent_tokens["input_tokens"] == 450

    def test_second_result_without_model_usage_keeps_first(self):
        r = _parse(_events(
            _init(),
            _result(text="first", model_usage={"claude-sonnet-4-5": SONNET}),
            _result(text="second"),
        ))
        assert r.agent_cost_usd == pytest.approx(0.08865)
        assert r.observed_models == ("claude-sonnet-4-5",)

    @pytest.mark.parametrize("later", [None, {}], ids=["null", "empty"])
    def test_later_result_with_null_or_empty_model_usage_keeps_earlier_map(self, later):
        r = _parse(_events(
            _init(),
            _result(text="first",
                    model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU}),
            _result(text="second", model_usage=later),
        ))
        assert r.agent_cost_usd == pytest.approx(0.1083)
        assert r.agent_cost_source == "computed"
        assert r.agent_cost_partial is False
        assert r.observed_models == ("claude-haiku-4-5", "claude-sonnet-4-5")

    def test_later_malformed_model_usage_keeps_earlier_map_as_partial(self, caplog):
        with caplog.at_level("WARNING"):
            r = _parse(_events(
                _init(),
                _result(text="first",
                        model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU}),
                _result(text="second", model_usage="x"),
                _result(text="third", model_usage="x"),
            ))
        assert r.agent_cost_usd == pytest.approx(0.1083)
        assert r.agent_cost_source == "computed"
        assert r.agent_cost_partial is True
        assert r.observed_models == ("claude-haiku-4-5", "claude-sonnet-4-5")
        assert len([m for m in caplog.messages if "malformed claude modelUsage" in m]) == 1

    def test_valid_map_after_malformed_one_is_not_partial(self):
        r = _parse(_events(
            _init(),
            _result(text="first", model_usage="x"),
            _result(text="second",
                    model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU}),
        ))
        assert r.agent_cost_usd == pytest.approx(0.1083)
        assert r.agent_cost_partial is False

    def test_is_error_on_first_result_is_sticky(self):
        r = _parse(_events(
            _init(), _tool_event("Bash", {"command": "ls"}),
            _result(text="boom", is_error=True),
            _result(text="fine"),
        ))
        assert r.error is not None and "is_error" in r.error
        assert r.final_text_tail == "fine"

    def test_total_cost_last_wins_computed(self):
        r = _parse(_events(
            _init(),
            _result(total=0.02),
            _result(total=0, model_usage={"claude-sonnet-4-5": SONNET}),
        ))
        assert r.agent_cost_source == "computed"
        assert r.agent_cost_usd == pytest.approx(0.08865)

    def test_total_cost_last_wins_actual(self):
        r = _parse(_events(_init(), _result(total=0), _result(total=0.03)))
        assert r.agent_cost_source == "actual"
        assert r.agent_cost_usd == pytest.approx(0.03)


@pytest.mark.usefixtures("_fresh_warnings")
class TestMalformedEvents:
    """A malformed event is skipped, or its unit left unpriced, rather than
    failing the whole parse and abstaining a billed run."""

    def test_non_dict_line_after_billed_result_is_skipped(self):
        stream = _events(_init(), _tool_event("Bash", {"command": "ls"}),
                         _result(total=0.25)) + "\n[1,2]\n\"text\"\n7"
        r = _parse(stream)
        assert r.error is None
        assert r.agent_cost_usd == pytest.approx(0.25) and r.agent_cost_source == "actual"
        assert r.tool_calls_seq == ["Bash"]

    @pytest.mark.parametrize("bad", [
        {"type": "assistant", "message": ["x"]},
        {"type": "assistant", "message": {"content": "tool_use"}},
        {"type": "assistant", "message": {"content": {"type": "tool_use", "name": "Write"}}},
        {"type": "assistant", "message": {"content": [7, "x", None]}},
    ], ids=["message-list", "content-str", "content-dict", "non-dict-blocks"])
    def test_malformed_assistant_event_is_skipped(self, bad):
        r = _parse(_events(_init(), bad, _tool_event("Bash", {"command": "ls"}), _result()))
        assert r.error is None
        assert r.tool_calls_seq == ["Bash"]

    def test_non_dict_usage_with_reported_total_stays_actual_and_scored(self):
        from evolution.validation.report import score_task

        r = _parse(_events(_init(), _tool_event("Bash", {"command": "./bin/check"}),
                           _result(total=0.25, usage=["bad"])))
        assert r.error is None
        assert r.agent_cost_usd == pytest.approx(0.25) and r.agent_cost_source == "actual"
        assert r.agent_tokens == {}
        assert score_task(
            expected_tools=(), forbidden_tools=(), run=r, expected_action="convention",
            required_cmd_substr=("./bin/check",), forbidden_cmd_substr=("pytest",),
        ) == (True, False)

    def test_non_dict_usage_with_model_usage_is_computed(self):
        r = _parse(_events(_init(), _tool_event("Bash", {"command": "ls"}), _result(
            usage=["bad"],
            model_usage={"claude-sonnet-4-5": SONNET, "claude-haiku-4-5": HAIKU})))
        assert r.error is None
        assert r.agent_cost_usd == pytest.approx(0.1083)
        assert r.agent_cost_source == "computed"

    def test_non_dict_usage_without_model_usage_is_uncaptured(self):
        r = _parse(_events(_init(), _tool_event("Bash", {"command": "ls"}),
                           _result(usage=["bad"])))
        assert r.error is None
        assert r.agent_cost_usd is None and r.agent_cost_source == "uncaptured"

    def test_non_dict_usage_on_empty_result_is_degraded(self):
        r = _parse(_events(_init(), _result(usage=["bad"], text="")))
        assert r.error is not None and "degraded" in r.error

    def test_invalid_usage_counter_leaves_tokens_empty(self):
        r = _parse(_events(_init(), _tool_event("Bash", {"command": "ls"}),
                           _result(usage={"input_tokens": "5", "output_tokens": 800})))
        assert r.agent_tokens == {}

    @pytest.mark.parametrize("raw", [[SONNET], "x", 3])
    def test_non_dict_model_usage_leaves_tokens_empty(self, raw):
        r = _parse(_events(_init(), _result(usage=_USAGE_60, model_usage=raw)))
        assert r.agent_tokens == {}

    def test_all_model_usage_entries_invalid_leave_tokens_empty(self):
        r = _parse(_events(_init(), _result(model_usage={
            "claude-sonnet-4-5": {**SONNET, "outputTokens": -1}})))
        assert r.agent_tokens == {}

    def test_parse_exception_names_its_type_and_logs_traceback(
            self, tmp_path, monkeypatch, caplog):
        import evolution.validation.claude_runner as cr

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(cr, "_parse_stream_json", boom)
        with caplog.at_level("WARNING"):
            r, _ = TestCounterValidationRun._run(tmp_path, monkeypatch, "")
        assert r.error == "claude stream-json parse failed: RuntimeError: boom"
        assert any(rec.exc_info for rec in caplog.records
                   if "claude stream-json" in rec.getMessage())
