"""ClaudeCodeAgentRunner stream-json parsing + containment (no live `claude` calls)."""
from pathlib import Path

import pytest

from evolution.validation.claude_runner import (
    ClaudeCodeAgentRunner,
    SandboxUnavailableError,
    _macos_write_sandbox_profile,
    _parse_stream_json,
    _price_from_tokens,
)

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
    assert _price_from_tokens(None, {"input_tokens": 5, "output_tokens": 5}) is None
    assert _price_from_tokens("claude-x", {"input_tokens": 0, "output_tokens": 0}) is None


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
