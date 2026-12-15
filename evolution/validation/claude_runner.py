"""ClaudeCodeAgentRunner — drive ``claude -p`` headlessly and map to AgentRunResult.

Implements the AgentRunner protocol so the agnostic scorer/validator consume it
unchanged. The candidate prompt-section under test is injected via
``--append-system-prompt-file`` (the installer writes the candidate to that file;
``claude`` reads it fresh each invocation), so the user's real CLAUDE.md is never
touched during validation.

Invocation recipe (verified against claude 2.1.169):
  - subscription auth via CLAUDE_CODE_OAUTH_TOKEN env (NOT --bare; bare ignores the token)
  - hermetic per-run: HOME=fresh tmp (no ambient ~/.claude CLAUDE.md / plugins / memory),
    --strict-mcp-config (no MCP servers), --no-session-persistence
  - cwd + --add-dir = fixture_dir
  - --output-format stream-json --verbose streams assistant tool_use blocks + a final
    result event carrying total_cost_usd + token usage

CONTAINMENT: the agent runs with ``--permission-mode bypassPermissions`` (no
interactive prompts in headless use), so filesystem confinement is enforced at the OS
level by wrapping the subprocess in macOS ``sandbox-exec`` with a profile that denies
all writes except under the fixture dir, the run's HOME, and temp dirs. The Claude Code
``sandbox`` *setting* is NOT used — it only confines Bash, leaving the native Write/Edit
tools free to escape (empirically confirmed). When OS sandboxing is unavailable (non-
macOS, or sandbox-exec missing), the runner REFUSES to run rather than silently
executing an unconfined agent — set ``require_sandbox=False`` to override deliberately.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from evolution.core.lm_timing_callback import (
    COST_LEDGER,
    CostLedger,
)
from evolution.core.sandbox import (  # noqa: F401 — re-exported at its historical import site
    SandboxUnavailableError,
    macos_write_sandbox_profile as _macos_write_sandbox_profile,
    sandbox_available,
    wrap_argv,
)
from evolution.validation.agent_cost import (
    INVALID,
    UsageReading,
    price_agent_tokens,
    read_usd,
    warn_invalid_usd,
)
from evolution.validation.agent_runner import (
    CANDIDATE_PLUGIN_NAME,
    AgentRateLimited,
    AgentRunResult,
    TaskRunContext,
)

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_TIMEOUT_SECONDS = 300
_DEFAULT_ALLOWED_TOOLS = ["Read", "Edit", "Write", "Bash", "Glob", "Grep"]
# The whole reply must be one of these one-line shapes, and any trailing text must
# follow a separator ("· resets 3pm"), so a real answer that opens "If you hit
# your rate limit, …" or "Rate limit reached means …" is still scored.
_STUB_TAIL = r"(?:\s*[·∙|,.…:;!-][^\n]{0,80})?"
_LIMIT_STUB_RE = re.compile(
    r"\A(?:"
    r"api error:[^\n]{0,400}"
    r"|(?:you'?ve|you have) hit your (?:[\w-]+ )?limit" + _STUB_TAIL +
    r"|(?:[\w-]+ ){0,2}limit reached" + _STUB_TAIL +
    r"|claude ai usage limit reached" + _STUB_TAIL +
    r"|credit balance is too low" + _STUB_TAIL +
    r"|invalid api key" + _STUB_TAIL +
    r"|overloaded(?:_error)?\.?"
    r")\s*\Z",
    re.IGNORECASE,
)
# Stubs in a row mean the backend is rate-limited; every further run would abstain.
_MAX_CONSECUTIVE_STUBS = 3
_STUB_ERROR_PREFIX = "claude returned a usage-limit/overload stub"
_WARNED: set[str] = set()


class ClaudeCodeAgentRunner:
    """Invoke ``claude -p`` (OS-sandboxed) and parse the resulting stream-json."""

    # The skill_select verdict reads ``Skill`` tool calls, which only this backend emits.
    supports_skill_routing = True

    def __init__(
        self,
        *,
        append_prompt_file: Optional[Path] = None,
        model: str = "sonnet",
        timeout_seconds: int = DEFAULT_CLAUDE_TIMEOUT_SECONDS,
        allowed_tools: Optional[list[str]] = None,
        tools: Optional[list[str]] = None,
        claude_command: str = "claude",
        cost_ledger: CostLedger = COST_LEDGER,
        require_sandbox: bool = True,
    ) -> None:
        # ``tools`` limits which built-in tools exist (``--tools``) and pre-approves
        # them. ``allowed_tools`` is only a permission allowlist, which
        # --permission-mode bypassPermissions makes moot: every default tool stays
        # available unless ``tools`` is given.
        self.tools = list(tools) if tools is not None else None
        self._consecutive_stubs = 0
        # The installer owns ``append_prompt_file``; ``claude`` reads it via
        # --append-system-prompt-file each run, so re-installing a new candidate
        # is picked up without reconstructing the runner. Resolve to absolute:
        # ``claude`` runs with cwd=fixture_dir, so a relative path (the default
        # output/<...> tree is relative) would be resolved under the fixture and
        # silently not found, abstaining every task.
        self.append_prompt_file = (
            Path(append_prompt_file).resolve() if append_prompt_file is not None else None
        )
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.allowed_tools = allowed_tools or list(_DEFAULT_ALLOWED_TOOLS)
        self.claude_command = claude_command
        self.cost_ledger = cost_ledger
        self.require_sandbox = require_sandbox

    def run(self, ctx: TaskRunContext) -> AgentRunResult:
        # A row the executor queued before the ceiling tripped must not
        # launch another paid agent run.
        pending = self.cost_ledger.abort_exception()
        if pending is not None:
            raise pending
        home = Path(tempfile.mkdtemp(prefix="cl_claude_home_"))
        try:
            (home / ".claude").mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                "HOME": str(home),
                "CLAUDE_CODE_OAUTH_TOKEN": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", ""),
                **ctx.extra_env,
            }
            # Candidate skill delivery: a fresh-HOME `claude -p` does NOT discover
            # personal ~/.claude/skills; skills are delivered as a plugin via
            # --plugin-dir (verified). Wrap ctx.skills_src in a
            # minimal plugin and enable the Skill tool so the agent can invoke it.
            allowed_tools = list(self.tools if self.tools is not None else self.allowed_tools)
            plugin_dir = self._stage_skill_plugin(home, ctx.skills_src)
            if plugin_dir is not None and "Skill" not in allowed_tools:
                allowed_tools.append("Skill")
            claude_argv = [
                self.claude_command, "-p", ctx.user_message,
                "--output-format", "stream-json", "--verbose",
                "--model", self.model,
                "--no-session-persistence",
                "--strict-mcp-config",
                "--permission-mode", "bypassPermissions",
                "--add-dir", str(ctx.fixture_dir),
                "--allowedTools", ",".join(allowed_tools),
            ]
            if self.tools is not None:
                claude_argv += ["--tools", ",".join(allowed_tools)]
            if plugin_dir is not None:
                claude_argv += ["--plugin-dir", str(plugin_dir)]
            if self.append_prompt_file is not None:
                claude_argv += ["--append-system-prompt-file", str(self.append_prompt_file)]
            argv = self._wrap_in_sandbox(
                claude_argv, write_roots=[Path(ctx.fixture_dir).resolve(), home.resolve()]
            )
            start = time.time()
            try:
                proc = subprocess.run(
                    argv, env=env, cwd=str(ctx.fixture_dir),
                    capture_output=True, text=True,
                    timeout=self.timeout_seconds, check=False,
                )
            except subprocess.TimeoutExpired:
                result = AgentRunResult(
                    tool_calls_seq=[], final_text_tail="",
                    duration_seconds=time.time() - start,
                    error=f"claude -p timed out after {self.timeout_seconds}s",
                )
            except FileNotFoundError as exc:
                result = AgentRunResult(
                    tool_calls_seq=[], final_text_tail="",
                    duration_seconds=time.time() - start,
                    error=f"claude command not found: {exc}",
                )
            else:
                try:
                    result = _parse_stream_json(
                        proc.stdout, duration_seconds=time.time() - start,
                        stderr_tail=proc.stderr[-500:],
                    )
                except Exception as exc:  # noqa: BLE001 — a billed run must still be metered
                    logger.warning("failed to parse claude stream-json: %s", exc, exc_info=True)
                    result = AgentRunResult(
                        tool_calls_seq=[], final_text_tail="",
                        duration_seconds=time.time() - start,
                        error=f"claude stream-json parse failed: {type(exc).__name__}: {exc}",
                    )
        finally:
            shutil.rmtree(home, ignore_errors=True)
        # Record + enforce the cost ceiling eagerly: Layer-1/convention scoring
        # makes no in-process LM call, so the BaseLM.__call__ guard would never
        # fire for an agent-cost overrun. Check + raise here instead.
        self.cost_ledger.record_agent_cost(
            result.agent_cost_usd, partial=result.agent_cost_partial
        )
        exc = self.cost_ledger.abort_exception()
        if exc is not None:
            raise exc
        self._track_stubs(result)
        return result

    def _track_stubs(self, result: AgentRunResult) -> None:
        if not (result.error or "").startswith(_STUB_ERROR_PREFIX):
            self._consecutive_stubs = 0
            return
        self._consecutive_stubs += 1
        logger.warning("claude -p abstained on a stub reply: %s", result.error)
        if self._consecutive_stubs >= _MAX_CONSECUTIVE_STUBS:
            raise AgentRateLimited(
                f"{self._consecutive_stubs} consecutive usage-limit/overload stub replies; "
                "the backend is rate-limited, so further runs would only abstain"
            )

    def _stage_skill_plugin(self, home: Path, skills_src: Optional[Path]) -> Optional[Path]:
        """Wrap a skill dir (a candidate skill or a multi-skill routing catalog)
        as a Claude Code plugin so a fresh-HOME ``claude -p`` discovers its skills
        via --plugin-dir.

        Returns the plugin dir (under HOME, a sandbox write-root), or None when
        no skill is being tested. The personal ``~/.claude/skills`` path is NOT
        discovered headlessly; a plugin (``.claude-plugin/plugin.json`` + a
        ``skills/`` tree) is. The skill is then invocable as
        ``cl-candidate:<skill_name>``.
        """
        if skills_src is None or not Path(skills_src).is_dir():
            return None
        plugin_dir = home / "_cl_candidate_plugin"
        (plugin_dir / ".claude-plugin").mkdir(parents=True, exist_ok=True)
        (plugin_dir / ".claude-plugin" / "plugin.json").write_text(
            json.dumps(
                {
                    "name": CANDIDATE_PLUGIN_NAME,
                    "description": "Skills staged for closed-loop evaluation.",
                    "version": "0.0.1",
                }
            )
            + "\n"
        )
        shutil.copytree(skills_src, plugin_dir / "skills", dirs_exist_ok=True)
        return plugin_dir

    def _wrap_in_sandbox(self, claude_argv: list[str], *, write_roots: list[Path]) -> list[str]:
        """Prepend an OS sandbox that denies writes outside ``write_roots`` + temp.

        Returns the argv to exec. Raises SandboxUnavailableError when no OS sandbox
        is available and ``require_sandbox`` is set — refusing to run an unconfined
        agent rather than silently escaping (the prior failure mode)."""
        # Through the shared wrapper rather than a second copy of the same
        # three-way branch: two implementations of "is confinement available"
        # would be free to drift apart, which is the failure this module's own
        # posture threading exists to prevent. The policy and the message stay
        # here, because refusing is this caller's choice, not the wrapper's.
        argv, sandboxed = wrap_argv(claude_argv, write_roots=write_roots, require=False)
        if sandboxed:
            return argv
        if self.require_sandbox:
            raise SandboxUnavailableError(
                "No OS filesystem sandbox available on this platform "
                f"({sys.platform}); refusing to run claude unconfined under "
                "bypassPermissions. Pass require_sandbox=False to override."
            )
        return claude_argv


def _warn_once(key: str, message: str, value: object) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    logger.warning(message, value)


def _warn_non_str_parent(value: object) -> None:
    _warn_once(
        "parent_tool_use_id",
        "non-string parent_tool_use_id=%r in claude stream-json; "
        "its tool calls are counted as the agent's own", value,
    )


def _price_model_usage(model_usage: dict) -> tuple[float | None, bool, dict[str, int]]:
    """Price a ``modelUsage`` map model by model.

    Returns ``(usd, partial, tokens)``: ``usd`` sums the entries that priced
    (``None`` when none did); ``partial`` means some entry was unreadable, or
    had tokens but no price, so ``usd`` is a lower bound; ``tokens`` sums every
    readable entry, priced or not, and is empty when no entry is readable.
    ``costUSD`` is never read.
    """
    usd: float | None = None
    partial = False
    readable = False
    tokens = UsageReading()
    for model, entry in model_usage.items():
        if not isinstance(entry, dict):
            partial = True
            continue
        reading = UsageReading.from_counts(
            input_tokens=entry.get("inputTokens"),
            output_tokens=entry.get("outputTokens"),
            cache_read_tokens=entry.get("cacheReadInputTokens"),
            cache_write_tokens=entry.get("cacheCreationInputTokens"),
        )
        if reading.invalid:
            partial = True
            continue
        readable = True
        tokens = tokens + reading
        priced = price_agent_tokens(model, reading)
        if priced is None:
            if reading.total() > 0:
                partial = True
            continue
        usd = (usd or 0.0) + priced
    if usd is not None and not math.isfinite(usd):
        usd = None
    return usd, partial and usd is not None, tokens.as_tokens() if readable else {}


def _parse_stream_json(
    stdout: str, *, duration_seconds: float, stderr_tail: str = ""
) -> AgentRunResult:
    """Parse ``claude -p --output-format stream-json`` events into an AgentRunResult.

    Events: ``system/init`` (model), ``assistant`` (content blocks incl. ``tool_use``),
    and ``result`` (total_cost_usd, usage, modelUsage, final text, is_error). An
    ``assistant`` event with a non-empty string ``parent_tool_use_id`` was forwarded
    from a subagent, so its tool calls go to ``nested_tool_calls``.

    A result's totals are cumulative, so the last result wins and none is summed;
    a later result without a non-empty ``modelUsage`` map keeps the earlier map, and
    ``is_error`` stays set once any result carries it. Cost resolves actual (finite,
    >0) → computed → uncaptured. With a non-empty ``modelUsage`` map, computed prices
    each billed model (subagents and side calls included) and never falls back to
    ``usage``, which covers the main loop only; an unreadable entry, or one with
    tokens but no price, keeps its siblings' dollars and marks the run partial, and
    if no entry prices the run is uncaptured. Without a map, the ``usage`` block is
    priced at the init model. A billed subscription run reports $0, so it is priced
    from tokens rather than silently counted free.

    A line that is not a JSON object, or an assistant event whose ``message``,
    ``content`` or content block has the wrong shape, is skipped. A ``usage`` block
    that is not an object is an unreadable unit: never priced, and unknown to the
    degraded check. A ``modelUsage`` value that is not an object is malformed: an
    earlier map is kept and the run marked partial; without one the run is
    uncaptured with no ``usage`` fallback.
    """
    tool_calls_seq: list[str] = []
    tool_calls_with_args: list[dict] = []
    nested_tool_calls: list[dict] = []
    final_text = ""
    last_total: object = None
    last_usage: object = None
    last_model_usage: dict | None = None
    model_usage_malformed = False
    model_name: Optional[str] = None
    err: Optional[str] = None
    saw_result = False

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if etype == "system" and ev.get("subtype") == "init":
            model_name = ev.get("model") or model_name
        elif etype == "assistant":
            parent = ev.get("parent_tool_use_id")
            if parent is not None and not isinstance(parent, str):
                _warn_non_str_parent(parent)
            nested_under = parent if isinstance(parent, str) and parent else None
            message = ev.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = block.get("name")
                    if name:
                        args = block.get("input")
                        call = {"name": str(name),
                                "arguments": args if isinstance(args, dict) else {}}
                        if nested_under is not None:
                            nested_tool_calls.append({**call, "parent": nested_under})
                        else:
                            tool_calls_seq.append(str(name))
                            tool_calls_with_args.append(call)
        elif etype == "result":
            saw_result = True
            final_text = str(ev.get("result") or "")
            last_total = ev.get("total_cost_usd")
            last_usage = ev.get("usage")
            model_usage = ev.get("modelUsage")
            if isinstance(model_usage, dict):
                if model_usage:
                    last_model_usage = model_usage
                    model_usage_malformed = False
            elif model_usage is not None:
                _warn_once("modelUsage", "malformed claude modelUsage=%r; ignored", model_usage)
                model_usage_malformed = True
            if ev.get("is_error"):
                err = f"claude result is_error: {final_text[:200]}"

    reading = UsageReading()
    tokens: dict = {}
    if saw_result:
        if last_usage is None or isinstance(last_usage, dict):
            u = last_usage or {}
            reading = UsageReading.from_counts(
                input_tokens=u.get("input_tokens"),
                output_tokens=u.get("output_tokens"),
                cache_read_tokens=u.get("cache_read_input_tokens"),
                cache_write_tokens=u.get("cache_creation_input_tokens"),
            )
        else:
            _warn_once("usage", "malformed claude usage=%r; that usage is left unpriced",
                       last_usage)
            reading = UsageReading(invalid=True)
        tokens = {} if reading.invalid else reading.as_tokens()

    if err is None and not saw_result:
        err = f"no result event in claude stream-json output (stderr: {stderr_tail[:200]})"
    # Degraded/empty completion (transport drop, interrupted run): a result event
    # that produced no tools, no text, and no tokens is not artifact-quality
    # evidence — abstain rather than score it as a (false) loss/pass. An invalid
    # counter is unknown rather than zero, so it cannot vouch for the run.
    if err is None and not tool_calls_seq and not final_text.strip() \
            and (reading.invalid or reading.total() == 0):
        err = "claude returned an empty/degraded result (no tools, text, or tokens)"
    # A usage-limit or overload reply is a normal-looking result with no tool calls;
    # scored as-is it fails every positive and passes every negative routing task.
    if err is None and not tool_calls_seq and _LIMIT_STUB_RE.search(final_text.strip()):
        err = f"{_STUB_ERROR_PREFIX}: {final_text.strip()[:120]}"

    observed_models: tuple[str, ...] = ()
    mu_usd: float | None = None
    mu_partial = False
    has_model_usage = last_model_usage is not None or model_usage_malformed
    if last_model_usage is not None:
        observed_models = tuple(sorted(str(k) for k in last_model_usage))
        mu_usd, mu_partial, tokens = _price_model_usage(last_model_usage)
        # Spend the malformed later map may have added is unknown, so the earlier
        # map's dollars are only a lower bound.
        mu_partial = mu_partial or (model_usage_malformed and mu_usd is not None)
    elif model_usage_malformed:
        tokens = {}

    reported_usd = read_usd(last_total)
    if reported_usd is INVALID:
        warn_invalid_usd("total_cost_usd", last_total)
    partial = False
    if isinstance(reported_usd, float) and reported_usd > 0:
        agent_cost, source = reported_usd, "actual"
    elif has_model_usage:
        agent_cost, partial = mu_usd, mu_partial
        source = "computed" if agent_cost is not None else "uncaptured"
    else:
        computed = price_agent_tokens(model_name, reading)
        agent_cost, source = (computed, "computed") if computed is not None else (None, "uncaptured")

    return AgentRunResult(
        tool_calls_seq=tool_calls_seq,
        final_text_tail=final_text[-4096:],
        duration_seconds=duration_seconds,
        model_name=model_name,
        error=err,
        tool_calls_with_args=tool_calls_with_args,
        agent_cost_usd=agent_cost,
        agent_cost_source=source,  # type: ignore[arg-type]
        agent_cost_partial=partial,
        agent_tokens=tokens,
        full_text=final_text,
        nested_tool_calls=nested_tool_calls,
        observed_models=observed_models,
    )
