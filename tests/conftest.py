"""Project-wide pytest fixtures.

Many tests construct ``EvolutionConfig()`` and patch ``dspy.LM`` upstream
to avoid real network calls. With Hermes-aware LM resolution, the
resolver runs *before* ``dspy.LM`` at every construction site, so a CI
runner with no Hermes-home ``config.yaml`` and no provider env vars hits
``HermesProviderError`` before the patched ``dspy.LM`` ever sees the
mock.

These autouse fixtures:

1. Seeds a fake ``OPENAI_API_KEY`` for the test session so the resolver
   finds *something* and returns a deterministic ``ResolvedLM``.
2. Stubs the auth-check preflight to a no-op so existing tests that
   patch ``dspy.LM`` upstream don't accidentally make real
   ``litellm.completion`` calls during preflight (preflight bypasses
   dspy by design).
3. Blocks live LM calls (see ``_block_live_lm_calls``).
4. Isolates the Hermes home (see ``_isolate_hermes_env``).
5. Isolates the process-wide cost ledger (see ``_isolate_cost_ledger``).
6. Gives every rich console a fixed, colourless, non-terminal view (see
   ``_console_without_terminal``).

Tests that explicitly need the no-credentials path or want to exercise
preflight clear env vars / patch preflight in their own fixtures.

The fake key is never sent anywhere because every test that exercises
the LM construction path patches ``dspy.LM``, and preflight is stubbed
out below.
"""

from __future__ import annotations

import errno
import os
import threading
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path

# Rich fixes a console's width, height and colour when the Console is built, and
# the CLI modules build theirs at import, so the developer's terminal settings
# must go before any test module imports them. TTY_COMPATIBLE needs rich >= 14;
# on 13 a `pytest -s` run in a real terminal can still colour.
for _var in ("COLUMNS", "LINES", "FORCE_COLOR"):
    os.environ.pop(_var, None)
os.environ["TTY_COMPATIBLE"] = "0"

import litellm
import pytest

import evolution.core.hermes_home as _hermes_home_mod
import evolution.core.lm_timing_callback as _ltc
from evolution.core import auth_check

_REAL_PREFLIGHT = auth_check.preflight

_SYNC_LM_APIS = (
    "completion", "text_completion", "responses", "embedding", "completion_with_retries",
)
_ASYNC_LM_APIS = (
    "acompletion", "atext_completion", "aresponses", "aembedding", "acompletion_with_retries",
)

_ORIGINAL_LM_APIS = {
    name: getattr(litellm, name)
    for name in (*_SYNC_LM_APIS, *_ASYNC_LM_APIS)
    if hasattr(litellm, name)
}

_REPO_ROOT = Path(__file__).resolve().parent.parent


class LiveLMCallBlocked(RuntimeError):
    """Raised in place of a live litellm network call during tests."""


@pytest.fixture(autouse=True)
def _stub_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure the Hermes resolver always finds a credential during tests.

    Tests that need the no-credentials path override this by clearing
    env vars and pinning a fresh ``hermes_home`` (see
    ``tests/core/test_hermes_provider.py::hermes_home``).
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-pytest-key-never-sent")


@pytest.fixture(autouse=True)
def _stub_auth_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """No-op the auth-check preflight by default. Preflight bypasses
    dspy.LM (calling litellm.completion directly), so it's not covered
    by tests that patch dspy.LM upstream — leaving it un-stubbed would
    have integration tests trying to hit api.openai.com with the fake
    key and failing with whatever the real endpoint returns.

    Patches both the source module and every call-site binding (the
    evolve modules import preflight as ``_preflight_lm_credentials`` at
    module top, so patching the source alone wouldn't reach them).

    Tests in ``tests/skills/test_evolve_skill_auth.py`` explicitly want
    to exercise preflight; they apply their own ``patch(...)`` which
    overrides this no-op for the test's scope.
    """
    noop = lambda lms, **kwargs: None  # noqa: E731
    monkeypatch.setattr("evolution.core.auth_check.preflight", noop)
    # Call-site bindings — silently skip if the module isn't imported.
    for module_path in (
        "evolution.skills.evolve_skill._preflight_lm_credentials",
        "evolution.tools.evolve_tool._preflight_lm_credentials",
    ):
        monkeypatch.setattr(module_path, noop, raising=False)


def _call_site() -> str:
    for frame in reversed(traceback.extract_stack()):
        if frame.filename == __file__:
            continue
        try:
            rel = Path(frame.filename).resolve().relative_to(_REPO_ROOT)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] in ("evolution", "tests"):
            return f"{rel.as_posix()}:{frame.lineno} in {frame.name}"
    return "<unknown>"


@pytest.fixture(autouse=True)
def _block_live_lm_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Block every litellm network API and fail the test at teardown if one was called.

    A blocked call raises at once, but product code (CLI runners, dspy's
    evaluator) may catch and swallow that exception, so the teardown audit is
    what makes a leak fail instead of silently retrying or spending on the
    developer's credentials. dspy resolves ``litellm.<fn>`` at call time, so
    patching the module covers it; ``auth_check.preflight`` binds its defaults
    at import, so those are replaced too.
    """
    attempts: list[str] = []
    lock = threading.Lock()

    def record(name: str, args: tuple, kwargs: dict) -> LiveLMCallBlocked:
        model = kwargs.get("model", args[0] if args else None)
        entry = f"litellm.{name}(model={model!r}) at {_call_site()}"
        with lock:
            attempts.append(entry)
        return LiveLMCallBlocked(f"test attempted a live litellm.{name} call")

    def sync_blocker(name: str):
        def blocked(*args, **kwargs):
            raise record(name, args, kwargs)
        return blocked

    def async_blocker(name: str):
        async def blocked(*args, **kwargs):
            raise record(name, args, kwargs)
        return blocked

    blockers = {name: sync_blocker(name) for name in _SYNC_LM_APIS}
    blockers.update({name: async_blocker(name) for name in _ASYNC_LM_APIS})
    for name, blocker in blockers.items():
        monkeypatch.setattr(litellm, name, blocker, raising=False)
    assert {"completion_fn", "responses_fn"} <= set(_REAL_PREFLIGHT.__kwdefaults__ or {})
    monkeypatch.setitem(_REAL_PREFLIGHT.__kwdefaults__, "completion_fn", blockers["completion"])
    monkeypatch.setitem(_REAL_PREFLIGHT.__kwdefaults__, "responses_fn", blockers["responses"])

    yield attempts

    if attempts:
        pytest.fail(
            "live LM call attempted (mock the LM seam instead): " + "; ".join(attempts),
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _isolate_hermes_env(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Clear ``HERMES_HOME``, point ``HOME`` at a fresh decoy outside
    ``tmp_path``, so tests that list ``tmp_path`` don't see it, and reset the
    resolver's once-per-process log state, so no test resolves the developer's
    real Hermes home. Named apart from the importer suites'
    ``_isolate_hermes_home`` pins, which a same-named fixture would shadow.
    """
    decoy = tmp_path_factory.mktemp("hermes_decoy_home")
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("HOME", str(decoy))
    monkeypatch.setattr(_hermes_home_mod, "_resolution_logged", False)
    monkeypatch.setattr(_hermes_home_mod, "_last_resolution", None)
    monkeypatch.setattr(_hermes_home_mod, "_blank_env_warned", False)
    monkeypatch.setattr(_hermes_home_mod, "_unreadable_warned", False)
    return decoy


def _no_terminal(fd: int = 1) -> os.terminal_size:
    raise OSError(errno.ENOTTY, "tests run without a terminal")


@pytest.fixture(autouse=True)
def _console_without_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Size every rich console at 80 columns unless the test sets ``COLUMNS``,
    including under ``pytest -s`` in a real terminal. Pinning ``COLUMNS=80``
    instead would freeze any console first built inside a test at 80.
    """
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("LINES", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("TTY_COMPATIBLE", "0")
    monkeypatch.setattr(os, "get_terminal_size", _no_terminal)


@pytest.fixture(autouse=True)
def _isolate_cost_ledger(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start and end every test with a reset ``COST_LEDGER``, cost recording
    off, and litellm's callback lists restored. A CLI test arms a ceiling, an
    unpriced-model policy and the callbacks process-wide; left in place they
    abort or skew an unrelated later test.
    """
    _ltc.COST_LEDGER.reset()
    monkeypatch.setattr(_ltc, "_COST_RECORDING", False)
    monkeypatch.setattr(litellm, "success_callback", list(litellm.success_callback or []))
    monkeypatch.setattr(litellm, "failure_callback", list(litellm.failure_callback or []))
    yield
    _ltc.COST_LEDGER.reset()


@pytest.fixture(scope="session", autouse=True)
def _repo_holdout_ledger_untouched() -> Iterator[None]:
    ledger = _REPO_ROOT / "output" / "holdout_looks.jsonl"

    def snapshot():
        try:
            st = os.stat(ledger)
        except FileNotFoundError:
            return None
        return (st.st_size, st.st_mtime_ns)

    before = snapshot()
    yield
    assert snapshot() == before, (
        "a test appended to the repo's real output/holdout_looks.jsonl; "
        "run it under tmp_path"
    )


@pytest.fixture
def set_umask() -> Iterator[Callable[[int], None]]:
    original = os.umask(0o022)
    os.umask(original)

    def _set(mask: int) -> None:
        os.umask(mask)

    try:
        yield _set
    finally:
        os.umask(original)
