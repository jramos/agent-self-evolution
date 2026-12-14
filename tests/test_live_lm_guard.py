"""The conftest guard that keeps every test away from a live LM."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
import pkgutil
import threading
import types
import warnings
from collections.abc import Iterator

import dspy
import litellm
import pytest

import evolution
from evolution.core.hermes_provider import ResolvedLM
from tests.conftest import (
    _ASYNC_LM_APIS,
    _ORIGINAL_LM_APIS,
    _REAL_PREFLIGHT,
    LiveLMCallBlocked,
)


def _import_evolution_modules() -> tuple[list[types.ModuleType], list[str]]:
    """Import every ``evolution.*`` module; skip, and name, those missing an optional dependency."""
    modules: list[types.ModuleType] = []
    skipped: list[str] = []
    for info in pkgutil.walk_packages(evolution.__path__, prefix="evolution.", onerror=lambda _: None):
        try:
            modules.append(importlib.import_module(info.name))
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] == "evolution":
                raise
            skipped.append(f"{info.name} (needs {exc.name})")
    return modules, skipped


def _bound_values(module: types.ModuleType) -> Iterator[tuple[str, object]]:
    """Yield module globals, class attributes and every function's default values."""
    def defaults(where: str, obj: object) -> Iterator[tuple[str, object]]:
        func = obj.__func__ if isinstance(obj, (staticmethod, classmethod)) else obj
        if not inspect.isfunction(func):
            return
        for i, value in enumerate(func.__defaults__ or ()):
            yield f"{where} default #{i}", value
        if func is _REAL_PREFLIGHT:
            return
        for key, value in (func.__kwdefaults__ or {}).items():
            yield f"{where} default {key}", value

    for name, value in vars(module).items():
        where = f"{module.__name__}.{name}"
        yield where, value
        yield from defaults(where, value)
        if inspect.isclass(value) and value.__module__ == module.__name__:
            for attr, member in vars(value).items():
                yield f"{where}.{attr}", member
                yield from defaults(f"{where}.{attr}", member)


def _bound_litellm_apis(modules: list[types.ModuleType]) -> list[str]:
    targets = {id(fn) for fn in _ORIGINAL_LM_APIS.values()}
    targets |= {id(getattr(litellm, name)) for name in _ORIGINAL_LM_APIS}
    return sorted({where for m in modules for where, v in _bound_values(m) if id(v) in targets})


class TestLiveLMGuard:
    def test_litellm_entry_points_are_blocked(self, _block_live_lm_calls):
        for name in ("completion", "responses"):
            with pytest.raises(LiveLMCallBlocked):
                getattr(litellm, name)(model="openai/gpt-4.1-mini", messages=[], input="x")
        assert [a.split("(")[0] for a in _block_live_lm_calls] == [
            "litellm.completion", "litellm.responses",
        ]
        _block_live_lm_calls.clear()

    def test_dspy_lm_call_is_blocked(self, _block_live_lm_calls):
        lm = dspy.LM("openai/gpt-4.1-mini", cache=False, num_retries=0)
        with pytest.raises(Exception):
            lm("hello")
        assert [a.split(" at ")[0] for a in _block_live_lm_calls] == [
            "litellm.completion(model='openai/gpt-4.1-mini')",
        ]
        _block_live_lm_calls.clear()

    @pytest.mark.parametrize(
        "lm_kwargs, api", [({}, "completion"), ({"model_type": "responses"}, "responses")],
    )
    def test_bound_preflight_defaults_are_blocked(self, _block_live_lm_calls, lm_kwargs, api):
        lm = ResolvedLM(
            model="openai/gpt-4.1-mini",
            lm_kwargs={"api_key": "sk-fake", **lm_kwargs},
            source="test",
        )
        with pytest.raises(LiveLMCallBlocked):
            _REAL_PREFLIGHT([lm])
        assert [a.split("(")[0] for a in _block_live_lm_calls] == [f"litellm.{api}"]
        _block_live_lm_calls.clear()

    @pytest.mark.parametrize("api", _ASYNC_LM_APIS)
    def test_async_api_is_blocked(self, _block_live_lm_calls, api):
        with pytest.raises(LiveLMCallBlocked):
            asyncio.run(getattr(litellm, api)(model="openai/gpt-4.1-mini", messages=[]))
        assert [a.split(" at ")[0] for a in _block_live_lm_calls] == [
            f"litellm.{api}(model='openai/gpt-4.1-mini')",
        ]
        _block_live_lm_calls.clear()

    def test_calls_from_worker_threads_are_recorded(self, _block_live_lm_calls):
        def call():
            with contextlib.suppress(LiveLMCallBlocked):
                litellm.completion(model="openai/gpt-4.1-mini", messages=[])

        threads = [threading.Thread(target=call) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(_block_live_lm_calls) == 8
        _block_live_lm_calls.clear()

    def test_pricing_lookup_is_allowed(self):
        litellm.cost_per_token(model="gpt-4o-mini", prompt_tokens=1, completion_tokens=1)

    def test_no_module_binds_a_litellm_api(self):
        """A litellm API bound at import (a global, class attribute or default)
        would escape the module-level patch; only ``auth_check.preflight``'s
        defaults may, because the guard replaces them."""
        modules, skipped = _import_evolution_modules()
        if skipped:
            warnings.warn(f"not scanned (optional dependency missing): {skipped}", stacklevel=1)
        assert len(modules) > 50
        assert _bound_litellm_apis(modules) == []

    def test_scan_sees_a_bound_api(self):
        fake = types.ModuleType("fake_bound")
        fake.completion = _ORIGINAL_LM_APIS["completion"]

        class Holder:
            api = litellm.responses

        Holder.__module__ = fake.__name__
        fake.Holder = Holder
        fake.call = lambda fn=litellm.acompletion: fn
        assert _bound_litellm_apis([fake]) == [
            "fake_bound.Holder.api", "fake_bound.call default #0", "fake_bound.completion",
        ]
