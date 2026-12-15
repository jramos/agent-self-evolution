"""Every ``dspy.LM`` site outside the provider routes its kwargs through
``reasoning_safe_lm_kwargs``, so a reasoning model resolved for any role is
built with sampling parameters it accepts."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

_EXEMPT = {"evolution/core/hermes_provider.py"}


def _dspy_lm_calls():
    for path in sorted((REPO / "evolution").rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "LM" and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "dspy" and rel not in _EXEMPT):
                yield rel, node


def _helper_call(node) -> ast.Call | None:
    """The site's ``**reasoning_safe_lm_kwargs(...)`` call, when every
    ``**`` spread is either ``*.lm_kwargs`` or exactly one helper call."""
    helpers = []
    for k in node.keywords:
        if k.arg is not None:
            return None
        if isinstance(k.value, ast.Attribute) and k.value.attr == "lm_kwargs":
            continue
        if isinstance(k.value, ast.Call) and getattr(k.value.func, "id", None) == "reasoning_safe_lm_kwargs":
            helpers.append(k.value)
            continue
        return None
    return helpers[0] if len(helpers) == 1 else None


def _role_kwargs(call: ast.Call) -> dict[str, str]:
    return {k.arg: ast.unparse(k.value) for k in call.keywords}


def _site_signature(node) -> tuple[str, dict[str, str]] | None:
    helper = _helper_call(node)
    if helper is None or not node.args or not helper.args:
        return None
    if ast.dump(helper.args[0]) != ast.dump(node.args[0]):
        return None
    return ast.unparse(node.args[0]), _role_kwargs(helper)


_JUDGE = {"temperature": "0.0", "max_tokens": "4000", "request_timeout": "60", "num_retries": "5"}
_DATASET = {"temperature": "0.7", "max_tokens": "16000", "request_timeout": "120", "num_retries": "5"}
_PROPOSER = {"temperature": "0.7", "max_tokens": "PROPOSER_MAX_TOKENS"}
_EXPECTED_ROLE_KWARGS = {
    "evolution/core/fitness.py": [_JUDGE],
    "evolution/tools/tool_judge.py": [_JUDGE],
    "evolution/prompts/prompt_judge.py": [{**_JUDGE, "max_tokens": "1000"}],
    "evolution/core/dataset_builder.py": [_DATASET, _DATASET],
    "evolution/code/evolve_code.py": [{"temperature": "0.7", "max_tokens": "32000"}],
    "evolution/code/campaign.py": [_PROPOSER],
    "evolution/code/audit_gaming.py": [_PROPOSER, _PROPOSER],
    "evolution/code/swebench/campaign.py": [_PROPOSER],
    "evolution/monitor/attempt.py": [_PROPOSER],
}


def test_every_dspy_lm_site_routes_its_kwargs_through_the_helper():
    sites = list(_dspy_lm_calls())
    assert len(sites) == 11
    assert [f"{rel}:{n.lineno}" for rel, n in sites if _site_signature(n) is None] == []


def test_each_site_keeps_its_role_kwargs():
    got: dict[str, list[dict[str, str]]] = {}
    for rel, n in _dspy_lm_calls():
        got.setdefault(rel, []).append(_site_signature(n)[1])
    assert got == _EXPECTED_ROLE_KWARGS


def test_importer_relevance_sites_keep_their_role_kwargs():
    for rel in ("evolution/core/external_importers.py", "evolution/tools/session_mining.py"):
        calls = [n for n in ast.walk(ast.parse((REPO / rel).read_text()))
                 if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "instantiate_lm"]
        assert [_role_kwargs(c) for c in calls] == [{"temperature": "0.0", "max_tokens": "2000"}], rel
