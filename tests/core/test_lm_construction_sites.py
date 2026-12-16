"""Every in-process LM is built by ``instantiate_lm``, the one place that calls a
resolved provider's factory; Tier 4/5 proposers get theirs from
``build_proposer_lm``. The preflight (``auth_check.py``) is the one module that
calls litellm directly. A contract table pins every ``instantiate_lm`` and
proposer-helper call to its resolver and role arguments, compared as a sorted set,
so moving a call does not fail it. Dynamic access (``getattr``, ``importlib``) is
not detected."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

SEAM = "evolution/core/hermes_provider.py"
LM_NAMES = {"LM", "CodexLM", "NousLM", "_CodexLM", "_NousLM"}
LITELLM_FNS = {
    "completion", "acompletion", "responses", "aresponses", "text_completion", "atext_completion",
}
LITELLM_ALLOWED = {"evolution/core/auth_check.py"}
PINNED = {"instantiate_lm", "build_proposer_lm", "_priced_proposer_lm"}
SEAM_INVENTORY = [
    ("_CodexLM", "_resolve_codex_lm._factory"),
    ("_NousLM", "_maybe_resolve_nous_lm._factory"),
    ("dspy.LM", "instantiate_lm"),
    ("resolved.lm_factory", "instantiate_lm"),
]

_FUNCTION_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _link_parents(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child._parent = node  # type: ignore[attr-defined]


def _enclosing_functions(node: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Enclosing function definitions, innermost first."""
    out = []
    while (node := getattr(node, "_parent", None)) is not None:
        if isinstance(node, _FUNCTION_DEFS):
            out.append(node)
    return out


def _scope(node: ast.AST) -> str:
    return ".".join(f.name for f in reversed(_enclosing_functions(node))) or "<module>"


def _own_nodes(fn: ast.FunctionDef | ast.AsyncFunctionDef):
    """Nodes in ``fn``'s body, not descending into nested functions or classes."""
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (*_FUNCTION_DEFS, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _resolver(call: ast.Call) -> str | None:
    """What the call's first argument was last assigned from in its function,
    else the parameter it came in as."""
    if not call.args or not isinstance(call.args[0], ast.Name):
        return None
    fns = _enclosing_functions(call)
    if not fns:
        return None
    name, fn = call.args[0].id, fns[0]
    assigns = [
        n for n in _own_nodes(fn)
        if isinstance(n, ast.Assign) and n.lineno < call.lineno
        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
    ]
    if assigns:
        return ast.unparse(max(assigns, key=lambda n: n.lineno).value)
    params = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    return f"param:{name}" if name in {a.arg for a in params} else None


def scan(rel: str, src: str) -> tuple[list[str], list[tuple[str, str]], list[tuple]]:
    """(violations, seam constructions, pinned calls) for one module at ``rel``."""
    tree = ast.parse(src)
    _link_parents(tree)
    lm_aliases: set[str] = set()
    ll_modules, ll_fns = {"litellm"}, set()
    litellm_allowed = rel in LITELLM_ALLOWED
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            ll_modules |= {a.asname or "litellm" for a in node.names
                           if a.name.split(".")[0] == "litellm"}
        elif isinstance(node, ast.ImportFrom):
            from_litellm = (node.module or "").split(".")[0] == "litellm"
            for a in node.names:
                if a.name in LM_NAMES:
                    lm_aliases.add(a.asname or a.name)
                if from_litellm and a.name in LITELLM_FNS:
                    ll_fns.add(a.asname or a.name)
                    if not litellm_allowed:
                        violations.append(f"{rel}:{node.lineno} imports litellm.{a.name}")
                elif from_litellm:
                    ll_modules.add(a.asname or a.name)
    seam: list[tuple[str, str]] = []
    calls: list[tuple] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in LM_NAMES or name in lm_aliases or name == "lm_factory":
                if rel == SEAM:
                    seam.append((ast.unparse(func), _scope(node)))
                else:
                    violations.append(f"{rel}:{node.lineno} {ast.unparse(func)}(")
            if name in PINNED:
                kwargs = tuple(sorted((k.arg or "**", ast.unparse(k.value))
                                      for k in node.keywords))
                calls.append((rel, name, _scope(node), _resolver(node), kwargs))
            if isinstance(func, ast.Name) and func.id in ll_fns and not litellm_allowed:
                violations.append(f"{rel}:{node.lineno} {func.id}(")
        # Not only calls: a bare reference (a default argument, a stored callable) counts.
        if (isinstance(node, ast.Attribute) and node.attr in LITELLM_FNS
                and _root_name(node.value) in ll_modules and not litellm_allowed):
            violations.append(f"{rel}:{node.lineno} {ast.unparse(node)}")
    return violations, seam, calls


def _scan_tree() -> tuple[list[str], list[tuple[str, str]], list[tuple]]:
    violations: list[str] = []
    seam: list[tuple[str, str]] = []
    calls: list[tuple] = []
    for path in sorted((REPO / "evolution").rglob("*.py")):
        v, s, c = scan(path.relative_to(REPO).as_posix(), path.read_text())
        violations += v
        seam += s
        calls += c
    return violations, sorted(seam), sorted(calls)


def test_no_lm_constructed_or_called_outside_the_seam():
    assert _scan_tree()[0] == []


def test_seam_file_construction_inventory_is_exact():
    assert _scan_tree()[1] == SEAM_INVENTORY


_OUT = "evolution/x.py"
_BYPASSES = {
    "dspy.LM": "import dspy\nlm = dspy.LM('m')\n",
    "aliased LM import": "from dspy import LM as L\nlm = L('m')\n",
    "dspy.clients.lm.LM": "import dspy\nlm = dspy.clients.lm.LM('m')\n",
    "CodexLM": (
        "from evolution.core.codex_lm import CodexLM\n"
        "lm = CodexLM(model='m', access_token='t')\n"
    ),
    "direct factory call": "lm = rlm.lm_factory()\n",
    "litellm.completion": "import litellm\nlitellm.completion(model='m', messages=[])\n",
    "litellm.responses default": "import litellm\ndef f(fn=litellm.responses):\n    pass\n",
    "aliased litellm module": "import litellm as ll\nll.completion(model='m', messages=[])\n",
    "aliased litellm function": "from litellm import completion as call\ncall(model='m')\n",
    "litellm submodule import": "from litellm.main import acompletion\n",
    "aliased litellm submodule": "import litellm.main as m\nm.completion(model='m')\n",
    "litellm submodule attribute": "import litellm\nlitellm.main.completion(model='m')\n",
    "litellm submodule from-import": "from litellm import main\nmain.completion(model='m')\n",
}
_SEAM_BYPASSES = {
    "second CodexLM in the seam": (
        "def helper():\n    return _CodexLM(model='m', access_token='t')\n"
    ),
    "second dspy.LM in the seam": "import dspy\ndef other(r):\n    return dspy.LM(r.model)\n",
}
_ALLOWED = {
    "instantiate_lm": "lm = instantiate_lm(rlm, temperature=0.0)\n",
    "subclass": "import dspy\nclass X(dspy.LM):\n    pass\n",
    "completion_cost": "import litellm\nlitellm.completion_cost(completion_response=r)\n",
}


@pytest.mark.parametrize("src", list(_BYPASSES.values()), ids=list(_BYPASSES))
def test_scanner_flags_each_bypass(src: str):
    assert scan(_OUT, src)[0]


@pytest.mark.parametrize("src", list(_SEAM_BYPASSES.values()), ids=list(_SEAM_BYPASSES))
def test_scanner_flags_an_extra_construction_in_the_seam(src: str):
    assert any(entry not in SEAM_INVENTORY for entry in scan(SEAM, src)[1])


@pytest.mark.parametrize("src", list(_ALLOWED.values()), ids=list(_ALLOWED))
def test_scanner_allows_the_seam_call_a_subclass_and_pricing(src: str):
    assert scan(_OUT, src)[0] == []


def _only_call(src: str) -> tuple:
    (call,) = scan(_OUT, src)[2]
    return call


def test_resolver_prefers_a_reassignment_over_the_parameter():
    src = (
        "def f(rlm):\n"
        "    rlm = resolve_default_lm(role='judge')\n"
        "    return instantiate_lm(rlm)\n"
    )
    assert _only_call(src)[3] == "resolve_default_lm(role='judge')"


def test_resolver_ignores_assignments_in_nested_functions():
    src = (
        "def f():\n"
        "    rlm = resolve_default_lm(role='judge')\n"
        "    def g():\n"
        "        rlm = other()\n"
        "        return rlm\n"
        "    return instantiate_lm(rlm)\n"
    )
    assert _only_call(src)[3] == "resolve_default_lm(role='judge')"


def test_a_keyword_spread_is_recorded_in_the_contract():
    src = "def f(rlm, **kw):\n    return instantiate_lm(rlm, temperature=0.0, **kw)\n"
    assert _only_call(src)[4] == (("**", "kw"), ("temperature", "0.0"))


_JUDGE = (
    ("max_tokens", "4000"), ("num_retries", "5"), ("request_timeout", "60"), ("temperature", "0.0"),
)
_DATASET = (
    ("max_tokens", "16000"), ("num_retries", "5"), ("request_timeout", "120"),
    ("temperature", "0.7"),
)
_REFLECTION = (
    ("cache", "False"), ("max_tokens", "core_config.REFLECTION_MAX_TOKENS"), ("num_retries", "2"),
    ("request_timeout", "300"), ("temperature", "1.0"),
)
_EVAL = (("num_retries", "5"), ("request_timeout", "60"))
_RELEVANCE = (("max_tokens", "2000"), ("temperature", "0.0"))
_OPTIMIZER = "resolve_default_lm(role='optimizer', explicit_model=proposer_model)"
_PROPOSER = (
    ("allow_unpriced", "allow_unpriced_models"), ("ceiling_usd", "max_cost_usd"),
    ("max_tokens", "PROPOSER_MAX_TOKENS"),
)
_EVAL_LM = "resolve_default_lm(role='eval', explicit_model=eval_model)"
_REFLECTION_LM = (
    "resolve_default_lm(role='reflection', explicit_model=reflection_model or optimizer_model)"
)
_RELEVANCE_LM = "resolve_default_lm(role='judge', explicit_model=self.model)"
_AUDIT_LM = "resolve_default_lm(role='optimizer')"

EXPECTED_CALLS = sorted([
    ("evolution/code/audit_gaming.py", "build_proposer_lm", "_priced_proposer_lm", "param:rlm",
     (("allow_unpriced", "False"), ("ceiling_usd", "max_cost"),
      ("max_tokens", "PROPOSER_MAX_TOKENS"))),
    ("evolution/code/audit_gaming.py", "_priced_proposer_lm", "adjudicate_main._adj",
     _AUDIT_LM, ()),
    ("evolution/code/audit_gaming.py", "_priced_proposer_lm", "main._run", _AUDIT_LM, ()),
    ("evolution/code/campaign.py", "build_proposer_lm", "run_campaign", _OPTIMIZER, _PROPOSER),
    ("evolution/code/evolve_code.py", "build_proposer_lm", "_resolve_proposer", _OPTIMIZER,
     (("allow_unpriced", "allow_unpriced"), ("ceiling_usd", "ceiling_usd"),
      ("max_tokens", "32000"))),
    ("evolution/code/repair.py", "instantiate_lm", "build_proposer_lm", "param:rlm",
     (("max_tokens", "max_tokens"), ("temperature", "0.7"))),
    ("evolution/code/swebench/campaign.py", "build_proposer_lm", "build_swebench_runner",
     _OPTIMIZER, _PROPOSER),
    ("evolution/core/auth_check.py", "instantiate_lm", "_probe_via_factory", "param:lm",
     (("cache", "False"), ("num_retries", "0"), ("request_timeout", "timeout"))),
    ("evolution/core/dataset_builder.py", "instantiate_lm", "generate",
     "self.config.get_lm('judge')", _DATASET),
    ("evolution/core/dataset_builder.py", "instantiate_lm", "_call_lm_for_bucket",
     "self.config.get_lm('judge')", _DATASET),
    ("evolution/core/external_importers.py", "instantiate_lm", "filter_and_score",
     _RELEVANCE_LM, _RELEVANCE),
    ("evolution/core/fitness.py", "instantiate_lm", "score", "self.config.get_lm('eval')", _JUDGE),
    ("evolution/monitor/attempt.py", "build_proposer_lm", "_build_runner", _OPTIMIZER, _PROPOSER),
    ("evolution/prompts/evolve_prompt_section.py", "instantiate_lm", "evolve_prompt_section",
     _EVAL_LM, (("num_retries", "3"), ("request_timeout", "120"), ("temperature", "0.0"))),
    ("evolution/prompts/evolve_prompt_section.py", "instantiate_lm", "evolve_prompt_section",
     _REFLECTION_LM, _REFLECTION),
    ("evolution/prompts/prompt_judge.py", "instantiate_lm", "score_with_feedback",
     "self.config.get_lm('eval')",
     (("max_tokens", "1000"), ("num_retries", "5"), ("request_timeout", "60"),
      ("temperature", "0.0"))),
    ("evolution/skills/evolve_skill.py", "instantiate_lm", "_default_gepa_runner",
     "resolve_default_lm(role='reflection', explicit_model=reflection_lm_model)", _REFLECTION),
    ("evolution/skills/evolve_skill.py", "instantiate_lm", "evolve", _EVAL_LM, _EVAL),
    ("evolution/tools/evolve_tool.py", "instantiate_lm", "evolve", _EVAL_LM, _EVAL),
    ("evolution/tools/evolve_tool.py", "instantiate_lm", "evolve", _REFLECTION_LM, _REFLECTION),
    ("evolution/tools/session_mining.py", "instantiate_lm", "filter_and_score",
     _RELEVANCE_LM, _RELEVANCE),
    ("evolution/tools/tool_judge.py", "instantiate_lm", "score", "self.config.get_lm('eval')",
     _JUDGE),
])


def test_every_lm_call_keeps_its_role_contract():
    assert _scan_tree()[2] == EXPECTED_CALLS
