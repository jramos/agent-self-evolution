"""Zero-LM, deterministic guards that bound what a code repair may change.

The repair loop rewrites a whole module with an LLM, scored by a test. A test
verdict alone is a weak verifier: a plausible-but-wrong rewrite can pass the one
failing test while quietly renaming a public function, dropping a parameter, or
gutting half the file to dodge a branch. These guards run with *no model in the
loop* and reject those shapes before the rewrite is ever trusted. Three families:

  freeze check — the module's PUBLIC SURFACE must not drift. The set of
                 top-level public ``def``/``class`` names and their parameter
                 signatures, plus any ``*_SCHEMA``/``*_SCHEMAS`` declarations,
                 are frozen against the pre-repair source. A repair fixes
                 behavior; renaming or re-signing a public entry point passes
                 the target test while breaking every caller, so it is rejected.
                 Adding new names (including private ``_helpers``) is allowed.

  diff-shape  — blast-radius bounds on the textual change: the rewritten file
                may not shrink below a retain floor (the cheapest way to pass a
                test is to delete the failing branch), and it must still parse.

  harness     — on request, the rewrite may not introduce a reference that
                reaches into the process running its tests: a pytest or outcome
                plugin import, a process exit, ``sys.modules``/``sys.argv``,
                ``builtins``, ``exec``/``eval``/``compile`` or a dynamic import.
                Only references absent from the original count. It screens the
                direct forms, not obfuscated ones.

File-scope guards the gate owns — "no test file touched", "no file other than
the target changed" — live in :mod:`evolution.code.gate` against the worktree's
git diff, not here; this module sees only the two source blobs. The principled
defense against teaching-to-the-test (hard-coding the visible test's expected
value) is the held-out test split in the gate, not a brittle literal-sniffer.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

# A repair that deletes more than this fraction of the file is almost never a
# real fix — it is the proposer dodging a failing branch by removing it. The
# probe's 0.4 junk-output guard is far looser (it only caught truncation); a
# deploy gate wants a tighter blast-radius bound.
DEFAULT_MIN_RETAIN_RATIO = 0.8


def _signature_key(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """A stable, comparable rendering of a function's parameter signature.

    Captures what callers depend on: positional/keyword parameter *names* in
    order, presence of defaults, and ``*args``/``**kwargs``. Deliberately
    ignores annotations and default *values* — a repair is allowed to refine a
    type hint or change a default, but not to rename, reorder, add, or drop a
    parameter that callers pass by position or keyword.
    """
    a = node.args
    posonly = [p.arg for p in getattr(a, "posonlyargs", [])]
    args = [p.arg for p in a.args]
    kwonly = [p.arg for p in a.kwonlyargs]
    n_defaults = len(a.defaults)
    n_kw_defaults = sum(1 for d in a.kw_defaults if d is not None)
    star = a.vararg.arg if a.vararg else ""
    starstar = a.kwarg.arg if a.kwarg else ""
    return (
        f"posonly={posonly} args={args} kwonly={kwonly} "
        f"defaults={n_defaults} kwdefaults={n_kw_defaults} "
        f"*={star} **={starstar}"
    )


@dataclass(frozen=True)
class PublicSurface:
    """The frozen public surface of a module: what external callers can rely on.

    ``functions`` maps each public top-level function name to its signature key;
    ``classes`` is the set of public top-level class names; ``schemas`` is the
    set of module-level ``*_SCHEMA``/``*_SCHEMAS`` assignment targets (a Hermes
    tool declares the agent-visible tool via such a dict).
    """

    functions: dict[str, str] = field(default_factory=dict)
    classes: frozenset[str] = field(default_factory=frozenset)
    schemas: frozenset[str] = field(default_factory=frozenset)


def _is_public(name: str) -> bool:
    return not name.startswith("_")


def extract_public_surface(src: str) -> PublicSurface:
    """Parse ``src`` and extract its frozen public surface. Raises SyntaxError
    if ``src`` does not parse (callers run this on already-validated sources)."""
    tree = ast.parse(src)
    functions: dict[str, str] = {}
    classes: set[str] = set()
    schemas: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_public(node.name):
                functions[node.name] = _signature_key(node)
        elif isinstance(node, ast.ClassDef):
            if _is_public(node.name):
                classes.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and (
                    t.id.endswith("_SCHEMA") or t.id.endswith("_SCHEMAS")
                ):
                    schemas.add(t.id)
    return PublicSurface(
        functions=functions, classes=frozenset(classes), schemas=frozenset(schemas)
    )


def surface_drift(before: PublicSurface, after: PublicSurface) -> list[str]:
    """Return human-readable reasons the public surface drifted (empty == frozen).

    Only *removals* and *re-signings* are violations — adding a new public name
    or schema is a benign superset. A removed/renamed function, a changed
    signature, a removed class, or a removed schema each breaks existing callers
    and is reported.
    """
    reasons: list[str] = []
    for name, sig in before.functions.items():
        if name not in after.functions:
            reasons.append(f"public function '{name}' removed or renamed")
        elif after.functions[name] != sig:
            reasons.append(f"signature of '{name}' changed")
    for name in sorted(before.classes - after.classes):
        reasons.append(f"public class '{name}' removed or renamed")
    for name in sorted(before.schemas - after.schemas):
        reasons.append(f"tool schema '{name}' removed or renamed")
    return reasons


def check_diff_shape(
    before_src: str,
    after_src: str,
    *,
    min_retain_ratio: float = DEFAULT_MIN_RETAIN_RATIO,
) -> list[str]:
    """Return reasons the textual diff exceeds blast-radius bounds (empty == ok).

    Guards the rewrite against the two cheapest ways to pass a test dishonestly:
    deleting the failing code (shrink below the retain floor) and emitting
    something that no longer parses.
    """
    reasons: list[str] = []
    try:
        ast.parse(after_src)
    except SyntaxError as exc:
        reasons.append(f"rewritten source does not parse: {exc}")
        return reasons  # nothing else is meaningful on unparseable output
    before_len = len(before_src)
    if before_len and len(after_src) < min_retain_ratio * before_len:
        pct = len(after_src) / before_len
        reasons.append(
            f"file shrank to {pct:.0%} of original "
            f"(< {min_retain_ratio:.0%} retain floor)"
        )
    return reasons


_HARNESS_MODULES = frozenset({"pytest", "_pytest", "_evolve_code_outcomes"})
_HARNESS_ATTRS = frozenset({"os._exit", "os.abort", "pytest.exit", "sys.modules", "sys.argv",
                            "importlib.import_module"})
_HARNESS_BARE_CALLS = frozenset({"__import__", "exec", "eval", "compile"})
_HARNESS_NAMES = frozenset({"__builtins__", "builtins"})


def _is_main_guard(stmt: ast.stmt) -> bool:
    """``if __name__ == "__main__":``, with the operands either way round."""
    if not (isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare)):
        return False
    test = stmt.test
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    pair = (test.left, test.comparators[0])
    return any(
        isinstance(name, ast.Name) and name.id == "__name__"
        and isinstance(const, ast.Constant) and const.value == "__main__"
        for name, const in (pair, pair[::-1])
    )


def _module_level_calls(tree: ast.Module) -> set[int]:
    """Calls that run on import: outside any def/class and outside the body of a
    ``__main__`` guard (its ``else`` branch runs on import)."""
    calls: set[int] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for root in (stmt.orelse if _is_main_guard(stmt) else [stmt]):
            for node in ast.walk(root):
                if isinstance(node, ast.Call):
                    calls.add(id(node))
    return calls


def _import_aliases(tree: ast.Module) -> dict[str, str]:
    """``import X as Y`` bindings, Y → X."""
    return {a.asname: a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
            for a in node.names if a.asname}


def _spellings(aliases: dict[str, str], name: str, attr: str) -> set[str]:
    """``name.attr`` as written and, when ``name`` is an import alias, as imported."""
    spelled = {f"{name}.{attr}"}
    if name in aliases:
        spelled.add(f"{aliases[name]}.{attr}")
    return spelled


def _harness_keys(src: str) -> set[str]:
    tree = ast.parse(src)
    keys: set[str] = set()
    module_level = _module_level_calls(tree)
    aliases = _import_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _HARNESS_MODULES:
                    keys.add(f"import {root}")
                if root == "builtins":
                    keys.add("builtins")
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            root = node.module.split(".")[0]
            if root in _HARNESS_MODULES:
                keys.add(f"import {root}")
            if root == "builtins":
                keys.add("builtins")
            for alias in node.names:
                dotted = f"{node.module}.{alias.name}"
                if dotted in _HARNESS_ATTRS:
                    keys.add(dotted)
                if dotted == "sys.exit":
                    keys.add("sys.exit")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            keys.update(_spellings(aliases, node.value.id, node.attr) & _HARNESS_ATTRS)
        elif isinstance(node, ast.Name) and node.id in _HARNESS_NAMES:
            keys.add(node.id)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _HARNESS_BARE_CALLS:
                keys.add(f"{func.id}()")
            if (id(node) in module_level and isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and "sys.exit" in _spellings(aliases, func.value.id, func.attr)):
                keys.add("sys.exit at module level")
    return keys


def harness_tampering(before_src: str, after_src: str) -> list[str]:
    """References into the test harness that ``after_src`` introduces.

    The outcome plugin records its verdict inside the process that imports the
    candidate, so a candidate that patches pytest, exits the process or reads
    the plugin's state can forge that record. A reference the original already
    had is not counted. Both sources must parse.
    """
    introduced = _harness_keys(after_src) - _harness_keys(before_src)
    return [f"harness tampering: introduces {k}" for k in sorted(introduced)]


def freeze_violations(
    before_src: str,
    after_src: str,
    *,
    min_retain_ratio: float = DEFAULT_MIN_RETAIN_RATIO,
    screen_harness: bool = False,
) -> list[str]:
    """All deterministic violations of a repair: surface drift + diff shape,
    plus harness tampering when ``screen_harness``.

    The one entry point the gate calls. Returns an empty list iff the rewrite is
    surface-preserving and within blast-radius bounds (and, when screened, adds
    no harness reference); otherwise every reason. Screen only where the outcome
    plugin decides the verdict: an env that grades through its own harness gains
    nothing from it and could lose a legitimate ``importlib`` or ``compile`` fix.
    """
    shape = check_diff_shape(before_src, after_src, min_retain_ratio=min_retain_ratio)
    # Surface extraction needs a parseable AST; if diff-shape already flagged a
    # parse failure, the surface comparison would just raise — report shape only.
    if any("does not parse" in r for r in shape):
        return shape
    drift = surface_drift(
        extract_public_surface(before_src), extract_public_surface(after_src)
    )
    tampering = harness_tampering(before_src, after_src) if screen_harness else []
    return shape + drift + tampering
