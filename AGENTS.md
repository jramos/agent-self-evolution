# AGENTS.md

Project-specific context for AI coding assistants. Read this first when picking up the codebase. For deeper material, jump from the [Knowledge Base Index](docs/index.md).

## Table of contents

- [What this project is](#what-this-project-is) — `[meta:project-overview]`
- [Repo layout at a glance](#repo-layout-at-a-glance) — `[meta:dir-structure]`
- [How a run works (5-line summary)](#how-a-run-works-5-line-summary) — `[meta:flow]`
- [What lives where](#what-lives-where) — `[meta:component-map]`
- [Coding conventions](#coding-conventions) — `[meta:style]`
- [Testing](#testing) — `[meta:test-workflow]`
- [Running the framework locally](#running-the-framework-locally) — `[meta:local-dev]`
- [Output artifacts on disk](#output-artifacts-on-disk) — `[meta:on-disk-formats]`
- [Things that look weird but aren't](#things-that-look-weird-but-arent) — `[meta:gotchas]`
- [PR / commit conventions](#pr--commit-conventions) — `[meta:vcs]`
- [What's planned vs. what exists](#whats-planned-vs-what-exists) — `[meta:roadmap]`
- [When to consult which doc](#when-to-consult-which-doc) — `[meta:doc-routing]`

---

## What this project is

`[meta:project-overview]` Cross-ref: [docs/codebase_info.md](docs/codebase_info.md), [docs/architecture.md](docs/architecture.md), [README.md](README.md)

`agent-self-evolution` evolves three kinds of agent *text* artifacts via DSPy + GEPA (a reflective prompt optimizer) — and, on a separate path, repairs tool *code* (Tier 4) and triages repair candidates (Tier 5; see "What's planned vs. what exists"). The three text artifacts: **skill files** (`SKILL.md` bodies wrapped as `dspy.Module`), **tool descriptions** (the `description` field on tools in an MCP-shape manifest, or in Hermes-style `*_SCHEMA` Python files), and **system-prompt sections** (a named constant in Hermes `prompt_builder.py`, or a sentinel-delimited region of a Claude Code `CLAUDE.md`). The pipeline is API calls only — no GPU training. GEPA mutates the instruction text using execution-trace feedback, candidates are scored (an LLM-as-judge for skills/tools; a purely behavioral closed-loop verdict for prompt sections), and the winner clears a deploy gate on a held-out split before being accepted.

A separate **closed-loop validation** surface (`evolution/validation/`) runs a real agent — `hermes -z`, or `claude -p` for the Claude Code backend — through a JSONL task suite with baseline vs evolved artifacts spliced into the live install (or, for Claude, injected statelessly via `--append-system-prompt-file`), scores actual tool-call behavior, and compares with a two-condition decision rule. The harness ships as a standalone CLI, a reflection-LM feedback enricher during the GEPA loop, and a score channel that contributes to GEPA's minibatch acceptance (so behavioral wins can break judge ties on saturated baselines).

Framework-agnostic at the optimizer layer: any agent that emits `SKILL.md` files (Hermes Agent, Claude Code skills, custom local layouts) is supported via the `SkillSource` Protocol in `evolution/core/skill_sources.py`. Tool sources are pluggable via the `ToolSource` Protocol (`MCPManifestSource` for MCP-shape JSON, `HermesToolSource` for Python `*_SCHEMA` declarations resolved via AST). Prompt-section backends are pluggable via the `PromptBackend` strategy (`evolution/prompts/backend.py`, `build_backend`): `hermes` (AST-splice a `prompt_builder.py` constant + `hermes -z`) and `claude` (sentinel-region in a `CLAUDE.md` + `claude -p`, OS-sandboxed). The agnostic core (GEPA, `ClosedLoopValidator`, `score_task`) is unchanged across backends; a third backend is a factory branch + three adapter classes (`AgentRunner` / `PromptSource` / `ArtifactInstaller`).

For *why this differs from raw DSPy + GEPA* (the small-N selection layer, the paired-bootstrap deploy gate, the composite judge fitness) see [docs/framework_advantages.md](docs/framework_advantages.md).

All five tiers are implemented. Tiers 1-3 evolve artifact *text* via GEPA: skill files in `evolution/skills/`, tool descriptions in `evolution/tools/`, system-prompt sections in `evolution/prompts/` (Hermes + Claude Code backends). **Tier 4** (`evolution/code/`) repairs tool *code* from a failing test — harvest a real bug → throwaway git worktree → iterative repair → executable-oracle + surface-freeze gate. **Tier 5** (`evolution/monitor/`) is a propose-only triage sentinel that scans a repo's git stream for repair candidates (never auto-evolves or opens a PR). See `PLAN.md` for each phase's "Deviations from plan" subsection.

## Repo layout at a glance

`[meta:dir-structure]`

```
agent-self-evolution/
├── evolution/           # the package (only thing installed into the venv)
│   ├── core/            # framework-agnostic infrastructure
│   ├── skills/          # Tier 1 — skill-file evolution
│   ├── tools/           # Tier 2 — tool-description evolution
│   ├── validation/      # closed-loop validation against a real agent (hermes -z / claude -p)
│   ├── prompts/         # Tier 3 — system-prompt-section evolution (Hermes + Claude backends)
│   ├── code/            # Tier 4 — tool-code repair (harvest/worktree/repair/gate)
│   └── monitor/         # Tier 5 — propose-only triage sentinel (scan/queue/attempt)
├── tests/
│   ├── core/            # mirrors evolution/core/
│   ├── skills/          # mirrors evolution/skills/
│   ├── tools/           # mirrors evolution/tools/
│   └── validation/      # mirrors evolution/validation/
├── datasets/
│   ├── skills/<name>/   # train.jsonl, val.jsonl, holdout.jsonl (+ mined_split.json from sessiondb)
│   └── tools/<name>/    # sessiondb only: train/val/holdout.jsonl + mined_split.json (synthetic tool data isn't saved)
├── output/<artifact>/<ts>/  # per-run artifacts (git-ignored)
├── reports/             # validation PDFs + reports/<phase>_prose.yaml
├── examples/            # copy-paste config artifacts (e.g. hermes_tools_evolution_metadata.json sidecar)
├── assets/              # logo PNGs used by the report (e.g. dna.png)
├── docs/                # the knowledge base — start at docs/index.md
├── generate_report.py   # renderer: --run output/<skill>/<ts>/ --prose reports/<phase>_prose.yaml --out reports/<phase>_validation_report.pdf
├── PLAN.md              # full roadmap
├── README.md            # quick start
└── AGENTS.md            # you are here
```

The `evolution/<tier>/` directories form **a clean layering**: `evolution/core/` has no imports from any tier package. Tier packages may import from core but never from each other.

## How a run works (5-line summary)

`[meta:flow]` Full mermaid: [docs/workflows.md Workflow 1](docs/workflows.md)

1. CLI resolves `--skill <name>` to a `SKILL.md` via the `SkillSource` walk.
2. Eval dataset is built (synthetic LM gen / golden file / sessiondb mining).
3. Skill body wrapped as `dspy.Module`. **Saturation pre-flight** (`evolution/core/saturation_check.py`) scores the baseline on the holdout + closed-loop suite, classifies into one of four bands, and aborts (or prompts) on non-`healthy` bands — `--no-saturation-check` to skip, `--force-saturation-check` to override the default-deny in non-interactive contexts. Then GEPA optimizes the candidate with `BudgetAwareProposer` injecting a char budget into the reflection prompt.
4. Candidate selection happens per `--knee-point-strategy`. Default `val-best` defers to GEPA's val-argmax (`detailed_results.best_idx`) — empirical calibration showed the ε-band walker picked GEPA's default on every run, so the val-best path skips the band entirely. `--knee-point-strategy smallest` walks the ε-band in ascending body-char order (greedy parsimony) for users explicitly chasing compression.
5. Static constraints + paired-bootstrap growth-quality gate decide deploy vs. reject; both outcomes write `gate_decision.json`. The default rule is `no_regression` (`mean >= 0`); `--quality-gate non-inferiority` switches to `lower_bound >= -inferiority_tolerance` (recommended for compression-focused runs at small N where the bootstrap CI swamps tiny effects). The post-GEPA holdout eval reuses the baseline scores from the pre-flight, so net cost stays ~zero when the pre-flight ran.

## What lives where

`[meta:component-map]` Cross-ref: [docs/components.md](docs/components.md)

| Concern | File |
|---|---|
| Skill CLI + orchestration | `evolution/skills/evolve_skill.py` |
| Tool CLI + orchestration | `evolution/tools/evolve_tool.py` |
| `EvolutionConfig` dataclass | `evolution/core/config.py` |
| `SkillSource` Protocol + 3 impls | `evolution/core/skill_sources.py` |
| `ToolSource` Protocol + MCP-JSON adapter | `evolution/tools/tool_source.py` |
| Hermes Python `*_SCHEMA` AST adapter | `evolution/tools/hermes_source.py` |
| SKILL.md ↔ DSPy bridge (`SkillModule`) | `evolution/skills/skill_module.py` |
| Tool manifest ↔ DSPy bridge (`ToolModule`) | `evolution/tools/tool_module.py` |
| Char-budget reflection prompt (skill) | `evolution/skills/budget_aware_proposer.py` |
| Sentinel-preserving reflection prompt (tool) | `evolution/tools/tool_proposer.py` |
| Knee-point Pareto picker | `evolution/skills/knee_point.py` |
| Synthetic dataset gen + golden loader + tool three-bucket gen | `evolution/core/dataset_builder.py` |
| Sessiondb mining (Claude Code, Copilot, Hermes) | `evolution/core/external_importers.py` |
| LLM-as-judge + skill metric + behavioral-example branch | `evolution/core/fitness.py` |
| Tool-flavored judge + tool metric | `evolution/tools/tool_judge.py` |
| Neighbor routing report (holdout rows a tool candidate takes from, or recovers for, other tools) | `evolution/tools/neighbor_routing.py` |
| Behavioral `dspy.Example` builder for closed-loop trainset | `evolution/core/behavioral_example.py` |
| Closed-loop verdict cache + deterministic feedback rendering | `evolution/core/closed_loop_feedback.py` |
| Saturation pre-flight (band classifier + Rich panel + interactive confirm) | `evolution/core/saturation_check.py` |
| Hermes home resolution (`HERMES_HOME` → active profile → platform default), shared by provider, miners and runner | `evolution/core/hermes_home.py` |
| Fail-closed holdout scorer (unscored rows → `HoldoutIncomplete`) | `evolution/core/holdout_eval.py` |
| Atomic file replace that keeps mode/group/symlink | `evolution/core/atomic_write.py` |
| Deploy gate (static + growth-quality) | `evolution/core/constraints.py` |
| Deploy-target drift check + `deploy_target` block | `evolution/core/deploy_target.py` |
| Holdout digest + look ledger (`output/holdout_looks.jsonl`) | `evolution/core/holdout_looks.py` |
| Preset table + gate-decision persistence (shared by skill/tool) | `evolution/core/quality_gate.py` |
| Abstained-rep counting shared by every closed-loop gate | `evolution/core/abstention.py` |
| Mined-split record (`mined_split.json`) + drift stop | `evolution/core/split_snapshot.py` |
| Paired-bootstrap CI | `evolution/core/stats.py` |
| LM observability (timing, heartbeats, retries) + cost ledger + cost-ceiling kill switch | `evolution/core/lm_timing_callback.py` |
| LM output integrity (completion state, role scopes, served-model normalisation) | `evolution/core/lm_integrity.py` |
| Closed-loop CLI (real-agent validation) | `evolution/validation/closed_loop.py` |
| Validator: mutate + restore live agent file, run task suite | `evolution/validation/validator.py` |
| `hermes -z` subprocess runner with sandboxed HOME | `evolution/validation/hermes_runner.py` |
| `claude -p` runner (stream-json parse, `sandbox-exec` containment, OAuth-token auth, cost ledger) | `evolution/validation/claude_runner.py` |
| Description splice into live tool file; prompt-section + Claude append-prompt installers | `evolution/validation/artifact_installer.py` |
| Task / TaskSuite (JSONL with sha256 audit) | `evolution/validation/task.py` |
| ValidationReport + two-condition decision rule; `_score_convention` (Bash-wrapper adherence) | `evolution/validation/report.py` |
| Prompt-section CLI + orchestration (`--target {hermes,claude}`) | `evolution/prompts/evolve_prompt_section.py` |
| `PromptBackend` strategy + `build_backend` factory (single per-target seam) | `evolution/prompts/backend.py` |
| Hermes `prompt_builder.py` constant read/write (AST splice) | `evolution/prompts/hermes_prompt_source.py` |
| Claude `CLAUDE.md` sentinel-region read/write | `evolution/prompts/claude_prompt_source.py` |
| `PromptModule` + sentinel-preserving GEPA proposer | `evolution/prompts/prompt_module.py`, `prompt_proposer.py` |
| `SaveCallJudge` + prompt fitness/splice scorers | `evolution/prompts/prompt_judge.py` |
| Per-node pytest outcome record: fold, completeness, compare, `observed_pass` (stdlib-only) | `evolution/code/outcomes.py` |
| Pytest plugin the code gates read outcomes from (copied into each run root, loaded with `-p`; stdlib + pytest, Python 3.10) | `evolution/code/_outcome_plugin.py` |

## Coding conventions

`[meta:style]`

Inferred from the existing source — follow these unless you have a specific reason to deviate.

### Comments
- **Comments should be rare and only when necessary to explain why an otherwise unintuitive decision was made.** If it's just explaining how the code works, that should be left to thoughtful variable naming and function docstrings.
- **Don't reference task IDs, PR numbers, internal change designators, or "in May 2026"-style dates anywhere user-visible** — not in source comments, not in docs, not in commit messages, not in PR bodies. Git log is authoritative for "when" and "why"; describe the *current state* or the *behavior change*, not the PR-numbered journey.
- **No "removed X" or "deprecated Y" placeholder comments.** Just delete.

### Imports
- Stdlib first, third-party second, local last — separated by blank lines.
- `from __future__ import annotations` at module top in newer files (`stats.py`, `skill_sources.py`, `lm_timing_callback.py`, `knee_point.py`, `budget_aware_proposer.py`). Older files don't. Don't add it to existing files just for consistency.

### Types
- Type hints on every function signature and dataclass field.
- `X | None` over `Optional[X]` in newer files; `Optional[X]` is also used (mixed). Don't refactor existing files just to switch styles.
- `typing.Protocol` + `runtime_checkable` for plug-in interfaces (see `SkillSource`).

### Dataclasses
- Plain `@dataclass` for state objects; `@dataclass(frozen=True)` for things that shouldn't mutate after construction (e.g., `CandidatePick`).
- `field(default_factory=...)` for mutable defaults — never bare mutable defaults.

### Logging
- Use module-level `logger = logging.getLogger(__name__)` then `logger.info/warning/...`.
- `evolve_skill.py:30-34` calls `logging.basicConfig(level=INFO)` at module import; importing this module from a notebook **will** configure the root logger — flag if undesirable.
- `LMTimingCallback` covers LM call observability — don't roll your own.

### CLI flags
- Use `click.option` with explicit `default=`, `type=`, `help=`.
- For optional advanced flags (overrides), `default=None` and check for `None` inside the callee. See `--growth-free-threshold` etc.
- Document deprecated flags in `--help` (see `--iterations`).

### Errors
- Validate at boundaries (`paired_bootstrap` raises `ValueError` on shape mismatch).
- `_clamp_to_unit` parses LLM-emitted score strings, clamps out-of-range values to 0.0/1.0 (NaN and -inf give 0.0, +inf gives 1.0), and falls back to 0.5 (neutral) only for strings `float()` cannot parse (including `8/10` and `80%`), never raising — loud failure here would crash a run over a single noisy judge call. **Pattern: at boundaries, fail loudly; downstream of boundaries, degrade gracefully when the failure mode is "noisy LM output."**

### Imports / dep boundaries
- `evolution.core.*` must not import from `evolution.skills.*` or any other tier. The reverse is allowed.
- Tier packages must not import from each other.

## Testing

`[meta:test-workflow]` Cross-ref: [docs/interfaces.md](docs/interfaces.md), [docs/workflows.md Workflow 8](docs/workflows.md)

- Run all tests: `uv run pytest tests/ -q` from the repo root (CI runs this on Python 3.10–3.13). Currently ~3,440 tests.
- All tests use mocks/fixtures for LM + agent calls — no API keys, no live `hermes`/`claude` required (the Claude runner tests parse captured stream-json; the sandbox/refusal paths are unit-tested without spawning a subprocess).
- Live runs (not the test suite) need `OPENAI_API_KEY` (reflection/judge LMs); the Claude backend additionally needs `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) and macOS `sandbox-exec` for containment.
- The `_skill_source_env` autouse fixture (defined per-module, e.g., `tests/core/test_constraints.py:9`) sets `SKILL_SOURCES_HERMES_REPO` to a `tmp_path` fake repo so discovery doesn't pick up real `~/.hermes` / `~/.claude` installs. Add this fixture to any new test that touches `EvolutionConfig`.
- Tests see a fixed console: `tests/conftest.py` drops `COLUMNS`, `LINES` and `FORCE_COLOR` and sets `TTY_COMPATIBLE=0` before any CLI module is imported (rich fixes a console's size and colour when it is built), and hides the terminal from `os.get_terminal_size` per test, so every rich console prints at 80 columns, uncoloured, even under `pytest -s` (rich 13, allowed by the floor, can still colour there). A test that needs another width sets it with `CliRunner(env={"COLUMNS": ...})` or `monkeypatch.setenv`, never `os.environ[...] =`. When a message embeds a tmp path, assert on whitespace-collapsed output, since pytest may put tmp_path anywhere. CI exports `COLUMNS=40 LINES=10 FORCE_COLOR=1` to prove the suite does not depend on the terminal.

### What to test
- New helper functions in `evolve_skill.py` go in `tests/skills/test_evolve_skill_helpers.py` (or `_validation_flow.py` if they're part of the post-optimization flow).
- New `gate_decision.json` fields → add a regression test in `TestGrowthGateDecisionSchema` so the calibration substrate doesn't silently drift.
- New constraints → add to `TestSizeConstraints` / `TestNonEmpty` / new test class in `test_constraints.py`. Lock both pass and fail paths.
- New `SkillSource` impl → add to `tests/core/test_skill_sources.py` with a `tmp_path`-based fake layout.

### What not to test
- Don't write tests that mock `dspy.GEPA.compile` end-to-end. Test the helpers around it (`_build_optimizer_and_compile` fallback chain, knee-point on a fake `detailed_results`).
- Don't test by hitting real LMs. Use `MagicMock`/`SimpleNamespace` for `dspy.Predict` etc. (see `test_evolve_skill_validation_flow.py:TestHoldoutEvaluate` for the pattern). Holdout scoring goes through `score_holdout`; drive it with a plain callable module and metric as `tests/core/test_holdout_eval.py` does.
- Don't add per-PR "changelog test" cases. The schema test locks the keys; that's the contract.

### Test naming
- `tests/<package>/test_<module>.py`.
- Test classes are `TestXxx`. Method names are `test_<behavior>` describing the assertion.

## Running the framework locally

`[meta:local-dev]` Cross-ref: [README.md](README.md), [docs/interfaces.md](docs/interfaces.md)

```bash
# install (creates .venv, installs project + dev group from uv.lock)
uv sync

# fast smoke test (no real LM calls)
uv run python -m evolution.skills.evolve_skill --skill <name> --dry-run

# real run (uses OpenAI by default; need OPENAI_API_KEY)
uv run python -m evolution.skills.evolve_skill \
    --skill <name> \
    --budget light \
    --eval-source synthetic
```

For Hermes Agent skills: `export SKILL_SOURCES_HERMES_REPO=~/.hermes/hermes-agent` (or set to wherever your checkout lives).
For Claude Code skills: nothing needed — `~/.claude/plugins/cache/` is auto-discovered.

```bash
# evolve a Hermes prompt-section constant
uv run python -m evolution.prompts.evolve_prompt_section \
    --section MEMORY_GUIDANCE --hermes-repo /path/to/hermes-agent \
    --tasks evolution/validation/suites/memory_guidance.jsonl

# evolve a Claude Code CLAUDE.md convention region (needs CLAUDE_CODE_OAUTH_TOKEN; macOS sandbox-exec)
uv run python -m evolution.prompts.evolve_prompt_section \
    --target claude --section REPO_CONVENTIONS --claude-md ./CLAUDE.md \
    --tasks evolution/validation/suites/claude_conventions.jsonl --agent-model sonnet --apply
```

Prompt-section runs always carry the default $150 ceiling, so a remote unpriced provider (Nous Portal `Hermes-4-*`, a custom OpenAI-compatible gateway) needs `--allow-unpriced-models`.

Cost rough cuts: light budget on a small skill = $0.50-2.00; heavy budget on a large skill = $5-15. Prompt-section runs spend on the agent subprocess per task × reps — meter with `--max-cost-usd`.

## Output artifacts on disk

`[meta:on-disk-formats]` Cross-ref: [docs/data_models.md](docs/data_models.md)

Per-run dir: `output/<skill>/<YYYYMMDD_HHMMSS>/`. Contents vary by outcome:

| File | When | Purpose |
|---|---|---|
| `run.log` | always | Every LM call (start, end, heartbeats), every retry |
| `gate_decision.json` | every run that gets past dataset construction | Structured deploy decision (schema_version `"5"`). A dataset-stage exit (no usable examples, an undersized holdout or empty val, a mined split-drift stop) exits 1 before it is written |
| `evolved_skill.md` | deploy only | New SKILL.md ready to ship |
| `baseline_skill.md` | deploy only | Original (for diffing) |
| `metrics.json` | deploy only | Top-level run summary |
| `evolved_FAILED.md` | reject, or an abort after GEPA (`holdout_incomplete`, `cl_eval_failed`, gate-stage `cl_eval_incomplete`, `regression_guard_failed`, `regression_guard_incomplete`), or a cost-ceiling or provider/auth abort after GEPA (`candidate_preserved` / `candidate_sha256` in `gate_decision.json`) | The proposed body that failed (for inspection) |

`output/holdout_looks.jsonl` is one ledger shared by every run under `output/`: forward-only, digests and counts only, locked with `fcntl` (POSIX-only), and counting this machine's runs only. A run dir outside `output/` records `prior_looks: null`.

`output/<skill>/gepa_failure.log` is written *only* when GEPA exceptions trigger MIPROv2 fallback. Path is per-skill, not per-timestamp.

`datasets/skills/<skill>/{train,val,holdout}.jsonl` are overwritten on every `sessiondb` and `synthetic` run; only `--dataset-path` and golden directories are reloaded. A sessiondb build also writes `mined_split.json` beside them (digests of each mined prompt and its side).

## Things that look weird but aren't

`[meta:gotchas]`

- **`evolution/{code,monitor}/` are shipped, not stubs** (Tier 4 code repair, Tier 5 sentinel). The code path is unusual: it mutates a *throwaway git worktree* (never the user's checkout, guarded by an authoritative-import check) and gates on an executable oracle, not an LLM judge. See [docs/components.md](docs/components.md) (`evolution/code/`, `evolution/monitor/`).
- **The Claude backend uses `sandbox-exec`, NOT the Claude Code `sandbox` *setting*** — the setting only confines Bash, so the native Write/Edit tools escape it (verified). Containment is a kernel-level `sandbox-exec` write-restrict profile around the `claude -p` subprocess; the runner *refuses to run* (`SandboxUnavailableError`) when OS sandboxing is unavailable rather than running an agent unconfined.
- **`claude -p` reports `$0` cost on subscription/OAuth auth** — the runner falls back to a litellm token-pricing estimate (`computed`) so spend still meters against `--max-cost-usd`; a true `$0`-with-no-tokens run is flagged `uncaptured`, not silently free.
- **Prompt-section validation uses the installer's throwaway file, never the user's real artifact** — for Claude, candidates are injected via a workdir `--append-system-prompt-file`; only `--apply` writes the real `CLAUDE.md`. `install_candidate` (validation) and `deploy` (`--apply`) target different files and must not be merged.
- **Code gates read a run-root pytest plugin's outcome file, not the exit code.** `WorktreeEnv.run_test` installs `_outcome_plugin.py` beside the worktree and appends `-p _evolve_code_outcomes` and `--maxfail=0` after any inherited arguments, so `-x` or `-p no:...` from `addopts` / `PYTEST_ADDOPTS` cannot stop a run early or switch recording off. A missing or malformed file is `recorded=False`, never green; a file already at a run's fresh outcome path raises `WorktreeError` before the run starts, so a stale file is never read. The evidence is in-process, so it covers non-adversarial proposers: the tampering screen (`freeze_check.harness_tampering`) is a screen against direct forms, not a proof, and the SWE-bench branch is unscreened. The source check compares the target file as read and does not see writes to other worktree files.
- **A test that stops running is a veto.** A skipped, xfailed, deselected, unreported or vanished test is never a pass, in the repair loop, the held-out split (which also runs on base), the regression floor and the oracle comparison alike; a skip the base or the upstream fix also had is allowed. `guards.holdout.passed` is the held-out run's own clean pass, so a skip-only run can record `passed: true` and still be rejected: read `reason`, `lost` and `newly_unobserved`.
- **Old campaign ledgers cannot be resumed.** `GATE_SCHEMA_VERSION` is `"2"`, every ledger row and sentinel `attempt` records it, and `check_ledger_schema` refuses (exit 2) a ledger with any row of another schema, rows with no version counting as `"1"`. Start a new `--output-dir`.
- **An abstained rep is not a tie.** `decide()` returns a verdict only when every outcome of the missing reps agrees; otherwise `incomplete`. An `incomplete` gate aborts a prompt-section run and the standalone closed-loop CLI exits 1, while GEPA feedback and the A/A noise probe carry on with it. The skill/tool pre-flight aborts on any abstained baseline rep before the band is used, and the skill/tool CL-primary gate on any abstained evolved rep. The skill gate also aborts on a baseline task that abstained in its own paired gate draw (`baseline_errored_draw: "gate"`).
- **A provider error bypasses the ordinary stage handlers, so the run functions need their own handler to keep the candidate.** `HermesProviderError` is a `BaseException` and `HermesHomeError` a `RuntimeError`; `evolve()` (skill and tool) and `evolve_prompt_section()` catch `HermesProviderError` / `HermesHomeError` and write a `provider_abort` record (`stage` says how far the run got) plus the candidate when one exists, then re-raise (exit 2). `UnpricedModelRefused` is only raised before the search and records nothing.
- **An unpriced remote model under a cost ceiling is refused, or aborts after its first call.** Local endpoints (loopback, private or link-local IPs, `localhost`) are exempt; `0.0.0.0`, `::` and private DNS names are not. `--allow-unpriced-models` opts out.
- **LM cost is recorded by the `BaseLM` guard from the response, not by litellm's background callback,** which only covers direct litellm calls. Overlapping runs in one process are unsupported.
- **A Codex or Nous `ResolvedLM` carries its token and endpoint only in its factory** (`lm_kwargs` is empty), so a raw `dspy.LM(model, **lm_kwargs)` silently calls litellm's default endpoint with ambient keys. Build every LM with `instantiate_lm` (Tier 4/5 proposers: `build_proposer_lm`); `tests/core/test_lm_construction_sites.py` fails otherwise.
- **Truncated or unverified LM output is refused per role.** The `BaseLM` guard feeds every response, cache hits included, to the innermost `lm_role` scope, and the call site calls `raise_if_incomplete()`; the guard itself never raises on completion state, and a failure inside it never breaks the call: a classification failure records an `unknown` (`facts_error`) response, a recording failure only logs a warning. `lm_role` raises `RuntimeError` when the guard was never installed (import `evolution.core.lm_timing_callback` first; the evolve CLIs and `external_importers` do). Reflection, task, judge, dataset-generation and relevance calls refuse a truncated or unknown final response (`LMOutputTruncated` / `LMOutputUnverified`, both `Exception`s, so GEPA skips the proposal and holdout scoring leaves the row unscored); a reply that is incomplete *and* fails to parse is reported as incomplete, chained from the parse error, in every scoped role. `PromptModule` passthrough only records, `SaveCallJudge` abstains the rep, and unscoped calls (MIPROv2 fallback, Tier 4) record and warn only. `reflection_incomplete` is the reason only when GEPA produced the result and every attempted proposal (at least one) was truncated or unverified; on the skill MIPROv2 fallback the reason stays `unchanged_candidate`.
- **litellm hides a missing `finish_reason`.** `Choices` rewrites a missing or `null` one to `"stop"` and maps unknown ones, so a server that omits the field reads as complete. Only an unmapped reason on the OpenAI wire survives, as `native_finish_reason`; Anthropic/Bedrock reasons litellm does not map (`pause_turn`, `model_context_window_exceeded`) also arrive as `"stop"`. That gap is not detectable here.
- **dspy's own truncation check is replaced by a no-op at import.** It reads `kwargs["max_tokens"]`, which dspy never stores for OpenAI reasoning models, so a truncated reply raised `KeyError` before the guard saw it. `_verify_dspy_truncation_seam` first checks that `LM._check_truncation(self, results)` exists and that `forward`/`aforward` call it; any mismatch raises `RuntimeError` at import naming the dspy version and the check that failed. See [docs/dependencies.md](docs/dependencies.md) (dspy section).
- **A score string the parser rewrites is counted, not changed.** `_clamp_to_unit` still returns exactly what it did; the judges read their score strings through `JudgeScoreReader`, which also classifies each string (`clean`, `clamped`, `suspected_scale` for a 0-10 or 0-100 value or a fraction/percent form, `non_finite`, `unparseable`) and counts it per judge and arm in the top-level `judge_scores` block of `gate_decision.json`. No gate reads the counts and no row becomes unscored. The judge-score counts and their warnings store and log no raw judge text; warnings carry judge, class, arm and string length only, for the first three off-format strings per judge and class. Counts are score strings parsed, so a resubmitted straggler or a cache-hit re-parse counts again. See [docs/data_models.md](docs/data_models.md).
- **A served model that differs from the requested one is recorded, never acted on.** The per-role served model is compared through `normalize_model_id` (last `/` segment, casefolded, dated snapshot suffix stripped); a mismatch is counted and warned once, only at non-local endpoints, and never aborts.
- **Malformed usage is not priced.** A negative, boolean, fractional or non-finite counter (or cached > prompt) records `cost_status: "malformed_usage"`: $0 toward the ceiling, a lower bound in the cost note, never `unpriced_model`, never an abort. Responses-API usage is read from `input_tokens` / `output_tokens` when the chat names are absent. litellm's `Usage` coerces a missing count to 0, so this mostly guards non-litellm response objects.
- **Closed-loop arms on different agent models abstain.** When baseline and evolved `TaskResult.model_names` are both non-empty and differ after `normalize_model_id`, both arms of that task abstain (`abstain_model_mismatches`), with a warning and a decision-reasons note; the decision, the regression guard and the A/A probe all go through `validate()`. `observed_models` is telemetry only: Claude Code legitimately bills a smaller model for side calls.
- **`logging.basicConfig` at module import** — `evolve_skill.py:30-34` configures the root logger when imported. Side effect, intentional for the CLI; surprising if you `from evolution.skills.evolve_skill import evolve` in a notebook.
- **`val_ratio + holdout_ratio + train_ratio = 1.40`** — looks like a bug; isn't. `split_examples()` normalizes the three ratios so they sum to 1; the synthetic, sessiondb, and golden paths all go through the same helper.
- **`split_examples` hashes groups, it doesn't cut them** — a row with an `EvalExample.split_group` (the session miners key it by conversation) goes where `split_for_group(key, seed, ratios)` sends it, so a conversation never straddles the split and keeps its side however the rest of the pool changes. Sizes only approximate the ratios, and val can come out empty. Ungrouped rows keep the original seeded row shuffle and cut (train and val get at least one row even at a zero ratio); an oracle test in `tests/core/test_dataset_builder.py` pins that. Changing the seed, the ratios or a group key moves conversations.
- **Mined examples are deduplicated by prompt before the split** — `split_group` is per session, so the miners keep one copy per `prompt_dedup_key` (stored 2000-char prefix, whitespace collapsed, casefolded); otherwise a prompt typed in two sessions straddles train and holdout. The tool miner reads every session before applying its candidate cap, and drops a prompt mined with two different manifest tools. `dataset.cross_split_duplicate_prompts` in `gate_decision.json` audits any dataset, including ones loaded from disk. A prompt whose copies hash to different splits is dropped entirely (`drop_cross_split_prompts`; the tool miner counts it as `cross_split` in `sessiondb_drops`, the skill miner prints and logs the count), since the surviving copy would otherwise carry it across. A message with no session id is keyed by its `prompt_dedup_key`, not its raw text.
- **A mined rebuild stops on holdout-boundary drift** — every sessiondb build records each prompt's side in `mined_split.json` (`evolution/core/split_snapshot.py`; digests only). A later build that would move a recorded prompt across the holdout boundary, whose record is unreadable or for another version/miner/assignment, or that first adopts an existing unrecorded mined dataset, exits 1 before saving anything unless `--accept-split-drift` is passed; an accepted drift lands in `dataset.rebuild_drift` in `gate_decision.json`. Builds into one directory take turns on an exclusive `flock` of that directory. Removing the file does not bypass this while the saved split files are still a mined split (every row carries `split_group`); split files with an ungrouped row read as not mined, and the next build starts a new record.
- **Holdout scoring drives `ParallelExecutor`, not `dspy.Evaluate`** — `evolution/core/holdout_eval.py::score_holdout` needs to know which row failed, which `Evaluate` hides by folding a raised row into 0.0. A row that raised (or returned a non-finite metric value) is *unscored*, not 0.0: skill and tool runs abort without a verdict with `reason: "holdout_incomplete"` (exit 0; `gate_decision.json`, plus `evolved_FAILED.*` when a candidate exists), and band re-evaluation records `holdout_failure` on that candidate's entry. The prompt-section pre-flight passes `on_unscored="score_zero"` and keeps scoring such rows 0.0.
- **Gate thresholds compare exactly, or by a stated tie policy.** Judge-score means count as meeting a threshold within `SCORE_TIE_TOLERANCE` (1e-12, `evolution/core/stats.py`): exact for ties up to 4,000 rows, and for real differences while n·10^(d+1) ≤ 10^11. Closed-loop rates, A/A tolerances and the noise floor are `Fraction`s, and sidecar flips are recovered with `limit_denominator(2*runs)`; never `json.dumps` or `:.2f` a `Fraction` (3.10/3.11 raise), persist `float(x)`. A noise sidecar is used only when its `suite_sha256`, `reps` and `agent_model` (after the LiteLLM prefix strip) match the gate and `runs` is a positive integer with flips recoverable from it; otherwise the legacy zero-tolerance gate runs and the reason is recorded. Tolerances and floors cover the gated task ids only.
- **A dspy-cache re-run measures zero noise.** Identical prompts are cache hits; a selector A/A needs `lm.copy(rollout_id=...)`.
- **`max_tokens=16000` on dataset gen LM** — load-bearing. At `eval_dataset_size>=60` the JSON output truncates mid-string with anything lower; the current default `eval_dataset_size=150` makes this even more critical. Locked by `TestSyntheticGeneratorLMConfig`.
- **`eval_dataset_size=150` is the current default**, sized for a ~53-example holdout that's tight enough on the bootstrap CI to detect ±2% effects. Per-skill calibration runs at smaller N are no longer authoritative.
- **Reasoning-model roles run at the provider-default temperature with `max_tokens >= 16000`.** o-series and `gpt-N` (N >= 5, except `gpt-5-chat*` and Azure's `gpt-35*`) reject a custom `temperature` and spend completion tokens on hidden reasoning, so `reasoning_safe_lm_kwargs` (`evolution/core/hermes_provider.py`) drops `temperature` (logged at INFO, once per model) and raises a passed `max_tokens` below 16000 to 16000 in `instantiate_lm`, the single LM construction point. There is no runtime retry. See [docs/model_resolution.md](docs/model_resolution.md).
- **Reflection LM `max_tokens=REFLECTION_MAX_TOKENS` (`evolution/core/config.py`, 32000), `request_timeout=300, num_retries=2`** (vs `=5` for judge) — one constant caps every GEPA reflection LM and is recorded as `run_inputs.reflection_max_tokens`; Tier 4 keeps its own `PROPOSER_MAX_TOKENS`. The timeouts are a deliberate fast-fail. A reflection-LM `TimeoutError` triggers MIPROv2 fallback rather than burning more time on a stuck call.
- **Candidate selection reads `optimized_module.detailed_results`** — only present when GEPA succeeded (and `track_stats=True`). The val-best path reads `details.candidates[details.best_idx]` directly; the `smallest` path additionally consumes `val_aggregate_scores` to walk the ε-band. MIPROv2 fallback path skips both cleanly. `gate_decision.json.knee_point.applied=false` with `reason="no_detailed_results"` is the signal.
- **`SkillModule.TaskWithSkill` docstring is a placeholder** — `__init__` overwrites the signature instructions per-instance via `with_instructions(skill_text)`. Don't rely on the class-level docstring.
- **`reassemble_skill` keeps the evolved body as scored** — only leading whitespace is trimmed; a `---…---` block at the start of a GEPA body ships as body text after the real header (agents read it as body, since the header is already closed), so the deployed file is what the optimizer scored. `split_frontmatter` treats only whole `---` lines as delimiters, so a `---` inside a header value doesn't end the header.
- **Delegated agent work is metered but is not the agent's own call** — only forbidden checks see nested calls, and for Claude only the nested events Claude Code forwards (direct subagents).
- **Test uses both `<Hermes home>/skills/` and `~/.hermes/hermes-agent/skills/`** — `external_importers._load_skill_text` (standalone CLI only) reads the former (profile-aware); `HermesSkillSource` (the optimizer's path) reads the latter, which does not follow the profile.
- **The Hermes home follows the sticky profile** — `get_hermes_home()` mirrors the `hermes` CLI, so `~/.hermes/profiles/<name>` wins when `active_profile` names it, and `HERMES_HOME` pointing at a root still follows that root's profile. A missing or invalid profile name stops the run, as `hermes` does. Tests run with `HERMES_HOME` cleared and `HOME` at a decoy (`tests/conftest.py::_isolate_hermes_env`).
- **A deploy writes only into the baseline it scored.** Before `--apply` or `--create-pr` writes, the target is re-read and compared on a per-artifact unit: the whole `SKILL.md` (skill), the selector surface, i.e. every tool's sorted name and description (tool), the live section text (prompt; not the `--baseline-override-file` text), the gated base's tool file (code). A match re-renders from the current content, so edits outside the unit survive; `--create-pr` renders from `origin/<base>` and creates no worktree and pushes nothing on a mismatch. Drift is scoped to the unit: a local edit made after the run read the target is neither checked nor included in the PR. A mismatch is a refusal, not a reject: `decision` stays `deploy`, `gate_decision.json` records `deploy_target.refused: true` (written once, before the CLI re-raises), `pr_created.reason` starts `base_changed:` for a PR, and the CLI exits 4. `--apply` and `--create-pr` are mutually exclusive on the skill and tool CLIs. Hermes deploys (tool `.py` sources, `prompt_builder.py`) hold the validator's flock on the target's directory so a running validator's splice is not reverted; a held lock is a `target_locked` refusal. A tool PR for a Python `*_SCHEMA` source is skipped (`pr_unsupported_source`). This is best-effort drift detection, not a compare-and-swap: an edit in the millisecond between the final read and the replace is still lost.
- **`--create-pr` does not itself write the user's checkout.** It commits in a detached `evolve_pr_*/wt` worktree at the pinned `origin/<base>` sha, populated with `--no-checkout` plus `reset --hard` (so no `post-checkout` hook runs, and the user's sparse checkout is overridden per command). The target is written as a fresh file through directory fds, missing parents are created, and the mode comes from the base tree entry. The commit is verified (one parent, exactly one path, the rendered blob, the mode) before `<sha>:refs/heads/<branch>` is pushed; `pushed` in `pr_created` is `yes`, `no` or `unknown`, settled by `ls-remote`. The guarantee: `create_pr` changes no ref, index or checkout state in the user's repository other than `refs/remotes/origin/<base>` and `FETCH_HEAD` (the fetch), `refs/remotes/origin/<branch>` for the branch it pushes (as any `git push origin` does), and its own transient worktree entry (the fetch and the commit also add objects). `gh pr create` runs with `GIT_OPTIONAL_LOCKS=0`, so its `git status` does not rewrite the index. Hooks, filters (LFS too), signing programs and credential helpers still run with the user's privileges, so a fingerprint of HEAD, the current branch, the index, local branches and the stash taken before and after warns if one changed. Unix-only. After a hard kill an inert leftover may remain; remove it with `git worktree remove --force <path>` for each `*/evolve_pr_*/wt` entry in `git worktree list`. If the directory is already gone, `git worktree prune` is safe only when no other worktree of this repository is on a missing volume. `create_pr` and `WorktreeEnv.destroy` never run a repo-wide `git worktree prune`, because it would also drop the user's own worktrees on an unmounted volume; `prune_orphan_worktrees` (at the start of a code campaign or sentinel attempt) still does. A failed PR that `create_pr` returns exits 5, keeps `decision: deploy`, records an `error` check in `deploy_target`, is `failed` in the orchestrator, and is not re-run by `--resume`; an exception raised by or around `create_pr` is recorded the same way (a failed `pr_created` block and an `error` check) and then re-raised, so the CLI exits 1 with a traceback. A PR skipped for a non-drift reason (not git-backed, `pr_unsupported_source`, a deferred prompt-section PR) still exits 0; a `base_changed` skip exits 4.
- **A replace swaps the inode, so every write to a user's file goes through `evolution/core/atomic_write.py`.** The temp file is created private; owner (when permitted) and group (retried alone, kept when the caller belongs to it) are restored, then the mode last so setuid, setgid and sticky survive. A lost owner or group logs a warning and drops its setuid/setgid bit. A symlinked target is resolved: the link stays a link, and backups, locks and recovery advice use the real path. xattrs, ACLs and hardlinks are not kept; Unix-only. A new `CLAUDE.md` follows the umask; the append-prompt file is created 0600 and an existing one tightened to 0600; backups copy the target's mode. `tests/core/test_atomic_write_call_sites.py` fails on any other replace/rename call; `core/split_snapshot.py` and `code/_outcome_plugin.py` keep their own writers.
- **`generate_report.py` is a renderer, not a content-store.** Numbers come from a run dir's `gate_decision.json` + `metrics.json` + `run.log` (auto-extracted); editorial prose + table contents come from `reports/<phase>_prose.yaml`; the title-page logo is `assets/dna.png` (Twemoji 14.0). Updating the report after a run is `python generate_report.py --run output/<skill>/<new-ts>/` — no script edit needed unless the prose itself changes. Run.log only carries `lm_timing_callback` lines; `dspy.teleprompt.gepa` "Iteration N" lines are not in the per-run artifact (they're stdout-only) so the report's pipeline-step text doesn't reference an iteration count.
- **`generate_findings_report.py` renders the cross-run synthesis reports** (e.g. `reports/asymmetry_report.pdf`, `reports/phase4_validation_report.pdf`, `reports/phase5_validation_report.pdf`) from a self-contained `reports/<name>_prose.yaml` — no run dir. It reuses `generate_report.py`'s shared title/footer/table/style primitives, and verifies every number in the prose's `provenance` block against its source JSON (a check may carry its own `source` for multi-source synthesis), failing closed if any number drifts: `python generate_findings_report.py --prose reports/<name>_prose.yaml --out reports/<name>.pdf`.

## PR / commit conventions

`[meta:vcs]`

- Conventional Commits: `feat:`, `fix:`, `refactor:`, `chore:`, `docs:` (no scope). Example: `feat: knee-point Pareto selection on GEPA candidate front (#8)`.
- Commits include the PR number at the end of the subject line on merge — `git log --oneline` is the running history.
- **Don't attribute reasoning to "senior reviewer" / "senior critique" in PR descriptions, commit messages, or code comments.** State the rationale directly. (Memory: `feedback_no_senior_reviewer_attribution.md`.)
- Branch from `main`. Single-PR-per-feature; PR titles match the merged commit subject.
- Never `--no-verify`, never `--no-gpg-sign` unless explicitly authorized.
- Use HEREDOC for multi-line commit messages to preserve formatting.

PR description template (loose, but the existing PRs follow it):
1. **What changed** (1-2 sentences, the *why*)
2. **Why now** (the calibration / incident / blocker that motivated the change)
3. **Verification** (tests added, e2e run if applicable)
4. **Honest scope statement** when the PR is bigger or smaller than the title implies — call out what it doesn't fix

## What's planned vs. what exists

`[meta:roadmap]` Cross-ref: [PLAN.md](PLAN.md), [docs/codebase_info.md](docs/codebase_info.md)

| Tier | Target | Status |
|---|---|---|
| 1 | Skill files (`SKILL.md`) | ✅ implemented (`evolution/skills/`) |
| 2 | Tool descriptions | ✅ implemented (`evolution/tools/`) — MCP-JSON and Hermes-Python-AST adapters; one target tool per run |
| 3 | System prompt sections | ✅ implemented (`evolution/prompts/`) — Hermes `prompt_builder.py` + Claude Code `CLAUDE.md` backends behind `PromptBackend`; purely-behavioral closed-loop deploy gate |
| 4 | Tool implementation code | ✅ implemented (`evolution/code/`) — iterative test-feedback repair (DSPy) in a throwaway worktree, behind the held-out + surface-freeze gate. No Darwinian/population-search engine: it was tested and strictly dominated by best-of-N (evolver 6/23 vs best-of-N 8/23, recovering nothing best-of-N missed) |
| 5 | Continuous improvement loop | ✅ implemented (`evolution/monitor/`) — propose-only triage sentinel: scan + ranked queue, human-gated attempts |

Open questions deferred to future PRs (per `PLAN.md` deviation notes):
- GEPA Pareto-frontier checkpointing (so a `TimeoutError` mid-run doesn't lose all candidates)
- Skill-size-based reflection-LM timeout scaling
- BCa bootstrap upgrade once N≥20 routinely
- **GEPA acceptance-gate work** (deviation #8 follow-up): the saturation pre-flight (`evolution/core/saturation_check.py`) addresses the user-visible symptom on saturated baselines (abort before GEPA spends budget). The underlying mechanism gap — stochastic small-minibatch `sum()` acceptance discarding per-instance signal — is tracked as Path D/E/C in `reports/pareto_frontier_feasibility.md` and remains future work (likely an upstream DSPy or GEPA PR).

## When to consult which doc

`[meta:doc-routing]` Cross-ref: [docs/index.md](docs/index.md)

| Question | Doc |
|---|---|
| What does flag X do? | [docs/interfaces.md](docs/interfaces.md) |
| Where is component Y? | [docs/components.md](docs/components.md) |
| Why was decision Z made? | [docs/architecture.md](docs/architecture.md) (decisions section) |
| What's in this JSON file? | [docs/data_models.md](docs/data_models.md) |
| How does the deploy gate decide? | [docs/architecture.md](docs/architecture.md) + [docs/components.md](docs/components.md) (`constraints.py`) |
| What dependency do I add for X? | [docs/dependencies.md](docs/dependencies.md) |
| What are the documented flow paths? | [docs/workflows.md](docs/workflows.md) |
| How does prompt-section / Claude CLAUDE.md evolution work? | [docs/workflows.md](docs/workflows.md) + [docs/components.md](docs/components.md) (Claude Code backend) |
| Where am I supposed to put new tests? | This file (Testing section) |
| What does the long-term roadmap look like? | [PLAN.md](PLAN.md) |
| Why use this over raw DSPy + GEPA? | [docs/framework_advantages.md](docs/framework_advantages.md) |
| Recent project state / commit history | `git log --oneline` |
