# Dependencies

External packages the framework depends on, what each is used for, and how they're constrained.

Last verified against `pyproject.toml` + `uv.lock` on 2026-05-25.

## Hard runtime dependencies

### `dspy>=3.2.0,<3.3`

The optimization engine. DSPy 3.2.0 is the floor; in practice the lock pins it at 3.2.0 because that's the version whose `gepa[dspy]==0.0.27` transitive constraint is what forced the gepa override below. Used pervasively:

| Module | Usage |
|---|---|
| `dspy.Module` | Base class for `SkillModule` (`evolution/skills/skill_module.py`). |
| `dspy.Signature`, `dspy.InputField`, `dspy.OutputField` | Declarative LM signatures (judge, dataset gen, relevance scoring, budget-aware proposer). |
| `dspy.ChainOfThought`, `dspy.Predict` | Wrapped predictors. |
| `dspy.Example` | Train/val/holdout examples (via `EvalDataset.to_dspy_examples`). |
| `dspy.Prediction` | Metric return type (`score`, `feedback`). |
| `dspy.LM` | All LM calls. `request_timeout` and `num_retries` kwargs are forwarded to litellm. |
| `dspy.configure` | Sets the global LM + callbacks. |
| `dspy.context(lm=...)` | Per-block LM override (used in dataset gen, judge, relevance scoring). |
| `dspy.GEPA` | The reflective optimizer. `track_stats=True` for `detailed_results`; `instruction_proposer=` for `BudgetAwareProposer`. |
| `dspy.MIPROv2` | Fallback optimizer (lazy `optuna` import). |
| `dspy.utils.parallelizer.ParallelExecutor` | Holdout scoring (`evolution/core/holdout_eval.py`), `num_threads=4`. **Internal API.** |
| `dspy.utils.callback.BaseCallback` | Subclassed by `LMTimingCallback`. **Internal-ish API.** |

**Truncation seam.** `evolution/core/lm_timing_callback.py` replaces `dspy.clients.lm.LM._check_truncation` with a no-op at import, because dspy's check reads `kwargs["max_tokens"]` (never stored for OpenAI reasoning models, so a truncated reply raised `KeyError` before the cost guard saw it) and does nothing for the Responses API; the `BaseLM` guard classifies every response instead. Before replacing it, `_verify_dspy_truncation_seam` checks that `LM._check_truncation` takes `(self, results)` and that `LM.forward` and `LM.aforward` call `self._check_truncation(results)`. Any mismatch, including a missing method or unreadable source, raises `RuntimeError` at import naming the dspy version and the check that failed, and pointing here. Verified on 3.2.0 (locked and tested) and 3.2.1 (seam source-identical, checked against the PyPI wheel).

When it fires after a dspy bump: read the new `LM.forward` / `aforward` / `_check_truncation`, decide whether the neutralisation is still needed and still correct (a truncated reply must reach the guard and must not raise inside dspy), update `_verify_dspy_truncation_seam` and `_neutralise_dspy_truncation_check` to match, and re-run `tests/core/test_lm_integrity_seam.py` and `tests/core/test_lm_cost_seam.py`. Do not bypass the check.

**Why pinned to `<3.3`:** `BaseCallback` lives at `dspy.utils.callback.BaseCallback` and is not in `dspy.__all__`. A 3.3 minor bump could move or rename it. Same for the `DspyAdapter` / `propose_new_texts` interaction in `gepa/api.py:317-321` that forces our use of `instruction_proposer` instead of `reflection_prompt_template`. The larger risk is a silent behavior change the mocked suite doesn't catch; see [Updating dspy and gepa](#updating-dspy-and-gepa).

### `gepa @ git+https://github.com/gepa-ai/gepa.git@5e24ee5c8e1857a62a1ba19731de9da45ffb6f1b`

GEPA itself is pinned to an exact git SHA — the merge commit for the upstream `acceptance_criterion` API. The framework's `--gepa-acceptance` flag forwards `acceptance_criterion="improvement_or_equal"` to `dspy.GEPA(..., gepa_kwargs={...})`; `gepa==0.1.1`, the PyPI release current when the pin was adopted, predates that merge and doesn't accept the kwarg.

**Why a git pin instead of a version range:** no release carried the merged API when the framework adopted it. One has since shipped (`0.1.4` carries it), but DSPy 3.2 hard-pins `gepa[dspy]==0.0.27`, so a PyPI range would still need the override below. The pin and the override retire together with the dspy bump; see [Updating dspy and gepa](#updating-dspy-and-gepa).

**`[tool.uv] override-dependencies`:** DSPy 3.2.0 hard-pins `gepa[dspy]==0.0.27` as a transitive constraint. Without the override, `uv sync` would resolve to that pre-`acceptance_criterion` build and the `improvement-or-equal` default would error at GEPA construction time. The override block forces every resolver path — direct dep, transitive via `dspy[optuna]`, transitive via anything else — onto the same git SHA:

```toml
[tool.uv]
override-dependencies = [
    "gepa @ git+https://github.com/gepa-ai/gepa.git@5e24ee5c8e1857a62a1ba19731de9da45ffb6f1b",
]
```

This is uv-specific (PEP 735 doesn't standardize overrides). Users installing with pip pick up the direct git dep but not the override — if they also install `dspy[optuna]`, pip's resolver will report a conflict. `uv sync` is the supported install path.

### Updating dspy and gepa

Dependabot's version updates never propose either bump. `.github/dependabot.yml` ignores dspy from 3.3 onward, pre-releases included, so in-pin 3.2.x patch releases still arrive, and it ignores every gepa version. The dspy rule is a `versions` range rather than `update-types` because only an explicit range also holds for security updates. The bare gepa rule may not: GitHub's docs say a bare rule blocks security updates too, while dependabot-core's code says it doesn't. Each rule covers only its own package; the packages they depend on can still be updated within their existing constraints.

The rules exist because a dspy bump can pass the non-slow test suite while breaking paths the mocked tests don't exercise. Probing 3.4.1 and 3.5.0 found:

- **3.4:** the default `engine="auto"` routes OpenAI, OpenRouter and Anthropic calls past litellm at every `dspy.LM(...)` site that passes neither `request_timeout` nor `num_retries`, and the litellm callbacks stop firing there. Those callbacks now carry only the mid-run auth abort (the failure callback) and the cost of direct litellm calls: `CostLedger` and the `--max-cost-usd` kill switch are fed by the `BaseLM._process_lm_response` guard. Whether 3.4's `engine="auto"` path still reaches `_process_lm_response` is unverified. The suite stays green.
- **3.5:** seven tests fail. In addition, `LM.forward` and `aforward` are gone, so the Codex and Nous OAuth-refresh subclasses (`evolution/core/codex_lm.py`, `nous_lm.py`) become dead code while calls still succeed. The default adapter moves from `ChatAdapter` to `XMLAdapter`, so judge and proposer scores aren't comparable across the bump. And `openai/*` models with a custom `api_base` go to `/v1/responses`.

gepa moves with dspy. dspy 3.3.1 through 3.4.1 pin `gepa[dspy]==0.1.4`, and 3.5.0 requires `gepa>=0.1.4,<0.2`. With the override still in place, `uv lock` resolves dspy 3.5 against the old gepa SHA despite dspy's `gepa>=0.1.4,<0.2` requirement. A migration should:

1. Pass `engine="litellm"` in `instantiate_lm` (`evolution/core/hermes_provider.py`) and in the Codex and Nous `lm_factory` constructions, which return before its `dspy.LM(...)` call; route the direct `dspy.LM(` constructions through it, and add tests that a guarded call records cost (as `tests/core/test_lm_cost_seam.py` does) and that the litellm failure callback fires.
2. On 3.5, port or retire the OAuth-refresh subclasses, set `model_type="chat"` where a custom `api_base` is used, and decide the adapter, re-baselining judge and proposer scores if it changes.
3. Replace the gepa git pin with the PyPI release dspy requires and delete the `[tool.uv]` override, in the same commit.
4. Move the Dependabot `ignore` floor with the pin; `tests/test_repo_config.py` fails if they disagree.
5. Run a live smoke with `--max-cost-usd` set and confirm the spend is metered.
   Confirm `BaseLM._process_lm_response(self, response, prompt, messages, **kwargs)` still exists and still runs for both `__call__` and `acall`: the cost guard wraps it, and `tests/core/test_lm_cost_seam.py` pins it.
6. Confirm `ParallelExecutor` still lives at `dspy.utils.parallelizer`, returns index-ordered results, keeps the first stored result on a straggler resubmission and propagates `thread_local_overrides`; `tests/core/test_holdout_eval.py` pins all four.

### `litellm>=1.82.0,<2.0`

The provider-agnostic LLM client that DSPy wraps. Used directly only in `evolution/core/lm_timing_callback.py`:

- `litellm.failure_callback` — module-level list mutation (not a documented public API). The framework registers `_log_litellm_failure` here so per-attempt retries are visible (DSPy's `BaseCallback.on_lm_end` only fires once per logical call).

- `litellm.success_callback` — records cost for direct litellm calls. It relies on `contextvars.copy_context()` propagating the guard's marker into litellm's callback thread so that guarded calls are skipped; `test_guarded_call_is_recorded_once` is the double-count tripwire.
- `litellm.get_llm_provider` — derives the ledger's `by_model` key for guarded calls, matching the callback's key.

Completion state and served model come from the response objects litellm returns, whose shape the integrity guard (`evolution/core/lm_integrity.py`) depends on:

- Chat `Choices` normalises `finish_reason` before the guard sees it: a missing or `null` value becomes `"stop"` (indistinguishable from a complete reply), a reason `map_finish_reason` knows is mapped (`max_tokens` becomes `"length"`), and an unmapped reason on the OpenAI wire becomes `"stop"` with the original kept in `provider_specific_fields["native_finish_reason"]`, which the guard reads to classify the reply `unknown`. A native reason that is itself a complete chat reason is complete: OpenRouter-style gateways send `native_finish_reason: "stop"` (or `"tool_calls"`) on every normal reply. Anthropic and Bedrock reasons litellm does not map arrive as plain `"stop"` and are not detectable.
- The Responses API (`CodexLM`) returns `status` (`completed` or `incomplete`) and `incomplete_details.reason` instead of choices; `max_output_tokens` is `truncated`, anything else is `unknown`. Usage is read from `input_tokens` / `output_tokens` when the chat names are absent.
- `response.model` is the served model, a plain string; anything else is recorded as `<unreported>`. A chat request for a gpt-5-family model carries `max_completion_tokens`, not `max_tokens`, so the cap reader checks both.

**Why pinned:** `failure_callback` is stable at 1.82 but not marked public. A future minor bump could move or change its protocol. The pin protects observability without rolling our own retry layer.

### `openai>=1.0.0`

The OpenAI SDK that litellm uses for `openai/*` model strings. Default models in `EvolutionConfig` are all OpenAI:
- `optimizer_model` / `judge_model` defaults: `openai/gpt-4.1`
- `eval_model` default: `openai/gpt-4.1-mini`
- `reflection_model` CLI default: `openai/gpt-5-mini`

Note: OpenAI's `_base_client` adds its own retry layer underneath litellm's tenacity layer. Visible as `openai._base_client: Retrying request` in `run.log`. This means `request_timeout × num_retries` is a bound, not a hard ceiling — observed worst case has been ~910s vs claimed 600s.

Models can be swapped to any provider litellm supports (Anthropic, OpenRouter, Together, etc.) via `--optimizer-model anthropic/claude-3-5-sonnet-20241022` etc. — no code changes required.

### `click>=8.0`

Used for the two CLIs:
- `evolution/skills/evolve_skill.py:main` — primary `evolve` CLI.
- `evolution/core/external_importers.py:main` — standalone session importer.

Standard `@click.command()` + `@click.option()` patterns; no plugins or custom types.

### `rich>=13.0`

Terminal UI. Two surfaces:
- `Console` — colored output throughout `evolve_skill.py` (cyan headers, green checks, red rejects).
- `Panel` — fallback banner when GEPA fails.
- `Table` — final results table (baseline / evolved / change).
- `Progress` — progress bars in `external_importers.py` for Copilot session reads + relevance scoring.

### `reportlab>=4.0`

Used only by the two top-level report renderers (not part of `evolution/`). `generate_report.py` renders `reports/phase{1,2,3}_validation_report.pdf` from a `*_prose.yaml` plus the per-run `output/<skill>/<ts>/{gate_decision.json,metrics.json,run.log}` artifacts. `generate_findings_report.py` renders the cross-run synthesis reports (`reports/asymmetry_report.pdf`, `reports/phase{4,5}_validation_report.pdf`) from a self-contained prose YAML, verifying each number against its source JSON before emitting. Neither is exercised by the optimization pipeline.

### `numpy>=1.24`

Used by `evolution/core/stats.py:paired_bootstrap` for the resample matrix and percentile computation (`np.array`, `np.percentile`, `np.random`). Floor 1.24 predates the 2.0 ABI break and stays compatible with both numpy 1.x and 2.x. No upper bound — only stable APIs are touched.

### `pyyaml>=6.0`

Used only by the report renderers (`generate_report.py`, `generate_findings_report.py`) to load `reports/<name>_prose.yaml` (editorial content + the findings reports' provenance blocks). Not exercised by the optimization pipeline. Was previously a transitive dep through dspy/litellm; promoted to a direct dep when the report became data-driven.

## Dev dependency group — `pytest>=7.0`, `pytest-asyncio>=0.21`

Declared under `[dependency-groups].dev` (PEP 735), so it stays out of the published package's extras. `uv sync` installs it by default; `uv sync --no-dev` skips it.

`pytest-asyncio` is declared but not currently exercised by the test suite (no `@pytest.mark.asyncio` tests). Reserved for future async work.

## Optional extras

### `[miprov2]` — `dspy[optuna]>=3.2.0,<3.3`

Required only when GEPA fails and the MIPROv2 fallback fires. The import is lazy inside `_default_mipro_runner()` — install on demand:

```bash
uv pip install "agent-self-evolution[miprov2]"
```

If missing, the fallback raises `ImportError` (re-raised with the GEPA failure preserved as `__cause__` so the user sees both).

> Tier 4 (code repair) is built and needs **no extra engine dependency** — it reuses the DSPy/litellm proposer stack for whole-file rewrites. The population-search `darwinian-evolver` was evaluated and dominated by plain best-of-N at equal budget, so it was not adopted (see `reports/darwinian_evolver_evaluation.md`); the former `[darwinian]` extra has been removed.

## Implicit dependencies (not in pyproject.toml)

### `threading` (stdlib)

`evolution/core/lm_timing_callback.py` uses `threading.Timer` (heartbeats) and `threading.Lock` (in-flight bookkeeping + idempotent litellm hook registration). The `timer_factory` constructor kwarg lets tests inject a `FakeTimer` that doesn't actually sleep.

### `pathlib`, `dataclasses`, `typing` (stdlib)

Used pervasively. `typing.Protocol` + `runtime_checkable` for `SkillSource`.

## External services

### OpenAI API

The default LM provider. Three call patterns with different cost profiles:

| Caller | Model (default) | Volume per run | Notes |
|---|---|---|---|
| Dataset gen | `openai/gpt-4.1` | 1 call (60-example JSON output, 16K max_tokens) | Synthetic mode only |
| GEPA reflection | `openai/gpt-5-mini` | ~iterations × 1-2 calls | Reasoning model; long P99 (103s observed max) |
| GEPA per-iteration scoring | `openai/gpt-4.1-mini` | ~iterations × |trainset| × judge calls | Bulk |
| Holdout eval | `openai/gpt-4.1-mini` | 2 × |holdout| judge calls | Done twice (baseline + evolved) |
| Knee-point per-candidate static | none | 0 LM calls | Pure-Python validation |

Typical run cost (light budget on a small skill): **$0.50 - $2.00**. Heavy budget on a large skill: **$5 - $15**.

### Agent subprocesses (closed-loop validation)

Closed-loop validation and prompt-section evolution shell out to a real agent CLI per task; these are runtime dependencies, not Python packages.

| Tool | Used by | Auth | Notes |
|---|---|---|---|
| `hermes` CLI (`hermes -z`) | Hermes backend / closed-loop tool+skill suites | per the hermes checkout | Sandboxed via `HERMES_HOME`/`HOME` override to a tmp dir; the sandbox's `config.yaml` is copied from the resolved Hermes home. |
| `claude` CLI (`claude -p`) | Claude Code backend (`--target claude`) | `CLAUDE_CODE_OAUTH_TOKEN` env (from `claude setup-token`; subscription billing) — **not** `--bare`, which ignores the token | stream-json parsed for tool calls + cost. |
| macOS `sandbox-exec` | Claude backend containment | n/a | Wraps `claude -p` in a write-restrict profile (deny writes outside the fixture + HOME + temp). The runner raises `SandboxUnavailableError` rather than running unconfined when it's absent (non-macOS). |

`litellm.cost_per_token` is used as a cost fallback in the Claude runner: subscription/OAuth runs report `total_cost_usd == 0`, so the runner prices the reported token usage via litellm to meter spend against `--max-cost-usd` (recorded as `computed`; a no-token run stays `uncaptured`).

### Local filesystem reads (sessiondb path)

| Source | Path | Format |
|---|---|---|
| Claude Code | `~/.claude/history.jsonl` | JSONL, one user message per line |
| Copilot CLI | `~/.copilot/session-state/<id>/{events.jsonl, workspace.yaml}` | JSONL events + YAML metadata |
| Hermes Agent | `<Hermes home>/state.db` (legacy `<Hermes home>/sessions/*.json` only when `state.db` is absent) | SQLite `sessions` + `messages`; legacy: OpenAI-format message list |

All reads are best-effort — missing files / dirs result in empty message lists, not errors. The exception is a present but unreadable or empty Hermes `state.db`, which yields no Hermes sessions and a warning instead of falling back to the legacy files.

### Skill source filesystem reads

| Source | Path | Layout |
|---|---|---|
| Hermes | `$SKILL_SOURCES_HERMES_REPO` or `~/.hermes/hermes-agent` | `<root>/skills/<category>/<name>/SKILL.md` |
| Claude Code | `~/.claude/plugins/cache` | `<vendor>/<plugin>/<version>/skills/<name>/SKILL.md` |
| LocalDir | passed via `--skill-source-dir` | `<root>/<name>/SKILL.md` |

Discovery walks all roots that exist; sources with missing roots are silently skipped.

## Build + tooling

### `setuptools>=68`, `wheel`

Build backend declared in `pyproject.toml`. Standard PEP 517 build.

```toml
[build-system]
requires = ["setuptools>=68.0", "wheel"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["evolution*"]
```

### `pytest` config

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
```

No pytest plugins are required to run this package. The code-repair path (`evolution/code/`) does load one of its own into the target repo's pytest: `evolution/code/_outcome_plugin.py`, copied into each run root and loaded with `-p`. It relies on these pytest hooks: `pytest_addoption`, `pytest_runtest_logreport`, `pytest_collectreport`, `pytest_deselected`, `pytest_collection_finish` and `pytest_sessionfinish`. Under pytest-xdist it also uses the optional hooks `pytest_xdist_node_collection_finished` and `pytest_testnodedown` and the `workeroutput` channel to merge the workers' rosters and deselections; xdist is not a dependency of this project. The plugin is verified on pytest 9.0.3 (the locked version, by the test suite) and by an offline probe on 9.2.0; another pytest version that changes those hooks' arguments makes a run read as unrecorded, which the gates refuse rather than score. The `_skill_source_env` autouse fixture is defined per-test-module rather than centrally — see `tests/core/test_constraints.py:9` for the pattern.

## What this codebase does NOT depend on

Worth noting because they often appear in similar projects:

- **No PyTorch / TensorFlow / JAX.** No GPU training; everything is API calls. `BootstrapFinetune` (the only DSPy component that trains weights) is explicitly excluded by the project plan.
- **No Pydantic.** Pure stdlib `dataclasses` + `typing.Protocol`. DSPy uses Pydantic internally but no Pydantic models are exposed by this codebase.
- **No FastAPI / Flask / web framework.** CLI-only.
- **No database.** All state is files (`output/`, `datasets/`, `~/.claude/history.jsonl`, etc.).
- **No async runtime.** `ParallelExecutor(num_threads=4)` uses threads, not asyncio. `pytest-asyncio` is declared but unused.
- **No Docker / container scaffolding.** Plain `uv sync` workflow.
- **No CI config in repo.** Tests are run locally via `pytest`.
