# Interfaces

The public APIs, CLIs, and data contracts the codebase exposes — both to users and to the integration points it depends on.

## CLI: `python -m evolution.skills.evolve_skill`

The primary user-facing interface.

### Required flags
| Flag | Purpose |
|---|---|
| `--skill <name>` | Skill name to evolve (resolved via `SkillSource` walk). |

### Optimizer / iteration
| Flag | Default | Notes |
|---|---|---|
| `--budget {light,medium,heavy}` | `light` (via `--iterations`) | GEPA budget. **Prefer this over `--iterations`.** |
| `--iterations <int>` | `10` | DEPRECATED. Maps `1→light`, `2→medium`, `3→heavy`; anything else collapses to `light`. |
| `--no-fallback` | off | Re-raise GEPA exceptions instead of falling back to MIPROv2. Debug only. |
| `--seed <int>` | `42` | RNG seed for dataset shuffles + DSPy optimizer. |
| `--gepa-minibatch-size <int>` | `3` | GEPA's reflective minibatch size. Default matches GEPA's own default. Bump to ~8 when the saturation pre-flight flags `weak_signal` (wider sampling window makes discriminating examples appear in ~68% of minibatches vs ~34% at default). Aborts at startup if value exceeds trainset size. |
| `--gepa-acceptance {strict-improvement,improvement-or-equal}` | `improvement-or-equal` | GEPA's acceptance criterion under the `sum(minibatch_scores)` gate. `improvement-or-equal` (default) allows plateau-equal candidates through — the literature-recommended fix for noisy LM-judge fitness where strict acceptance rejects ~50% of true-equal mutations. `strict-improvement` is the legacy `gepa<0.1.2` default; pass it only to reproduce strict-acceptance behavior for comparison runs. Mapped to GEPA's underlying `acceptance_criterion` kwarg with hyphens converted to underscores. |

### Models
| Flag | Default | Notes |
|---|---|---|
| `--optimizer-model <name>` | `openai/gpt-4.1` | Default LM bound to `dspy.configure` (eval LM). |
| `--reflection-model <name>` | `openai/gpt-5-mini` | Drives the GEPA instruction proposer. Reasoning models require `max_tokens >= 16000` (`REFLECTION_MAX_TOKENS` in `evolution/core/config.py`, value 32000). |
| `--eval-model <name>` | `openai/gpt-4.1-mini` | Judge model for scoring + dataset gen. |

### Dataset
| Flag | Default | Notes |
|---|---|---|
| `--eval-source {synthetic,golden,sessiondb}` | `synthetic` | Where eval examples come from. |
| `--dataset-path <dir>` | — | Required for `golden`; optional override for `sessiondb` output dir. A single-file golden dataset accepts `input` / `expected` / `group` aliases and reports errors as `file:line` (format in [data_models.md](data_models.md)); pre-split `train/val/holdout.jsonl` files are loaded as is. |
| `--accept-split-drift` | off | `sessiondb` only. A mined rebuild exits 1, saving nothing, when it would move a prompt recorded in `mined_split.json` across the holdout boundary (for example after changing `--seed`), when that record is unreadable or for another version/miner/assignment, or when it first adopts an existing unrecorded mined dataset. This flag accepts the new assignment and records it (`dataset.rebuild_drift` in `gate_decision.json`). |
| `--skill-source-dir <path>` | — | Repeatable. Adds a `LocalDirSkillSource` ahead of auto-discovered sources. |
| `--eval-dataset-size <int>` | `EvolutionConfig.eval_dataset_size` (150) | Total examples generated; train/val/holdout splits derived via the configured ratios. The synthetic generator treats this as a soft target — actual count may be lower for small skills. |
| `--holdout-ratio <float>` | `EvolutionConfig.holdout_ratio` (0.50) | Fraction of the dataset reserved for the holdout split (after train/val are taken). Higher → tighter bootstrap CI, smaller train+val. Under `--compile-floor` or `--closed-loop-gate-primary` it also sizes the closed-loop suite's gate holdout (a suite that pins `split` keeps its own sides). |

### Quality gate
| Flag | Default | Notes |
|---|---|---|
| `--quality-gate {strict,default,lenient,off,non-inferiority}` | `default` | Preset bundling free threshold + slope + abs ceiling + gate mode. `non-inferiority` ships variants statistically not-worse-than-baseline by more than `--inferiority-tolerance` (recommended for compression runs). `off` is misnamed — it disables the slope/ceiling but still enforces `mean >= 0`; emits a warning and recommends `non-inferiority` instead. |
| `--inferiority-tolerance <float>` | (preset; `0.05` for `non-inferiority`) | Tolerance for the non-inferiority gate: pass when `bootstrap.lower_bound >= -tolerance`. Only meaningful with `--quality-gate non-inferiority`. |
| `--growth-free-threshold <float>` | (preset) | Override growth % below which no improvement justification required. |
| `--growth-quality-slope <float>` | (preset) | Override linear coefficient on required improvement. |
| `--max-absolute-chars <int>` | (preset) | Override absolute char ceiling. |
| `--bootstrap-confidence <float>` | `0.90` | Two-sided CI confidence for the holdout improvement bootstrap. |
| `--bootstrap-resamples <int>` | `2000` | Bootstrap iterations. |
| `--knee-point-epsilon <float>` | `1/n_val` | ε for knee-point Pareto band. Only consulted by `--knee-point-strategy smallest`; the default `val-best` path defers to GEPA's val-argmax and ignores ε. Override only with calibrated reason. |
| `--knee-point-strategy {val-best,smallest}` | `val-best` | How to pick the deployed candidate from GEPA's output. `val-best` (default): defer to GEPA's `detailed_results.best_idx` — empirical calibration showed the ε-band walker picked GEPA's default on every observed run, so this path skips the band entirely. `smallest`: walk the ε-band in ascending body-char order (greedy parsimony) for users explicitly chasing compression even at val cost. |
| `--fitness-profile {balanced,compression,growth}` | `balanced` | Composite fitness weighting profile for the LLM judge. `balanced` (0.5/0.3/0.2 for correctness/procedure/conciseness) is general-purpose. `compression` (0.4/0.2/0.4) upweights conciseness for shrink-direction work. `growth` (0.6/0.4/0.0) drops conciseness so the optimizer doesn't punish necessary additions. Also selects the `BudgetAwareProposer` template: `compression` → compression-mode (cut redundancy under a tight budget), `balanced` → balanced-mode (direction-agnostic, soft ±20% target), `growth` → growth-mode (add only what feedback identifies as missing). Both the profile and the resolved proposer mode are recorded in `gate_decision.json`. |

### Proposer
| Flag | Default | Notes |
|---|---|---|
| `--bap-max-growth <float>` | `EvolutionConfig.bap_max_growth` (0.20) | `BudgetAwareProposer`'s prompt target for the reflection LM — the growth fraction the proposer asks the LM to aim for. Decoupled from `--growth-free-threshold` so the gate parameter and the proposer's prompt can be tuned independently. A user-supplied `0.0` is preserved as "no headroom" (the proposer floors at zero). |
| `--bap-safety-margin <float>` | `0.10` | Cushion subtracted from `max_growth` to absorb the reflection LM's overshoot tendency (~+8-9% observed empirically). Lower this (e.g. `0.0`) when explicitly calibrating against the gate's bar. |

### Delivery
| Flag | Default | Notes |
|---|---|---|
| `--apply` | off | On a deploy decision, copy `evolved_skill.md` over the source `SKILL.md` in place. No git operations — leaves workflow to the user. No-op (with warning) when the skill source is read-only (Claude Code plugin cache under `~/.claude/plugins/cache`). Writes only when the source `SKILL.md` still holds the text the run scored: if it changed since the run read it, nothing is written and the run exits 4 (see Exit conditions). A symlinked `SKILL.md` is written through to its target. Mutually exclusive with `--create-pr`. |
| `--patch` | off | On a deploy decision, emit a unified diff of (baseline → evolved) to stdout, labelled with the source path. Pipe to `patch`, `git apply`, or a code-review tool. |
| `--create-pr / --no-create-pr` | off | On a deploy decision, commit the evolved artifact in a temporary worktree at `origin/<base>`, verify the commit, push it to a new branch, and open a GitHub PR via `gh pr create`. The framework does not write your checkout, index or local branches (your hooks and filters still run). Uncommitted changes in your checkout are ignored. Skips cleanly when the source isn't git-backed (e.g. Claude Code plugin cache). Skips (`pr_created.reason` starts `base_changed:`, no worktree created, nothing pushed) when `origin/<base>`'s `SKILL.md` differs from the baseline the run scored, so a PR never reverts upstream edits. A PR that `create_pr` reports as failed exits 5 (see below). Mutually exclusive with `--apply` (usage error, exit 2). Requires `gh` on `$PATH`. |
| `--pr-base-branch <name>` | `main` | Target branch for the PR opened by `--create-pr`. The PR's head branch is created from `origin/<base>`. |
| `--pr-branch-prefix <prefix>` | `evolve/` | Prefix for the PR's head branch under `--create-pr`. Branch names become `{prefix}{artifact}-{timestamp}-{hex}`. |
| `--pr-draft` | off | Open the `--create-pr` PR as a draft. Recommended for personal automation pipelines that want a human review gate before merge. |
| `--pr-allow-dirty` | off | Deprecated; no effect. |

`--apply`, `--patch`, and `--create-pr` are all no-ops on a reject decision and emit a one-line stderr notice in that case. All three default off; they only fire when the user opts in.

### Misc
| Flag | Default | Notes |
|---|---|---|
| `--dry-run` | off | Validate setup; don't run optimization. |
| `--evaluate-band-on-holdout / --no-evaluate-band-on-holdout` | off | Calibration telemetry: after the picked candidate is selected, re-evaluate every candidate in the knee-point band on the holdout and write `band_holdout.json` alongside `gate_decision.json`. Adds judge calls proportional to band size × holdout examples (subsampled to ≤100). Off by default to keep production runs cheap. |
| `--max-total-cost-usd FLOAT` | off | Safety net: abort cleanly when cumulative LM cost exceeds this dollar amount. Best-effort bound: each call's cost is recorded before it returns and the next call aborts at start, so overshoot is at most one in-flight call per worker thread plus one agent run per runner. `--max-cost-usd` is accepted as an alias. 0 is accepted (aborts on the first call after any spend is recorded). Negatives rejected. Calls to a model litellm cannot price count as uncaptured, not as $0; see `--allow-unpriced-models`. Writes a `decision="aborted"` `gate_decision.json` with `cost_at_abort_usd`, `cost_ceiling_usd`, and the full `cost_summary` block. |
| `--benchmark-cmd "<shell command>"` | off | Deploy-gate hook: shell command run AFTER the framework's own deploy gate passes; nonzero exit flips the decision to `reject` with `reason="benchmark_failed"`. Receives `EVOLVED_PATH`, `BASELINE_PATH`, `RUN_DIR`, `TARGET_NAME`, `ARTIFACT_TYPE` via env. Runs under `bash -o pipefail -c` (falling back to `/bin/sh -c` when bash is not installed), so a failing stage fails a pipeline; a `| head` can make an upstream stage exit 141 and fail it. The block records the shell as `shell`. Aliases and shell functions from your interactive shell are not available. Trust boundary: the command string is yours; do not pass strings you didn't write. Adds a `benchmark` block to `gate_decision.json`. |
| `--benchmark-timeout-seconds INT` | `600` | Wall-clock cap for the `--benchmark-cmd` hook. Timeout treated as a benchmark fail with `reason="timeout"`. |
| `--closed-loop-during-evolution <suite.jsonl>` | off | Path to a closed-loop JSONL task suite. The skill-side flow drives `hermes -z` against a temporary working copy of the resolved `SKILL.md` for each task; same `--closed-loop-mode`/`--closed-loop-in-valset` semantics as `evolve_tool`. The full closed-loop flag family (`--closed-loop-mode`, `--closed-loop-saturation-threshold`, `--closed-loop-min-iters`, `--closed-loop-window-size`, `--closed-loop-in-valset`, `--closed-loop-agent-model`, `--closed-loop-task-timeout-seconds`) is wired symmetrically with `evolve_tool`. |
| `--closed-loop-gate-primary` | off | Make the closed-loop suite the deploy gate regardless of saturation band (requires `--closed-loop-during-evolution`). Splits the suite like `--compile-floor`: `--holdout-ratio`, or the pinned `split` sides; needs at least 2 tasks. Cannot be combined with `--no-saturation-check` (a usage error: the gate routes on the pre-flight's closed-loop baseline). GEPA learns on the train side; the gate is a fresh draw on the holdout side with both arms from one report. The reps=1 `+1` rule's null false-pass rate (at least 25%, 5/16 to 793/2048 for 2 to 6 gate tasks) is accepted and recorded as `cl_gate_null_false_pass`, and the console warns above 10%. |
| `--allow-unpriced-models` | off | Under a cost ceiling, a remote model litellm cannot price is refused before any spend (exit 2, no `gate_decision.json`; not checked under `--dry-run`), or aborts the run after its first call with `reason: "unpriced_model"`. This flag runs such models unmetered; their calls are tallied in `n_lm_cost_uncaptured`. Local endpoints (loopback, private or link-local IP literals, `localhost`) never need it; `0.0.0.0`, `::` and private DNS names count as remote. |
| `--closed-loop-regression-guard` / `--no-closed-loop-regression-guard` | on when `--closed-loop-during-evolution` is given | Before a skill candidate deploys, re-run the whole `--closed-loop-during-evolution` suite on the baseline SKILL.md and the candidate SKILL.md, both with frontmatter as they would ship (the compiled floor when it ships), and reject with reason `regression_guard` when the candidate fails every rep of a task the baseline passes every rep. Partial drops are reported, not vetoed; a task with any abstained rep never vetoes, so an agent timeout or runner error during a rep cannot reject a candidate. When the missing reps could still complete a veto the task is undecided and the run aborts as `regression_guard_incomplete`. Runs in every saturation band, including when the closed-loop gate decides (its net-gain rule can hide one lost task), and only when the candidate would otherwise deploy. Costs 2 × tasks × reps agent runs per deploy candidate, metered by `--max-total-cost-usd`; a capped run can finish evolution and then abort on the guard's spend. If the guard itself errors, the run is recorded as `aborted` / `regression_guard_failed` and nothing deploys. `--no-closed-loop-regression-guard` turns it off (recorded as `run_inputs.regression_guard: false`; an orchestrator spec writes `closed_loop_regression_guard: false`, which the skills adapter passes as the off-switch). Asking for it without `--closed-loop-during-evolution` is an error. Recorded in `gate_decision.json` as `regression_guard`. |
| `--regression-guard-reps N` | 3 | Reps per task for the regression guard. A guard needs the baseline to pass all N; a veto needs the candidate to fail all N. |
| `--no-saturation-check` | off | Skip the saturation pre-flight (`evolution/core/saturation_check.py`). By default, the framework scores the baseline on the holdout (and the closed-loop suite, if `--closed-loop-during-evolution` is set) BEFORE GEPA starts; non-`healthy` bands prompt for confirmation (interactive) or default-deny (non-interactive) with a `--force-saturation-check` override. Pass `--no-saturation-check` to skip the probe entirely. |
| `--force-saturation-check` | off | Run the saturation pre-flight, render the panel, but proceed regardless of band. Required to override a non-`healthy` verdict in non-interactive contexts (no TTY on stdin). Without this in such a context, the framework exits cleanly without spending GEPA budget. |

### Exit conditions
- `sys.exit(1)` if skill not found across all `SkillSource`s — prints available skills per source.
- `sys.exit(1)` if `eval_source` requires `--dataset-path` but none provided.
- `sys.exit(1)` if `sessiondb` finds no relevant examples.
- `sys.exit(1)` if holdout split has fewer than `min_holdout_size` (default 10) examples.
- Returns normally (rejection path) if static or growth-quality gate fails — `evolved_FAILED.md` + `gate_decision.json` are written.
- `sys.exit(4)` when `--apply` is refused because the source `SKILL.md` changed after the run read it, or `--create-pr` is skipped with `base_changed` because `origin/<base>` differs from the scored baseline. The decision stays `deploy`; `gate_decision.json` records `deploy_target.refused: true`, and `evolved_skill.md` and `baseline_skill.md` are kept for a hand merge.
- `sys.exit(5)` when `create_pr` returns a failed PR (a hook, the commit check, the push or `gh pr create`). The decision stays `deploy`, `gate_decision.json` records `pr_created.status: "failed"` and an `error` check, and the run artifacts are kept. An exception raised by or around `create_pr` is recorded the same way and then re-raised, so the CLI exits 1 with a traceback. A PR skipped with `base_changed` exits 4; a PR skipped for a non-drift reason (no git root, plugin cache) still exits 0.

Exit codes across the CLIs: 0 success, 1 run failure or reject, 2 usage/auth/home/unpriced-model error, 3 non-interactive denial, 4 refused deploy write, 5 failed PR.

## CLI: `python -m evolution.tools.evolve_tool`

Evolves one tool's top-level `description` field inside an MCP-shape manifest. The agent sees the full rendered manifest at evaluation time, so cross-tool regressions surface through the deploy gate.

### Required flags
| Flag | Purpose |
|---|---|
| `--tool <name>` | Tool name to evolve. Must match a `name` in the manifest. |
| `--manifest <path>` | Path to the MCP-`list_tools()`-shape JSON file. |

### Optional flags
| Flag | Default | Notes |
|---|---|---|
| `--iterations <int>` | `5` | GEPA `max_full_evals`. |
| `--fitness-profile {compression,balanced,growth}` | `balanced` | Same composite-weighting profile as `evolve_skill`. Maps to `BudgetAwareToolProposer` mode via `resolve_proposer_mode`. |
| `--quality-gate {strict,default,lenient,off,non-inferiority}` | `default` | Same preset semantics as `evolve_skill`. |
| `--max-absolute-chars <int>` | preset value | Override the description's absolute-length ceiling. |
| `--gepa-minibatch-size <int>` | `3` | GEPA's reflective minibatch size; same meaning as the skill-path flag. Bump alongside `--iterations` when the saturation pre-flight flags `weak_signal`. Aborts at startup if value exceeds trainset size. |
| `--gepa-acceptance {strict-improvement,improvement-or-equal}` | `improvement-or-equal` | Same meaning as the skill-path flag. `improvement-or-equal` (default) lets plateau-equal candidates through GEPA's acceptance gate. `strict-improvement` is the legacy `gepa<0.1.2` default; pass it only to reproduce strict-acceptance behavior for comparison runs. |
| `--apply` | off | Rewrite the source manifest file in place with the evolved description on a deploy decision. Preserves every non-target tool's description, `inputSchema`, and any `_evolution_metadata` block; every byte outside the target description is untouched (a symlinked manifest is written through to its target). No-op (with stderr notice) when the manifest is under `~/.claude/plugins/cache`. Writes only when the **selector surface** (the sorted name and description of every tool, which is all the selector prompt varies on) still matches the one the run scored; schema-only edits, metadata edits and reorderings pass, while a changed description, an added, removed or renamed tool, or a malformed manifest refuses and exits 4. A Python `*_SCHEMA` source is re-parsed and spliced at fresh offsets under the validator's lock on the tools directory. Mutually exclusive with `--patch` and `--create-pr`. |
| `--patch` | off | Emit a unified diff of (baseline → evolved) manifest JSON to stdout. Mutually exclusive with `--apply`. |
| `--create-pr / --no-create-pr` | off | On a deploy decision, splice the evolved description into `origin/<base>`'s copy of the manifest (so the PR carries only that description change), commit it in a temporary worktree, verify the commit, push, and open a GitHub PR via `gh pr create`. The framework does not write your checkout, index or local branches (your hooks and filters still run). Uncommitted changes in your checkout are ignored. Skips cleanly when the source isn't git-backed. Skips with `base_changed:` when `origin/<base>`'s selector surface differs from the scored one. Skips with `pr_unsupported_source:` for a Python `*_SCHEMA` source, whose tools span several files: use `--apply` and open the PR by hand. A PR that `create_pr` reports as failed exits 5. Mutually exclusive with `--apply` (usage error, exit 2). Requires `gh` on `$PATH`. |
| `--pr-base-branch <name>` | `main` | Target branch for the PR opened by `--create-pr`. |
| `--pr-branch-prefix <prefix>` | `evolve/` | Prefix for the PR's head branch. Branch names become `{prefix}{tool}-{timestamp}-{hex}`. |
| `--pr-draft` | off | Open the `--create-pr` PR as a draft. |
| `--pr-allow-dirty` | off | Deprecated; no effect. |
| `--seed <int>` | `42` | RNG seed for dataset splitting. |
| `--eval-source {synthetic,sessiondb}` | `synthetic` | Where the eval dataset comes from. `synthetic` runs the three-bucket generator (50%/30%/20% target-correct / confusable-neighbor / regression-detection). `sessiondb` mines Hermes sessions for `(task, invoked_tool)` pairs and re-judges them against the current manifest; misselections at judge confidence ≥0.85 become flipped-label training examples. Claude Code and Copilot logs aren't mined (no tool-call data). |
| `--accept-split-drift` | off | `sessiondb` only. A mined rebuild exits 1, saving nothing, when it would move a prompt recorded in `mined_split.json` across the holdout boundary (for example after changing `--seed`), when that record is unreadable or for another version/miner/assignment, or when it first adopts an existing unrecorded mined dataset. This flag accepts the new assignment and records it (`dataset.rebuild_drift` in `gate_decision.json`). |
| `--dry-run` | off | Build the eval dataset and stop. Useful for confirming sessiondb discovery before spending judge + GEPA budget. Returns `{"decision": "dry-run", "dataset_size": N}`. |
| `--max-total-cost-usd FLOAT` | off | Same as the skill-path flag: abort cleanly when cumulative LM cost (dataset gen + judge + GEPA + holdout eval) exceeds this dollar amount. Best-effort bound: overshoot is at most one in-flight call per worker thread plus one agent run per runner. `--max-cost-usd` is accepted as an alias. Writes a `decision="aborted"` `gate_decision.json` with `cost_at_abort_usd`, `cost_ceiling_usd`, `cost_summary`, plus the tool-path `artifact_type` and `target_tool` fields for grouping by surface. |
| `--allow-unpriced-models` | off | Same as the skill-path flag: run remote models litellm cannot price under a ceiling, unmetered (not checked under `--dry-run`). |
| `--benchmark-cmd "<shell command>"` | off | Same as the skill-path hook: shell command run AFTER deploy gate passes; nonzero exit flips to `reject`. Env vars `EVOLVED_PATH` and `BASELINE_PATH` point at the rendered manifest JSONs in the run dir. `ARTIFACT_TYPE` is `"tool_description"`. Same shell as the skill path: `bash -o pipefail`, or `/bin/sh` when bash is missing. |
| `--benchmark-timeout-seconds INT` | `600` | Wall-clock cap for the hook. |
| `--closed-loop-during-evolution <suite.jsonl>` | off | Path to a closed-loop JSONL task suite (same shape consumed by the standalone `closed_loop` CLI). Constructs a `ClosedLoopFeedbackCache` and threads it into the metric. Requires `--closed-loop-hermes-repo`. |
| `--closed-loop-hermes-repo <path>` | required when the suite path is set | Path to the hermes-agent checkout the validator should mutate in place during evolution. |
| `--closed-loop-mode {feedback,trainset,both}` | `feedback` | How the cached verdict participates in GEPA. `feedback`: append a `[CLOSED_LOOP]` block to the reflection LM's input — proposal-prompt signal only, no acceptance change. `trainset`: add behavioral `dspy.Example`s to the trainset whose score (binary pass/fail) contributes to GEPA's `sum(minibatch_scores)` acceptance — lets behavioral wins break judge ties on saturated baselines. `both`: trainset + the `[CLOSED_LOOP]` feedback block on non-behavioral examples (most expensive). |
| `--closed-loop-in-valset / --no-closed-loop-in-valset` | off | When `--closed-loop-mode` is `trainset` or `both`, also include behavioral examples in the valset (adds them to the Pareto frontier + holdout scoring). Each accepted candidate triggers another full-eval pass over the behavioral examples. |
| `--closed-loop-saturation-threshold FLOAT` | `0.95` | Min judge score over the recent window for the saturation gate to open. Only consumed in `feedback` mode (`trainset` / `both` use `gate_mode="always"`). |
| `--closed-loop-min-iters INT` | `3` | Periodic-fire floor: fire closed-loop at least every N reflective iterations even when the judge isn't saturating. `feedback` mode only. |
| `--closed-loop-window-size INT` | `8` | Number of recent judge scores the saturation gate inspects. `feedback` mode only. |
| `--closed-loop-regression-guard` / `--no-closed-loop-regression-guard` | on when `--closed-loop-during-evolution` is given | Same guard as the skill path: before a tool description deploys, re-run the whole suite on the baseline and candidate descriptions (each spliced into the live Hermes tool file) and reject a candidate that fails every rep of a task the baseline passes every rep (`reason: "regression_guard"`). Runs in every saturation band, only on a candidate that would deploy, before `--benchmark-cmd`. Costs 2 × tasks × reps `hermes -z` runs per deploy candidate. The off switch is recorded as `run_inputs.regression_guard: false`; an orchestrator spec's `closed_loop_regression_guard: false` maps to it. |
| `--regression-guard-reps N` | 3 | Reps per task for the regression guard. A guard needs the baseline to pass all N; a veto needs the candidate to fail all N. |
| `--no-saturation-check` | off | Skip the saturation pre-flight (`evolution/core/saturation_check.py`). By default, the framework scores the baseline on the holdout (and the closed-loop suite, if configured) BEFORE GEPA starts; non-`healthy` bands prompt for confirmation (interactive) or default-deny (non-interactive) with a `--force-saturation-check` override. Pass `--no-saturation-check` to skip the probe entirely. |
| `--force-saturation-check` | off | Run the saturation pre-flight, render the panel, but proceed regardless of band. Required to override a non-`healthy` verdict in non-interactive contexts (no TTY on stdin). |

`main()` rejects `--closed-loop-during-evolution` without `--closed-loop-hermes-repo`, rejects `--closed-loop-mode != feedback` without `--closed-loop-during-evolution`, and rejects `--closed-loop-regression-guard` without `--closed-loop-during-evolution`. Local imports keep the validation stack out of cold-path runs.

`--apply`, `--patch`, and `--create-pr` are all no-ops on a reject decision and emit a one-line stderr notice in that case.

### Exit conditions
- `sys.exit(1)` if `--eval-source sessiondb` produces zero usable examples — the run.log includes a per-reason drop breakdown (importer + judge stages); the suggestion is to switch to `--eval-source synthetic`.
- `sys.exit(1)` if the holdout split has fewer than `min_holdout_size` (default 10) examples.
- Returns normally (rejection path) if static or growth-quality gate fails — `evolved_FAILED.json` + `gate_decision.json` are written.
- `sys.exit(4)` when `--apply` is refused (the selector surface changed after the run read it, the manifest is malformed, a Hermes source's tools directory no longer yields any tool, or it is locked by a running validator), or `--create-pr` is skipped with `base_changed`. The decision stays `deploy` and `deploy_target.refused` is `true`.
- `sys.exit(5)` when `create_pr` returns a failed PR. The decision stays `deploy`, `pr_created.status` is `"failed"` and `deploy_target` records an `error` check. An exception raised by or around `create_pr` is recorded the same way and then re-raised (exit 1 with a traceback). A PR skipped for a non-drift reason (not git-backed, `pr_unsupported_source`) still exits 0; a `base_changed` skip exits 4.

## CLI: `python -m evolution.prompts.evolve_prompt_section`

Evolves one named section of an agent's system prompt. Two backends, selected by `--target`: `hermes` evolves a top-level string constant in Hermes Agent's `agent/prompt_builder.py` (e.g. `MEMORY_GUIDANCE`); `claude` evolves a sentinel-delimited region of a CLAUDE.md (`<!-- evolve:NAME start -->` … `<!-- evolve:NAME end -->`). Unlike the skill and tool paths, evaluation is **purely behavioral**: there is no synthetic LLM-judge signal. Every candidate is scored by running the real agent (`hermes -z` or `claude -p`) against the task suite, so the deploy gate is a `ClosedLoopValidator` run (pass-rate + win/loss), not a paired-bootstrap CI over judge scores. The agnostic core (GEPA, `ClosedLoopValidator`, scorer) is shared across both backends; `claude` is three adapter classes behind the existing AgentRunner / PromptSource / ArtifactInstaller protocols.

For `--target claude`, the validation agent runs hermetically: a fresh tmp `HOME` (no ambient `~/.claude` CLAUDE.md / plugins / memory), an OS `sandbox` settings.json confining filesystem writes to the fixture dir, `--strict-mcp-config`, and `--no-session-persistence`. Auth is subscription-based via the `CLAUDE_CODE_OAUTH_TOKEN` env var (the runner does **not** pass `--bare`, which would ignore the token). The candidate region is injected statelessly through `--append-system-prompt-file`, so the user's real CLAUDE.md is never read or written during validation — only `--apply` writes it.

The verdict is **compound**: Layer 1 is the same `expected_tools` / `forbidden_tools` membership rule as the closed-loop tool path; Layer 2 is an LLM judge that scores each `memory(action=add|replace)` call's content against the task's `expected_save_content` rubric (only tasks that declare a rubric are Layer-2 judged). A task may also assert an **action-level** verdict — set `expected_action`, `target_skill`, and `stale_token` (with a `skills_src` skill seeded into the sandbox) and the task passes only when the agent calls `skill_manage(action=patch|edit)` on the target skill and the patch actually touches the stale token. This is what makes discipline sections like `SKILLS_GUIDANCE` (proactively patch a stale skill) scorable. The candidate is spliced in for the duration of the run and the file is restored byte-for-byte afterward, reusing the tool-path backup + flock + checksum-drift machinery.

The `claude` backend adds a third verdict mode (agent-agnostic, in `score_task`): a task with `expected_action:"convention"` is scored for **convention adherence** with no LLM judge — it passes iff some shell-tool call (the task's `command_tool`, default `Bash`) used one of the task's `required_cmd_substr` (the repo wrapper the agent should use) AND no such command used any of its `forbidden_cmd_substr` (the default tool it must avoid). This targets project-specific conventions — inert in the base prompt by construction (the agent can't guess a custom wrapper) yet temptable — which is where the headroom lives; generic disciplines saturate. Claude candidates are injected statelessly via `--append-system-prompt-file` rather than spliced into the user's CLAUDE.md. A task with `expected_action:"skill_select"` scores skill routing instead: it passes iff the first non-ignored `Skill` call is in `acceptable_skills`, or no call for `[]`; it needs a catalog (the row's `skills_src` or `--skills-src`).

Behavioral triggers are often stochastic, so both the GEPA fitness and the deploy gate can run each task multiple times and score a **pass rate** rather than a single coin-flip (`--fitness-reps` / `--gate-reps`); when a candidate save/patch judge produces a rationale it is surfaced to GEPA's reflection LM as outcome-grounded feedback rather than the bare budget note. See the signal-strength note below the flag tables.

### Required flags
| Flag | Purpose |
|---|---|
| `--section <name>` | The section to evolve. For `--target hermes`: a `prompt_builder.py` top-level string constant (e.g. `MEMORY_GUIDANCE`); dict-typed constants (e.g. `PLATFORM_HINTS`) are not supported. For `--target claude`: the name of a sentinel-delimited region in the CLAUDE.md (`<!-- evolve:NAME start -->` … `<!-- evolve:NAME end -->`). |
| `--hermes-repo <path>` | Path to your hermes-agent checkout. `agent/prompt_builder.py` inside it is the splice/restore target. **Required only for `--target hermes`.** |
| `--tasks <path>` | JSONL eval suite (e.g. `evolution/validation/suites/memory_guidance.jsonl` for hermes, `evolution/validation/suites/claude_conventions.jsonl` or `evolution/validation/suites/skill_routing.jsonl` for claude). Same task shape as the closed-loop tool suite, plus an optional `expected_save_content` rubric per task for Layer 2 (hermes save tasks) or `required_cmd_substr` / `forbidden_cmd_substr` for the `expected_action:"convention"` verdict (claude), or `acceptable_skills` / `ignored_skills` for the `expected_action:"skill_select"` verdict (claude). Must contain ≥2 tasks (so the split yields a non-empty trainset and holdout). |

### Backend selection
| Flag | Default | Notes |
|---|---|---|
| `--target {hermes,claude}` | `hermes` | Which agent backend to evolve against. `hermes` evolves a `prompt_builder.py` constant scored by `hermes -z`; `claude` evolves a CLAUDE.md sentinel-region scored by `claude -p`. The agnostic GEPA + `ClosedLoopValidator` core is unchanged — `claude` swaps in `ClaudeCodeAgentRunner` / `ClaudeCodePromptSource` / `ClaudeAppendPromptInstaller` behind the existing AgentRunner / PromptSource / ArtifactInstaller protocols. |
| `--claude-md <path>` | — | **Required for `--target claude`.** The CLAUDE.md whose sentinel-delimited `--section` region is read to seed GEPA and (on `--apply`) deployed into. During validation the candidate is injected statelessly via `--append-system-prompt-file`; this file is touched only on `--apply`. |

### Optional flags
| Flag | Default | Notes |
|---|---|---|
| `--iterations <int>` | `10` | GEPA `max_full_evals`. |
| `--holdout-ratio <float>` | `0.5` | Fraction of tasks held out for the deploy gate. Clamped to keep both the trainset and holdout non-empty. Ignored (with a notice when given explicitly) for a suite whose rows all pin `split`: `"train"` / `"holdout"`; a partly pinned suite, or a pinned suite missing a side, is a load error. |
| `--seed <int>` | `42` | RNG seed for the train/holdout split (unless the suite pins it) and GEPA. |
| `--max-growth <float>` | `0.2` | Section length budget as a fraction over the baseline; passed to the `PromptSectionProposer`, whose target length is `baseline × (1 + max(0, max_growth − 0.10))` (275 chars for a 250-char baseline at 0.2, 725 at 2.0); set it higher when evolving from a short baseline that needs to grow. Advisory: an over-length candidate is not rejected. |
| `--optimizer-model` / `--reflection-model` / `--eval-model <name>` | config default | Per-role LiteLLM model overrides; resolved like the other CLIs. `--eval-model` is the Layer 2 content judge. |
| `--agent-model <name>` | config default (hermes); `sonnet` (claude) | The model the validation agent itself runs as. A deliberately weaker agent exposes more behavioral signal (a strong agent saturates the suite regardless of the prompt). For `hermes`, LiteLLM provider prefixes are stripped before `hermes -m`; for `claude`, the value is passed straight to `claude --model` and defaults to `sonnet` when unset. |
| `--layer2-threshold <float>` | `0.7` | Minimum mean content-judge score for a save task to pass Layer 2. |
| `--fitness-reps <int>` | `3` | Reps per task in the GEPA fitness eval; the score is the mean pass rate (abstentions excluded from the denominator). `1` reproduces single-run scoring. Raise it when the behavior is stochastic — a single rep makes GEPA optimize a coin-flip and overfit to lucky runs. |
| `--gate-reps <int>` | `5` | Reps per task in the deploy-gate eval; the per-task verdict becomes a pass rate and a "win" requires `evolved_rate > baseline_rate`. `1` reproduces the legacy binary gate. The gate ships the decision, so it gets the cleaner (higher-rep) signal. |
| `--task-timeout-seconds <int>` | `120` | Per-task wall-clock cap for `hermes -z`. Timeouts abstain; an abstained rep that could change the verdict makes the gate `incomplete`, which aborts the run. |
| `--max-cost-usd <float>` | `150.0` | Abort cleanly when cumulative **end-to-end** LM cost exceeds this — both in-process spend (judge + reflection + the passthrough predictor) **and** the `hermes -z` agent's own spend. Agent cost per run resolves in order: hermes `actual_cost_usd` (real billing, if > 0) → **`litellm`-priced from the captured token counts** (hermes often reports $0 for models its billing config doesn't price, so we price the tokens ourselves with the same source used for in-process cost; source `"computed"`) → hermes `estimated_cost_usd` (if > 0) → uncaptured. Computed pricing is cache-aware (`prompt_tokens` includes cache reads and writes; a cache bucket is priced separately only when the model has a price for it) and summed over delegate sessions and every model a Claude run billed. A non-finite or negative reported cost is ignored, and a malformed counter leaves its unit unpriced. The ceiling trips on the combined total. A run is only `uncaptured` when neither hermes nor litellm can price it, and a partly priced run adds its known dollars and is also counted as uncaptured: either way the unpriced part counts $0 toward the ceiling and is tallied in `n_cost_uncaptured` in the `gate_decision.json` cost block so the total is honestly marked approximate rather than silently treated as complete. The agent cost dominates behavioral runs (multiplied by `--fitness-reps`/`--gate-reps`), so this ceiling now reflects the real spend. Best-effort bound: overshoot is at most one in-flight call per worker thread plus one agent run per runner. `--max-total-cost-usd` is accepted as an alias. |
| `--allow-unpriced-models` | off | The default ceiling is always armed, so a remote model litellm cannot price (Nous Portal `Hermes-4-*`, a custom OpenAI-compatible gateway) is refused (exit 2; not checked under `--dry-run`) or aborts after its first call (`reason: "unpriced_model"`) unless this flag is passed. Local endpoints are exempt. |
| `--gepa-minibatch-size <int>` | `3` | GEPA reflective minibatch size; same meaning as the other paths. |
| `--gepa-acceptance {improvement-or-equal,strict-improvement}` | `improvement-or-equal` | Same meaning as the other paths. |
| `--apply` | off | On a deploy decision, write the evolved section into `prompt_builder.py` (or the CLAUDE.md region) in place (byte-precise AST splice, `ast.parse`-guarded, atomic). Writes only when the live section still equals the text the run read; a changed section (or a changed Claude region, or one that appeared after the run found it absent) refuses and exits 4. A Hermes `--apply` holds the validator's lock on `prompt_builder.py`'s directory. The text written is saved as `deployed_section.txt`. |
| `--create-pr` | off | **Deferred for prompt sections** — accepted and recorded as a `skipped` PR block in `gate_decision.json`, but no PR is opened (copying a full evolved `prompt_builder.py` over `origin/<base>` would carry unrelated local changes into the diff). Use `--apply` + a manual PR. |
| `--baseline-override-file <path>` | off | Start evolution from this text instead of the live section. The live section is still the splice/restore target (backed up + restored); `--apply` still writes the evolved text, and the drift check compares against the live section, not the override. A duplicated Claude region fails when the backend is built, before any spend. Use it to create headroom on an already-tuned section (e.g. a deliberately-weakened baseline) or for regression-injection ablations. |
| `--skills-src <dir>` | off | `--target claude` only. A skill catalog (a dir of `<skill>/SKILL.md`) staged as plugin `cl-candidate` for every task that doesn't set its own `skills_src`; a row's own `skills_src` wins. The GEPA scorer and the deploy gate resolve it the same way. Rejected at parse time if the dir holds no `<skill>/SKILL.md`; every `skill_select` task must resolve to a valid catalog that contains each acceptable skill before any agent runs. |
| `--agent-tools <a,b>` | every built-in tool | `--target claude` only. Comma-separated built-in tools the agent has, passed as `--tools` (e.g. `Skill` for a routing run that may only invoke skills); `Skill` is added whenever a catalog is staged. Without it every built-in tool stays available: the runner's `--allowedTools` list is only a permission allowlist, which `bypassPermissions` makes moot. |
| `--saturation-ceiling <float>` | off | Stop before GEPA when the baseline's pre-flight holdout score is at or above this value (it replaces the pre-flight's no-headroom threshold for the run). A hard stop: it denies on a TTY too and overrides `--force-saturation-check`. It also denies (`reason: "invalid_preflight"`) when the pre-flight is invalid — fewer reps scored than `holdout tasks × --fitness-reps`, or more than 5% abstained — since the stop rule can't be applied to that score. Needs the pre-flight: combining it with `--skip-saturation-check` is a usage error. The score, thresholds and rep counts are recorded as `saturation_preflight`. |
| `--skip-saturation-check` | off | Skip the saturation pre-flight entirely. |
| `--force-saturation-check` | off | Run the pre-flight, render the panel, but proceed regardless of band — required to override a non-`healthy` verdict non-interactively. Has no effect when `--saturation-ceiling` is set. |
| `--dry-run` | off | Resolve the baseline + build the modules, then stop — exercises wiring with no LM/agent calls. Writes a `decision="dry_run"` `gate_decision.json`. |
| `--output-dir <path>` | `output/prompts/<section>/<timestamp>/` | Where `gate_decision.json` and the baseline/evolved section text files land. |

### Exit conditions
- `0` on a `deploy` decision (or a `--dry-run`).
- `4` when `--apply` is refused because the live section changed after the run read it; the decision stays `deploy`.
- `1` on `reject` (the holdout deploy gate found a regression), `denied` (saturated baseline default-denied non-interactively), or `aborted` (cost ceiling).
- `ValueError` at startup if the suite has fewer than 2 tasks.

### Signal strength (read before evolving a stochastic behavioral section)
Evolving a section whose target behavior fires stochastically (e.g. proactive skill-patching) has a real precondition on **both** splits. GEPA selects on the train split, so **the train split needs at least one high-base-rate task** — a task the *intended* behavior passes reliably — for its val-argmax to tell a good candidate from the baseline; with only weak/low-base-rate train tasks, selection is noise and reverts to the baseline regardless of `--iterations` or budget. The deploy gate scores the holdout, so **the holdout needs one too**, or the gate cannot tell a real gain from noise. `val_signal_warning` (recorded in `gate_decision.json`) is that gate-signal check: it fires when the pre-flight's holdout baseline rates are degenerate (all ≈0 or all ≈1). Put high-signal tasks in **both** train (so the reflection LM learns from them and selection has a signal) and holdout (so the gate has one).

Given a high-base-rate holdout task, the rate-based deploy gate ships real improvements even when they are sub-majority: a per-task "win" requires only `evolved_rate > baseline_rate`, so a candidate that lifts a stochastic trigger from (say) 0/10 toward 4/10 is credited and deployed (`n_wins`), where the legacy binary gate would have scored both as a fail and missed it. Evolved prompts tend to be correct but more concise than a hand-tuned section, so their trigger rate is often lower than a forceful production prompt's — raising `--fitness-reps`/`--gate-reps` stabilizes the measurement of that gain rather than inflating it. Steering the proposer toward more forceful, imperative phrasing (so evolved prompts hit higher trigger rates) is an available enhancement, not a prerequisite for deployment.

## CLI: `python -m evolution.core.external_importers`

Standalone session-history importer. Useful for previewing what `--eval-source sessiondb` would produce without running the full evolution.

| Flag | Default | Notes |
|---|---|---|
| `--source {claude-code,copilot,hermes,all}` | `all` | Which session source(s) to mine. |
| `--skill <name>` | required | Target skill name. |
| `--output <dir>` | `datasets/skills/<skill>/` | Where to write `train/val/holdout.jsonl`. |
| `--model <name>` | the judge role from the Hermes config | Model for relevance scoring. Resolved once, inside scoring, after mining finds messages (an import that mines none needs no provider), and printed as `Relevance model: <model> (<source>)`; an unresolvable provider exits 2. |
| `--max-examples <int>` | `50` | Cap on generated eval examples. |
| `--dry-run` | off | Show source counts without LLM scoring. |
| `--accept-split-drift` | off | A mined rebuild exits 1, saving nothing, when it would move a prompt recorded in `mined_split.json` across the holdout boundary, when that record is unreadable or for another version/miner/assignment, or when it first adopts an existing unrecorded mined dataset. This flag accepts the new assignment and records it. |

**Note:** the standalone CLI uses `_load_skill_text(skill_name)` which expects skills under the Hermes home's `skills/`. The `evolve_skill.py` `--eval-source sessiondb` path uses the same `build_dataset_from_external` orchestration but resolves the skill via `SkillSource` instead.

## CLI: `python -m evolution.validation.closed_loop`

Closed-loop validation: drive a real Hermes Agent through a task suite with the baseline and evolved artifacts, score real tool-selection behavior, compare. Exit 0 on pass, 1 on regression — drop-in compatible with `--benchmark-cmd`.

### Required flags

| Flag | Notes |
|---|---|
| `--tool <name>` | Hermes tool whose description is being validated (e.g. `patch`). Identifies which tool file's description gets spliced. |
| `--hermes-repo <path>` | Path to your hermes-agent checkout. The tool file inside its `tools/` directory is mutated and restored. |
| `--tasks <path>` | JSONL task-suite file. Each task has `task_id`, `user_message` (with optional `{fixture_dir}` placeholder), `expected_tools`, `forbidden_tools`, `fixture_setup`; a malformed row fails at load with its `path:line` (row rules in [data_models.md](data_models.md#task-evolutionvalidationtaskpy)). |
| `--baseline <path>` | Path to the baseline tool-module file (typically `hermes-agent/tools/<file>.py` unmutated). |
| `--evolved <path>` | Path to the evolved tool-module file (an `evolve_tool --apply` output, or a hand-crafted candidate). |

### Optional flags

| Flag | Default | Notes |
|---|---|---|
| `--output-dir <path>` | `output/validation/<tool>/<timestamp>/` | Where the `validation_report.json` lands. |
| `--max-cost-usd <float>` | off | Best-effort cap on cumulative agent cost; overshoot is at most one agent run past the ceiling. On overrun the run stops, writes `validation_aborted.json` and exits 3. An agent run nobody can price counts $0 toward the ceiling and is reported as uncaptured, with a lower-bound note. |
| `--task-timeout-seconds <int>` | `600` | Per-task wall-clock cap for `hermes -z`. Timeouts count as **abstentions** in the report, not failures. An abstained rep that could change the verdict decides `incomplete`, and the CLI exits 1. |

### Exit conditions

- `0` if the two-condition decision rule passes (`evolved_pass_rate >= baseline_pass_rate` AND (`n_losses == 0` OR `n_wins >= 2 * n_losses`)).
- `1` if either condition fails (regression).
- `StaleBackupError` (non-zero exit, clear message) if a `.cl_backup` file exists from a prior crashed run — the user must `mv` it back before re-running.
- `3` if `--max-cost-usd` was exceeded: the run stops and writes `validation_aborted.json` (see [data_models.md](data_models.md#validation_abortedjson)).
- `ConcurrentRunError` if another harness or interactive `hermes` session holds the `fcntl.flock` on the target tool file's parent directory.

### Crash safety

The harness mutates the user's hermes-agent install in place. Defenses:

- `.cl_backup` written atomically before any splice, validated with `ast.parse` before being trusted for restore.
- `fcntl.flock` sentinel in the parent dir prevents concurrent harness runs from corrupting each other's restore.
- `sha256` verification after every task — a YOLO-mode agent that rewrites the spliced file mid-suite (`terminal(echo > file_tools.py)`) is caught before later tasks silently run a corrupt baseline.

## CLI: `python -m evolution.code.evolve_code` (Tier 4: tool-code repair)

Repairs one broken tool from a failing test in a throwaway worktree, behind the code deploy gate. Not GEPA — a whole-file repair loop scored by an executable oracle.

### Required flags

- `--repo <path>` — target git repo root.
- `--tool <repo-rel path>` — source file to repair (e.g. `tools/foo.py`).
- `--visible-test <repo-rel path>` — failing test fed to the repair loop.
- `--holdout-test <repo-rel path>` — a test the proposer never sees; **must differ from `--visible-test`** (a config sanity check rejects equal splits) and must pass at deploy.

### Optional flags

- `--base-ref <ref>` — git ref to repair from (default: `origin/<pr-base-branch>` with `--create-pr`, else `HEAD`).
- `--repair-rounds <n>` — max propose→test→feedback rounds (default 5).
- `--proposer-model <model>` — override the proposer LM (else resolved from Hermes config).
- `--floor-path <path>` (repeatable) — regression-floor test path(s) (default `tests/tools`).
- `--min-retain-ratio <f>` — reject a rewrite shrinking below this fraction (default 0.8).
- `--benchmark-cmd <cmd>` — full-suite floor run once at deploy (receives `WORKTREE_PATH`, `EVOLVED_PATH`, `RUN_DIR`, `TARGET_NAME`, `ARTIFACT_TYPE`). Runs under `bash -o pipefail` (or `/bin/sh` without bash); the `full_suite` block records the `shell`.
- `--create-pr` / `--pr-base-branch` / `--pr-draft` — open an opt-in **draft** human-review PR on deploy (never auto-merges). The PR file is rendered from the gated base's tool file; when `origin/<base>`'s copy differs from it, no worktree is created, `pr_created.reason` starts `base_changed:`, and the run exits 4. The PR is built in a temporary worktree, so the framework does not write your checkout (your hooks and filters still run); a PR that `create_pr` reports as failed exits 5, and an exception raised by or around it is recorded and re-raised (exit 1).
- `--require-sandbox` / `--allow-unconfined` — refuse to run tests unless the OS can confine writes to the run dir (default: allow). Also on `campaign` and the gaming audit.
- `--output-dir <path>` — default `output/code/<tool-stem>/<timestamp>`.
- `--max-cost-usd <usd>` (alias `--max-total-cost-usd`) — best-effort cap on the repair loop's LM spend; overshoot is at most one in-flight call. On overrun, including a ceiling crossed by the last proposer call, the run writes an aborted gate (`reason: "cost_ceiling_exceeded"`) before the gate or any PR runs, and exits 1. Off by default. Every gate decision carries a `cost_summary`.
- `--allow-unpriced-models` — with a ceiling set, run a remote proposer model litellm cannot price unmetered. Without it such a model is refused (exit 2, no gate) or aborts after its first call (`reason: "unpriced_model"`). Also on `campaign`, the SWE-bench campaign and `evolution.monitor` (with `--attempt-top`). `evolution.code.audit_gaming` takes no flag and fails closed on an unpriced remote model.

**Test-execution containment.** Tests run against LLM-modified source, so where the platform supports it (macOS `sandbox-exec`) their writes are confined to the run dir and the OS temp roots — enough to keep candidate code out of your checkout and home dir, not isolation (reads and network are unrestricted). Elsewhere runs proceed unconfined and say so: the posture lands in `repair_trace.json` and in `campaign_report.json`. `--require-sandbox` turns an unavailable sandbox into a startup refusal instead. A confined run that exits with a non-pytest status is reported as a containment failure rather than a test result, so a sandbox that fails to start can never read as "no failures".

Outputs `gate_decision.json` + `repair_trace.json` (rounds + final diff). **Measurement campaign:** `python -m evolution.code.campaign --repo <r> --max-organisms N [--seeds 3] [--max-cost-usd C]` harvests organisms and runs the loop at scale with a Wilson futility-stop, writing `campaign_ledger.jsonl` + `campaign_report.json`.

## CLI: `python -m evolution.monitor` (Tier 5: propose-only triage sentinel)

Scans a repo's recent git stream for repair candidates, ranks them, and writes a queue. Propose-only: never edits the repo, evolves code, or opens a PR.

### Flags

- `--repo <path>` — target repo to scan (required).
- `--since-days <n>` — scan the fix-stream this many days back (default 90).
- `--max-per-tool <n>` — cap candidates per tool (default 5); `--top <n>` — rows shown in the report (default 20).
- `--attempt-top <K>` — run the validated repair loop on the top K and annotate the queue (default 0 = scan only).
- `--max-cost-usd <cap>` — **required whenever `--attempt-top > 0`** (the CLI refuses to spend uncapped).
- `--allow-unpriced-models` — with `--attempt-top`, run a remote model litellm cannot price unmetered; otherwise it is refused (exit 2).
- `--proposer-model`, `--output-dir` (default `output/monitor/<timestamp>`).

Two-step model: the **scan** is free (pure git, no LLM, safe to schedule); the **attempt** is the only step that spends and stays manual. Outputs `triage_queue.json` + `triage_report.md`. See [`operating_the_sentinel.md`](operating_the_sentinel.md).

## CLI: `python -m evolution.orchestrator`

Runs the per-phase evolvers from one YAML run-spec, each as a subprocess, and writes `run_history.jsonl`, `summary.json` and `summary.md` under the run root (see [data_models.md](data_models.md#orchestrator-run_historyjsonl--summaryjson)).

- `--spec <path>` — the run-spec (required); `--only <phase>` — run only these phases (repeatable).
- `--resume` — skip phases already recorded in the run root's `run_history.jsonl`: passed and denied phases, and phases whose PR failed (listed under "PR not opened"; retry those by hand from the run dir, since a re-run would replace the run dir and spend a new evolution). Every other failed or aborted phase, and every dry-run row, re-runs.
- `--stop-on-error` / `--continue-on-error` — halt on a failed or aborted phase (default: continue). A phase whose deploy write or PR failed is `failed`.
- `--base-output <dir>`, `--phase-timeout <seconds>`, `--dry-run`, and `--allow-pr` (honour `create_pr` in the spec; without it every phase runs without a PR).

## Python API: `evolve()`

```python
from evolution.skills.evolve_skill import evolve

evolve(
    skill_name="github-code-review",
    iterations=10,
    eval_source="synthetic",          # synthetic | golden | sessiondb
    dataset_path=None,
    optimizer_model="openai/gpt-4.1",
    eval_model="openai/gpt-4.1-mini",
    reflection_model="openai/gpt-5-mini",
    skill_source_dirs=None,           # list[str]
    dry_run=False,
    seed=42,
    budget=None,                      # "light" | "medium" | "heavy"
    no_fallback=False,
    quality_gate="default",           # "strict" | "default" | "lenient" | "off" | "non-inferiority"
    growth_free_threshold=None,
    growth_quality_slope=None,
    max_absolute_chars=None,
    inferiority_tolerance=None,       # float, only meaningful with quality_gate="non-inferiority"
    bootstrap_confidence=None,
    bootstrap_n_resamples=None,
    knee_point_epsilon=None,
    knee_point_strategy="val-best",   # "val-best" | "smallest"
    bap_safety_margin=None,           # None falls back to BAP's 0.10 default
    bap_max_growth=None,              # None falls back to EvolutionConfig.bap_max_growth (0.20)
    eval_dataset_size=None,           # None falls back to EvolutionConfig.eval_dataset_size (150)
    holdout_ratio=None,               # None falls back to EvolutionConfig.holdout_ratio (0.50)
    evaluate_band_on_holdout=False,
    fitness_profile="balanced",       # "balanced" | "compression" | "growth"
    apply_in_place=False,             # --apply: copy evolved over source SKILL.md on deploy
    emit_patch=False,                 # --patch: emit unified diff to stdout on deploy
)
```

Returns `None`. All side effects go to `output/<skill>/<timestamp>/`. Failures are surfaced via `sys.exit(1)` (printed banner) or via the rejection-path artifacts (`evolved_FAILED.md` + `gate_decision.json`).

## SkillSource Protocol

```python
from typing import Protocol, runtime_checkable
from pathlib import Path

@runtime_checkable
class SkillSource(Protocol):
    name: str
    def find_skill(self, skill_name: str) -> Path | None: ...
    def list_skills(self) -> list[str]: ...
```

Implementations live in `evolution/core/skill_sources.py`. To plug in a new agent framework:

1. Create a class that satisfies the protocol (set `name`, implement both methods).
2. Either pass it explicitly into `EvolutionConfig.skill_sources`, or extend `discover_skill_sources()` to sniff for it.

## Output artifacts

Per-run directory: `output/<skill_name>/<YYYYMMDD_HHMMSS>/`. Contents vary by outcome:

| File | When | Contents |
|---|---|---|
| `run.log` | always | All `INFO`+ logs from the run, including `LMTimingCallback` start/end + heartbeats + litellm retries. |
| `gate_decision.json` | always (deploy + reject paths) | Structured decision payload. See [data_models.md](data_models.md). |
| `evolved_skill.md` | deploy only | Full reassembled SKILL.md with new body + original frontmatter. |
| `baseline_skill.md` | deploy only | Baseline SKILL.md verbatim (for diffing). |
| `metrics.json` | deploy only | Top-level run metrics (skill name, scores, sizes, timing, and `baseline_sha256` / `evolved_sha256` of the sibling artifact files; skill and tool). |
| `evolved_FAILED.md` | reject only | The proposed body that failed; saved for post-hoc inspection. |
| `gepa_failure.log` | only on GEPA→MIPROv2 fallback | Path is `output/<skill>/gepa_failure.log` (not per-timestamp). Contains GEPA exception + traceback. |

## DSPy integration points

- **`dspy.configure(lm=..., callbacks=[LMTimingCallback()], warn_on_type_mismatch=False)`** — done once in `evolve()`. The callback gives end-to-end LM observability; `warn_on_type_mismatch=False` silences spam from signatures that pass empty/None into `str` inputs.
- **`dspy.clients.base_lm.BaseLM` cost guard** — `_install_cost_ceiling_lm_guard()` wraps `BaseLM.__call__`, `acall` and `_process_lm_response(self, response, prompt, messages, **kwargs)`. The wrappers record each call's cost into the ledger from the response before the call returns, in the calling thread (async included), and raise `CostCeilingExceeded` at call start once the ceiling is crossed or an unpriced remote model is met. Cache hits cost $0. `tests/core/test_lm_cost_seam.py` pins the seam.
- **`dspy.LM(model, ..., request_timeout, num_retries)`** — `request_timeout` and `num_retries` are forwarded to litellm's tenacity layer. Three different timeout regimes:
  - judge LM (`fitness.py`): `request_timeout=60, num_retries=5`
  - dataset gen LM (`dataset_builder.py`): `request_timeout=120, num_retries=5`
  - reflection LM (`evolve_skill.py:_default_gepa_runner`): `request_timeout=300, num_retries=2` (lower retries to fast-fail and trigger MIPROv2 fallback)
- **`dspy.GEPA(metric, auto, reflection_lm, seed, track_stats=True, instruction_proposer=...)`** — `track_stats=True` is required for knee-point selection; `instruction_proposer=BudgetAwareProposer(...)` is required for the char budget.
- **`dspy.MIPROv2(metric, auto="light", init_temperature=0.5, seed)`** — fallback only. Requires the `[miprov2]` extra (lazy `optuna` import).
- **`dspy.utils.parallelizer.ParallelExecutor(num_threads=4, disable_progress_bar=True)`** — used for holdout evaluation through `evolution/core/holdout_eval.py::score_holdout`, which returns `(mean, per_example)` and raises `HoldoutIncomplete` (or scores 0.0 under `on_unscored="score_zero"`) for a row whose forward pass or metric raised. `dspy.Evaluate` is still what GEPA uses internally for its own minibatch and valset scoring.

## litellm integration points

- **`litellm.failure_callback`** — module-level list. `register_litellm_failure_callback()` appends `_log_litellm_failure` if not already present. Idempotent + lock-guarded.
- **`litellm.success_callback`** — records cost for direct litellm calls only. It skips any call made under the `BaseLM` guard, which has already recorded it from the response, so no call is counted twice.
- The callback signature is litellm's documented `(kwargs, exception, start_time, end_time)` shape. Logged at `WARNING`.

## Test surfaces locked by tests (don't break without versioning)

These are technically internal but tested directly because downstream calibration scripts depend on them:

- `_write_gate_decision(output_dir, payload) -> Path` — keep filename `gate_decision.json`.
- `gate_decision.json` schema fields — `tests/skills/test_evolve_skill_validation_flow.py:TestGrowthGateDecisionSchema` and `TestStaticValidationShortCircuitsBeforeHoldout` lock `schema_version="5"` plus the full key list. See [data_models.md](data_models.md).
- `_dataset_payload(dataset)` — `size_total`, `size_train`, `size_val`, `size_holdout`, `sources` (per-source counter; "unknown" bucket for `source=""`), `cross_split_duplicate_prompts`, and `split_groups` when any row is grouped. Locked by `TestDatasetPayloadHelper`, `TestDatasetPayloadCrossSplit` and `TestDatasetPayloadSplitGroups`.
- `_knee_point_payload(pick)` — applied/skipped shapes both locked by `TestKneePointPayloadHelper`.
- `paired_bootstrap()` return shape — `mean`, `lower_bound`, `upper_bound`, `n_examples`, `n_resamples`, `confidence`, plus `resampled_by`, `n_groups`, `min_groups`, `session_mean_delta`, `interval_available` (and `reason`) on a grouped holdout, where the bounds can be `null`. Calibration scripts depend on these key names and keep session-resampled runs out of their row-interval strata.
- `SyntheticDatasetBuilder` LM construction — `tests/core/test_dataset_builder.py:TestSyntheticGeneratorLMConfig` asserts `max_tokens=16000` (regression guard against the JSON-truncation bug at `eval_dataset_size=60`).

## Environment variables

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Required by litellm for the OpenAI models in the defaults. |
| `HERMES_HOME` | Hermes home for model resolution, session mining and the closed-loop agent's config, used literally (no `~` expansion). A root still follows its `active_profile`; unset → active profile, then `~/.hermes`. See `docs/model_resolution.md`. |
| `SKILL_SOURCES_HERMES_REPO` | Points `HermesSkillSource` at a custom repo location. Falls back to `~/.hermes/hermes-agent` then a sibling `hermes-agent/` checkout. |

`HERMES_AGENT_REPO` (without the `SKILL_SOURCES_` prefix) is a legacy alias seen in older shell snippets — only `SKILL_SOURCES_HERMES_REPO` is read by current code.

## Logging conventions

`evolution/skills/evolve_skill.py:30` calls `logging.basicConfig(level=INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")` at module import. Format is matched by the per-run `FileHandler`.

Logger names follow the module path: `evolution.skills.budget_aware_proposer`, `evolution.core.lm_timing_callback`, etc. Filter on these to isolate signal in `run.log`.
