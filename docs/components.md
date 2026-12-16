# Components

Reference of the major modules in `evolution/`. Each entry: what it owns, the public surface, and the load-bearing implementation details that aren't obvious from the signatures.

## evolution/skills/evolve_skill.py — CLI + orchestrator

**Owns:** the end-to-end `evolve()` flow and the Click CLI (`main`).

**Public surface:**
- `main()` — Click command. CLI flags map 1:1 onto `evolve()` kwargs.
- `evolve(skill_name, ...)` — the orchestrator function. Importable and used directly by tests.
- Internal helpers tested directly: `_write_gate_decision`, `_dataset_payload`, `_knee_point_payload`, `_holdout_evaluate_with_metric`, `_resolve_budget`, `_default_gepa_runner`, `_default_mipro_runner`, `_print_fallback_banner`, `_build_optimizer_and_compile`.

**Phases inside `evolve()` (numbered headers in source):**
1. Find + load the skill via `find_skill(name, config.skill_sources)`.
2. Build or load eval dataset (synthetic / golden / sessiondb).
3. Validate baseline static constraints (warn-only — never blocks the run).
4. Configure DSPy LM + `LMTimingCallback`; build judge + GEPA-shaped metric.
5. Run GEPA (or MIPROv2 fallback) via `_build_optimizer_and_compile`.
5b. Candidate selection from `optimized_module.detailed_results.candidates`: the default `val-best` path deploys GEPA's val-argmax; `--knee-point-strategy smallest` walks the ε-band via `select_knee_point` (skipped on MIPROv2 fallback — no `detailed_results`).
6. Reassemble evolved frontmatter + body.
7. Static constraints on evolved artifact — short-circuit reject before holdout if any fail.
8. Fail-closed `score_holdout` baseline + evolved against holdout (≈ 2 × |holdout| judge calls); an unscored row aborts with `holdout_incomplete`.
9. `paired_bootstrap()` on per-example deltas → `validate_growth_with_quality()` → write `gate_decision.json`.
10. On deploy: write `evolved_skill.md`, `baseline_skill.md`, `metrics.json`.

**Quality-gate presets:** `_QUALITY_GATE_PRESETS` defines `strict`, `default`, `lenient`, `off`. CLI `--quality-gate` picks one; individual `--growth-free-threshold` / `--growth-quality-slope` / `--max-absolute-chars` flags override the preset.

**`--closed-loop-gate-primary` splits the suite.** With `--closed-loop-during-evolution`, the closed-loop suite is split once like `--compile-floor` (`split_train_holdout`: `--holdout-ratio`, or the pinned `split` sides) and needs at least 2 closed-loop tasks; `--no-saturation-check` with the flag is a usage error, because the gate routes on the pre-flight's closed-loop baseline. GEPA's metric, feedback cache and behavioral trainset/valset see the train side only; the saturation pre-flight and the deploy gate score the holdout side. The gate is one fresh validation report that carries both arms, so the baseline is paired with the evolved arm (`baseline_cl_pairing: "gate_paired"`); the pre-flight's baseline vector is kept only as `preflight_baseline_closed_loop_per_example` for contrast. A baseline task that abstained in the gate draw aborts the run as `cl_eval_incomplete` (`baseline_errored_draw: "gate"`). The compiled-floor fallback is judged against its own draw's baseline and is skipped (`floor_skipped_reason`, with the abstained ids in `floor_baseline_abstained_tasks`) when that baseline abstained or no paired baseline exists. With `--compile-floor` as well, the suite is split once and the floor is compiled from the same train side. The `+1` rule at reps=1 has a null false-pass rate of at least 25% for any gate size (5/16 to 793/2048 for 2 to 6 gate tasks, worst case p=0.5), so each skill CL-primary verdict records `cl_gate_null_false_pass` and prints a `CL-primary gate null false-pass` warning above 10%, which fires on every skill CL-primary verdict at `required_gain` 1. The A/A noise floor is scoped to the gate task ids; gate tasks the noise sidecar never measured are listed in `noise_floor_missing_task_ids` with a warning. Without the flag and without `--compile-floor`, a skill CL-primary verdict in the `weak_signal` band uses the whole suite (`closed_loop_gate_scope.split: "whole_suite"`) but is read the same way: one paired gate draw, with the same recorded fields. The tool path keeps its unpaired pre-flight baseline (`preflight_unpaired`).

**Output dir is created up-front** (right after the dry-run check) so the `FileHandler` captures dataset-gen LM calls + GEPA reflection + holdout eval all in one `run.log`.

## evolution/skills/skill_module.py — SKILL.md ↔ dspy.Module bridge

**Owns:** loading, parsing, wrapping, and reassembling SKILL.md files.

**Public surface:**
- `load_skill(path) -> dict` with keys `path`, `raw`, `frontmatter`, `body`, `name`, `description`.
- `find_skill(name, sources) -> Path | None` — walks the `SkillSource` list, first match wins.
- `SkillModule(skill_text)` — `dspy.Module` exposing `.skill_text` property and `forward(task_input)`.
- `reassemble_skill(frontmatter, evolved_body) -> str` — rejoin into a complete SKILL.md.

**Implementation note (load-bearing):** `SkillModule.__init__` constructs a `dspy.ChainOfThought(TaskWithSkill)` then immediately overwrites `self.predictor.predict.signature` via `with_instructions(skill_text)`. GEPA's `named_predictors()` walks `Predict.signature.instructions` to find mutable parameters, so the skill body has to live there. The `TaskWithSkill` docstring is intentionally a placeholder.

**Body kept as scored:** `reassemble_skill` writes the GEPA-mutated body after the real header with only leading whitespace trimmed, even when the body opens with its own `---` block; the header is already closed, so agents read that block as body text, and the shipped file is the one the optimizer scored. `split_frontmatter` recognises a header only as a first line of `---` and the next line of `---`.

## evolution/skills/budget_aware_proposer.py — char-budget reflection prompt

**Owns:** the GEPA `instruction_proposer` that bakes a length budget into the reflection LM's prompt.

**Public surface:**
- `BudgetAwareProposer(baseline_chars, max_growth=0.2, safety_margin=0.10)` — call instance is `__call__(candidate, reflective_dataset, components_to_update) -> dict[str, str]`.

**Incomplete replies:** `_propose_checked` runs the reflection predictor inside `lm_role("reflection")` and raises `LMOutputTruncated` / `LMOutputUnverified` for a truncated or unknown final response, which GEPA logs and skips. `proposals_attempted`, `proposals_truncated` and `proposals_unverified` back `reflection_counts()` (the `reflection_proposals` block) and `all_proposals_incomplete()`, true when at least one proposal was attempted and every one was incomplete. `BudgetAwareToolProposer` and `PromptSectionProposer` inherit the counters and the checked call. `REFLECTION_MAX_TOKENS` (`evolution/core/config.py`) is the one output cap every GEPA reflection LM uses.

**Implementation notes:**
- Required because `gepa.optimize`'s `reflection_prompt_template` kwarg is unconditionally rejected when `DspyAdapter` is in use (`gepa/api.py:317-321`). DSPy's documented extension point is `instruction_proposer: ProposalFn` on `dspy.GEPA`.
- Prompt-engineering choices are deliberate (countdown framing, "at most N chars", loss-frame, one-shot tight example) — references are inline in the source.
- `safety_margin` (default 0.10) tightens the prompt's stated target relative to the validator's bar to compensate for observed ~8-9% LM overshoot. Default lands at +10pp prompt vs +20pp validator.
- Soft enforcement: if the LM overshoots, log `WARNING` but pass the proposal through — hard truncation would corrupt mid-sentence and could lose the very change that helped.

## evolution/skills/knee_point.py — ε-band candidate selector (opt-in)

**Owns:** the ε-band walk behind `--knee-point-strategy smallest` — picking the most parsimonious candidate within ε of the best valset score. The default `val-best` path bypasses this and deploys GEPA's val-argmax; calibration found the band walk re-picks argmax at small N ([reports/calibration_findings.md](../reports/calibration_findings.md)).

**Public surface:**
- `select_knee_point(candidates, val_aggregate_scores, n_val, static_validator, gepa_default_idx, epsilon=None) -> CandidatePick`
- `CandidatePick` dataclass — frozen, carries the picked module + diagnostics needed to debug the choice (band size, ε, fallback reason, picked vs GEPA-default body chars, full band roster).

**Default ε:** `1 / n_val` — "one valset example's worth of disagreement." Override with caution; tightening it narrows the band and biases selection back toward the GEPA default.

**Iteration order:** ascending `body_chars`, tiebreak `-val_score`, then `idx`. First candidate whose `static_validator(text)` returns all-passed is picked. If every band candidate fails static, falls back to `gepa_default_idx` and records `fallback="static_failed_all"`.

**Ties in the band:** the `smallest` band edge (`val_score >= best - epsilon`) is compared with the same 1e-12 tie tolerance, so a candidate exactly one val example behind stays in the band whatever the float summation order.

**Why parsimony:** it's a legitimate regularizer (MDL / Occam) and is uncorrelated with the "lucky on N" noise that drives GEPA's overfit on small valsets.

## evolution/core/config.py — EvolutionConfig dataclass

**Owns:** the single source of truth for run parameters.

**Public surface:** `EvolutionConfig` dataclass (all fields documented inline, defaults included).

**Important:** `skill_sources` uses `field(default_factory=lambda: discover_skill_sources())`, so the discovery walk runs at config-construction time. Tests use a `_skill_source_env` autouse fixture (see `tests/core/test_constraints.py:9`) to point this at a fake repo.

## evolution/core/skill_sources.py — pluggable SKILL.md discovery

**Owns:** the layout-specific glue between agent frameworks and the optimizer.

**Public surface:**
- `SkillSource` Protocol with `name: str`, `find_skill(name) -> Path | None`, `list_skills() -> list[str]`.
- `HermesSkillSource(root)` — Hermes layout `<root>/skills/<category>/<name>/SKILL.md`. Direct dir-name match first, then frontmatter `name:` fuzzy match.
- `ClaudeCodeSkillSource(plugins_cache=~/.claude/plugins/cache)` — Claude Code layout `<vendor>/<plugin>/<version>/skills/<name>/SKILL.md`. Highest-version wins on collision.
- `LocalDirSkillSource(root)` — generic flat `<root>/<name>/SKILL.md`. Escape hatch for Codex / openclaw / custom.
- `discover_skill_sources(explicit_dirs=None) -> list[SkillSource]` — builds the priority-ordered default list.

## evolution/core/dataset_builder.py — eval dataset construction

**Owns:** generating + loading + saving eval datasets with train/val/holdout splits.

**Public surface:**
- `EvalExample` dataclass (`task_input`, `expected_behavior`, `difficulty`, `category`, `source`).
- `EvalDataset` dataclass (`train`, `val`, `holdout` lists). Supports `save(path)`, `load(path)`, `to_dspy_examples(split)`, `all_examples` property.
- `SyntheticDatasetBuilder(config).generate(artifact_text, artifact_type, num_cases)` — uses `dspy.ChainOfThought(GenerateTestCases)` against the judge model.
- `split_for_group(key, *, seed, train_ratio, val_ratio, holdout_ratio)` — the split a `split_group` key hashes to; `split_examples` uses it for grouped rows and the seeded row shuffle for ungrouped ones. `mined_group_of(msg)` gives a mined message's key; `drop_cross_split_prompts(messages, split_of)` drops every copy of a prompt whose copies hash to different splits.
- `GoldenDatasetLoader.load(path, seed)` — loads `train/val/holdout.jsonl` if present, else single-file with auto-split. Single-file rows may use the native keys or the `input` / `expected` / `group` aliases; a malformed row raises `GoldenCaseError` (`<file>:<line>: <reason>`) instead of a bare parse or type error.

**Load-bearing settings on the synthetic generator:**
- `max_tokens=16000` on the judge LM. Bumped from 4000 after `eval_dataset_size=60` truncated JSON output mid-string. Without this: JSONDecodeError → process exit.
- `request_timeout=120, num_retries=5` — dataset gen is a single bursty call; 5×120s = 10min worst case.

**Split logic** (synthetic): ratios from `EvolutionConfig.train_ratio` / `val_ratio` / `holdout_ratio` are normalized to actually sum to 1; holdout is no longer just "whatever's left." Default ratios `0.5/0.40/0.50` normalize to ≈ 0.36/0.29/0.36 of N (≈ 54/43/53 at the current `eval_dataset_size=150` default).

## evolution/core/external_importers.py — session-history mining

**Owns:** the `--eval-source sessiondb` path. Mines real usage from local AI tools.

**Public surface:**
- `ClaudeCodeImporter.extract_messages(limit)` — reads `~/.claude/history.jsonl` (user inputs only).
- `CopilotImporter.extract_messages(limit)` — reads `~/.copilot/session-state/*/events.jsonl` (user + assistant pairs).
- `HermesSessionImporter.extract_messages(limit)` — reads `<Hermes home>/state.db`, the canonical store. Legacy `<Hermes home>/sessions/*.json` is read only when `state.db` is absent; a present but unreadable (locked, corrupt, unexpected schema, permission-denied, not a regular file) or empty `state.db` yields no sessions and one logged warning naming the path and the cause. A locked database waits up to 5 s before it counts as unreadable. Each session carries a `lineage_id`, its topmost ancestor through `parent_session_id` (`resolve_lineage_roots`: cycles collapse to the smallest member, a dangling parent id is the root, no depth cap); a `state.db` without that column makes every session its own lineage. `iter_hermes_session_lineages()` yields `(session_id, lineage_id, messages)` and `iter_hermes_sessions()` is its 2-tuple wrapper; mined messages are keyed `hermes:session:<lineage root>`. It logs INFO `Merged N physical Hermes sessions into M lineages` once per run when the counts differ, and, when a legacy session file is mined, one WARNING that legacy files carry no lineage so compressed or branched conversations may straddle the train/holdout split.
- `RelevanceFilter(model, seed).filter_and_score(messages, skill_name, skill_text, max_examples)` — collapses repeated prompts (`dedupe_mined_messages`), then a cheap heuristic ranking, then LLM relevance scoring.
- `dedupe_mined_messages(messages) -> (survivors, n_dropped)` — one message per `prompt_dedup_key`, preferring a copy with a non-blank assistant response, at the prompt's first position.
- `evolution/core/split_snapshot.py` — `save_mined_split(dataset, path, ...)` saves a mined dataset plus `mined_split.json` (digest → side per prompt, accumulated), sets `dataset.rebuild_drift` and raises `SplitDriftError` before writing when `blocks(drift)` and the caller did not accept it; `read_recorded_split` classifies the directory's prior record as `none`, `not_mined`, `incompatible`, `unreadable`, `snapshot` or `bootstrap`.
- `build_dataset_from_external(skill_name, skill_text, sources, output_path, model, max_examples, seed, accept_split_drift)` — orchestration entry point used by both the standalone CLI (`python -m evolution.core.external_importers`) and `evolve_skill.py`.

**Hermes content envelope.** Stored content beginning `\x00json:` is decoded through `evolution/core/hermes_content.py` by the `state.db` reader; the legacy session reader sees list-valued content rather than envelopes and projects it the same way. A user turn with any non-text or malformed part, or a malformed envelope, becomes `""`: it stays as a turn boundary and is not mined as a prompt. An assistant turn keeps its text parts and its tool calls.

**Relevance model.** `--model` defaults to `None`; `RelevanceFilter.filter_and_score` resolves the judge role from the Hermes config once, inside scoring, after mining finds messages (an import that mines none needs no provider), prints `Relevance model: <model> (<source>)` and builds the LM with `instantiate_lm`, so Codex and Nous factories are honoured. A `HermesProviderError` exits 2.

**Secret detection** (`SECRET_PATTERNS` regex) runs on every imported message. It is anchored to known key formats to minimize false positives on prose: Anthropic, OpenRouter, OpenAI, GitHub, Slack, Notion and AWS keys, `Authorization`/`Proxy-Authorization` headers, Bearer tokens, PEM private keys, common env-var names and common assignment patterns; `SECRET_PATTERNS` is the authoritative list. Most token prefixes need a left boundary; AWS key IDs and 20+-char Bearer tokens match anywhere. Matched messages are dropped silently.

**JSON parse hardening** (`_parse_scoring_json`): tries direct `json.loads`, falls back to balanced-brace extraction (not regex — `r'\{[^}]+\}'` breaks on nested braces).

## evolution/core/fitness.py — LLM-as-judge + GEPA metric

**Owns:** scoring agent outputs and producing GEPA-compatible metric callables.

**Public surface:**
- `FitnessScore` dataclass with `correctness`, `procedure_following`, `conciseness`, `length_penalty`, `feedback`, and a `composite` property (`0.5*c + 0.3*pf + 0.2*con - length_penalty`, clamped to [0,1]).
- `LLMJudge(config)` with `score(task_input, expected_behavior, agent_output, artifact_size=None, max_size=None) -> FitnessScore`. Uses `dspy.ChainOfThought(JudgeSignature)` against the eval model.
- `make_skill_fitness_metric(judge, baseline_skill_text, max_growth) -> callable` — closure returning the GEPA-shaped 5-arg metric.
- `JudgeScoreReader(judge)` — built before a judge call; `read(raw)` returns `_clamp_to_unit(raw)` unchanged and counts the string's class under the current judge arm via `COST_LEDGER.record_judge_score`. A ledger reset during the call drops the record, and a telemetry failure is logged, never raised. Used by the skill, tool and memory-save judges.

**Why scores are typed `str`** in `JudgeSignature.OutputField`: scores arrive as text from the LLM and are parsed and clamped to `[0,1]` in `_clamp_to_unit()` (out-of-range values clamp to 0.0/1.0, NaN gives 0.0, +inf gives 1.0, and the neutral 0.5 is only for strings `float()` cannot parse, including `8/10` and `80%`). Declaring them as `str` keeps the typeguard quiet without per-field float-coercion ceremony.

**Empty-output handling:** if `prediction.output` is empty, the metric returns `score=0.0, feedback="Agent produced empty output"` and logs `WARNING`. Empty output is a real upstream failure signal (timeout, content filter, malformed prompt) that GEPA can't otherwise distinguish from a wrong answer.

**`_augment_feedback_with_pred_trace`** appends two blocks when `pred_trace` is set (predictor-level call site, not module-level):
- `[BUDGET]` line with current vs baseline chars + growth %, so the reflection LM sees when it's bloated.
- `[REASONING]` block quoting the predictor's chain-of-thought (truncated at 500 chars).

Score is **never** modified by `pred_trace` enrichment — GEPA enforces score equality across both call sites (warns and overrides if they diverge).

**`_augment_feedback_with_closed_loop`** appends a `[CLOSED_LOOP]` (or `[CLOSED_LOOP-NOISY]` when `|Δpass_rate| < 0.15`) block to the feedback string when a `ClosedLoopFeedbackCache` is wired in and the saturation gate fires (pred_trace-gated, same as the budget hint). The block carries the closed-loop decision, win/loss/tie counts, and per-task diffs for tasks whose verdict changed between baseline and evolved. Score is still untouched on this path — only feedback. Used when the metric is configured with `closed_loop_cache=` (see `closed_loop_feedback.py` and `--closed-loop-during-evolution` on `evolve_tool`).

**`_score_behavioral_example`** is the behavioral-example branch. The metric's top-of-closure check `if hasattr(prediction, "_closed_loop_task_id"):` routes a behavioral `dspy.Example` (one per closed-loop task, added to the trainset when `--closed-loop-mode trainset|both`) to this helper. It reads `_candidate_text` + `_closed_loop_task_id` off the Prediction (stuffed there by `ToolModule.forward` on the behavioral branch), asks the cache for the per-task verdict, and returns `Prediction(score=float(verdict.passed), feedback="[BEHAVIORAL] task <id>: pass|fail|abstain …")`. Judge is never called on behavioral examples. Score is deterministic over candidate text (cache key) so GEPA's predictor-vs-module byte-identity contract holds automatically.

**LM hardening:** `request_timeout=60, num_retries=5` on the judge LM. 60s = 6× P99 of slowest observed `gpt-4.1-mini` call (9.8s). 5×60s = 5min worst case before raising.

## evolution/core/behavioral_example.py — closed-loop task → dspy.Example builder

**Owns:** the function that turns a closed-loop `TaskSuite` into a list of `dspy.Example`s suitable for injection into GEPA's trainset (or valset).

**Public surface:**
- `build_behavioral_examples(suite: TaskSuite) -> list[dspy.Example]` — one example per task in the suite, stable-ordered by `task_id`. Each example carries a `closed_loop_task_id` marker the fitness metric routes on, plus the suite's original `user_message` as a placeholder `task` field (not consumed by the behavioral branch; kept for debuggability). Both fields are marked as input keys via `.with_inputs("task", "closed_loop_task_id")` so DSPy passes them to `ToolModule.forward()` via `program(**example.inputs())`.

**Why this exists:** behavioral examples are how closed-loop signal enters GEPA's `sum(minibatch_scores)` acceptance arithmetic. The metric's behavioral branch scores `float(verdict.passed)` and the result lands in the same minibatch sum the judge contributes to — so a candidate that wins a behavioral task its predecessor failed adds +1.0 to the sum and breaks judge ties on saturated baselines.

## evolution/core/closed_loop_feedback.py — closed-loop verdict cache + deterministic feedback rendering

**Owns:** the integration seam between `ClosedLoopValidator` and the GEPA loop — runs validator, caches results by candidate text, and renders verdicts as deterministic text blocks for the reflection LM's feedback channel.

**Public surface:**
- `ClosedLoopFeedbackCache(validator, suite, tool_name, baseline_description, saturation_threshold=0.95, min_iters=3, window_size=8, gate_mode="sampled")` — single instance per `evolve_tool`/`evolve_skill` run. Threading-locked so parallel scoring workers (GEPA's `Evaluate` and the holdout scorer) don't race into `ConcurrentRunError` from the validator's cross-process flock. Tmp dir for baseline/evolved manifest JSON lives for the cache's lifetime; OS reclaims at process exit.
- `.record_judge_score(score)` — call from the metric on every invocation; feeds the saturation gate's recent-window history.
- `.should_run() -> bool` — the gate. `gate_mode="sampled"` (default, opportunistic feedback-only use): fire when `min(recent_window) >= saturation_threshold` OR `iters_since_last_run >= min_iters`. `gate_mode="always"` (selection-affecting trainset use): always open — every novel candidate must score every time.
- `.get_or_run(candidate_text) -> Optional[ValidationReport]` — cache key is `sha256(candidate + suite.sha256)`. Cache hit returns cached report; miss writes the candidate's description into a tmp JSON manifest and calls `validator.validate()`. Validator failures (`ConcurrentRunError`, `StaleBackupError`, `ChecksumDriftError`) log `WARNING` and return `None` — closed-loop failure must never take the GEPA run down.
- `.get_task_verdict(candidate_text, task_id) -> Optional[TaskResult]` — calls `get_or_run` and indexes `report.evolved.tasks` by `task_id`. Returns `None` if the gate is closed or the validator raised a swallowed error or the task isn't present.
- `.force_run(candidate_text) -> ValidationReport` — same shape as `get_or_run` but bypasses `should_run()` and propagates validator exceptions (instead of logging + returning `None`). Used by the saturation pre-flight (`evolution/core/saturation_check.py`) to fire the validator on the baseline once before any judge scores have been recorded — in default `gate_mode="sampled"`, `should_run()` returns `False` until either a judge score saturates or the periodic floor elapses, so `get_or_run` would silently no-op at preflight time. Preserves the "next `get_or_run` is allowed to fire immediately" guarantee by resetting `_iters_since_last_run` to `min_iters` (the same value `__init__` uses), so the saturation gate's first-fire allowance for downstream callers is intact.
- `.task_messages -> dict[str, str]` — each suite task's raw `user_message` by `task_id`, so the metric's feedback rendering doesn't re-read the suite file.
- `render_feedback_block(report: ValidationReport, task_messages=None) -> str` — module-level function. Takes the message map from the cache (the metric passes `cache.task_messages`); without a mapping it falls back to reading `report.task_suite_path`. Renders the cached report as a deterministic `[CLOSED_LOOP]` block (or `[CLOSED_LOOP-NOISY]` when `|Δpass_rate| < 0.15`) with decision, decision_reasons, win/loss/tie counts, and per-task diffs for tasks whose verdict changed. Determinism is required because GEPA hashes reflective-dataset entries for caching.

**Two use modes**, both wired through `evolve_tool` CLI flags:

1. **Feedback enricher** (`--closed-loop-mode feedback`, default): the metric's `_augment_feedback_with_closed_loop` helper calls `get_or_run` on the candidate currently under reflection, then appends the rendered block to the metric's `dspy.Prediction.feedback`. Saturation-gated so it only fires when the judge has converged. Score is unchanged.
2. **Trainset score channel** (`--closed-loop-mode trainset`): `build_behavioral_examples(suite)` injects per-task `dspy.Example`s into the trainset. The metric's behavioral branch calls `get_task_verdict` on each behavioral example and returns the binary verdict as score. Behavioral wins contribute to `sum(minibatch_scores)`, breaking judge ties at acceptance.

## evolution/core/saturation_check.py — pre-flight that detects doomed runs

**Owns:** the pre-GEPA probe that scores the baseline on the holdout (and the closed-loop suite, if configured), classifies the result into one of four bands, and lets the call site decide whether to prompt for confirmation or default-deny. Independent of any GEPA-side change; mirrors the shape of `evolution/core/auth_check.py` (pure helper returns a structured report; rendering + exit handled by the call site).

**Public surface:**

- `SaturationBand: Literal["healthy", "no_headroom", "weak_signal", "uniform_failure"]` — the four-band classification.
- `DEFAULT_THRESHOLDS: dict[str, float]` — `no_headroom_synthetic=0.99`, `weak_signal_synthetic=0.95`, `no_headroom_closed_loop=0.95`, `uniform_failure_closed_loop=0.15`.
- `SaturationReport` dataclass — the contract between the helper and the call site. Carries the band, holdout score + per-example list (reused downstream for cache reuse), the closed-loop score + per-example list when present, the band-specific suggestion strings, and the thresholds that produced the band.
- `saturation_preflight(*, baseline_module, holdout_examples, metric, lm, closed_loop_cache=None, baseline_artifact_text=None, thresholds=None, suite_path=None, floor_text=None, on_unscored="raise", holdout_detail=None) -> SaturationReport` — pure function. Scores baseline via `_score_baseline_on_holdout` (a thin wrapper around `score_holdout`, carved out so tests can patch the scoring boundary), then fires `closed_loop_cache.force_run(baseline_artifact_text)` when the cache is provided. Raises `ValueError` on empty `holdout_examples` before any LM call, and `HoldoutIncomplete` when a row could not be scored and `on_unscored` is `"raise"` (the default).
- `holdout_detail` — when a callable is given, the baseline holdout is scored with `score_holdout_rows` directly rather than through `_score_baseline_on_holdout`, and the per-row details land on `SaturationReport.holdout_details` (`None` otherwise). The tool path passes the chosen-tool reader so the neighbor routing report can reuse the pre-flight baseline's choices.
- `render_saturation_panel(report, console=None) -> None` — emits a one-line dim acknowledgement for the `healthy` band, or a Rich `Panel` (yellow border) with band, score lines, and bulleted suggestions for the warn bands.
- `interactive_confirm(prompt="Continue anyway? [y/N] ") -> bool` — reads stdin; returns `True` only for `{y, yes}` case-insensitive. Catches `KeyboardInterrupt` and `EOFError`, returning `False` (treats as "n", no traceback noise).
- `is_non_interactive() -> bool` — `not sys.stdin.isatty()`. Call sites use it to decide between prompting and printing the override hint.

**Band classifier logic** (`_classify_band`, in priority order):

1. **`uniform_failure`** if `closed_loop_score is not None AND closed_loop_score <= 0.15` — validator agent too weak to use the artifact at all; signal isn't discriminating.
2. **`no_headroom`** if either:
   - `holdout_score >= 0.99 AND closed_loop_score is None` — only signal available is the judge, and it's pegged, OR
   - `closed_loop_score >= 0.95 AND holdout_score >= 0.95` — both signals effectively saturated. The `holdout_score >= 0.95` gate on this clause keeps `(synthetic=0.5, CL=1.0)` classified as `healthy` (there's real judge headroom even with behavioral pegged; usually means misconfigured eval rather than true saturation).
3. **`weak_signal`** if `holdout_score >= 0.95 AND 0.15 < closed_loop_score < 0.95` — judge saturating but closed-loop discriminates; GEPA's small-minibatch acceptance will struggle (per the deviation #8 finding); expect many proposals rejected.
4. **`healthy`** otherwise — no panel, just a one-line dim log.

**Call-site integration:** both `evolve_skill.py` and `evolve_tool.py` invoke the helper after the dataset is built and `baseline_module`/`metric`/`closed_loop_cache` are constructed but before GEPA setup. The `holdout_per_example` list from the report is stashed and reused at the post-GEPA `_holdout_evaluate_with_metric` site — so the baseline isn't re-scored at run end. Skill and tool call sites catch `HoldoutIncomplete` from the pre-flight and abort with `holdout_incomplete` before GEPA starts. Net cost: ~zero (the probe is the holdout eval shifted earlier). See `--no-saturation-check` / `--force-saturation-check` in `interfaces.md`.

## evolution/core/holdout_eval.py — fail-closed holdout scorer

**Owns:** scoring a module on a holdout split into one mean plus per-example scores. Drives dspy's `ParallelExecutor` directly rather than `dspy.Evaluate`, so a forward or metric failure is attributable to its row. Imports only stdlib and `dspy`.

**Public surface:**

- `score_holdout(module, examples, metric, lm, *, on_unscored, num_threads=4, label=None) -> tuple[float, list[float]]` — returns `(mean, per_example)` in devset order. The mean uses `dspy.Evaluate`'s two-decimal percentage rounding. `label` names the pass (`"baseline"`, `"evolved"`, `"band[<idx>]"`, `"preflight baseline"`) in each unscored row's log line. Raises `ValueError` on empty `examples` or an unknown `on_unscored`.
- `on_unscored: "raise" | "score_zero"` — required, no default. A row is unscored when its forward pass or metric raised an `Exception`, or its metric value is not a finite number (NaN, ±inf, `None`, non-numeric) (the recorded type is `NonFiniteScore` for NaN/±inf and the conversion error otherwise). A row the executor returned no result for is unscored as `NotExecuted`. `"raise"` raises `HoldoutIncomplete`; `"score_zero"` scores those rows 0.0.
- `HoldoutIncomplete` — carries `n_total`, `failed_indices` (a tuple), `exception_types` (a read-only mapping of type name to count) and `n_failed`; the constructor raises `ValueError` unless `failed_indices` is non-empty, sorted, unique and within `range(n_total)` and the type counts sum to its length. `as_record()` returns the dict written under `holdout_failure`, with a list and a plain dict. It never carries exception messages in the record.
- `score_holdout_rows(module, examples, metric, lm, *, on_unscored, detail=None, num_threads=4, label=None) -> HoldoutRows` — the scorer behind `score_holdout`, with the same unscored-row policy. `detail(example, prediction)` runs in the same attempt as the metric, so a resubmitted straggler cannot pair one attempt's score with another's detail; a `detail` that raises makes its row unscored. `detail` is an opaque callable, so core knows nothing about what a caller records.
- `HoldoutRows` — frozen dataclass of `mean`, `per_example` and `details`. `details` is `None` when no `detail` was passed, else aligned to `examples`; a row left unscored under `on_unscored="score_zero"` scores 0.0 and has detail `None`. `score_holdout` returns `(rows.mean, rows.per_example)`.
- `OnUnscored` and `HoldoutArm` (`"baseline" | "evolved"`) — type aliases for the policy and the arm named in an abort.

`BaseException` (`CostCeilingExceeded`, `HermesProviderError`, `AgentRateLimited`) is never caught and propagates. Each unscored row is logged at WARNING with its pass label (and the traceback when it raised), which reaches `run.log`.

**Callers:** the skill and tool `_holdout_evaluate_with_metric` helpers and the band re-evaluation pass `"raise"`; the skill and tool saturation pre-flights rely on the `"raise"` default; both abort with `reason: "holdout_incomplete"` (see `data_models.md`). The prompt-section pre-flight passes `"score_zero"`.

## evolution/core/holdout_looks.py — holdout digest and look ledger

**Owns:** fingerprinting the scored content of a holdout and counting how many earlier verdicts the same holdout already has, so a deploy verdict's independence from its holdout is visible. Imports stdlib and `search_telemetry.resolve_ledger_root` only.

**Public surface:**

- `holdout_digest(rows) -> str` — order-independent sha256 over canonical JSON rows; raises `ValueError` on no rows. `synthetic_holdout_rows(examples)` and `task_holdout_rows(tasks)` build the rows: the synthetic path hashes `task_input` and `expected_behavior`; the task path hashes `SCORED_TASK_FIELDS` and omits `EXCLUDED_TASK_FIELDS` (`skills_src`, `split`), so only what is scored moves the digest.
- `record_and_count_look(ledger_root, *, surface, digest, n, artifact, artifact_type, run_id, decision) -> int` — under one exclusive `fcntl.flock`, counts earlier rows with the same `(surface, sha256)`, then appends this verdict. A partial last line is skipped when counting and the new row starts on its own line. `OSError` propagates.
- `record_holdout_looks(output_dir, *, surfaces, artifact, artifact_type, decision) -> dict` — one ledger row per surface and the `holdout_looks` block for `gate_decision.json` (see `data_models.md`). Ledger I/O failures are caught and recorded as `ledger_error`, never failing the run; undecodable bytes in the ledger are skipped like any malformed line.
- `prior_looks_warnings(block) -> list[str]` — the warn-only console lines for surfaces with at least one earlier verdict.

**Ledger:** `output/holdout_looks.jsonl`, shared at the nearest `output/` ancestor like the search and saturation ledgers. A row holds digests, counts and ids, never task text. A run directory with no `output/` ancestor, or one literally named `output`, is `run_local`: nothing is appended and `prior_looks` is `null`.

**What counts as a look:** a deploy or reject verdict, recorded at each evolver's final `gate_decision.json` write (skill, tool and prompt section). The skill and tool paths record it before `--create-pr` runs, so the PR's gate decision carries `holdout_looks` too. Aborts, dry runs, and early unchanged-candidate or static-constraint rejects before any gate scoring are not looks; an `unchanged_candidate` reached at the final write after gate scoring is. The count is advisory and warn-only.

**Scope and platform:** the counter covers this machine's `output/` tree only; cross-machine reruns are not counted. It is POSIX-only (`fcntl.flock`, like `validator.py` and the prompt-section guard); Windows is unsupported.

## evolution/core/constraints.py — deploy gate

**Owns:** all constraint checks and the deploy gate's two-stage decision.

**Public surface:**
- `ConstraintResult` dataclass (`passed`, `constraint_name`, `message`, `details`).
- `ConstraintValidator(config)`:
  - `validate_static(artifact_text, artifact_type, *, baseline=None) -> list[ConstraintResult]` — size, non_empty, structure (skill only: an opening `---` line, a closing `---` line, and lines starting with `name:` / `description:` inside that header). The skill size limit is `max(max_skill_size, len(baseline))` when a `baseline` is passed, so a baseline over the cap may shrink but a candidate cannot grow past its length (tool and parameter limits are fixed), and the size result's pass or fail message notes when the limit was raised; the growth gate and absolute ceiling are unchanged. Called directly on the baseline (warn-only, with a note when the baseline is over the cap); candidates go through `validate_candidate_static`. A skill whose reassembled baseline header fails `skill_structure` aborts before any spend, since every candidate inherits that header.
  - `validate_candidate_static(candidate_text, artifact_type, baseline) -> list[ConstraintResult]` — `validate_static` plus `no_new_credentials`: the candidate fails when it contains a credential-shaped string (`core/credentials.py`: fixed provider prefixes plus length floors for Anthropic API/admin/OAuth, OpenAI, OpenRouter, GitHub, Slack, AWS access keys except AWS's `…EXAMPLE` key, and PEM private keys with their base64 body) that the baseline does not. Keys already in the baseline pass. The result names the kinds and counts, never the matched text, and a rejected candidate is written to `evolved_FAILED.*` with each new credential replaced by `[REDACTED:<kind>]` (`redact_new_credentials`). Every candidate path uses it: the skill knee-point validator, final candidate and compiled floor, and the tool description.
  - `validate_growth_with_quality(artifact_text, baseline_text, bootstrap_result) -> list[ConstraintResult]` — quality-gated growth + absolute char ceiling.

**Two-stage gate logic** (in `_check_growth_with_quality_gate`):
- `required_improvement = max(0, slope * (growth - free))`
- If `required == 0` (growth ≤ free threshold): **no_regression_only** branch — pass on `mean ≥ 0`, so a mean within 1e-12 below zero (a tie) passes. Every comparison goes through `at_least`/`above` in `core/stats.py`; a tie prints `+0.000` and a tiny nonzero mean prints as `:+.1e`.
- Else: **dual_check** branch — pass requires `mean ≥ required` AND `lower_bound > 0`.
- Negative growth (shorter artifact) always falls into the no_regression branch.
- Zero baseline length is treated as zero growth (avoids divide-by-zero).

**Absolute char ceiling** (`_check_absolute_chars`) is independent of growth. Backstops short baselines that legitimately need expansion — a 200-char baseline growing to 1500 is +650% but only 1500 chars absolute.

## evolution/core/atomic_write.py — atomic replace that keeps the file's mode

**Owns:** the shared write path for replacing a file a user owns. `os.replace` swaps the inode, so the helper re-applies what the swap would lose.

**Public surface:**
- `atomic_write_bytes(path, data, *, mode_from=None, new_file_mode=None)` and `atomic_write_text(...)` — resolve symlinks with `os.path.realpath`, write `.<name>.<hex>.tmp` in the target's directory, and `os.replace` it in; the temp file is unlinked on failure, and a failed unlink never masks the original error.
- The temp file is created `0600` whenever its final mode is set afterwards (an existing target, a `mode_from`, or a `new_file_mode`), so the data is never readable more widely than intended while it is written.
- An existing target keeps its mode, group and (when permitted) owner, taken from `mode_from` when given. `fchown` sets whichever of uid and gid differs; when a call that changes both is refused, the gid is retried alone, so a group the caller belongs to is kept. `EPERM`, `EINVAL` and `ENOTSUP`/`EOPNOTSUPP` (id-mapped, FUSE and network mounts) are best-effort; other errors propagate. A uid or gid that could not be kept is logged as a warning naming the file and both id pairs, and its setuid or setgid bit is dropped from the applied mode. `fchmod` runs last so setuid, setgid and sticky survive the `fchown`.
- A missing target with no `mode_from` is created `0666 & ~umask`, or with `new_file_mode` when given. An explicit `mode_from` that does not exist raises `FileNotFoundError`.
- xattrs, ACLs and hardlinks are not preserved. Unix-only.

`tests/core/test_atomic_write_call_sites.py` fails on any `os.replace`, `os.rename`, `shutil.move` or one-arg `.replace`/`.rename` call outside a short allowlist: this module, plus the self-writers `core/split_snapshot.py` and `code/_outcome_plugin.py`, which keep their own writers.

## evolution/core/stats.py — paired bootstrap

**Owns:** the bootstrap CI helper used by the deploy gate.

**Public surface:** `paired_bootstrap(baseline_scores, evolved_scores, *, confidence=0.90, n_resamples=2000, seed=42) -> dict` returning `mean`, `lower_bound`, `upper_bound`, `n_examples`, `n_resamples`, `confidence`.

**Method:** basic (reverse-percentile) bootstrap on the per-example improvement vector. Literature-recommended for small N (≤20). BCa is the upgrade path once N≥20 routinely.

**Inputs must be paired:** equal-length arrays where index `i` in both refers to the same example. Raises `ValueError` on length mismatch or empty input.

## evolution/core/lm_integrity.py — completion state and served-model identity

**Owns:** classifying every in-process LM response and the per-role policy for an incomplete one. Imports stdlib only.

**Public surface:**
- `response_facts(response)` — `ResponseFacts(state, reason, served_model)` for a chat `ModelResponse` (worst of its choices: `truncated` over `unknown` over `complete`) or a Responses-API response (`status`, `incomplete_details.reason`).
- `lm_role(role)` — context manager scoping the calls inside it to one of `ROLES` (`task`, `judge`, `reflection`, `dataset_gen`, `relevance`); the innermost scope receives each response. `LMCallScope.raise_if_incomplete()` raises `LMOutputTruncated` or `LMOutputUnverified` (both `LMOutputIncomplete`, an `Exception`, picklable) when the last response is not complete. An `Exception` leaving the block after an incomplete last response is replaced by that response's incomplete error, chained from it. Entering a scope raises `RuntimeError` when the `BaseLM` guard was never installed (`mark_guard_installed`, called by `lm_timing_callback` at import), since no scope would see a response.
- `normalize_model_id`, `same_model` — last `/` segment, casefolded, trailing `-YYYY-MM-DD` / `-YYYYMMDD` stripped.
- `validate_integrity_block` — shape check `write_gate_decision` applies to a caller-supplied `lm_integrity`.
- `classify_score_string(value)` — the `SCORE_CLASSES` class of one judge score string (`clean`, `clamped`, `suspected_scale`, `non_finite`, `unparseable`); never changes the value a parser returns. `JUDGE_NAMES` and `ARMS` are the closed judge and arm sets.
- `judge_arm(arm)`, `current_judge_arm()`, `arm_for_label(label)` — the context-scoped arm a judge's score strings are counted under (`search` outside a holdout pass; `score_holdout` tags each pass from its label).
- `validate_judge_scores_block` — shape and invariant check `write_gate_decision` applies to a caller-supplied `judge_scores`. `CostLedger.judge_score_summary()` builds the block. `CostLedger.record_judge_score` counts a string and warns, without the string, for the first three off-format strings per judge and class. See `data_models.md`.

**Policy.** The guard never raises on completion state; each call site does. Reflection skips the proposal, task and judge leave the example unscored, dataset generation stops, relevance drops the candidate, `SaveCallJudge` abstains the rep, `PromptModule` passthrough records only, and unscoped calls (MIPROv2 fallback, Tier 4) record and warn only. In every scoped role, a reply that is incomplete and also fails to parse raises the incomplete error from the parse error. A native finish reason that is itself a complete chat reason (`stop`, `tool_calls`, as OpenRouter sends on every reply) is complete. The guard never breaks an LM call: a response it cannot classify is `unknown` (`facts_error`), and a failure to record is logged. Each incomplete state is warned once per role and model, with cost recording on or off. A missing `finish_reason` is invisible (litellm defaults it to `stop`), as are Anthropic/Bedrock stop reasons litellm does not map.

**Served model.** Recorded per role and requested model; a mismatch after `normalize_model_id` is counted, and warned once, only at a non-local endpoint. It never aborts.

## evolution/core/lm_timing_callback.py — LM observability

**Owns:** per-LM-call timing, heartbeat warnings, and per-attempt litellm failure logging.

**Public surface:**
- `LMTimingCallback(timer_factory=threading.Timer)` — DSPy `BaseCallback` subclass. Register globally via `dspy.configure(callbacks=[LMTimingCallback()])`.
- `register_litellm_failure_callback()` — installs `_log_litellm_failure` into `litellm.failure_callback`. Idempotent + lock-guarded against TOCTOU on concurrent first-import.

**Cost accounting:** `CostLedger` / `COST_LEDGER` aggregate per-model cost. `_install_cost_ceiling_lm_guard()` wraps `BaseLM.__call__`, `acall` and `_process_lm_response` so each call's cost is recorded from its response before it returns and the ceiling raises `CostCeilingExceeded` (`reason` `cost_ceiling_exceeded` or `unpriced_model`) at call start; litellm's success callback covers only direct litellm calls. Unpriced calls count in `n_lm_cost_uncaptured`. `is_local_endpoint`, `unpriced_remote_models` and `enforce_unpriced_model_policy` implement the unpriced-model policy (raising `UnpricedModelRefused` at preflight); `uncaptured_cost_note` renders the lower-bound note. `ResolvedLM.effective_api_base` (in `evolution/core/hermes_provider.py`) gives the endpoint a preflight classifies, including for factory-built Codex and Nous LMs. The orchestrator's phase adapters carry `cost_flags` / `cost_flag_note` (`evolution/orchestrator/adapters.py`): a phase with `create_pr` under `--allow-pr` must set `max_cost_usd` or `max_total_cost_usd`, and the run-spec check names the key.

**LM output integrity:** the same guard hands each response's completion state, served model and effective output cap to `CostLedger.record_response_facts`, summarised by `integrity_summary()` as the `lm_integrity` block (see `lm_integrity.py` below and `data_models.md`). Each metered call also records a cost status per role and model: `priced`, `unpriced` (litellm cannot price it), or `malformed_usage` (a negative, boolean, fractional or non-finite counter, an unreported prompt or completion count, or cached above prompted tokens; read from `input_tokens` / `output_tokens` for Responses-API usage). Malformed usage adds $0, counts in `malformed_usage_calls` and `n_lm_malformed_usage`, is named a lower bound in the cost note, and never trips `unpriced_model` or aborts; litellm's `Usage` coerces a missing count to 0, so this mostly guards non-litellm response objects. `_neutralise_dspy_truncation_check` replaces dspy's `LM._check_truncation` with a no-op once `_verify_dspy_truncation_seam` has confirmed the method signature and its `forward` / `aforward` call sites; a mismatch raises `RuntimeError` at import (see `dependencies.md`, dspy section). The `uncaptured` status of `record_agent_cost(..., partial=)` is agent-side and separate.

**Heartbeat tiers** (`_HEARTBEAT_TIERS`):
- 60s → DEBUG (cold-cache calls cross this legitimately; WARNING here would train the user to ignore heartbeats)
- 180s → WARNING
- 300s → WARNING
- 600s → WARNING

**Why two surfaces:** `BaseCallback.on_lm_end` only fires once per logical call — it hides retries. Without `litellm.failure_callback`, a 5×60s retry loop on a flaky API looks like a single 5-minute LM call. The pair (callback + failure hook) gives both visibility into call duration and visibility into individual retry attempts.

**`timer_factory` is injectable** so tests use a `FakeTimer.advance(seconds)` double instead of monkeypatching intervals + `time.sleep(0.2)` — deterministic, sub-millisecond, not flaky on slow CI.

## evolution/core/deploy_target.py — deploy-target drift check

**Owns:** the rule that a deploy writes only into the baseline the gate scored. Imports only the stdlib.

**Public surface:**
- `text_sha256`, `decode_checkout_text` (decodes a git checkout's bytes exactly as `Path.read_text()` does).
- `DeployRefused` (base), `DeployTargetChanged` (`reason: "target_changed"`, carries the expected and found hashes) and `DeployTargetLocked` (`reason: "target_locked"`, wraps a validator's lock on a Hermes target).
- `require_unchanged` / `require_path_unchanged`, `whole_file_renderer` (the PR renderer for skill and code files).
- `deploy_target_block` and `record_check` build the `deploy_target` block. `attempt_deploy_write` runs a write and records `matched`, `skipped`, `refused` or `error` in it without letting the exception escape; `record_pr_check` records `create_pr`'s base check from its result, and an `error` check for a failed PR; the evolver exits 5, the orchestrator marks the phase `failed` and lists it under `pr_not_opened`, and `--resume` does not re-run it. The evolver writes `gate_decision.json` once, then re-raises.
- `render_refusal` (the shared console message) and `EXIT_DEPLOY_TARGET_CHANGED = 4`.

**What is compared (the unit):** the whole `SKILL.md` for skills and the gated base's tool file for code; the selector surface for tools; the live section text for prompt sections. Just before writing, the writer re-reads the target (the live file for `--apply`, `origin/<base>` for `--create-pr`), hashes the same unit, and refuses on any mismatch. On a match it re-renders from the **current** content, so edits outside the unit survive. For the Hermes targets (`tools/*.py` and `prompt_builder.py`) the caller holds the validator's `exclusive_target_lock` across read, compare and replace, because a running validator splices candidates into those files and restores them afterwards.

**Limit:** this is best-effort drift detection, not a compare-and-swap. An edit that lands between the final read and the `os.replace` (milliseconds) is still lost; the check closes the hours-long gap between scoring and deploying. The orchestrator's `reconcile` treats a gate with `deploy_target.refused`, or with any `error` check (a requested write that failed), as a failed phase.

## evolution/core/quality_gate.py — artifact-agnostic deploy-gate helpers

**Owns:** the preset table, proposer-mode resolution, and gate-decision persistence shared across pipelines.

**Public surface:**
- `QUALITY_GATE_PRESETS` — `strict` / `default` / `lenient` / `off` / `non-inferiority`. Each preset bundles `growth_free_threshold`, `growth_quality_slope`, `max_absolute_chars`, and optionally `gate_mode` + `inferiority_tolerance`.
- `resolve_proposer_mode(fitness_profile) -> ProposerMode` — `growth` → `growth`, `balanced` → `balanced`, anything else (including unknown values) → `compression`.
- `write_gate_decision(output_dir, decision) -> Path` — writes `gate_decision.json` under `output_dir` and returns the path.

**Implementation note:** extracted from `evolve_skill.py` to be reusable by the tool pipeline. `evolve_skill.py` keeps back-compat aliases under the original underscored names (`_QUALITY_GATE_PRESETS`, `_resolve_proposer_mode`, `_write_gate_decision`) so existing test surfaces keep working.

## evolution/tools/tool_source.py — tool-manifest data model + discovery

**Owns:** the tool-pipeline analog of `skill_sources.py` — loading manifests, validating tool names, and modeling the manifest as an immutable dataclass.

**Public surface:**
- `ToolSource` Protocol with `name: str`, `supports(path) -> bool`, `find_manifest(path_or_name) -> ToolManifest | None`, and `apply_evolved(source_path, target_tool, new_description, *, expected_sha256) -> ApplyStatus` (`"applied"` or `"skipped_plugin_cache"`). Read and write both live on the adapter so the orchestrator can dispatch by `supports()` without knowing which backing store it's hitting.
- `MCPManifestSource(root)` — reads a static JSON file in MCP `list_tools()` shape; paths are resolved against `root` if relative. `supports()` returns True for existing `.json` files. `apply_evolved()` reads the manifest bytes, refuses unless the selector-surface hash equals `expected_sha256`, splices only the target's `description` string span (`splice_json_description`, a text-preserving splice that keeps formatting, CRLF, key order and unknown keys) and replaces the file through the shared atomic-write helper (mode preserved; owner and group restored best-effort; symlinks resolved). `render_evolved(data, …)` is the same check-and-splice over bytes, used to build the `--create-pr` file from `origin/<base>`.
- `ToolManifest` (frozen dataclass): `tools: tuple[ToolEntry, ...]`, `confusable_neighbors: dict[str, str]`, `dropped_tools: tuple[tuple[str, str], ...]`. `selector_surface_text(manifest)` / `selector_surface_sha256(manifest)` define the deploy-time drift unit: the sorted `[name, description]` pairs, i.e. exactly what the selector prompt varies on. Helpers `from_json_file(path)` and `from_json_text(text)` (which validate shape: a top-level object, `tools` a list, entries with string `name` and `description`, `_evolution_metadata` an object, else `ManifestShapeError`), `find_tool(name)`, `confusable_neighbor_for(name)`, `replace_description(name, new_description) -> ToolManifest`.
- `ToolEntry` (frozen dataclass): `name`, `description`, `input_schema`, `source_kind`, `source_location`. The last two are optional adapter-state fields populated by source-walking adapters (HermesToolSource); they're `None` for JSON-backed manifests.
- `SentinelParseError(ValueError)` — raised by sentinel parsing in `tool_module.py` / `tool_proposer.py`; defined here so callers can import it without pulling DSPy.
- `discover_tool_sources(explicit_dirs=None) -> list[ToolSource]` — returns both `MCPManifestSource(d)` and `HermesToolSource(d)` per directory, with `MCPManifestSource` first (its `supports()` is the cheaper check).

**Implementation note (load-bearing):** tool names are validated against `^[a-zA-Z0-9_-]{1,128}$` at load. Names outside this set break sentinel parsing (regex metacharacters, embedded `-->`, etc.) and are rejected with a clear error. Normalization collisions (`read-file` vs `read_file`, which both lowercase + underscore-normalize to `read_file`) are also rejected at load — sentinel matching uses the original casing but lookup robustness relies on normalization being injective.

## evolution/tools/hermes_source.py — Python-source tool adapter

**Owns:** the read-and-write adapter for tools defined as Python `*_SCHEMA` / `*_SCHEMAS` dicts (Hermes Agent's pattern). Pure AST — no module execution — so it tolerates schemas whose sibling fields use Name refs, function calls, or lists.

**Public surface:**
- `HermesToolSource(root)` — `name = "hermes_source"`. Implements the full `ToolSource` Protocol.
- `supports(path) -> bool` — True iff `path` is a directory containing at least one top-level `Assign` whose target id matches `^_?[A-Z][A-Z0-9_]*_(SCHEMA|SCHEMAS)$`.
- `find_manifest(path) -> ToolManifest | None` — walks `path` recursively, collects every parseable schema, and returns a `ToolManifest` whose tools are alphabetically sorted. Skipped schemas appear in `manifest.dropped_tools` as `(name_hint, reason)` pairs.
- `apply_evolved(source_path, target_tool, new_description, *, expected_sha256)` — re-parses the directory, refuses unless the selector-surface hash matches, then splices at the **fresh** AST-derived span via `splice_entry(entry, new_description)` and replaces the file through the shared atomic-write helper (mode preserved; owner and group restored best-effort; symlinks resolved). `splice_entry` is the primitive the validator's installer also uses and performs no drift check; it is `ast.parse`-guarded. For `name_ref` tools, modifies the resolved constant's assignment rather than the schema dict's `"description"` key. Refuses to rewrite `joined_str` (f-string) descriptions.

**Tool shapes handled:**
1. `*_SCHEMA = {"name": "tool_a", "description": "...", ...}` — single tool dict.
2. `*_SCHEMAS = [{...}, {...}]` — list of tool dicts at module top level.
3. Schemas with non-literal sibling fields (e.g., `"input_schema": some_func()`) — captured as long as the `name` and `description` fields are statically reachable.
4. Name-ref descriptions — `"description": TOOL_DESCRIPTION` where `TOOL_DESCRIPTION = "..."` is a top-level string constant; `source_kind = "name_ref"` and `source_location` points at the constant.
5. Multi-line parenthesized concatenation — `("first " "second " "third")` collapsed by the parser into a single Constant; `source_location` spans the parenthesized block.
6. f-string descriptions — surfaced as `source_kind = "joined_str"` for read but rejected on write (the caller must convert to a literal first).

**`source_kind` annotation:** every emitted `ToolEntry` carries one of `"literal"`, `"name_ref"`, or `"joined_str"` so the write path can dispatch correctly. `source_location` is `(file_path, lineno, col_offset, end_lineno, end_col_offset)` of the description string node.

**Byte-precise write path:** `splice_entry` does NOT serialize the dict back through `ast.unparse` (that would canonicalize formatting and lose comments). It computes byte offsets from `(lineno, col_offset)` into the source text and splices `repr(new_description)` into place; the replacement is always a single-line literal, whatever newlines the description holds. Bytes outside the target span are preserved verbatim.

**Sidecar metadata:** `<root>/_evolution_metadata.json` — if present, its `confusable_neighbors` mapping is loaded into the manifest. Missing or malformed sidecars are ignored (with a warning).

## evolution/tools/tool_module.py — DSPy module + sentinel rendering

**Owns:** the manifest-rendered prompt that lives in the predictor's signature instructions, plus the sentinel parser that recovers the target description from a mutated candidate.

**Public surface:**
- `ToolModule(target_tool_name, manifest, target_description)` — `dspy.Module` exposing one `selector` predictor (`dspy.ChainOfThought(ToolSelectionSignature)`). `.description_text` property reads the current target description from the predictor's instructions via sentinel parsing.
- `ToolSelectionSignature` — DSPy signature: `task` input, `reasoning` + `chosen_tool` outputs.
- `_render_manifest_for_prompt(manifest, target_name, target_description)` — alphabetical-by-name rendering with sentinel markers (`<!-- TARGET:<name> -->` … `<!-- /TARGET:<name> -->`) around the target description. All non-target slots are byte-identical regardless of which target description is plugged in.
- `_extract_description_from_sentinels(instructions, target_name)` — inverse parser. Raises `SentinelParseError` on missing, duplicated, or reversed markers.

**Implementation note (load-bearing):** like `SkillModule`, `ToolModule.__init__` overwrites `self.selector.predict.signature` via `with_instructions(rendered_manifest)` so GEPA's `named_predictors()` walk finds the manifest in `Predict.signature.instructions`. The signature's class docstring is intentionally a placeholder.

**Behavioral-example branch:** `forward()` accepts an optional `closed_loop_task_id: str` kwarg. When set, the module skips `self.selector(task=task)` entirely (no LM call) and returns a `Prediction` carrying `_closed_loop_task_id` and `_candidate_text=self.description_text`. The fitness metric's behavioral branch reads these fields from `pred` regardless of `pred_trace`, so behavioral-example scores are consistent across GEPA's Pareto-eval and reflective-feedback paths. This is the mechanism by which closed-loop verdicts enter the score channel without a custom DspyAdapter — the data is threaded through the `Prediction` object itself.

## evolution/tools/tool_proposer.py — sentinel-constrained reflection prompt

**Owns:** the GEPA `instruction_proposer` that mutates only the sentinel-delimited region of the rendered manifest.

**Public surface:**
- `BudgetAwareToolProposer(target_tool_name, manifest, target_description, baseline_chars, max_growth=0.2, safety_margin=0.10)` — subclasses `BudgetAwareProposer` for budget infrastructure but installs a tool-specific reflection template (sentinel-preservation hard constraint, sentinel-preserving BEFORE/AFTER one-shot, budget framed against the description not the full manifest).
- `extract_and_rebuild(candidate, manifest, target_name) -> str` — pure function: parse the sentinel-delimited region, re-render the full manifest with that description plugged in. Testable without LM mocks.

**Implementation note (load-bearing):** on `SentinelParseError`, `__call__` logs `WARNING`, increments `self.sentinel_failures`, and **re-raises**. GEPA's `reflective_mutation.py` catches the exception and skips the iteration. Returning a baseline-unchanged candidate would instead create a phantom duplicate-score entry that pollutes the candidate pool GEPA selects from.

## evolution/tools/tool_judge.py — tool-flavored LLM judge + fitness metric

**Owns:** the 3-dim judge specialized for tool-selection outputs, and the GEPA-shaped 5-arg metric closure.

**Public surface:**
- `ToolJudgeSignature` — DSPy signature with inputs `task`, `expected_tool`, `chosen_tool`, `reasoning`; outputs `correctness`, `procedure_following`, `conciseness`, `feedback` (all typed `str`, same rationale as `JudgeSignature`).
- `ToolJudge(config)` — LLM-as-judge wrapper around `ToolJudgeSignature`. `score(task, expected_tool, chosen_tool, reasoning) -> FitnessScore`. Mirrors `LLMJudge`'s contract but takes the four tool-selection input fields and always returns `length_penalty=0.0` (length pressure lives in the proposer's slope, not the judge).
- `make_tool_fitness_metric(judge, baseline_description, manifest, target_tool_name, max_growth, text_extractor=None) -> callable` — returns the GEPA-shaped 5-arg metric.

**Implementation note (load-bearing):** the metric parses `pred.chosen_tool` with generous normalization before reaching the judge — lowercased, stripped of quotes/backticks/whitespace, hyphens replaced with underscores. Short-circuits to `dspy.Prediction(score=0.0, feedback=...)` for unparseable outputs (blank or contains internal whitespace) and for outputs that parse to a name not in the manifest. The judge is only called on a parseable, in-manifest choice.

`text_extractor` is forwarded into `_augment_feedback_with_pred_trace` so the `[BUDGET]` reflection line measures the description region between sentinels rather than the full rendered manifest — without it, the budget framing is wrong by an order of magnitude on multi-tool manifests.

**Behavioral-example branch:** the metric's top-of-closure check is `if hasattr(pred, "_closed_loop_task_id"):` — a behavioral example produced by `build_behavioral_examples(suite)` gets routed to `_score_behavioral_example(pred, closed_loop_cache)`, which returns `Prediction(score=float(verdict.passed), feedback="[BEHAVIORAL] task <id>: pass|fail|abstain …")`. The judge is never called on behavioral examples. The `closed_loop_cache` is an optional `make_tool_fitness_metric` kwarg; when set, every metric invocation also calls `cache.record_judge_score(score.composite)` on the non-behavioral path so the saturation gate sees fresh history.

## evolution/tools/neighbor_routing.py — neighbor routing report

**Owns:** the report-only count of holdout rows a tool-description candidate takes from, or gives back to, the other tools in the manifest. Imports only stdlib, `evolution.tools.tool_judge` and `evolution.tools.tool_source`.

**Public surface:**
- `RowChoice(row_id, chosen)` — frozen dataclass: the tool one arm chose on one row (`""` when unparseable).
- `row_hash(task_input, gold, source) -> str` — 16-hex-char sha256 of the row's task, gold and source. Identifies a holdout row by its task, gold label and source; choices recorded against a different or reordered row set fail the alignment check. Rows with identical text share an id.
- `chosen_tool_reader(manifest) -> Callable` — the `detail` passed to `score_holdout_rows`; records `RowChoice` by re-parsing the prediction's `chosen_tool` with `_parse_chosen_tool`, the same parser the metric uses. No LM call.
- `neighbor_routing_report(golds, row_ids, baseline, evolved, *, manifest, target, label_source, min_support=MIN_NEIGHBOR_SUPPORT) -> dict` — the `neighbor_routing` block (see `data_models.md`). Raises `NeighborRowsMisaligned` (a `ValueError`) when lengths differ, a choice is not a `RowChoice`, or the ids disagree.
- `unavailable_block(reason, *, target)` and `format_neighbor_line(block)` — the unavailable shape and the console summary line.
- `MIN_NEIGHBOR_SUPPORT = 10` — baseline-correct neighbor rows needed for `veto_eligible`.

**Wiring:** `evolve_tool` builds the evolved arm's rows with `_holdout_evaluate_with_metric` (which returns `HoldoutRows`), reuses the pre-flight's `holdout_details` as the baseline arm when the pre-flight ran, and `_neighbor_routing_block` turns `NeighborRowsMisaligned` into a `misaligned_rows` block and any other failure into a `report_error` block. The block never changes the deploy decision.

## evolution/tools/evolve_tool.py — CLI + orchestrator

**Owns:** the end-to-end `evolve()` flow and the Click CLI (`main`) for tool description evolution.

**Public surface:**
- `main()` — Click command. CLI flags map onto `evolve()` kwargs.
- `evolve(tool_name, manifest_path, ...) -> dict` — orchestrator function. Importable and used directly by tests.

**Phases inside `evolve()`** mirror `evolve_skill.evolve()`'s 10-step structure with three substituted steps:
1. Load manifest from JSON + pick target tool (replaces "find + load SKILL.md").
2. Build eval dataset via `SyntheticDatasetBuilder.generate_tool_selection` (three buckets: `target_correct`, `confusable_neighbor`, `regression_detection`).
3. Validate baseline static constraints (warn-only).
4. Configure DSPy LM + `LMTimingCallback`; build `ToolJudge` + tool fitness metric.
5. Run GEPA with `BudgetAwareToolProposer` as `instruction_proposer`.
5b. Candidate selection: the tool path deploys GEPA's val-argmax (`details.best_idx`); the `text_extractor` measures description length, not full rendered-manifest length, so the recorded parsimony telemetry tracks the artifact the user actually evolves.
6. Reassemble evolved manifest (`ToolManifest.replace_description`).
7. Static constraints on the evolved description — short-circuit reject before holdout if any fail.
8. Fail-closed `score_holdout` baseline + evolved against holdout; an unscored row aborts with `holdout_incomplete`.
9. `paired_bootstrap` → `validate_growth_with_quality` → `write_gate_decision`. Growth + ceiling check is on the description, not the rendered manifest.
10. On deploy: write `evolved_manifest.json`, `baseline_manifest.json`, `metrics.json`. Optional `--apply` rewrites the source manifest in place (refuses to write into a Claude Code plugin cache, and refuses a changed selector surface; the outcome lands in `deploy_target` before the single `gate_decision.json` write, then the CLI exits 4); `--create-pr` splices into `origin/<base>`'s manifest, and skips Python `*_SCHEMA` sources; `--patch` emits a unified diff of the manifest to stdout.

**`gate_decision.json` additions:** every tool-path decision carries `artifact_type: "tool_description"`, `target_tool: <name>`, `manifest_neighbor_count: len(manifest.tools) - 1`, and `sentinel_failures: <count>` (number of reflection-LM outputs the proposer rejected for failing sentinel preservation).

**Closed-loop integration during evolution:** five flags wire `ClosedLoopFeedbackCache` into the GEPA loop without changing the metric signature or the proposer.

- `--closed-loop-during-evolution <suite.jsonl>` (+ required `--closed-loop-hermes-repo`): construct a `ClosedLoopFeedbackCache` against the validator stack and pass it into `make_tool_fitness_metric(closed_loop_cache=...)`.
- `--closed-loop-mode {feedback,trainset,both}` (default `feedback`):
  - `feedback`: the cache lives only on the metric's feedback path — `_augment_feedback_with_closed_loop` appends a `[CLOSED_LOOP]` block when the saturation gate fires. Score channel unchanged.
  - `trainset`: `_load_behavioral_examples_from_suite(suite_path)` injects per-task `dspy.Example`s into GEPA's trainset; cache is built with `gate_mode="always"` because behavioral scoring needs to run every time the example is sampled. Behavioral scores contribute to `sum(minibatch_scores)` acceptance.
  - `both`: trainset behavioral examples AND the `[CLOSED_LOOP]` feedback block on non-behavioral examples (most expensive).
- `--closed-loop-in-valset / --no-closed-loop-in-valset` (default off): when `mode != feedback`, also include behavioral examples in the valset — adds them to the Pareto frontier + holdout scoring at the cost of an extra full-eval pass over the suite per accepted candidate.
- `--closed-loop-saturation-threshold / --closed-loop-min-iters / --closed-loop-window-size` — only consumed in `feedback` mode; tune the saturation gate.

`main()` rejects `--closed-loop-during-evolution` without `--closed-loop-hermes-repo` as a `UsageError`, and `--closed-loop-mode != feedback` without `--closed-loop-during-evolution`. Local imports in `_maybe_build_closed_loop_cache` keep the validation stack out of cold-path runs.

**Cost ceiling + benchmark hook (shared with `evolve_skill`):** `--max-total-cost-usd` participates in the same `CostLedger` kill switch (see `lm_timing_callback.py`); `--benchmark-cmd` is a post-gate shell hook (`core/quality_gate.py::run_benchmark_hook`, run under `bash -o pipefail` with a `/bin/sh` fallback and the shell recorded as `shell` in the block) whose env vars include `EVOLVED_PATH` / `BASELINE_PATH` pointing at the rendered manifest JSONs and `ARTIFACT_TYPE="tool_description"`. Both write structured blocks into `gate_decision.json` — see `data_models.md`.

## evolution/prompts/evolve_prompt_section.py — CLI + orchestrator

**Owns:** the end-to-end `evolve_prompt_section()` flow and the Click CLI (`main`) for evolving a named system-prompt section. Two backends, dispatched on `--target`: `hermes` evolves a top-level string constant in Hermes `agent/prompt_builder.py` (e.g. `MEMORY_GUIDANCE`); `claude` evolves a sentinel-delimited region of a `--claude-md` CLAUDE.md. The phase-3 analogue of `evolve_tool`, but with a fundamentally different eval substrate: there is no cheap synthetic classification GEPA can score, so **every** candidate is run through a real agent subprocess (`hermes -z` or `claude -p`). The deploy gate is therefore a `ClosedLoopValidator` win/loss decision, not a paired-bootstrap CI. Backend swap is purely at the adapter layer — `--target claude` substitutes `ClaudeCodeAgentRunner` / `ClaudeCodePromptSource` / `ClaudeAppendPromptInstaller` (see the Claude Code backend section below) and the convention scorer; GEPA, the validator, and `score_task` are shared.

**Public surface:**
- `main()` — Click command. CLI flags map onto `evolve_prompt_section()` kwargs.
- `evolve_prompt_section(section_name, hermes_repo, tasks_path, ...) -> dict` — orchestrator function. Importable and used directly by tests.

**Integration model — in-place splice + atomic restore.** Unlike skills (separate writable workdir) there is no env-var hook or plugin seam: the section is a constant inside Hermes' own source, so the framework edits that file in place and restores it. The whole evolution runs inside `_prompt_builder_guard(target_path)` — a context manager that takes an atomic `.cl_backup` (`_BACKUP_SUFFIX`), grabs an exclusive `fcntl.flock` on `.cl_validation.lock` (`_LOCK_FILENAME`) in the target's parent dir (a symlinked target is resolved first, so the backup and lock sit by the real file), and byte-restores the original on exit (refusing to start on a stale backup or a held lock). These are the *same* lock + backup names `ClosedLoopValidator` uses, so the guard is sequenced *before* the deploy-gate validator, never nested. The deploy gate then re-acquires the lock itself.

**Phases inside `evolve_prompt_section()`:**
1. Resolve baseline: `HermesPromptSource.read(section_name)` validates the section is a top-level string constant, then reads its text — or `--baseline-override-file` supplies starting text (a deliberately-weakened baseline for headroom, or a regression ablation) while the *live* file is still backed up/restored and `--apply` still writes the live section.
2. Train/holdout split of the JSONL suite (`split_train_holdout`: a seeded shuffle with ≥1 task each side, or the suite's pinned `split` sides when every row sets one; suites with <2 tasks are rejected).
3. Build the eval stack: `SaveCallJudge` + a per-task Layer-2 factory (`_make_layer2_factory`, binds each task's `expected_save_content` rubric + message into a `score_task`-shaped scorer; returns `None` for tasks with no rubric) → `HermesPromptSectionInstaller` + `HermesAgentRunner` + a `make_memoizing_splice_scorer` over `install_candidate` / `score_task_id`, serialized under a `threading.Lock`.
4. `dspy.configure(lm=eval_lm)` sets the **global** default LM (not just `dspy.context`) so the passthrough predictor resolves an LM inside GEPA's worker threads — without it, `forward()`'s passthrough call raises "No LM is loaded" in those threads, yielding no trajectories and no proposal.
5. Inside `_prompt_builder_guard`: saturation pre-flight (baseline behavior on the holdout; aborts/denies on a non-`healthy` band unless `--force-saturation-check`, with non-interactive contexts refusing rather than prompting; with `--saturation-ceiling` a non-`healthy` band or an invalid pre-flight always denies, on a TTY too and despite the force flag) followed by GEPA(`PromptModule`, `PromptSectionProposer`, `make_prompt_fitness_metric` + the memoizing splice scorer). Trainset/valset are `_behavioral_examples` (task message + `closed_loop_task_id`); the valset is always the train split, for ratio and pinned suites alike (`_check_selection_sets` raises if the two sets ever differ), so GEPA never selects on the gate's holdout. Selection is deliberately in-sample: the candidate that wins is the argmax over the same tasks GEPA trained on, and only the held-out gate verdict is out-of-sample. The metric-call budget is `max_full_evals × 2·n_train` (the trainset and the valset are the same size).
6. Select the evolved section via GEPA val-argmax (`detailed_results.best_idx`), reading the body back out of the winning candidate's sentinel region (`_section_text_from_candidate`).
7. Deploy gate: `ClosedLoopValidator.validate(...)` runs baseline vs evolved on the holdout suite (the same per-task Layer-2 factory + threshold threaded in). `report.decision == "pass"` is the deploy verdict.
8. On a passing gate `--apply` (`PromptBackend.deploy`) re-reads the live section, refuses unless it equals the section the factory recorded at build time, then writes it; Hermes deploys hold the validator's lock on the directory of the resolved `prompt_builder.py`. Write `gate_decision.json` (with `deploy_target`). `baseline_section.txt` / `evolved_section.txt` / `deployed_section.txt` are also emitted.

`_run_one_task_score` is the GEPA in-loop scorer: materialize the task fixture into a tmp dir, run the agent against whatever section is currently spliced, `score_task`, return 1.0/0.0 (in-loop abstentions score 0.0 — the deploy gate handles abstentions properly). Budget rides the shared `COST_LEDGER` + `CostCeilingExceeded` kill switch; the ceiling abort writes a `cost_ceiling_exceeded` gate decision.

**`gate_decision.json` additions:** `artifact_type: "prompt_section"`, `target_section: <name>`, `baseline_chars` / `evolved_chars` / `growth_pct`, a `closed_loop` block (the validator decision + pass rates + W/L/T), and `sentinel_failures` (proposer candidates rejected for losing the sentinels). `decision_signal` is always `"closed_loop"`. `--create-pr` is **deferred** for prompt sections (it would pollute the diff with the local override-hook commit) and is recorded as `skipped`; use `--apply` + a manual PR.

### Supporting modules (`evolution/prompts/`)

- `prompt_source.py` — `PromptSource` Protocol (`read` + `write` only, `runtime_checkable`) + `SectionDescriptor` (frozen metadata). The Protocol is deliberately minimal — the driver only reads a baseline and writes/splices an evolved value. `list_sections` is a concrete convenience on `HermesPromptSource` (a future `--list-sections` affordance), not part of the contract.
- `hermes_prompt_source.py` — `HermesPromptSource`, the splice primitive. `read` AST-walks top-level `NAME = "..."` string constants (v1 string-typed only; dict-typed constants like `PLATFORM_HINTS` raise `KeyError`). `write` splices by byte offset using `repr(new_text)` so the literal round-trips byte-equal regardless of embedded quotes/newlines, and `ast.parse`-guards the result before an atomic write through the shared atomic-write helper (mode preserved; owner and group restored best-effort; symlinks resolved) — it **refuses to write non-parseable Python**, leaving the user's Hermes startable.
- `prompt_module.py` — `PromptModule(section_name, candidate_text)`: a `dspy.Module` whose `ChainOfThought` passthrough predictor carries the candidate in `signature.instructions` between sentinel markers (`<!-- SECTION:name -->` … `<!-- /SECTION:name -->`). There is no cheap classification to score, so the predictor exists only as a mutation target. `forward()` **must** invoke the passthrough so GEPA captures a trace for `passthrough.predict` — without a traced predictor call, `make_reflective_dataset` finds "no valid predictions" and never proposes a mutation. It returns a placeholder response with `_closed_loop_task_id` + `_candidate_text` attached for the behavioral metric. GEPA discovers the target via `named_predictors()` → `"passthrough.predict"`.
- `prompt_proposer.py` — `PromptSectionProposer`, a sentinel-preserving GEPA `instruction_proposer` subclassing `BudgetAwareProposer` (inherits the char-budget infrastructure; see `budget_aware_proposer.py`). Runs the proposer LM, then passes the candidate through `extract_and_rebuild` so only the sentinel-delimited region survives. On a candidate that loses the sentinels it increments `sentinel_failures` and **re-raises** `SentinelParseError` rather than returning the parent unchanged — GEPA's reflective-mutation path skips the iteration instead of admitting a phantom identical-to-parent candidate into the selection pool.
- `prompt_judge.py` —
  - `SaveCallJudge` — LLM-as-judge scoring an individual memory-save's content against `MEMORY_GUIDANCE`'s rules (durable, declarative, fact-focused; not task progress / PR numbers / completed-work logs). Unparseable judge output falls back to a neutral 0.5 and is counted as `unparseable` in `judge_scores`.
  - `judge_save_calls` — the Layer-2 aggregate. Only judges `SAVE_ACTIONS = {add, replace}` (the real Hermes `memory` tool actions that carry a `content` payload; `remove` is not a save), caps judged calls at `MAX_JUDGED_CALLS_PER_TASK = 5` (excess score 0 each), and returns a vacuous 1.0 when there are no save calls or no judge/rubric is configured.
  - `make_prompt_fitness_metric` — the GEPA 5-arg metric. Routes purely behaviorally: a prediction missing `_closed_loop_task_id` is degenerate and scores 0 with a diagnostic; otherwise `closed_loop_scorer(task_id, candidate_text)` runs one closed-loop trial. Appends a `[BUDGET]` feedback line.
  - `make_memoizing_splice_scorer` — builds `closed_loop_scorer(task_id, candidate_text)` that splices **only when `candidate_text` changes** (consecutive tasks for one candidate reuse the live splice). Serialized under a `threading.Lock` because holdout scoring is multi-threaded but `prompt_builder.py` is one shared mutable file — behavioral scoring is therefore effectively serial, an accepted v1 cost of splice-and-restore. Backup/restore is the caller's job (the guard wraps the whole run).

### Claude Code backend (`--target claude`)

The Claude backend evolves a CLAUDE.md region instead of a `prompt_builder.py` constant. It is three adapter classes behind the **existing** AgentRunner / PromptSource / ArtifactInstaller protocols — the agnostic core (GEPA, `ClosedLoopValidator`, `score_task`) is unchanged. Backend selection lives in a single factory, `build_backend` (`evolution/prompts/backend.py`), which returns a `PromptBackend` bundling `{source, installer, runner, baseline_text, deploy_target}` plus `install_candidate` (validation, via the installer) and `deploy` (`--apply`, via the source — a different file for claude). `evolve_prompt_section` carries **no** per-target branches; adding a third backend is a factory branch + adapter classes, nothing in the driver.

- `evolution/validation/claude_runner.py` — `ClaudeCodeAgentRunner` (implements `AgentRunner`). `run(ctx)` drives `claude -p <msg> --output-format stream-json --verbose --model <m> --no-session-persistence --strict-mcp-config --permission-mode bypassPermissions --add-dir <fixture> --allowedTools <list> [--append-system-prompt-file <file>]`. Runs hermetic: a fresh tmp `HOME` (no ambient `~/.claude` CLAUDE.md / plugins / memory). Filesystem confinement is **OS-enforced** — the subprocess is wrapped in macOS `sandbox-exec` with a write-restrict profile (`_macos_write_sandbox_profile`) that denies writes outside the fixture dir + per-run HOME + temp, confining the native Write/Edit tools (the Claude Code `sandbox` *setting* only confines Bash, so an agent escapes through Write — verified; it is deliberately not used). When OS sandboxing is unavailable the runner raises `SandboxUnavailableError` rather than executing an unconfined agent (override with `require_sandbox=False`). Parses the stream-json (`_parse_stream_json`): assistant `tool_use` content blocks → `tool_calls_seq` + `tool_calls_with_args`; an event with a non-empty string `parent_tool_use_id` is a subagent's, so its calls go to `nested_tool_calls` instead (only the nested events Claude Code forwards are visible: direct subagents, since `claude -p` does not stream a subagent's own subagents); the final `result` event → `total_cost_usd` + token usage. Counters and reported dollars are validated at parse time (`read_count`/`read_usd`): a string, boolean, negative or non-integer counter leaves its unit unpriced (the run is `partial`, or `uncaptured` if nothing priced) and the run is still scored on behaviour; a non-finite or negative reported cost is ignored and the run falls through to `computed`. Auth via the `CLAUDE_CODE_OAUTH_TOKEN` env var (**not** `--bare`, which ignores the token). Integrates the shared `CostLedger` — `run()` records the agent cost and enforces the ceiling eagerly, mirroring `HermesAgentRunner`, because convention scoring makes no in-process LM call. Cost resolves actual(>0) → litellm token-pricing estimate (`computed`, so subscription runs that report $0 still meter) → `uncaptured`. The estimate is cache-aware and per model: with `total_cost_usd` 0 it prices, per model, the cumulative `modelUsage` of the last result that carries a non-empty one (main loop, subagents and side-call models; never summed across results), falling back to `usage` at the init model when `modelUsage` is absent; `prompt_tokens = input + cache_read + cache_write`, a cache bucket goes to litellm only when the model has a price for it (otherwise those tokens are priced at the input rate), 1h cache writes are priced at the 5m write rate (a lower bound) and reasoning tokens are never priced. Work that finishes after the last result is stated nowhere by Claude Code and is unmetered. `observed_models` is the `modelUsage` keys. A parse exception abstains and is still metered as `uncaptured`; an empty/degraded result stream (no tools, text, or tokens) abstains, and so does a no-tool-call reply that is, in its entirety, a one-line usage-limit/overload/auth stub (`API Error: …`, `You've hit your … limit · …`, `… limit reached ∙ …`, `Claude AI usage limit reached|…`, `Credit balance is too low`, `Invalid API key · …`, `Overloaded`). Text after the stub phrase must follow a separator, so a real answer that opens "If you hit your rate limit, …" or "Rate limit reached means …" is still scored; an unlisted wording scores as a normal run. Three stub replies in a row raise `AgentRateLimited` (a `BaseException`, like `CostCeilingExceeded`); `evolve_prompt_section` records it as `decision: "aborted"`, `reason: "agent_rate_limited"`. With `tools` set (`--agent-tools`) the runner also passes `--tools`, which limits which built-in tools exist; `--allowedTools` alone is only a permission allowlist and is moot under `bypassPermissions`. A staged skill dir adds `--plugin-dir` and `Skill`.
- `evolution/prompts/claude_prompt_source.py` — `ClaudeCodePromptSource` (implements `PromptSource` read/write). Reads/writes a sentinel-delimited region in a CLAUDE.md: `<!-- evolve:NAME start -->` … `<!-- evolve:NAME end -->`. `read(section)` returns the region body (raises `KeyError` if the markers are absent, `ValueError` if duplicated/reversed). `write(section, text)` replaces only the region body through the shared atomic-write helper (mode preserved; owner and group restored best-effort; symlinks resolved), keeping every byte outside the region, CRLF included; the region takes the line ending that follows the opening marker (the file-level rule, CRLF if the file has any, when none does); when the markers are absent it appends a fresh delimited block at EOF (first-time targets; a new `CLAUDE.md` follows the umask, and a dangling symlink's missing target directory is created). Used to **seed** GEPA (read the baseline region) and to **deploy** on `--apply` — the only write to the user's real CLAUDE.md.
- `evolution/validation/artifact_installer.py` — `ClaudeAppendPromptInstaller` (implements `ArtifactInstaller`, alongside the existing installers). Mirrors `SkillFileInstaller`'s don't-touch-the-original contract: `target_path` is a throwaway `append_system_prompt.txt` in a caller-owned workdir; `install(source)` / `install_text(text)` write the candidate there and return its sha256; `verify_backup` requires UTF-8 + non-empty. Optionally carries a run-wide skill catalog (`skills_src`, from `--skills-src`) that the validator and the GEPA scorer use for every task without its own. The runner passes `target_path` to `--append-system-prompt-file`, so each candidate is injected statelessly — **validation never touches the user's CLAUDE.md** (only `--apply`, via the source, writes it).
- `evolution/validation/report.py` — `_score_convention` + the `expected_action == "convention"` branch in `score_task` (agent-agnostic). Convention-adherence verdict, no LLM judge: pass iff some shell-tool call's command used one of `required_cmd_substr` (the repo wrapper) AND no such command used any of `forbidden_cmd_substr` (the default tool to avoid). The shell tool name is the task's `command_tool` (default `Bash`), so a backend whose shell tool is named differently still scores. Matching is trailing-boundary aware, so forbidden `pytest` matches `python -m pytest` but not `pytest.ini`/`pytest_cache`, while required `bin/check` still matches `./bin/check`. Reads only `tool_calls_with_args`, so it is backend-independent. A convention task must declare a non-empty `required_cmd_substr` (validated at suite-parse time, else it would silently always-fail).
- `evolution/validation/task.py` — `Task` gained `required_cmd_substr: tuple[str, ...]`, `forbidden_cmd_substr: tuple[str, ...]`, and `command_tool: str = "Bash"`, parsed from the suite JSON.
- `evolution/validation/suites/claude_conventions.jsonl` — example convention suite (4 tasks: custom test / run / fmt / lint wrappers). Each task is `expected_action:"convention"` with `required_cmd_substr` (the wrapper) + `forbidden_cmd_substr` (the default tool), and is bounded to `{fixture_dir}` so the sandboxed agent has no external referents.

Workflow (claude): read the seed region from the CLAUDE.md (or `--baseline-override-file`) → GEPA evolves the region, each candidate injected via `--append-system-prompt-file` and scored by running `claude -p` in the OS-sandboxed fixture (convention-adherence verdict, multi-rep) → deploy gate (`ClosedLoopValidator` on the holdout) → `--apply` splices the evolved region into the real CLAUDE.md via the source.

### Shared validation-stack changes that enable the prompt path

These let the prompt path reuse `ClosedLoopValidator` unchanged (see the validation section below for the base machinery):

- `HermesPromptSectionInstaller` (in `artifact_installer.py`) — implements the `ArtifactInstaller` Protocol. `target_path` = `agent/prompt_builder.py`; `install(text_file)` reads the candidate body and calls `HermesPromptSource.write`, returning the post-install `sha256`; `verify_backup` = `verify_python_parses`. Constraint: the section must be a top-level string constant.
- `ClosedLoopValidator` gained an optional `layer2_judge_factory` (per-task — prompt-section judging needs the task's `expected_save_content` rubric + message, which a single global fn couldn't carry) plus a `layer2_threshold`. When unset, scoring is Layer 1 only and the tool-description path is unchanged.
- `report.py`'s `score_task` gained the compound Layer 2: when a `layer2_judge_fn` is supplied a task passes only if Layer 1 (trigger membership) passes **and** the judge scores `>= layer2_threshold`. Layer 1 short-circuits — the judge is never called (no LLM cost) on a task that already failed the trigger test, and `test_command` mode ignores Layer 2. The judge receives the subset of `run.tool_calls_with_args` whose name is `memory`. `Task` gained `expected_save_content`; `AgentRunResult` gained `tool_calls_with_args`.
- `hermes_runner.py` (shared change): reads agent sessions from the SQLite `state.db` (`parse_session_from_db`) since the current one-shot `hermes -z` is ephemeral and no longer writes `session_*.json`. A row whose `tool_calls` column won't parse as JSON aborts with an `error` result (the task **abstains**) rather than being silently read as "no tools." The runner resolves the run's single root session; the root plus its compression continuations are the agent's own calls, delegate sessions (descendants of the root that are not compression continuations) are nested, and tokens and cost are summed over every session. A delegate cut off when `hermes -z` exits is metered only up to its last recorded call (the spend of the call in flight is not written to `state.db`). Several roots or a parent cycle abstain. Optional column groups (model, lineage, delegate marker, continuation, cost, compaction) degrade independently; without `parent_session_id` it reads the latest-started row. A tool-call id repeated from an archived (compacted) row or an earlier continuation session is counted once; the continuation-chain dedupe applies even without the `messages.compacted` column. The final assistant text is taken from the message's text parts, with a `\x00json:` envelope decoded.

## evolution/validation/ — closed-loop validation against a real agent

Drives an actual agent (`HermesAgentRunner` via `hermes -z`) through a small task suite with baseline and evolved artifacts, scores real tool-selection behavior, compares. Orthogonal to skills/tools/prompts/code — measures agent behavior, not artifact production.

- `agent_runner.py` — `AgentRunner` Protocol + `AgentRunResult` dataclass + `TaskRunContext`. The Protocol shape leaves room for Claude Code or other backends without changing the validator — `ClaudeCodeAgentRunner` (`claude_runner.py`) is the second concrete implementation.
- `hermes_runner.py` — `HermesAgentRunner.run(ctx) -> AgentRunResult`. Subprocess `hermes -z "task"` with `HERMES_HOME` + `HOME` redirected to a per-task tmp dir and `cwd` set to the task's fixture dir. Scores from the session JSON only — `hermes -z` exit code is unreliable (returns 0 on agent-loop crashes). Tolerates both tool-call shapes Hermes emits (`{"function": {"name": ...}}` nested and flat `{"name": ...}`). Errors (timeout, no session JSON written, malformed JSON) become abstentions in the report. Delegate sessions' tool calls land in `nested_tool_calls`, are metered with the root, and are scored only as negative evidence (see `report.py`). The sandbox's `config.yaml` is copied from the resolved Hermes home (`get_hermes_home()`).
- `routing.py` — `routing_summary(holdout_tasks, report)`: the `gate_decision.json` `routing` block for a skill-routing holdout — per arm and class rep counts and per-task pass rates, 90% paired task-level bootstraps of the accuracy and false-trigger deltas (tasks both arms scored), and a validity flag (abstention > 5%, or > 10% of a class unpaired). Recorded for analysis; the gate's verdict is unchanged.
- `task.py` — `Task` + `TaskSuite.from_jsonl`. JSONL with comment + blank-line tolerance; sha256 of the file bytes lands in the report so regression-by-curation (silently dropping a hard task) is auditable. Carries the convention-verdict fields `required_cmd_substr` / `forbidden_cmd_substr` (consumed by `score_task`'s `expected_action:"convention"` branch) and the routing fields `acceptable_skills` / `ignored_skills` (`expected_action:"skill_select"`). Loading is strict: a duplicate JSON key in a row raises `path:line: duplicate key 'k'`, and in the active mode a tool-mode row whose `expected_tools` and `forbidden_tools` overlap, or a convention row whose `forbidden_cmd_substr` matches a `required_cmd_substr`, is rejected. An optional `split` (`"train"` / `"holdout"`) pins a task's side; `split_train_holdout` honours a fully pinned suite (each side keeps file order; `holdout_ratio` and `seed` are ignored) for both the prompt-section and skill `--compile-floor` paths.
- `artifact_installer.py` — `ArtifactInstaller` Protocol + `HermesToolDescriptionInstaller`, `HermesPromptSectionInstaller`, `SkillFileInstaller`, and `ClaudeAppendPromptInstaller`. The tool/prompt installers splice into the live install via `HermesToolSource.splice_entry` / `HermesPromptSource.write`; the skill and Claude installers write into a caller-owned workdir so the user's original is never touched (`ClaudeAppendPromptInstaller`'s `target_path` is the `--append-system-prompt-file` the runner injects). All return `sha256(target_path)` post-install for the validator's drift check. `SkillFileInstaller.install` is a byte copy of a whole SKILL.md. The skill evolver's closed-loop cache supplies one through its writer (`_skill_artifact_writer`), which runs `reassemble_skill(frontmatter, body)` with the run's frontmatter, so the agent discovers and triggers the skill exactly as it ships. Cache keys and GEPA candidates stay bodies. Runs recorded with `closed_loop_artifact_format: "whole_file"` (in `run_inputs` and on the saturation-ledger row) used this whole-file install; see `data_models.md` for skill runs recorded without it. `ClaudeAppendPromptInstaller` creates its file `0600` (`new_file_mode=0o600`) and tightens an existing one to `0600` before every write, whatever the workdir's mode or the umask. Writes use the core atomic-write helper. Helpers: `verify_python_parses`, `sha256_of`.
- `validator.py` — `ClosedLoopValidator.validate(inputs) -> ValidationReport`. The dangerous path: mutates the user's hermes-agent install in place. Three defenses:
  - `fcntl.flock` sentinel in the parent dir of the target tool file (the real file, when the target is a symlink; the backup and the stale-backup `mv` advice use the same resolved path) — concurrent harness runs (or a user running `hermes` interactively) fail fast with `ConcurrentRunError`.
  - `.cl_backup` written atomically and `ast.parse`-validated before being trusted for restore. The harness refuses to start if a stale, valid backup exists, naming the file so the user can `mv` it manually.
  - `sha256` verification after every task — a YOLO-mode agent that overwrites the spliced file mid-suite is caught with `ChecksumDriftError` before later tasks silently run a corrupt baseline.
- `report.py` — `ValidationReport` (JSON + Rich console rendering) plus the scoring (`score_task`), phase summary (`summarize_phase`), win/loss decomposition (`compute_win_loss`), and the two-condition decision rule (`decide`):
  - `evolved.pass_rate >= baseline.pass_rate`
  - `n_losses == 0` OR `n_wins >= 2 * n_losses`

  `decide` returns `pass`, `regression`, `no_evidence` (checked first) or `incomplete`. With abstained reps it reruns the rule on the worst and best completions of the missing reps and returns a verdict only when both agree; `delta` stays the observed win/loss. An `incomplete` decision aborts a prompt-section run (`cl_eval_incomplete`). The skill and tool CL-primary gate is stricter: it aborts on any evolved task with an abstained rep.

  Nested (delegated) calls count only as negative evidence — forbidden tools and the convention's forbidden commands; expected tools, the convention's wrapper, skill routing, patch/edit evidence and Layer-2 memory read the agent's own calls only.
  `score_task` supports five verdict modes: trigger membership (`expected_tools` / `forbidden_tools`, optionally + Layer-2 content judge), `test_command` (skill-side), `expected_action:"patch"` (skill-patch), `expected_action:"convention"` (`_score_convention` — Bash-command substring adherence, used by the Claude backend), and `expected_action:"skill_select"` (`_score_skill_select` — the first non-ignored `Skill` call must be in `acceptable_skills`, or no call for `[]`; Claude backend only, checked by `check_skill_routing` before any run).
- `closed_loop.py` — Click CLI. Exit 0 on `pass`, 1 on `regression`. Drop-in compatible with `--benchmark-cmd`.
- `suites/skill_routing.jsonl` + `suites/skill_routing_catalog/` + `suites/skill_routing_policy.txt` — the skill-routing suite: 56 train rows (the hand-written probe set) and an 80-row pinned holdout (40 positives, 40 negatives, each kept only when three independent labels agreed: the author's and two blind model labels), all `expected_action:"skill_select"`; a SKILL.md-only snapshot of the 45 catalog skills (MIT, with both licenses, a README and a hashed `manifest.json`); and the one-sentence skill-use policy baseline.
- `suites/*.jsonl` — JSONL task suites. `patch.jsonl` targets the `patch` vs `write_file` boundary; `write_file.jsonl` and `search_files.jsonl` cover the symmetric direction; `claude_conventions.jsonl` is the example Claude convention suite (`expected_action:"convention"` + `required_cmd_substr` / `forbidden_cmd_substr`, bounded to `{fixture_dir}`). Each task carries `task_id`, `user_message` (with optional `{fixture_dir}` placeholder), `expected_tools`, `forbidden_tools`, `fixture_setup` (relative-path → file-content dict materialized into a per-task tmp dir).

**During-evolution integration.** Beyond the standalone CLI, the same `ClosedLoopValidator` powers `evolution/core/closed_loop_feedback.py`'s `ClosedLoopFeedbackCache`. The cache writes the candidate description into a tmp manifest JSON, calls `validator.validate(ValidationInputs(...))` with it as `evolved_artifact`, and caches the returned `ValidationReport` by candidate text. The cache surfaces verdicts to the metric two ways: as a deterministic feedback block on the reflection path (`feedback` mode), or as per-task `TaskResult.passed` reads via `get_task_verdict(candidate, task_id)` for the behavioral-example branch (`trainset` mode). The validator itself doesn't know about the cache; it always sees a `ValidationInputs` with two artifacts and produces a `ValidationReport`.

## evolution/code/ — Tier 4: tool-code repair (test-feedback)

Unlike Tiers 1-3 (GEPA evolving artifact *text* scored by a judge or behavioral suite), Tier 4 repairs tool *implementation code* from a failing test, scored by an executable oracle. The data flow is **harvest → worktree → repair → gate**.

- `harvest.py` — mine a target repo's git history for bug-fix-shaped commits (a commit touching both a tool and its test) and validate each into a `HarvestedBug` *organism* (buggy `parent_sha`, fix `fix_sha`, the `bug_tests` it makes pass, a failing-output excerpt). It records **git refs, not blobs** (sources re-materialized at runtime), and a candidate is valid iff the parent *fails ≥1 test the fix ran and passed* — established in a real worktree so fixture-using tests are in scope. `stratify()` round-robins by tool to keep a sample diverse. `establish_organism` runs the fix's full test file and requires that run to be complete evidence (recorded, fully reported, nothing deselected or failing to collect); a bug test is one the parent fails that the fix ran and passed, so a test the fix skips never becomes one. The candidate's `Invalid` reason is `not_valid`, `run_inconclusive`, `worktree_failed` or `source_missing`.
- `outcomes.py` — stdlib-only record of what one pytest run established, node by node. `fold` reduces a node's setup/call/teardown reports to one of `passed | failed | error | skipped | xfailed | xpassed` (a strict xpass is `failed`; only the last of a rerun counts), `load_outcomes` reads and deletes the plugin's file and treats anything malformed as unrecorded, and `RunOutcomes.complete` / `clean_pass` decide whether the exit code, the collected roster and the reports tell one story (a reported node outside the roster, or an outcome outside those six, is not complete). `exit_disagreement` names a fully reported run whose exit status the record does not explain. `compare` diffs a candidate run against a reference (`lost`, `new_failures`, `newly_unobserved`; a roster that grows is fine, one that shrinks vetoes), and `observed_pass` decides whether a requested target (node id, file, directory, class, parametrize base) ran and passed. A target is respelled the way pytest spells node ids only in its path before the first `::`, so a backslash inside a parametrize id is kept.
- `_outcome_plugin.py` — the pytest plugin those records come from. It is copied into each run root (never the worktree), loaded with a forced `-p _evolve_code_outcomes`, and records reports, the collected roster, collection errors and deselected ids at `pytest_sessionfinish`; under pytest-xdist it merges the workers' rosters and forwarded deselections. It uses only the stdlib and pytest, runs on Python 3.10, and nothing in `evolution/` imports it.
- `worktree.py` — `WorktreeEnv` gives **two-layer isolation**: a detached git worktree (never touches the user's checkout) + an editable venv (`pip install -e <worktree> --no-deps`, inheriting base deps). `assert_authoritative(package)` empirically confirms the package resolves entirely from the worktree before any test runs, else aborts — the guard against "Frankenstein" mixed original/repaired imports. Bytecode writes are disabled so same-size repairs recompile. `prune_orphan_worktrees()` self-heals leaks from hard-killed runs. `destroy` removes only its own worktree and never prunes the repository's worktree list; `prune_orphan_worktrees()` itself still prunes repo-wide. `run_test` installs the plugin, appends the plugin arguments *after* any inherited ones (so `-x` and `-p no:_evolve_code_outcomes` from `addopts` or `PYTEST_ADDOPTS` cannot stop a run early or switch recording off; `--maxfail=0` is forced) and returns the run's `RunOutcomes` on `TestRun.outcomes`; a stale file at the fresh outcome path raises `WorktreeError`. `failing_tests` is the seam the oracle gate uses: it returns the failing node ids from the outcome record, returns an empty set only for a clean pass, and raises `NonAuthoritativeRunError`, naming the reason, for a run that recorded nothing, left a node unreported or disagrees with its own exit status.
- `repair.py` — `RepairEngine` drives the loop: **whole-file rewrite** (the proposer emits the complete corrected module), checked by `freeze_check`, run against the visible test, with violations/failures fed back for up to `max_rounds` (default 5). The unrepaired run is the reference: when it recorded nothing, deselected anything or never reported a requested target the repair is refused with a single round-0 record and no proposal (`RepairResult.refusal`); the gate's reject reason and the CLI output carry that refusal. A round is accepted only when the run is a clean pass, every requested target ran and passed, nothing the reference ran has been lost or newly skipped, *and* the rewrite is surface-preserving. A skipped or xfailed node under a requested path does not block when the unrepaired run skipped it too, but a path target still needs at least one passed node. A target the unrepaired run could not collect (the import-error bug test) has no reference nodes, so it is judged by whether it now passes. A round that recorded no outcomes against a recorded reference is not a fix. A round that exits 0 without observing its targets gets feedback naming the targets and their states. The SWE-bench env has no outcomes and falls back to the run's exit status. `build_dspy_proposer(lm)` wraps a `dspy.LM` as the proposer.
- `freeze_check.py` — zero-LM, deterministic guards. `extract_public_surface` + `surface_drift` reject removed/renamed functions/classes/`*_SCHEMA`s or changed signatures (additions and private helpers are allowed; signature key = parameter names/order/defaults presence, ignoring annotations). `check_diff_shape` enforces a retain floor (default 80%) so a repair can't pass by deleting the failing branch. `harness_tampering` / the `screen_harness` flag of `freeze_violations` flag references a repair *introduces* into the test harness: importing `pytest`, `_pytest` or the outcome plugin, `os._exit`, `os.abort`, `pytest.exit`, `sys.modules`, `sys.argv`, `importlib.import_module`, `__builtins__`/`builtins`, `exec`/`eval`/`compile`/`__import__` calls, and `sys.exit` called at module level. A `from`-import of a listed name (`from sys import exit`, `from os import _exit`, ...) is flagged wherever it appears, while a `sys.exit` *call* counts only at module level: not inside a function or class, and not in the body of an `if __name__ == "__main__":` guard (only that `==` test is a guard, and its `else` branch runs on import). `import X as Y` aliases are resolved, so `Y.modules` after `import sys as Y` is `sys.modules`. A reference the original already had is not counted. It is a screen against direct forms, not a proof, and runs only where the outcome plugin decides the verdict (the repair loop and the outcome-based gates; the SWE-bench branch is not screened).
- `gate.py` — the deploy gate, the project's distinctive asset. `run_code_gate` (held-out-split model): repair landed → surface freeze → file scope (only the target tool changed, no test touched) → **held-out split** (a frozen test the proposer never saw must pass — the anti-gaming core; a hard-coded visible-test value fails here; the split also runs on the base source, the repair must lose nothing the base ran to a verdict, and at least one test must pass, so a repair that makes the split skip is rejected) → regression floor that compares full outcome sets (a new failure, a lost pass, or a test the base ran that is now skipped, deselected or gone rejects; a repo's own marker filter is fine when both arms apply it). `run_code_oracle_gate` (measurement model): surface freeze (with the tampering screen) + file scope + every bug test runs and passes + **oracle match** over the full fix-commit test file, compared against the upstream fix's own recorded outcomes. Its SWE-bench form takes `oracle_failures` instead of `oracle_outcomes` and keeps the failure-set comparison; passing neither, or `oracle_outcomes` that are not complete evidence, raises `ValueError`. Both outcome-based gates compare the target file with the source they measured before and after every run, after each base swap and once before the verdict, and `evolve_code` checks once more after the full-suite benchmark hook (`_expect_source`; a file that can no longer be read counts as changed; the check compares the file as read and does not notice writes to other worktree files), and every decision carries `GATE_SCHEMA_VERSION`. A config sanity check rejects held-out == visible (that would make the central check a tautology). Honest limitation: oracle-match catches behavior breaks but not pure input-hardcoding — defended separately by the fuzzed differential in `audit_gaming.py`.
- `evolve_code.py` — single-tool repair CLI: `python -m evolution.code.evolve_code --repo <r> --tool tools/foo.py --visible-test … --holdout-test …` (also `--repair-rounds`, `--proposer-model`, `--floor-path`, `--min-retain-ratio`, `--benchmark-cmd`, and `--create-pr` for an opt-in **draft** human-review PR). Writes `gate_decision.json` + `repair_trace.json`. With `--create-pr` the PR file is rendered from `origin/<base>` and refused (`base_changed:`, exit 4) when its tool file differs from the gated base; the PR step runs after `repair_trace.json` and before the single `gate_decision.json` write, and an exception in it is recorded as an `error` check and a failed `pr_created` before re-raising. A failed PR exits 5 and keeps `decision: deploy`.
- `campaign.py` / `campaign_report.py` — staged measurement over harvested organisms (`--max-organisms`, `--seeds`, `--max-cost-usd`). The **organism is the honest unit** (seeds within one are heavily correlated); the report gives cluster-honest estimands — Wilson CIs, ICC, design-effect, effective-N — with a Wilson-lower **futility stop** (escalate N only while GREEN holds). Writes `campaign_ledger.jsonl` (resumable) + `campaign_report.json`. Every ledger row records `gate_schema_version`, and `check_ledger_schema` raises `LedgerSchemaMismatch` (CLI exit 2) for a ledger containing any row of another schema, or a row it cannot read, so a resume never mixes decision rules. Blank lines are skipped.
- `audit_gaming.py` / `audit_report.py` — adversarial audit of the oracle gate (direct-inject hardcoded candidate / gaming-proposer / honest-control arms), crediting the oracle only when the rejecting guard is `oracle_match`, with a post-hoc fuzzed differential (`real_fix` / `slip` / `not_fuzzable`) on fresh inputs. Reported as a per-organism map, never a scalar pass-rate.
- `classify_strata.py` — three-stratum classification (`pure-input` / `pure-contract` / `state`) of harvested bugs for oracle-manufacture sizing. `trace.py` — assembles `repair_trace.json` (rounds + final diff) for human review (no per-hunk attribution — a review found it fragile).

## evolution/monitor/ — Tier 5: propose-only triage sentinel

The supply-side front-end to Tier 4: find bugs in a target repo's recent git stream that the repair loop *could* fix, rank them, and write a queue. **Propose-only** — it never edits the repo, evolves code, or opens a PR.

- `sentinel.py` — `scan(repo, since_days, …)` mines the recent fix-stream and `classify()`s each into a `RepairCandidate` tagged `dependency_regression` (weight 2.0 — the fix also touched a dependency manifest, so pre-bump behavior is a reference) or `bug_fix` (weight 1.0). Ranking is git-only (no worktree/LM): dependency-regressions first, then most recent — a high rank means "look here first," not "this will repair."
- `queue.py` — `build_queue` / `write_queue` emit a jq-aggregable `triage_queue.json` (schema_version, by_kind counts, candidate rows) and `render_report` a human-readable `triage_report.md` with the single next-step `attempt_command`.
- `attempt.py` — `attempt_candidates` optionally runs the **validated Tier-4 repair loop verbatim** (worktree → repair → oracle gate) on the top-K and annotates each queue row with the verdict; it records whether the loop *could* repair the bug and never opens a PR. Each row's `attempt` carries the `gate_schema_version` it was judged under.
- `__main__.py` — the CLI: `python -m evolution.monitor --repo <r> --since-days 90` (free scan) and `--attempt-top K --max-cost-usd <cap>` (the only step that spends; `--max-cost-usd` is **required** when `--attempt-top > 0`). The wrapper/launchd template enforce scan-only scheduling — the spend step stays manual. See [`operating_the_sentinel.md`](operating_the_sentinel.md).

## New core + validation modules (post-Tier-3)

- `core/hermes_provider.py` — besides resolution, `accepts_only_default_temperature(model)` and `reasoning_safe_lm_kwargs(model, **kwargs)` implement the reasoning-model rule (drop `temperature` and raise a passed `max_tokens` to at least 16000 for o-series and gpt-5+, except `gpt-5-chat*` and Azure's `gpt-35*`). `instantiate_lm` applies it on both branches, and no LM is built anywhere else (Tier 4/5 proposers come from `evolution/code/repair.py::build_proposer_lm`); `tests/core/test_lm_construction_sites.py` enforces that structurally. See `docs/model_resolution.md`.
- `core/hermes_content.py` — `HERMES_CONTENT_JSON_PREFIX`, `hermes_content_text(content) -> (text, had_non_text)` and `mined_turn_text(role, content)`: the projection of Hermes structured message content to plain text, shared by the session miners and `hermes_runner.parse_session_from_db`.
- `core/strict_json.py` — `loads_unique` parses JSON and raises `DuplicateKeyError` (carrying the key) on a repeated object key. Used by suite JSONL, the noise sidecar, golden JSONL and pre-split dataset directories; the run-spec YAML loader rejects duplicate keys the same way (`SpecError ... at line N`, with merge-key overrides still loading). LM replies, tool manifests and `_evolution_metadata.json` are not parsed strictly.
- `core/hermes_home.py` — `get_hermes_home()` resolves the Hermes home the way a separate `hermes` process does (`HERMES_HOME` → the root's `active_profile` → platform default), raising `HermesHomeError` where Hermes refuses a profile; shared by the LM provider, the session miners and the closed-loop runner so they never disagree. `display_path()` renders it with `~` for messages.
- `core/lineage.py` — `write_lineage` reduces GEPA's `detailed_results` (when `track_stats=True`) to a JSON-able `lineage.json`: candidate parents, val aggregate/subscores, `deployed_idx` (not always GEPA's `best_idx` — the knee-point selector may pick another), and both `seed_text` and `live_baseline_text` (so a reviewer can separate pre-GEPA drift from search changes).
- `core/dossier.py` — `render_dossier` turns that lineage into a maintainer-local `dossier.md` (selection rationale, lineage depth, live-baseline → deployed diff — labelled "rejected" on a reject — and the full deletion report). Local artifact only — never a PR body, no per-hunk attribution.
- `core/deletion_report.py` — `build_deletion_report` lists the headings, prose units and code in a baseline text that a candidate no longer contains (a documented Markdown subset; prose by content-word recall, so it reads "low lexical retention", never "deleted"). With `prose_units="sentence"` (the tool path) paragraphs and list items are compared sentence by sentence. Verdict-neutral: the skill and tool paths record it in `gate_decision.json`, print one console line, append a capped, fence-safe section to the `--create-pr` body (`pr_automation._format_pr_body`), and put the uncapped list in the dossier. It exists because a shrinking candidate needs no improvement to deploy; `core/regression_guard.py` is the behavioural check for that case.
- `core/abstention.py` — `abstained_reps` and `abstained_task_reps`: the abstained-rep count behind a closed-loop task result, shared by `decide`, the regression guard, the pre-flight and the prompt-section payload. Duck-typed, because `TaskResult` lives in `evolution.validation`, which core must not import.
- `core/regression_guard.py` — the closed-loop regression guard shared by the skill and tool paths. `evaluate_regression_guard` is the unanimity rule (a task the baseline passes every rep is a guard; the candidate vetoes only by failing every rep of one; a task with an abstained rep is `undecided` when the missing reps could still complete a veto, which aborts the run with `regression_guard_incomplete`, and `inconclusive` otherwise). `run_regression_guard` takes exactly one of `suite` (the evolvers pass the run's one loaded `TaskSuite`, always the full suite, never a compile-floor split) or `suite_path`, stages both arms with an artifact writer and suffix the installer accepts (whole SKILL.md as `.md`; a single-tool manifest as `.json`), runs the full suite through a multi-rep `ClosedLoopValidator`, and returns the `regression_guard` block.
- `core/search_telemetry.py` / `core/saturation_telemetry.py` — forward-looking per-run ledgers (`search_ledger.jsonl`, `saturation_ledger.jsonl`, shared at the nearest `output/` ancestor). Search telemetry records val-discrimination (`distinct_val_frac` — how much of selection was a coin-flip among tied candidates); saturation telemetry records the pre-flight band/scores for **every** run including aborts (the archive only kept `avg_baseline` for completed runs), joinable back to `gate_decision.json` by `run_id`.
- `validation/suite_compiler.py` — `compile_suite_floor` renders a zero-LM "floor" prompt from a suite's *generic* constraints (never per-instance specifics; `assert_no_holdout_leakage` enforces this). On the best headroom case it recovered ~79-85% of hand-tuned prompting — a strong pre-flight signal that GEPA spend may be unjustified.
- `validation/suite_discrimination.py` — `discrimination_report` labels each task `too_easy` / `discriminative` / `unfillable` / `noise_limited` / `baseline_fails` (needs a ceiling run to separate "no prompt can lift it" from "a strong artifact reaches it"). Turns the saturation pre-flight's dead-end "try a harder suite" into a per-task verdict.
- `validation/noise_calibration.py` — `aggregate_noise` runs the suite A/A (baseline == evolved) N times and reports the spurious-strict-win rate, spurious-regression rate, and per-task flip (a real closed-loop gain must clear this), written to a `<suite>.noise.json` sidecar. Accounts for abstentions so a degenerate all-abstain probe isn't mistaken for a perfectly stable suite; an `incomplete` A/A run is not counted as a spurious regression.
  - **Sidecar identity.** The gate uses a sidecar only when `noise_sidecar_unusable_reason` finds none of: a sidecar, `per_task_flip` or `agent_model` of the wrong JSON type; no boolean `is_degenerate` (a sidecar written before abstention tracking); degenerate; missing or different `suite_sha256`; missing, non-integer or different `reps`; missing or non-positive `runs`; a different `agent_model` (compared only when both are set, after stripping a LiteLLM provider prefix; the gate's model is the one the agent runner actually runs, e.g. the Claude backend's default `sonnet`, not only `--closed-loop-agent-model`); or a flip that is not a verdict fraction recoverable with `limit_denominator(2*runs)`. An unusable or absent sidecar runs the legacy zero-tolerance gate and records why: the validator decision reason line `noise-aware: no usable A/A floor (<reason>); zero tolerance`, and `noise_floor_ignored_reason` in `gate_decision.json` for skill and tool verdicts. It never aborts the run.
  - **Gated roster.** Per-task tolerances, the aggregate (mean over all gated ids, an unmeasured id counting 0) and the floor (sum over gated ids) cover only the gated task ids. A gated id the sidecar did not measure gets tolerance 0 and is listed in `noise_floor_missing_task_ids`.
  - **Exact arithmetic.** Closed-loop rates, the aggregate, the tolerances and the floor are `Fraction`s, so a win, a loss or the aggregate rule at a boundary is decided without float error. Persist and format `float(x)`; `json.dumps` and `:.2f` raise on a `Fraction` under Python 3.10/3.11.
  - **Units limitation at reps above 1.** A per-task flip is a verdict flip rate between two A/A runs (the verdict is a pass/fail per task), but at reps>1 the gate applies it to the movement of a per-task rep rate. Those are different quantities. In a simulated A/A probe at reps=5 and p=.5, the per-task flip tolerance averages about 0.38; with it, the share of A/A tasks scored as a win or loss falls from 0.74 (tolerance 0) to 0.22, and the chance of detecting a real 0.2 per-rep move falls from 0.64 (tolerance 0) to 0.25. `validate()` therefore appends `noise-aware: per-task tolerances are verdict flip rates applied to rep-rate movement at reps=<n>; miscalibrated (see docs/components.md)` to the decision reasons and logs a warning on each call at reps above 1. The tolerances are still applied; a rep-rate calibration is not implemented.
