# Architecture

## One-line model

A SKILL.md body or a tool description is wrapped as a `dspy.Module`; GEPA mutates the module's instruction text using execution-trace feedback; candidates are scored by an LLM-as-judge; the winning candidate has to clear a paired-bootstrap quality gate on a held-out split before it's accepted. An orthogonal closed-loop validation surface runs a real agent against a JSONL task suite to compare baseline vs evolved behavior — either as a post-gate veto, as a reflection-LM feedback enricher during evolution, or as a score channel that contributes to GEPA's minibatch acceptance.

The framework is **agent-agnostic** at the optimizer layer — `(artifact_text, eval_examples) → optimized_artifact_text`. Agent-specific layout is isolated to `evolution/core/skill_sources.py` (skills) and `evolution/tools/{tool_source,hermes_source}.py` (tools).

## Top-level flow

```mermaid
flowchart LR
    A[CLI<br/>--skill X] --> B[Resolve SKILL.md<br/>SkillSource]
    B --> C[Build eval dataset<br/>synthetic / golden / sessiondb]
    C --> D[Wrap as<br/>SkillModule dspy.Module]
    D --> SAT[Saturation pre-flight<br/>baseline holdout + closed-loop probe]
    SAT --> SATB{band ==<br/>healthy?}
    SATB -- no --> SATA[Rich panel + prompt<br/>or default-deny]
    SATA -- abort --> Z[sys.exit 0]
    SATA -- proceed --> E
    SATB -- yes --> E[GEPA optimizer<br/>+ BudgetAwareProposer]
    E --> F[Knee-point<br/>Pareto selection]
    F --> G[Static<br/>constraints]
    G --> H{pass?}
    H -- no --> I[Write evolved_FAILED.md<br/>+ gate_decision.json]
    H -- yes --> J[Synthetic holdout<br/>score_holdout × 1 evolved<br/>baseline reused from SAT<br/>unscored row → holdout_incomplete abort]
    H -- yes --> CL[Closed-loop behavioral suite<br/>validator agent on JSONL tasks]
    J --> K[Paired bootstrap<br/>per-example deltas]
    K --> L[Dual-signal deploy gate<br/>synth + CL; decision_signal field<br/>CL-primary on synth-tie]
    CL --> L
    L --> M{deploy?}
    M -- no --> I
    M -- yes --> N[Write evolved_skill.md<br/>+ metrics.json + gate_decision.json]
```

## Module dependency graph

```mermaid
graph TB
    subgraph cli[CLI Entry]
        evolve_skill[evolution.skills.evolve_skill<br/>main + evolve]
    end

    subgraph orchestration[Orchestration]
        skill_module[skills.skill_module<br/>SkillModule, load_skill, find_skill]
        budget[skills.budget_aware_proposer<br/>BudgetAwareProposer]
        knee[skills.knee_point<br/>select_knee_point]
    end

    subgraph tools_tier[Tool Tier]
        evolve_tool[tools.evolve_tool<br/>main + evolve]
        tool_module[tools.tool_module<br/>ToolModule + sentinels]
        tool_proposer[tools.tool_proposer<br/>BudgetAwareToolProposer]
        tool_judge[tools.tool_judge<br/>ToolJudge + tool metric]
        tool_source[tools.tool_source<br/>MCPManifestSource + ToolManifest]
        hermes_source[tools.hermes_source<br/>Hermes *_SCHEMA AST adapter]
    end

    subgraph prompts_tier[Prompt Tier]
        evolve_prompt[prompts.evolve_prompt_section<br/>main + evolve]
        prompt_module[prompts.prompt_module<br/>PromptModule + sentinels]
        prompt_proposer[prompts.prompt_proposer<br/>PromptSectionProposer]
        prompt_judge[prompts.prompt_judge<br/>SaveCallJudge + judge_save_calls<br/>+ prompt fitness/splice scorer]
        prompt_source[prompts.prompt_source<br/>PromptSource protocol + SectionDescriptor]
        hermes_prompt_source[prompts.hermes_prompt_source<br/>HermesPromptSource — prompt_builder.py AST]
        claude_prompt_source[prompts.claude_prompt_source<br/>ClaudeCodePromptSource — CLAUDE.md region]
    end

    subgraph validation_subsystem[Closed-loop validation]
        validator[validation.validator<br/>ClosedLoopValidator]
        hermes_runner[validation.hermes_runner<br/>hermes -z subprocess]
        claude_runner[validation.claude_runner<br/>ClaudeCodeAgentRunner — claude -p]
        installer[validation.artifact_installer<br/>HermesToolDescriptionInstaller +<br/>HermesPromptSectionInstaller +<br/>ClaudeAppendPromptInstaller]
        savejudge[validation.report<br/>score_task Layer-2 judge hook]
        report[validation.report<br/>ValidationReport + decision]
        task[validation.task<br/>Task + TaskSuite]
        cl_cli[validation.closed_loop<br/>CLI]
    end

    subgraph core[Core Infrastructure]
        config[core.config<br/>EvolutionConfig]
        constraints[core.constraints<br/>ConstraintValidator]
        quality[core.quality_gate<br/>presets + write_gate_decision]
        dataset[core.dataset_builder<br/>Synthetic + Golden + tool 3-bucket]
        importers[core.external_importers<br/>ClaudeCode/Copilot/Hermes]
        fitness[core.fitness<br/>LLMJudge + skill metric + behavioral helper]
        cl_feedback[core.closed_loop_feedback<br/>ClosedLoopFeedbackCache + renderer]
        behavioral[core.behavioral_example<br/>build_behavioral_examples]
        sources[core.skill_sources<br/>SkillSource protocol + 3 impls]
        stats[core.stats<br/>paired_bootstrap]
        timing[core.lm_timing_callback<br/>LMTimingCallback + cost ledger + litellm hook]
    end

    subgraph external[External]
        dspy[dspy.GEPA / dspy.MIPROv2 / dspy.LM / dspy ParallelExecutor]
        litellm[litellm.failure_callback]
        hermes[hermes -z subprocess]
        claude[claude -p subprocess]
    end

    evolve_skill --> skill_module
    evolve_skill --> budget
    evolve_skill --> knee
    evolve_skill --> config
    evolve_skill --> constraints
    evolve_skill --> quality
    evolve_skill --> dataset
    evolve_skill --> importers
    evolve_skill --> fitness
    evolve_skill --> sources
    evolve_skill --> stats
    evolve_skill --> timing

    evolve_tool --> tool_module
    evolve_tool --> tool_proposer
    evolve_tool --> tool_judge
    evolve_tool --> tool_source
    evolve_tool --> hermes_source
    evolve_tool --> knee
    evolve_tool --> config
    evolve_tool --> constraints
    evolve_tool --> quality
    evolve_tool --> dataset
    evolve_tool --> stats
    evolve_tool --> timing
    evolve_tool -.closed-loop opt-in.-> cl_feedback
    evolve_tool -.trainset mode.-> behavioral
    cl_feedback --> validator
    behavioral --> task
    tool_judge --> fitness
    tool_proposer --> budget

    evolve_prompt --> prompt_module
    evolve_prompt --> prompt_proposer
    evolve_prompt --> prompt_judge
    evolve_prompt --> prompt_source
    evolve_prompt --> hermes_prompt_source
    evolve_prompt -.target=claude.-> claude_prompt_source
    evolve_prompt -.target=claude.-> claude_runner
    evolve_prompt --> config
    evolve_prompt --> quality
    evolve_prompt --> timing
    evolve_prompt --> validator
    hermes_prompt_source --> prompt_source
    claude_prompt_source --> prompt_source
    prompt_module --> dspy
    prompt_proposer --> budget
    prompt_judge --> fitness
    installer --> hermes_prompt_source

    validator --> hermes_runner
    validator -.target=claude.-> claude_runner
    validator --> installer
    validator --> report
    validator --> task
    validator --> savejudge
    cl_cli --> validator
    hermes_runner --> hermes
    claude_runner --> claude

    skill_module --> dspy
    budget --> dspy
    tool_module --> dspy
    fitness --> dspy
    dataset --> dspy
    timing --> dspy
    timing --> litellm
    config --> sources
    constraints --> config
    dataset --> config
    fitness --> config
    importers --> dataset
```

`evolution/core/` has no dependency on `evolution/skills/`, `evolution/tools/`, `evolution/prompts/`, or `evolution/validation/`. The reverse holds: tier packages use core helpers but core never imports from a tier package. `closed_loop_feedback.py` imports `evolution.validation.*` types because it's the integration seam, but the validation subpackage doesn't import from skills/tools/prompts. This keeps the tier-4/5 expansion path open.

The `prompts` tier (Phase 3) is the prompt-section evolution path: `evolve_prompt_section` wraps a named section as a `PromptModule` (a passthrough predictor carrying the candidate in sentinel-delimited instructions), mutates it with `PromptSectionProposer`, and — because there is no synthetic classification signal for a system-prompt section — scores **purely behaviorally** through the closed-loop validator running a real agent against a curated JSONL suite. The deploy gate is therefore a closed-loop pass-rate / win-loss decision, not a paired-bootstrap one. Unlike the skill/tool tiers it reuses `ClosedLoopValidator` directly rather than going through `closed_loop_feedback.py`.

The tier supports **two agent backends** behind the same three protocols, selected once by the `build_backend` factory (`evolution/prompts/backend.py`) into a `PromptBackend` strategy — `evolve_prompt_section` itself has no per-target branches. Selected by `--target`:
- **`hermes`** (default): the section is a `prompt_builder.py` constant; the agent is `hermes -z`; integration is an in-place AST splice into the live `agent/prompt_builder.py` (`HermesPromptSectionInstaller`) with atomic restore; the verdict is the Layer-1 trigger-membership check plus an optional Layer-2 content judge (`SaveCallJudge` / `judge_save_calls`) grading memory-save *content* inside `score_task`.
- **`claude`**: the section is a sentinel-delimited region of a CLAUDE.md; the agent is `claude -p` run hermetically under an OS sandbox; integration is stateless — the candidate is injected via `--append-system-prompt-file` (`ClaudeAppendPromptInstaller`) so the user's real CLAUDE.md is never touched during validation, and only `--apply` writes the evolved region back via `ClaudeCodePromptSource`; the verdict is an agent-agnostic `score_task` branch with no LLM judge: `expected_action:"convention"` (`_score_convention`, Bash-command substring adherence) or `expected_action:"skill_select"` (`_score_skill_select`, which skill the agent invoked first).

Both backends feed the **same** agnostic GEPA + `ClosedLoopValidator` + `score_task` core: the Claude backend is `ClaudeCodeAgentRunner` (AgentRunner), `ClaudeCodePromptSource` (PromptSource), and `ClaudeAppendPromptInstaller` (ArtifactInstaller) — three adapters, no core change. The headroom is in project-specific conventions (inert in the base prompt by construction, yet temptable); generic disciplines saturate.

## Design patterns in active use

### 1. Pluggable skill discovery via Protocol
`SkillSource` (`evolution/core/skill_sources.py:30`) is a `typing.Protocol` with `find_skill()` + `list_skills()`. Three concrete classes (`HermesSkillSource`, `ClaudeCodeSkillSource`, `LocalDirSkillSource`) all duck-type it. `discover_skill_sources()` returns a priority-ordered list; `find_skill(name, sources)` walks them in order, first match wins. This is the only place the optimizer touches agent-framework specifics.

### 2. Closure-based DSPy metric
`make_skill_fitness_metric()` (`evolution/core/fitness.py:113`) returns a callable closed over a configured `LLMJudge`, the baseline skill text, and the growth budget. The closure produces GEPA's expected 5-arg signature `(example, prediction, trace, pred_name, pred_trace)` and returns `dspy.Prediction(score, feedback)` so the reflection LM sees the judge's natural-language critique directly. Same callable is reused by GEPA's per-iteration scoring and by the post-optimization holdout evaluation, so DSPy's LM cache lines up across both surfaces.

### 3. Custom GEPA `instruction_proposer`
`BudgetAwareProposer` (`evolution/skills/budget_aware_proposer.py:87`) implements GEPA's `ProposalFn` protocol. It overrides DSPy's default `InstructionProposalSignature` so the reflection LM gets a length budget baked into its prompt every iteration. Necessary because `gepa.optimize`'s `reflection_prompt_template` kwarg is rejected whenever `DspyAdapter` is in use (`gepa/api.py:317-321`).

### 4. Paired-bootstrap deploy gate
`paired_bootstrap()` (`evolution/core/stats.py`) runs a plain percentile bootstrap on per-example improvement vectors. The gate (`ConstraintValidator._check_growth_with_quality_gate`) requires both:
- Sample mean ≥ continuous required threshold (zero below `growth_free_threshold`)
- Bootstrap lower bound > 0 (no-regression)

When growth is below the free threshold, the gate degrades to "no-regression only" (mean ≥ 0) — the optimizer doesn't need to justify a shorter artifact.

**Threshold ties.** Judge-score means are floating-point sums, so a mean that is mathematically equal to a threshold can land a few ulps off it. `at_least` and `above` (`evolution/core/stats.py`) treat a value within `SCORE_TIE_TOLERANCE` (1e-12) of the threshold as meeting it for `>=` and as not exceeding it for `>`. The no-regression, dual-check and non-inferiority rules, the CL-primary synthetic sanity check, and the knee-point `smallest` band all use them. The tolerance is exact for ties up to 4,000 rows (the rounding error of a mean over n rows stays far below 1e-12), and for real differences while n·10^(d+1) ≤ 10^11 (n rows scored to d decimals: the smallest real composite gap is w_min·10^-d/n, and the composite weights have w_min ≥ 0.1, so it stays at least 10× above the tolerance; the bound applies to sub-scores with a nonzero weight, as the `growth` profile weights conciseness 0.0). Past either bound a tie or a real gap can be misread. Closed-loop gates do not use the tolerance: their rates, the aggregate and the noise floor are exact `Fraction`s.

**Session-mined holdouts.** Rows mined from one session are correlated, so on a grouped holdout (`--eval-source sessiondb`) the bootstrap resamples sessions instead of rows: each resample draws as many sessions as there are, with replacement, and averages every delta in the drawn sessions, so the point estimate stays the row mean. With fewer than `min_holdout_groups` (15) sessions there is no interval, and the rules that read the lower bound (non-inferiority, growth above the free threshold) reject; the mean-only rule is unaffected. The minimum comes from a simulation fixed before the code shipped (53 rows, within-session correlation 0.3, nominal 90%):

| Sessions | Row bootstrap coverage (unequal sessions) | Session bootstrap coverage (unequal) | Session (equal sizes) |
|---|---|---|---|
| 5 | 0.594 | 0.790 | 0.800 |
| 10 | 0.662 | 0.828 | 0.846 |
| 15 | 0.715 | 0.862 | 0.871 |
| 20 | 0.717 | 0.863 | 0.868 |
| 30 | 0.746 | 0.866 | 0.892 |

15 is the smallest count where the session interval reaches 0.85 while the row interval stays below it. Ungrouped holdouts (synthetic, golden) resample rows exactly as before.

### 5. Candidate selection (static-validation, optional parsimony)
`select_knee_point()` (`evolution/skills/knee_point.py:48`) consumes `DspyGEPAResult.candidates` + `val_aggregate_scores`. The default `val-best` path returns GEPA's argmax candidate after static-validating it (size/structure), falling back to GEPA's next choice if it fails — calibration found the ε-band walk re-picks argmax at this scale, so the default skips it ([reports/calibration_findings.md](../reports/calibration_findings.md)). The opt-in `--knee-point-strategy smallest` walks the ε = 1/n_val band by ascending body size for explicit compression at iso-quality.

### 6. Two-stage deploy gate (static then quality)
`ConstraintValidator.validate_candidate_static()` is called first — size/non-empty/structure plus `no_new_credentials` against the baseline — so a malformed artifact short-circuits before spending judge calls on the holdout. Only after static passes does the holdout run, then `validate_growth_with_quality()` consumes the bootstrap result.

### 7. Optimizer fallback chain
`_build_optimizer_and_compile()` (`evolution/skills/evolve_skill.py:288`) tries GEPA; on any exception (including `TimeoutError` from a stuck reflection LM) it falls back to MIPROv2 unless `--no-fallback` is passed. ImportError from MIPROv2 (lazy `optuna` requirement) is re-raised with the GEPA failure preserved as `__cause__`.

### 8. Per-attempt LM observability
`LMTimingCallback` (DSPy `BaseCallback`) logs every LM call's start/end with model + duration; heartbeat warnings fire at 60s/180s/300s/600s tiers (60s = DEBUG, rest = WARNING). `register_litellm_failure_callback()` installs a module-level hook on `litellm.failure_callback` so each retry attempt is logged separately. Without this, a 5×60s retry loop on a flaky API looks like a single 5-minute LM call.

### 9. Cost-ceiling kill switch
A guard on `dspy.clients.base_lm.BaseLM` (`__call__`, `acall` and `_process_lm_response`) records each call's cost into the per-run `CostLedger` synchronously from the response, in the calling thread, before the call returns. litellm's success callback records only direct litellm calls and skips guarded ones, so nothing is counted twice. Cache hits are free. Records carry the run generation they started in; overlapping runs in one process are unsupported, warned about on `reset()`, and their late records are dropped.

A cost ceiling (`--max-total-cost-usd`, alias `--max-cost-usd`) arms the ledger; once accumulated in-process plus agent spend crosses it, the next guarded call raises `CostCeilingExceeded` at call start. The raise happens in the guard and each CLI catches it. The skill, tool, prompt-section and `evolve_code` CLIs write a `decision="aborted"` `gate_decision.json` with `cost_at_abort_usd` + `cost_ceiling_usd` + `cost_summary`, and `evolve_code` exits 1; `closed_loop` writes `validation_aborted.json` instead and exits 3. The ceiling is best-effort: overshoot is at most one in-flight call per worker thread plus one agent run per runner.

A call litellm cannot price is recorded as uncaptured, not $0. Under an armed ceiling the policy is: a remote unpriced model is refused at preflight (exit 2, no gate) or aborts after its first call with `reason: "unpriced_model"`, unless `--allow-unpriced-models`. Local endpoints (`localhost`, loopback, private or link-local IP literals) are exempt; the check resolves nothing, so wildcard addresses (`0.0.0.0`, `::`) and private DNS names are treated as remote. Library callers keep the permissive default; every CLI that makes in-process LM calls sets the policy explicitly, classifying factory-built Codex and Nous LMs by `ResolvedLM.effective_api_base`.

A response's usage is validated before it is priced. A counter that is negative, boolean, fractional or non-finite, an unreported prompt or completion count, or more cached tokens than prompted makes the usage `malformed_usage`: the call adds $0 (the cached count adds nothing to the token totals), is counted per model, makes the recorded total a lower bound, and never trips the unpriced-model policy or aborts. Each call's cost status (`priced`, `unpriced` or `malformed_usage`) is also recorded per role in `lm_integrity`. The agent-side `record_agent_cost(..., partial=)` path is separate and covers agent runs.

### LM output integrity
The same guard classifies every in-process response as `complete`, `truncated` or `unknown` (from the chat `finish_reason`, or the Responses `status`), records the served model and the effective output cap, and hands the facts to the innermost `lm_role` scope. The guard never raises on completion state; policy lives at each call site, which calls `scope.raise_if_incomplete()`, and an error that leaves a scope after an incomplete last response (a cut reply that failed to parse) becomes that response's incomplete error. Reflection, task, judge, dataset-generation and relevance roles refuse a truncated or unknown final response (an `Exception` subclass, so GEPA skips the proposal and holdout scoring leaves the row unscored); `PromptModule` passthrough records only, `SaveCallJudge` abstains the rep, and unscoped calls (MIPROv2 fallback, Tier 4) record and warn only. Every gate decision carries an `lm_integrity` block of per-role counters, and the three GEPA tiers add `reflection_proposals`. A served model that differs from the requested one is recorded and warned once at a non-local endpoint, never acted on. In closed-loop validation, a task whose baseline and evolved arms ran on different agent models abstains both arms. See [dependencies.md](dependencies.md) for the dspy seam and litellm normalisation this rests on.

### 10. Saturation pre-flight as a separate concern from the gate
`evolution/core/saturation_check.py` runs BEFORE GEPA setup: scores the baseline on the holdout (and the closed-loop suite when configured), classifies into four bands (`healthy` / `no_headroom` / `weak_signal` / `uniform_failure`), and renders a Rich panel. Non-healthy bands prompt for confirmation in interactive contexts; default-deny in non-interactive contexts (no TTY) with a `--force-saturation-check` override. Skippable with `--no-saturation-check`. The probe's `holdout_per_example` is stashed and reused at the post-GEPA holdout site so net cost stays ~zero. Mirrors the `evolution/core/auth_check.py` pattern: pure helper returns a structured `SaturationReport`; rendering + exit handled by the call site. This is independent of the deploy gate (which runs AFTER GEPA on the evolved artifact) — the pre-flight is a "should we even start" decision; the gate is a "did we improve" decision.

### 11. Closed-loop validation as a separate surface
`evolution/validation/` runs a real agent (`hermes -z`) through a JSONL task suite with baseline vs evolved artifacts spliced into the live install. Available three ways:
- **Post-gate veto** (`--benchmark-cmd "python -m evolution.validation.closed_loop ..."`) — runs after the deploy gate passes; nonzero exit flips the decision to reject with `reason="benchmark_failed"`.
- **Reflection feedback** (`--closed-loop-during-evolution <suite.jsonl> --closed-loop-mode feedback`) — `ClosedLoopFeedbackCache` runs the validator during the GEPA loop, saturation-gated, and the verdict is rendered into the reflection LM's input via the metric's `dspy.Prediction.feedback` string. Score channel untouched.
- **Trainset score channel** (`--closed-loop-mode trainset`) — `build_behavioral_examples(suite)` injects per-task `dspy.Example`s into the trainset. The metric's behavioral branch returns binary pass/fail as score. Behavioral wins contribute to `sum(minibatch_scores)` acceptance, breaking judge ties on saturated baselines. `ToolModule.forward` accepts a `closed_loop_task_id` kwarg and short-circuits past the selector LM, stuffing `_candidate_text` + `_closed_loop_task_id` into the returned `Prediction` so the metric can read them on any pred_trace path without a custom DspyAdapter.

## Data flow on a single run

```mermaid
sequenceDiagram
    participant CLI as evolve_skill CLI
    participant Disc as SkillSource
    participant DS as SyntheticDatasetBuilder
    participant SM as SkillModule
    participant GEPA as dspy.GEPA
    participant Prop as BudgetAwareProposer
    participant Refl as Reflection LM
    participant Knee as select_knee_point
    participant Val as ConstraintValidator
    participant Eval as score_holdout
    participant Boot as paired_bootstrap
    participant CLV as ClosedLoopValidator

    CLI->>Disc: find_skill("obsidian")
    Disc-->>CLI: Path to SKILL.md
    CLI->>DS: generate(skill_text, n=60)
    DS-->>CLI: EvalDataset(train,val,holdout)
    CLI->>SM: SkillModule(body)
    CLI->>GEPA: compile(baseline, trainset, valset)
    loop per iteration
        GEPA->>Prop: __call__(candidate, reflective_dataset, ["self"])
        Prop->>Refl: propose(current, examples_with_feedback)
        Refl-->>Prop: improved_instruction
        Prop-->>GEPA: {self: new_text}
    end
    GEPA-->>CLI: optimized_module (w/ detailed_results)
    CLI->>Knee: select_knee_point(candidates, val_scores, n_val, validator)
    Knee-->>CLI: CandidatePick
    CLI->>Val: validate_candidate_static(reassembled_evolved, baseline)
    Val-->>CLI: [results]
    CLI->>Eval: score_holdout(baseline, holdout)
    Eval-->>CLI: avg_baseline, baseline_per_example
    CLI->>Eval: score_holdout(evolved, holdout)
    Eval-->>CLI: avg_evolved, evolved_per_example
    CLI->>Boot: paired_bootstrap(baseline_per_ex, evolved_per_ex)
    Boot-->>CLI: {mean, lower_bound, upper_bound, ...}
    opt closed-loop suite configured
        CLI->>CLV: validate(baseline, evolved, suite.jsonl)
        CLV-->>CLI: per-task pass/fail + aggregate deltas
    end
    CLI->>Val: validate_growth_with_quality(evolved, baseline, bootstrap, cl_report)
    Val-->>CLI: [growth_quality_gate, cl_aware_gate, decision_signal]
    CLI->>CLI: write gate_decision.json + evolved_skill.md
```

## Statistical / decision-theoretic substrate

The framework's deploy decisions rest on three calibrated knobs in `EvolutionConfig`:

| Parameter | Default | Role |
|---|---|---|
| `growth_free_threshold` | 0.20 | Growth % below which no improvement justification required |
| `growth_quality_slope` | 0.30 | Linear coefficient: `required_improvement(growth) = max(0, slope*(growth - free))` |
| `max_absolute_chars` | 5000 | Hard ceiling regardless of growth — backstops short baselines |
| `bootstrap_confidence` | 0.90 | Two-sided confidence on the per-example improvement CI |
| `bootstrap_n_resamples` | 2000 | Bootstrap iterations |
| `eval_dataset_size` | 150 | Total synthetic examples (≈ 54 train / 43 val / 53 holdout) |
| `min_holdout_size` | 10 | Hard refuse-to-gate threshold |
| `gate_mode` | `"no_regression"` | Decision rule for the required==0 branch. `"non_inferiority"` switches to `lower_bound >= -inferiority_tolerance`. |
| `inferiority_tolerance` | 0.0 | Tolerance for the non-inferiority gate; only meaningful when `gate_mode == "non_inferiority"`. |

At N=150 the holdout sits ~53 examples — under the GEPA paper's n=300 but enough that ±2% effects are detectable on the bootstrap CI. Smaller N produces CIs too wide to detect small effects on previously-unevolved skills.

Five named presets (`strict`, `default`, `lenient`, `off`, `non-inferiority`) bundle the curve parameters together and are exposed via `--quality-gate`. The `off` preset is misleadingly named — it disables the slope/ceiling but still enforces `mean >= 0`; use `non-inferiority` for true compression-without-regression semantics. Individual params can still be overridden via `--growth-free-threshold`, `--inferiority-tolerance`, etc.

## Architectural decisions worth knowing

1. **Skill-text-as-instruction.** `SkillModule` installs the SKILL.md body via `predict.signature.with_instructions(skill_text)`. GEPA mutates `Predict.signature.instructions` via `named_predictors()`, so what GEPA writes is what `forward()` reads. No separate "current text" state to keep in sync.

2. **Frontmatter survives mutation.** `load_skill()` splits frontmatter/body; only the body goes into the optimizer. `reassemble_skill()` rejoins them, keeping the evolved body as the optimizer produced it (only leading whitespace is trimmed).

3. **No GPU training.** Everything is API calls. DSPy + GEPA mutate strings, don't train weights. `BootstrapFinetune` is explicitly excluded from the project plan.

4. **Quality gate is the substrate, not the optimizer.** GEPA optimizes against the LLM-judge metric; the deploy gate runs *after* on the holdout with paired bootstrap. The bar for shipping is independent of GEPA's own scoring.

5. **Logging is plumbed end-to-end.** `evolve_skill.py:30` calls `logging.basicConfig(level=INFO)` at module import, and `evolve()` adds a per-run `FileHandler` writing `output/<skill>/<ts>/run.log`. Created up-front so dataset-gen LM calls land in the log too.

6. **Cache isolation on the reflection LM.** `dspy.LM(reflection_lm_model, cache=False)` — at temperature=1.0 the disk cache would replay stale mutations across runs and shrink candidate diversity.

7. **Tightened reflection budget.** `BudgetAwareProposer` asks the LM for `max_growth - safety_margin` (default 10pp tighter than the validator's bar), because in observed runs the reflection LM overshoots requested length by ~8-9pp. Soft-enforced (logged on overshoot, not truncated) so a partially-helpful proposal isn't corrupted mid-sentence.

8. **Code gates read per-test outcomes, not exit codes.** An exit code of 0 is what a runtime skip, `pytest.exit(0)`, `os._exit(0)` and an inherited `--co` all produce, and a conftest can rewrite the status after every test has reported. So every in-worktree pytest run loads a small plugin (`evolution/code/_outcome_plugin.py`) that writes each node's reports, the collected roster, collection errors and deselected ids to a fresh file, and `evolution/code/outcomes.py` folds that into one outcome per node. A plugin rather than `--junitxml` or parsing terminal output, because it sees the roster and the deselections (a report file lists only what ran), is not affected by `-q`, `-rs` or `-x` in the repo's own options (the plugin arguments and `--maxfail=0` are appended after inherited ones), and cannot be truncated like an output tail. Anything that is not exactly the shape the plugin writes loads as unrecorded and is never read as green.

   Skips and vanished tests veto because "nothing failed" is only evidence when the test ran. A skipped, xfailed, deselected, unreported or no-longer-collected node is never a pass; the repair loop, the held-out split (which also runs on the base source), the regression floor and the oracle comparison all fail closed on it. A skip that the base or the upstream fix also had is a property of the test and is allowed.

   **The integrity claim covers non-adversarial proposers.** The plugin records inside the process that imports the candidate, so evidence produced in-process is forgeable by code that patches pytest, exits the process or reads the plugin's state. An `os._exit(0)` or `pytest.exit(0)` candidate, which an exit-code gate certifies `correct`, is rejected: its run records nothing or leaves tests unreported. Hand-written evidence from inside the candidate can still be made to look complete. The tampering screen (`freeze_check.harness_tampering`) rejects the direct forms a repair might add, but it is a screen, not a proof: obfuscated forms (computed attribute names, reflection through objects already in scope) are out of its reach. It is not applied to the SWE-bench branch, which grades through its own harness.

   **Measured versus shipped source.** Test code can write to the worktree, the target file included. The gates therefore compare the target with the source they expect before and after every run, after each swap to the base source and once before the verdict, and reject with the stage named when it differs. The comparison is of the file as read, with line endings normalized, so it ties a verdict to the source it measured; it does not detect writes to other files in the worktree.

   The published code-repair figures, 0.74 from the Hermes code campaign and 0.43 from SWE-bench, were measured by the exit-code gate and are unaudited for the skip and `os._exit` vectors. Campaign ledgers record the gate schema they were judged under, and a resume against another schema is refused so two decision rules never share one estimate.
