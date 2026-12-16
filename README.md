# 🧬 Agent Self-Evolution

[![tests](https://github.com/jramos/agent-self-evolution/actions/workflows/tests.yml/badge.svg)](https://github.com/jramos/agent-self-evolution/actions/workflows/tests.yml)

**Automated evolution for the skills, prompts, and tool code your agent runs on.**

Agent Self-Evolution proposes better versions of the artifacts your agent depends on — skills, tool descriptions, system prompts, tool implementations — and ships only the ones that prove out against the real agent. A noise-aware deploy gate, a closed-loop behavioral suite, and an executable-test oracle for code separate genuine gains from lucky ones, so your agent improves without ever shipping a regression. No GPU, no training — everything runs via API calls at ~$1–5 per run.

**Works on any agent framework that emits `SKILL.md` files** — [Hermes Agent](https://github.com/NousResearch/hermes-agent) is the original target; Claude Code and any other `<dir>/<skill>/SKILL.md` layout are supported via a pluggable skill-source abstraction.

## How It Works

```mermaid
flowchart LR
    A[Read current<br/>skill/prompt/tool] --> B[Generate<br/>eval dataset]
    B --> C[GEPA<br/>Optimizer]
    C --> D[Candidate<br/>variants]
    D --> E1[Synthetic<br/>holdout]
    D --> E2[Closed-loop<br/>behavioral suite]
    E1 -. Execution traces .-> C
    E1 --> F["Dual-signal deploy gate<br/>(synthetic + closed-loop;<br/>CL-primary on synth-tie)"]
    E2 --> F
    F --> G[Best<br/>variant]
    G --> H[PR against<br/>source repo]
```

GEPA reads execution traces to understand *why* things fail, then proposes targeted improvements ([ICLR 2026 Oral](https://arxiv.org/abs/2507.19457), MIT). On top of GEPA the framework adds a **held-out deploy check**, **three-dimensional judge scoring**, and a **closed-loop behavioral suite**, so a candidate that just got lucky on a small eval set can't ship — the argument for why these layers matter is in [docs/framework_advantages.md](docs/framework_advantages.md). A **saturation pre-flight** refuses to spend budget on a baseline with no headroom, and **closed-loop validation** runs the real agent on a task suite to confirm behavior actually shifted (both in the [usage guide](docs/usage.md)).

## Quick Start

```bash
git clone https://github.com/jramos/agent-self-evolution.git
cd agent-self-evolution
uv sync
```

**Evolve a skill with Hermes Agent.** Running Hermes? No env vars — it auto-detects the Hermes home's `config.yaml` (`$HERMES_HOME`, else the profile chosen with `hermes profile use`, else `~/.hermes`) for provider, model, and credentials.

```bash
uv run python -m evolution.skills.evolve_skill --skill github-code-review --iterations 10
```

**Evolve a skill with any provider.** Set a standard env var and run:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
uv run python -m evolution.skills.evolve_skill --skill writing-skills --iterations 10
```

With `--eval-source sessiondb`, mined splits are recorded in `mined_split.json`; if a rebuild would move recorded prompts across the holdout boundary (for example the first run after upgrading, or a changed `--seed`) the run stops. Re-run with `--accept-split-drift` to accept.

**Evolve a Claude Code `CLAUDE.md` convention** — the clearest win: a project-specific convention the base prompt can't know (e.g. "run tests with `./bin/check`, never `pytest`"), driven headlessly and scored by convention adherence (no LLM judge):

```bash
uv run python -m evolution.prompts.evolve_prompt_section \
    --target claude --section REPO_CONVENTIONS --claude-md ./CLAUDE.md \
    --tasks evolution/validation/suites/claude_conventions.jsonl --agent-model sonnet --apply
```

Prompt-section runs always carry a cost ceiling (default `--max-cost-usd 150`). Against a remote provider litellm cannot price (Nous Portal `Hermes-4-*`, a custom OpenAI-compatible gateway) add `--allow-unpriced-models`, or the run is refused before it spends. Local endpoints (loopback, private or link-local IPs, `localhost`) are exempt.

Skill-routing suites (`skill_select` tasks: did the agent invoke the right skill first, or none on an unrelated request) take a run-wide skill catalog: add `--skills-src <dir-of-skills>` (the `Skill` tool is enabled whenever a catalog is staged; `--agent-tools Skill` also removes every other built-in tool). A row's own `skills_src` overrides the run-wide catalog. The committed routing suite:

```bash
uv run python -m evolution.prompts.evolve_prompt_section \
    --target claude --section SKILL_USE_POLICY --claude-md ./CLAUDE.md \
    --baseline-override-file evolution/validation/suites/skill_routing_policy.txt \
    --tasks evolution/validation/suites/skill_routing.jsonl \
    --skills-src evolution/validation/suites/skill_routing_catalog \
    --agent-model sonnet --fitness-reps 3 --gate-reps 5 --max-growth 2.0 \
    --saturation-ceiling 0.85 --max-cost-usd 200
```

**Cap spend on code repair and closed-loop validation.** Both accept a best-effort ceiling: `evolve_code`, like the other LM-driven commands, overshoots by at most one in-flight call per worker thread, and `closed_loop` by at most one agent run:

```bash
python -m evolution.code.evolve_code --repo ~/src/target --tool tools/foo.py \
    --visible-test tests/tools/test_foo_visible.py --holdout-test tests/tools/test_foo_holdout.py \
    --max-cost-usd 5.0
python -m evolution.validation.closed_loop --tool patch --hermes-repo ~/.hermes/hermes-agent \
    --tasks suite.jsonl --baseline baseline.py --evolved my_change.py --max-cost-usd 10.0
```

Under a ceiling, `evolve_code` and the other LM-driven commands refuse a remote model litellm cannot price (or abort after its first call) unless you pass `--allow-unpriced-models`; its calls then count as uncaptured and the reported total is a lower bound. `closed_loop` meters agent runs only: an agent run nobody can price counts $0 toward the ceiling and is reported as uncaptured, with a lower-bound note.

**Migration notes.**
- An orchestrator spec that sets `create_pr` with `--allow-pr` on a code phase now needs `max_cost_usd` or `max_total_cost_usd` (in the phase's args or the spec defaults); the run-spec check names the missing key.
- `--create-pr` no longer switches your checkout or creates a local `evolve/...` branch: the commit is built in a temporary worktree and pushed from there. To amend a PR, `git fetch origin <branch>`.
- A dirty working tree no longer skips `--create-pr`, and `--pr-allow-dirty` has no effect.
- A `--create-pr` that `create_pr` reports as failed exits 5 (the gate's `deploy` decision and the run artifacts stay); an exception raised by or around `create_pr` is recorded the same way and re-raised (exit 1). In the orchestrator the phase is `failed`, `--resume` does not re-run it, and you retry the PR by hand from the run dir.
- A git hook that stages, rewrites or re-modes anything in the PR commit fails the PR before the push.
- `evolve(create_pr_flag=True)` raises `PRFailed` when `create_pr` reports a failed PR, after the run artifacts are written; an unexpected exception from it propagates as itself.
- Prompt-section runs, which always carry the default $150 ceiling, now need `--allow-unpriced-models` against a remote unpriced provider: Nous Portal (`Hermes-4-*`) and any custom OpenAI-compatible gateway.

Full usage guide for every target (tools, prompts, session-history evals, tuning, shipping) → **[docs/usage.md](docs/usage.md)** · all CLI flags → **[docs/interfaces.md](docs/interfaces.md)** · or run `--help` on any command.

## What You Can Evolve

| Phase | Target | Engine | Status |
|-------|--------|--------|--------|
| **Phase 1** | Skill files (`SKILL.md`) | DSPy + GEPA | ✅ [Mechanism validated](reports/phase1_validation_report.pdf) |
| **Phase 2** | Tool descriptions + dual-signal deploy gate | DSPy + GEPA | ✅ [Mechanism validated](reports/phase2_validation_report.pdf) |
| **Phase 3** | System prompt sections (Hermes + Claude Code) | DSPy + GEPA | ✅ [Mechanism validated](reports/phase3_validation_report.pdf) |
| **Phase 4** | Tool implementation code | Iterative test-feedback repair | ✅ [Validated](reports/phase4_validation_report.pdf) |
| **Phase 5** | Continuous improvement loop | Propose-only triage sentinel | ✅ [Sentinel shipped](reports/phase5_validation_report.pdf) |

Phases 1–3 are validated as a working *mechanism* (the pipeline runs end-to-end and the gate catches regressions); on a *capable* agent, evolving these artifacts mostly catches regressions rather than finding improvements — see [Findings](#findings) for where evolution actually pays off.

## Run Phases Together

Sequence the per-phase evolvers from one run-spec instead of invoking each by hand. The orchestrator runs them in order (skills → tools → prompts → code), isolates each as a subprocess, and writes a JSONL run history + summary to its run root. It is **propose-only**: it never deploys, and opens no PRs unless you pass `--allow-pr`.

```bash
# Validate a run-spec without spending (prints each phase's resolved command):
python -m evolution.orchestrator --spec examples/orchestrator/sample_run.yaml --dry-run

# Run it for real — continue-on-error by default; --only restricts to a subset:
python -m evolution.orchestrator --spec examples/orchestrator/sample_run.yaml --only skills --only tools
```

See [`examples/orchestrator/sample_run.yaml`](examples/orchestrator/sample_run.yaml) for the spec format. A phase whose PR failed is listed under "PR not opened" and is not re-run by `--resume`.

## Use the Gate Without Evolution

The gate is useful whether or not GEPA generated the candidate. Bring your own change and ask whether it's real — none of these run evolutionary search:

```bash
# "Did my hand-written tool-description change actually help the real agent?"
# Real-agent A/B with an A/A noise floor, so a within-noise gain can't deploy.
python -m evolution.validation.closed_loop --tool patch --hermes-repo ~/.hermes/hermes-agent \
    --tasks suite.jsonl --baseline baseline.py --evolved my_change.py --noise-aware-gate

# "Repair this broken tool from its failing test — and prove the fix isn't gamed."
# Throwaway worktree + isolated venv; held-out split, surface freeze, file scope, regression floor.
# A skipped or vanished test is never a pass.
# Test execution is OS-confined where the platform supports it (macOS), and the posture is
# recorded either way; --require-sandbox refuses to run unconfined.
python -m evolution.code.evolve_code --repo ~/.hermes/hermes-agent \
    --tool tools/foo.py --visible-test tests/tools/test_foo_a.py --holdout-test tests/tools/test_foo_b.py

# "What real bugs in this repo's git stream could the loop fix?" ($0, pure git, no LLM)
python -m evolution.monitor --repo ~/.hermes/hermes-agent
```

The deploy gate (held-out split, surface freeze, baseline-diff regression floor) is the most reusable thing here: point it at any LLM-authored patch and it resists the specific ways a green test lies. It reads every test's outcome rather than an exit code, so a skipped or vanished test is never a pass.

## Findings

Skill / prompt / tool-description text changes a capable agent's behavior **only where it carries a signal the model can't already infer**. The campaign resolves that into three regimes:

- **GREEN — non-inferable signal (proven).** An operating convention or project wrapper the agent can't guess: a `CLAUDE.md` region drove adherence to a counter-default wrapper from **0% → 100%** held-out (judge-free oracle, n=10); code repair fixes **~60–74% of real bugs** from a failing test. **This is the product** — install the missing signal; the gate certifies it didn't regress.
- **NULL — binary-correctness reasoning (a measured cliff).** Where a task is pass/fail and the agent is already competent, there's no room: capable agents bracketed the headroom band from both sides (aced debugging at 1.00; uniformly failed a 13-requirement conjunction at 0.00). The pre-flight detects this and refuses the run.
- **FRONTIER — open-ended generative quality (open).** The regime where "a better prompt yields better output" is most plausible (writing, analysis, review) resists measurement: the LLM judge saturates, and an execution oracle needs a *targeted* task while open-ended quality is intrinsically un-targeted ([reports/frontier_quality_findings.md](reports/frontier_quality_findings.md)).

Two consequences worth stating plainly. Evolution earns no magic on its own — on this corpus GEPA is matched by plain best-of-N resampling, and a population-based evolutionary search (the actual [imbue `darwinian_evolver`](https://github.com/imbue-ai/darwinian_evolver)) was tested at equal budget and **strictly dominated by best-of-N** (6/23 vs 8/23, recovering nothing best-of-N missed), so the value is the **signal + the gate, not the search**. And self-evolution reached deploy-grade traction only under a conjunction — an executable oracle, real headroom, and code repair from failing-test feedback (deploy-reachable **~0.60–0.74**, clearing a pre-registered futility floor) — which a leakage check confirms is *test-feedback repair, not autonomous re-derivation*.

Full evidence, CIs, and validity threats: **[headroom experiments](reports/asymmetry_headroom_experiments_findings.md)** · **[consolidated findings](reports/asymmetry_findings.md)** ([PDF](reports/asymmetry_report.pdf)) · **[frontier-quality](reports/frontier_quality_findings.md)** · **[evolver vs best-of-N](reports/darwinian_evolver_evaluation.md)**.

## Engines

| Engine | What it does | Targets | License |
|--------|-------------|---------|---------|
| **[DSPy](https://github.com/stanfordnlp/dspy) + [GEPA](https://github.com/gepa-ai/gepa)** | Reflective prompt evolution from execution traces | skills, tool descriptions, prompt sections | MIT |
| **Iterative test-feedback repair (DSPy)** | Whole-file repair from a failing test in a throwaway worktree, behind the held-out + surface-freeze gate | tool implementation code | MIT |

## Guardrails

Every evolved variant must pass: (1) the full test suite (`pytest tests/ -q`, 100%); (2) size limits (skills ≤15KB, tool descriptions ≤500 chars); (3) caching compatibility (no mid-conversation changes); (4) semantic preservation (no drift from the original purpose); and (5) human PR review — never a direct commit.

A shrinking skill or tool candidate needs no score improvement to deploy, so two extra checks cover deletions. Every skill and tool run records which headings, paragraphs (sentences, for a tool description) and commands the candidate no longer contains (`deletion_report` in `gate_decision.json`, and in the `--create-pr` body when a deploy drops anything). With a closed-loop suite, the regression guard (on by default; `--no-closed-loop-regression-guard` turns it off) re-runs the suite before deploying and rejects a candidate that fails every rep of a task the baseline passes every rep, and aborts when abstained reps leave such a veto open.

## Operating the Sentinel

The code-evolution loop has a **propose-only** front-end: a triage sentinel that scans a target repo's recent git stream for bugs the repair loop could fix, ranks them, and writes a queue. It never evolves code or opens a PR — a human reads the queue and decides what to attempt.

```bash
# Scan ($0, pure git, no LLM) — safe to schedule
python -m evolution.monitor --repo /path/to/target-repo --since-days 90

# Attempt the top candidates (the only step that spends; cost-capped, human-gated)
python -m evolution.monitor --repo /path/to/target-repo --attempt-top 3 --max-cost-usd 5.0
```

See **[docs/operating_the_sentinel.md](docs/operating_the_sentinel.md)** for the queue format, the verdict taxonomy, and an opt-in scheduled scan.

## Docs & Reference

- **[docs/usage.md](docs/usage.md)** — worked examples for every target, plus tuning, shipping, and validation
- **[docs/interfaces.md](docs/interfaces.md)** — complete CLI flag reference
- **[docs/model_resolution.md](docs/model_resolution.md)** — provider/model resolution, local servers, per-role overrides
- **[docs/framework_advantages.md](docs/framework_advantages.md)** — why the layered gate beats raw DSPy + GEPA
- **[docs/architecture.md](docs/architecture.md)** + **[docs/workflows.md](docs/workflows.md)** — system design and step-by-step traces
- **[PLAN.md](PLAN.md)** — full architecture, eval-data strategy, and phased timeline
- **[reports/](reports/)** — validation reports and findings

## License

MIT — © 2026 [jramos](https://github.com/jramos) and [Nous Research](https://github.com/NousResearch). See [LICENSE](LICENSE); third-party material and its licenses are listed in [NOTICE](NOTICE).
