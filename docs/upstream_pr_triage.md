# Upstream PR Triage

Living record of our periodic review of open pull requests on the upstream parent
(`NousResearch/hermes-agent-self-evolution`) and what, if anything, we incorporate into
this fork (`jramos/agent-self-evolution`).

This fork has diverged substantially from upstream — we run our own evolution stack
(closed-loop behavioral validation, held-out anti-gaming deploy gates, statistical
significance gating, shipped+measured code evolution, a propose-only sentinel). As a
result **most open upstream PRs are already addressed or strictly superseded here.** The
job of this review is to dedup the backlog, decide the few items worth adopting, and
record dispositions so we don't re-litigate the same clusters every cycle.

## How to run a review

**Cadence: quarterly**, or event-driven when we touch a subsystem with a parked item.
Yield falls as the fork diverges — the first cycle mined ~7 actionable items from 70 PRs,
a later one 1 defect plus 2 liftable ideas from 26 new PRs. As of 2026-12-14 upstream is active and so far merges each change individually (integration batches were the
earlier pattern), so a cycle's population is a numeric range plus any still-open stragglers. We rebuild ideas and never merge: the fork has
diverged, and upstream's `dspy>=3.5,<4` floor is ahead of our `dspy<3.3` pin until the DSPy migration row
below lands.

1. **Pull the open PRs** with metadata:
   `gh pr list --repo NousResearch/hermes-agent-self-evolution --state open --limit 200 --json number,title,author,changedFiles,additions,deletions`
   Then list the range merged since the last cycle:
   `gh pr list --repo NousResearch/hermes-agent-self-evolution --state all --limit 80 --json number,state,title`
   (gh defaults to 30; always pass `--limit`, and size it above the newest PR number minus the cursor PR number plus
   headroom, e.g. from `git log --first-parent --oneline <cursor>..upstream/main | wc -l`; 80 was the example that sufficed
   for the last range). The open-PR query stays mandatory: still-open PRs (e.g. #262) sit below the cursor.
   **Cursor technique:** record the commit that landed the last PR triaged (`7f3df8a8` for #291, a squash or linear
   commit, not a merge commit), run `git fetch upstream`, then start the next cycle at
   `git log --first-parent --oneline <cursor>..upstream/main`, here `7f3df8a8..upstream/main` (one line per landed PR;
   first-parent assumes squash or merge-commit merges and would also list direct pushes; only #241–#244 landed as merge
   commits).
2. **Group by theme** from titles. Expect heavy duplication — the same early bug is
   often re-fixed by dozens of contributors.
3. **Pre-filter on titles before reading any diff.** Match each new title against the
   "Already covered" clusters below. A match is dispositioned `SKIP` on the title plus one
   confirming glance; only non-matching titles earn a deep-dive pass. Most of the backlog
   clears here, which is what keeps the expensive step affordable.
4. **Deep-dive each group with the right lens.** For every PR: read it
   (`gh pr view N --repo … --json title,body` + `gh pr diff N --repo …`), understand the
   root problem, then **grep/read our actual code** to decide our current state. Our fork
   may have fixed the bug differently, replaced the code path entirely, or never had it.
   Many upstream diffs won't even apply (they patch call sites we refactored away).
5. **Classify**: `ADOPT` / `REBUILD <what>` / `INVESTIGATE` / `SKIP (<why>)`.
6. **Don't re-review settled clusters** — see "Already covered" below; only reconsider if
   our code in that area changes materially.
7. **Flag sensitive PRs as do-not-merge** — several upstream PRs commit client identifiers,
   API keys, or local paths. Never import these; note them so a future cycle skips them.

## Review log

- **2026-06-28** — First full review. 70 open PRs → 9 thematic groups → ~7 actionable
  items after dedup. No upstream PR was incorporated wholesale; the value is in *gaps the
  upstream crowd built that we skipped*, not fixes to anything we got wrong.
- **2026-06-28** — #132 (parameter-description evolution) **investigated → null**. A
  measure-first kill-gate compared precise vs. name-only parameter descriptions on the case
  most favorable to signal (the hermes `terminal` background/notify *convention*, carried
  entirely in prose), scoring the agent's supplied argument values: **capable model 10/10 vs
  10/10; weak `gpt-5.4-nano` 23/26 vs 27/29** (reps=3). The non-saturated weak model had room
  to benefit from the guidance and didn't — the description text does not move value-selection;
  the agent infers it from the task + param name. Did not build the `evolution/parameters/`
  subsystem; ~$1 spent vs. a six-file build. (Probe + results are a local spike under
  `spikes/param_probe/`, uncommitted per convention; reproducible via `probe.py`.)
- **2026-06-28** — #102 (skill/tool importer sourced stale JSON) **fixed**.
  `iter_hermes_sessions` read `~/.hermes/sessions/*.json` — request-error dumps with no
  `messages` key — so the skill *and* tool mining paths silently got zero sessions. Now reads
  the canonical `state.db` first (JSON fallback; since narrowed: JSON is read only when `state.db` is absent), mines all sessions regardless of
  `sessions.source`, and strips the prepended model-switch note while keeping the real
  instruction. End-to-end: the importer went 0 → real pairs; full non-slow suite green.
  The #26 `RelevanceFilter` recall improvement remains a follow-up.
- **2026-06-28** — #106 (Dependabot + pre-commit) **added**. `.github/dependabot.yml` (weekly
  `uv` + `github-actions`) and `.pre-commit-config.yaml` (hygiene hooks: trailing-whitespace,
  end-of-file-fixer, check-yaml/toml, check-merge-conflict, check-added-large-files with
  `uv.lock` excluded); `pre-commit` added to the dev group. Dropped upstream's `ruff`/`ruff-format`
  (the codebase isn't ruff-clean — needs a line-length policy first) and kept `gitleaks` separate
  (#107). Hooks enforce on changed files; a one-time `--all-files` cleanup (~18 EOF/whitespace
  nits, mostly report JSONs) is a deferred follow-up.
- **2026-06-28** — #134 (graduated skill-size cap) **investigated → not applicable**. The
  premise — a pre-cap length-penalty "cliff" in `LLMJudge.score` that docks under-cap skills — is
  dead code on our fork: no caller passes the `artifact_size`/`max_size` the penalty needs, so it
  is always 0.0 and docks nothing. Length pressure is handled on purpose by the proposer's length
  budget and two hard deploy ceilings (`_check_size`/`max_skill_size` and the baseline-scaled
  `effective_absolute_char_ceiling`); building the graduated ramp would re-introduce a
  deliberately-removed mechanism. Removed the vestigial `length_penalty` instead (the field, the
  ratio/penalty computation, and the unused `artifact_size`/`max_size` params) — behavior-preserving,
  since the penalty was always 0.0, so `composite` values are unchanged; full non-slow suite green.
- **2026-06-28** — #133 (cross-phase orchestrator) **built native**. Upstream's PR is a real
  `evolution/loop/` orchestrator (history + scheduler + orchestrator + `evolve_all` CLI), but it
  couples phases in-process, targets a phase set our fork has diverged from (it has `params` — which
  we killed as NULL in #132 — and lacks our `code` phase), and bundles unrelated changes (a Jaccard
  "semantic-preservation" constraint, a model-alias map, a judge cache, length penalties — which we
  just removed in #134). Built our own `evolution/orchestrator/` instead: a propose-only
  `python -m evolution.orchestrator` that sequences skills→tools→prompts→code from a YAML run-spec,
  isolates each phase as a **subprocess** (true fault containment + handles the CLI-only code phase),
  captures each phase's existing `gate_decision.json` at a deterministic `--output-dir`, and writes a
  JSONL run history + summary. Verdict status is grounded in the gate file (not the evolvers'
  inconsistent exit codes); `--allow-pr` is required to honor any PR opt-in (default strips it). Also
  added the missing `--output-dir` CLI option to the skills and tools evolvers so capture is uniform.
- **2026-06-28** — #127 (broad-benchmark-regression-as-a-gate, on the **skill** path) **investigated →
  already covered**. The premise — "we have the regression-floor/oracle analogue for code only" — does
  not hold up: the broad-benchmark deploy gate is the `--benchmark-cmd` hook, and it is symmetric across
  evolvers. `evolve_skill.py` stages `evolved_skill.md`/`baseline_skill.md`, passes `$EVOLVED_PATH`/
  `$BASELINE_PATH`/`$RUN_DIR`, fails closed on nonzero exit, and records the outcome in `gate_decision.json`
  — the *same* `run_benchmark_hook` (`evolution/core/quality_gate.py`) the code evolver uses for its
  full-suite tier (`evolve_code.py`). Upstream's `benchmark_gate.py` (a hard-coded TBLite command → JSON
  `{score|pass_rate}` → 2% absolute floor) is a strict special case of our BYO hook: the user runs the broad
  benchmark on both arms and applies any floor inside the command (a 2% floor reproduces upstream's
  threshold). The one thing the **code** path uniquely has — the automatic per-candidate Tier-5 `tests/tools`
  regression floor (`evolution/code/gate.py`, baseline-vs-repaired diff) — has **no cheap analogue for
  skills**: a skill is a scoped, opt-in instruction artifact installed in isolation per task
  (`SkillFileInstaller`), so it can't deterministically break a sibling the way a code edit to tool A breaks
  tool B's unit test. Its only broad-regression failure mode (a widened trigger that mis-fires on unrelated
  tasks) is stochastic agentic behavior detectable solely by expensive rollout — exactly what the opt-in hook
  provides — so no automatic skill backstop is warranted. No code change; added a skill broad-regression
  `--benchmark-cmd` recipe to `docs/usage.md` to retire the perception gap. (Note: the standalone
  `evolution.validation.closed_loop` CLI is **not** the skill's broad gate — it is tool-only, requires
  `--tool`/`--hermes-repo`, and even inline scores the skill's *own* task suite, not a broad benchmark.)
- **2026-06-28** — #85 (Claude Code subscription backend — FastAPI OpenAI-compatible shim over
  `claude-agent-sdk`) **investigated → SKIP (ToS-prohibited + server-side-blocked)**. The proposed
  design re-exposes Pro/Max subscription OAuth as a `provider:custom` + `base_url` endpoint for the
  framework's LM roles — exactly the pattern Anthropic banned. Anthropic's compliance docs (updated
  2026-02-19/20) state: *"Using OAuth tokens obtained through Claude Free, Pro, or Max accounts in any
  other product, tool, or service — including the Agent SDK — is not permitted and constitutes a
  violation of the Consumer Terms of Service"*; subscription OAuth is exclusive to Claude Code +
  claude.ai. It is also enforced at the wire: since 2026-01-09 subscription OAuth tokens are rejected
  outside the official CLI (the OpenClaw/OpenCode/Roo Code/Goose sweep), and subscriptions stopped
  covering third-party tools on 2026-04-04 — so the shim is neither permitted nor technically viable.
  The legitimate path is unaffected and already present: our closed-loop agent backend drives the
  **real `claude -p` CLI** with `CLAUDE_CODE_OAUTH_TOKEN` (the sanctioned scripts/CI use of the official
  product, not a re-exposing shim). What it does *not* buy is cheap subscription inference for the GEPA
  optimizer/judge roles — the part #85 wanted and the part that is prohibited. Claude inference for
  evolution stays on API-key billing via `resolve_default_lm`. No code change. (Sources: Claude Code
  Authentication docs, code.claude.com/docs/en/authentication; The Register, 2026-02-20.)
- **2026-06-28** — **ruff linter adopted** (the #106 deferred follow-up). Measured first: at ruff's
  default rule set (`E4/E7/E9/F`) the tree had 134 findings, 79 auto-fixable. Adopted the linter only —
  `[tool.ruff.lint] select = ["E4","E7","E9","F"]` in `pyproject.toml`, ruff pinned in the dev group, a
  `ruff` pre-commit hook (`--fix`), and a `lint` CI job (`uv run ruff check evolution tests`). The
  **formatter stays deferred**: 169/225 files would reflow (+10.8k/−4.5k lines) and the deferral blocker
  from #106 is real — the tree is written to ~100 chars (1208 lines > 88 but only 318 > 100), so `E501`
  is intentionally **not** selected and a one-shot `line-length = 100` reformat (logged in
  `.git-blame-ignore-revs`) remains the separate, optional path. Shipped code (`evolution/`) is fully
  clean under the rules; `tests/**` gets a scoped ignore for three style-only rules (`E402`/`E702`/`E741`)
  while every pyflakes (F) real-bug rule stays enforced there. The linter earned its keep immediately —
  it surfaced **two genuine latent issues**: an undefined `Optional` in `tool_module.py` (F821, masked by
  `from __future__ import annotations`) and dead test setup in `test_validator.py` (a `_ScriptedRunner`
  built then overridden, F841). Full non-slow suite green (1754 passed). Making the `lint` job a *required*
  status check is a one-line branch-protection change for the maintainer; gitleaks (#107) and the one-time
  pre-commit `--all-files` hygiene pass remain deferred.
- **2026-06-30** — Incremental sweep. Backlog 70 → **72 open**; **two new PRs since the 2026-06-28 cycle**,
  both **already covered → SKIP** (no action):
  - **#139** (MaxFreedomPollard, "emit a pull request for an evolved skill") — its central premise, *"there is
    no git or `gh` code anywhere in the tree; only a `create_pr` flag and a dry-run print exist,"* is true of
    **upstream**, not our fork. We already ship `evolution/core/pr_automation.py` (`create_pr`) wired into **all
    four** evolvers (skills `evolve_skill.py:1737`, tools, prompts, code), gated behind `--create-pr` flags and
    governed centrally by the orchestrator's propose-only boundary (`--allow-pr`, `__main__.py:26`
    `_enforce_propose_only`). #139 adds the last-mile PR step for the **skill path only** — a strict subset of
    what we have, minus the cross-phase propose-only enforcement. The dry-run line it cites as "the only trace"
    (`evolve_skill.py:808`) is just the `--dry-run` message; the real path is at line 1737. Nothing to adopt.
  - **#140** (aranya-chatterjee, "Fix evolve_skill validation and assembly bugs (fixes #119)") — all three code
    bugs land in settled clusters and are already fixed here: Bug 1 (validate `evolved_full` not `evolved_body`)
    is the constraint-validator cluster — we validate the reassembled full text at `evolve_skill.py:1261`; Bug 2
    (nested frontmatter on reassembly) is **#104**, already done — `reassemble_skill` stripped a leading
    frontmatter-like block (later removed on purpose — see review log, 2026-12-04; don't re-adopt); Bug 3 (declare `optuna`) is **#41/#105**, already done — it
    ships via `dspy[optuna]` in the `miprov2` extra. Re-fix of already-covered ground.
- **2026-07-06** — Incremental sweep. Backlog steady at **72 open** (6 opened, 6 closed since 2026-06-30);
  **six new PRs #142–#147**. Five already covered → SKIP; **one genuinely-new latent bug surfaced → new
  action item** (symlink-aware skill resolver, see table):
  - **#142** (bob0x-ai, "GEPA 3.2.x compat + symlink resolver + validator false-positive") — 6 fixes, 5 already
    covered: three GEPA/DSPy-3.2 compat items (explicit `reflection_lm`, `max_full_evals`-only, 5-arg metric)
    are the GEPA-compat cluster; `validate_all(body)` → `raw` is the constraint-validator cluster; one is
    provider-specific. **The 6th is real and new here:** `find_skill` traversal via `Path.rglob("SKILL.md")`
    does not descend into **symlinked** skill dirs on Python <3.13 — our `skill_sources.py:63/67/80` use exactly
    that. Promoted to an action item (REBUILD, recommended).
  - **#143** (diegokolling, "read Hermes session history from state.db, not dead JSON") — **our #102**, already
    done; `iter_hermes_sessions`/`_iter_state_db_sessions` read `state.db` **read-only** (`mode=ro`,
    `external_importers.py:414`) with JSON fallback (since narrowed: JSON is read only when `state.db` is absent). #143's only extras are cross-platform DB discovery
    (`HERMES_STATE_DB` env override + Windows `%LOCALAPPDATA%`) — marginal for our macOS/Linux posture; the
    one-line env override is a trivial optional pickup, not worth a cycle. SKIP.
  - **#144 / #145** (Sunwo0u, "HSE … sanitized evidence packet") — report-bundle-only PRs (9 and 13 files, all
    under `reports/…`), no reusable mechanism — the same status-token evidence pattern already skipped for
    #108/#117/#120. SKIP.
  - **#146** (mgandal, "extract evolved instruction with overfit/collapse guard") — premise (*"`skill_text` is
    an input field never mutated, so evolved == baseline"*) is **upstream-only**: our `skill_text` is a
    `@property` over `signature.instructions` (`skill_module.py:113`), the surface GEPA mutates — the
    extraction cluster (#5/#24/#49). Its metric caveat (keyword-overlap prefers boilerplate) is moot — we
    default to `LLMJudge` + closed-loop behavioral scoring. SKIP.
  - **#147** (andreransom58-coder, "DSPy compat + report material skill diffs honestly") — overlaps #142
    (GEPA compat), #140 (optuna, validate full file), #146 (extraction). Its one distinct idea — track
    `material_diff` separately so a run never claims a deployable win when the saved `SKILL.md` is
    byte-identical to baseline — is largely subsumed here: an identical artifact scores ~0 improvement and our
    behavioral deploy gate won't deploy it. Low-value belt-and-suspenders; parked, not adopted. SKIP.
    *(Rationale wrong — corrected 2026-11-29: in the default band the behavioral gate does not decide, and a
    zero delta passes the synthetic gate.)*
- **2026-07-06** — #142 (partial, symlink-aware skill resolver) **fixed**. `HermesSkillSource` discovery used
  `Path.rglob("SKILL.md")` at three sites; `rglob` refuses to descend into **symlinked** directories on Python
  <3.13 (the `recurse_symlinks` kwarg is 3.13-only), so a Hermes layout that symlinks user-installed skills into
  the framework tree resolved "not found" (reproduced red on 3.13: the symlinked-*directory* discovery tests
  failed while the symlinked-*file* case already worked, since `rglob` matches symlinked files). Replaced all
  three sites with one private `_iter_skill_files(root)` helper: `os.walk(followlinks=True)` + a `(st_dev,
  st_ino)` visited-set cycle guard (prunes a symlink pointing back to an ancestor — provably terminating) +
  per-level `sort()` for deterministic first-match-wins; `onerror`/`stat` failures are debug-logged and skipped
  (parity with the old silent skip). `find_skill` now walks once and runs both passes over the materialized
  list. Scope held to `HermesSkillSource` — the flat `ClaudeCode`/`LocalDir` sources already follow symlinks via
  `is_file()`/`iterdir()` (noted inline). 9 new symlink tests (correctness C1–C5, cycle/permission/dangling
  safety S1–S3, determinism D1) with an `os.symlink`-unavailable skip-guard; full non-slow suite green (1763
  passed, +9), ruff clean. The other five #142 fixes are already-covered clusters (GEPA/DSPy compat,
  validate-full) — not adopted.

- **2026-08-31** — Quarterly sweep. Backlog **72 → 92 open**: 31 opened, 11 closed (5 of them
  opened *and* closed inside the window), leaving **26 new PRs** (#149–#183) and closing 6 of
  the 72 previously tracked. Of the 26: **24** SKIP (already covered, superseded, or otherwise
  not actionable), **1** a verified defect in our tree promoted to an action item, **1** hostile.
  Three of those skips nonetheless prompted native work here — #162, #154 and #179.
  Structural finding worth recording: upstream has merged **3 PRs ever** (most recent
  2026-06-17) against 52 closed-unmerged, and this fork is **156 commits ahead, 0 behind** —
  there is no upstream code to catch up on, only a contributor backlog to mine. The 26 new PRs
  come from 21 mostly one-shot authors. This is what moved the cadence to quarterly and added
  the title pre-filter (step 3).
  - **#149** (diegokolling, rank pre-filter candidates by relevance before the LLM-scoring cap) — the one
    **verified defect**, and the long-deferred #26 recall follow-up. `RelevanceFilter` picks
    candidates with a boolean predicate, then truncates at `max_examples * 3` in
    source-then-import order, so the strongest matches past the cap are dropped before scoring.
    Two aggravations found while confirming it: `build_dataset_from_external` concatenates per importer, so an
    overflowing source can crowd out a later one entirely; and the scoring loop's early break
    means candidate *order* decides the output set on every run, not only on overflow. Promoted
    to an action item (REBUILD).
  - **#179** (ideas24h, importer test isolation) — premise **falsified against our tree**: autouse fixtures
    already neutralize `STATE_DB` for the importer suites, verified by running them on a machine
    with a real populated `~/.hermes/state.db`: the importer suites pass with no leakage. One
    narrow residual — a non-UTF8 legacy session file escapes the
    `except (JSONDecodeError, OSError)` guard — is tracked as the hardening action item below. SKIP.
  - **#162** (MaxFreedomPollard, Phases 2–5) — SKIP wholesale: a parallel reconstruction of ground we already hold,
    with gates weaker than ours. Two narrow ideas **rebuilt natively** rather than adopted: OS-level
    confinement for the code-evolution test runner, and a minimum-detectable-effect diagnostic. Its
    per-tool pairwise interference gate is a real gap but costly; parked with the anchor recorded.
  - **#150** (MaxFreedomPollard, objective ground-truth verifier) — SKIP. The checker is genuinely deterministic and
    LLM-free, but its oracle is a 17-paper table of hardcoded bibliographic facts while the artifact GEPA mutates is
    the skill text itself, so the answer key is memorizable into the skill body and a held-out split
    cannot rescue a 17-item universe. Same circularity that got #126 hard-skipped, better disguised;
    it also targets a knowledge/recall axis our own campaigns found saturated. About 65% of its diff
    is machinery carried over from #162.
  - **#182** (numandev1, full self-evolution feature set) — SKIP. Its one genuinely absent mechanism is a
    post-deploy canary with auto-rollback, but that is infrastructure ahead of demand here: our
    deploy gate is a verified cold path with two deploys ever, both demos. Its code sidecar also
    shells out to a separately-packaged **AGPL** tool; the PR discloses and isolates that boundary
    carefully — a README section, module docstrings, and a test asserting nothing under
    `evolution/` imports it — but it remains a licensing entanglement we don't want.
  - **#154** (smfworks, constraint validator + JSON repair) — the validator half is the settled cluster; the
    JSON-robustness half is real and was rebuilt without taking the proposed dependency.
  - **#166** (trippyogi, add an MIT LICENSE) — surfaced that this fork has no `LICENSE` file. Deliberately not
    actioned here: upstream carries no license at all, which makes this a licensing decision rather
    than repo hygiene.
    Superseded 2026-12-13: #166 merged upstream, which now ships an MIT `LICENSE`; the fork ships its own
    `LICENSE` (both copyright holders) and a `NOTICE`.
  - **#163, #165, #176** (RomanXSad, RomanXSad, enzo-adami — growth-limit waiver, skipped-holdout reporting, rejected-variant
    overwrites) — SKIP. Our gate architecture structurally avoids the first two bug classes, and all
    four evolvers already timestamp their default output dirs. One trace initially read as a defect
    in the rejection path turned out to be behavior the code deliberately documents.
  - **#157** (Baal-TehDriverman) — hostile; see do-not-merge below.
  - Remaining: #153, #155, #159, #161, #167, #168, #173, #174, #177, #178, #183 (GEPA/DSPy compat
    and validate-full clusters), #158, #160, #180, #181 — all SKIP, dispositioned by cluster.

- **2026-08-31** — #149 (rank pre-filter candidates by relevance) **fixed**. `RelevanceFilter`
  qualified candidates with a boolean predicate and then truncated at `max_examples * 3` in
  source-then-import order, so on any skill where heuristic matches overflow the cap the
  strongest matches were dropped before the LLM scorer ever saw them. Confirming it surfaced a
  second, wider path to the same loss: the scoring loop breaks at `len(examples) >= max_examples`,
  so candidate *order* decides the output set on every run, not only when the cap engages.
  Replaced the boolean with `_relevance_score`, returning a tiered tuple
  `(name_match, name_words, keyword_overlap)`; `_is_relevant_to_skill` is now `any()` over that
  tuple. A tuple rather than weighted integers because `skill_name` is caller-supplied and
  unbounded, so no fixed weight can stop a long name's word count from outranking a full-name
  match. The keyword tier contributes 0 below two overlaps — the one way this change could have
  silently *widened* the qualifying set instead of reordering it. Candidates now sort
  strongest-first before both caps; `sorted` is stable, so equally-scored messages keep import
  order and the seeded backfill is untouched. 6 new tests, including a 2000-case oracle
  comparison against a verbatim copy of the old predicate proving the qualifying set is
  unchanged; the pre-existing relevance tests were deliberately left unmodified as the
  equivalence surface (the boolean predicate now has no production callers and survives only
  to keep that guarantee tested — noted in its docstring so it isn't mistaken for live code
  or deleted). Review of the first pass found two things worth recording. First, every
  ordering test used a single-word skill name, which makes the middle tier indistinguishable
  from the top one, so a weighted-sum implementation would have passed all of them; added a
  multi-word-name case where the tiers genuinely disagree and confirmed by mutation (swapping
  the tuple for a weighted sum) that the new tests fail and the others do not. Second, the
  equivalence fuzz was weaker evidence than claimed — its charset left case folding and both
  punctuation strippers as no-ops on every case and never varied `skill_text`; widened to
  span case, punctuation, non-ASCII and the 500-char truncation boundary, though score-tuple
  diversity stays low, so it is an equivalence check over the normalisation paths rather than
  a broad exploration of the score space. 10 tests total. Full non-slow suite green
  (1773 passed, +10), ruff clean.
  Two consequences to carry forward. Scoring every tier removed the old short-circuit, so the
  keyword set is now built on the name-match path too; it is cached on `skill_text`, which
  cuts that cost from ~90x the old predicate to ~3x (0.024s per 20k messages), negligible
  ahead of a pipeline that then makes hundreds of LLM calls. And for the common single-word
  skill name the top two tiers coincide, leaving keyword overlap as the only intra-tier
  discriminator — a count that grows with message length, so eval-set composition now skews
  toward more verbose messages. That replaces one arbitrary intra-tier order (import order)
  with another, and is not obviously worse; normalising overlap by message length or capping
  the tier would remove the skew, and is parked rather than tuned on intuition. Note for future
  cycles: eval sets drawn after this change differ from earlier ones in both composition and
  train/val/holdout assignment, so don't compare them naively across the boundary.
- **2026-08-31** — #162 (partial, confine code-evolution test execution) **fixed**. `run_test`
  executed pytest against an LLM-modified worktree through a bare subprocess, while the agent
  runner two directories away refuses to run unconfined at all — an asymmetry in our own
  doctrine, and the code path where autonomously-generated source actually runs. Extracted the
  macOS profile builder, availability check and error type into `evolution/core/sandbox.py`, and
  gave `WorktreeEnv` a `require_sandbox` policy plus a `sandboxed` posture resolved once at
  create time. Reach was wider than first scoped: eleven `run_test` call sites rather than six,
  and three entry points drive the loop — the single-tool evolver, the campaign, and the gaming
  audit, whose proposer is deliberately built to game the gate and therefore has the strongest
  claim on confinement. All three take `--require-sandbox`; the bug harvester does not, since no
  LLM-authored code executes there.
  Two findings from review shaped the result. First, **a containment failure could have been
  certified as a passing gate**: `sandbox-exec` exits 65 without running the child when a profile
  fails to compile, the gate special-cases only pytest's exit 5, and its failure parser returns an
  empty set on unrecognised output — so a run where zero tests executed would have read as "no
  failures". A confined run whose exit code is not one of pytest's own now raises instead of
  returning a result. Second, the write-root argument is **a no-op on macOS**: the profile
  blanket-allows the temp roots and the run dir lives under one, so the real boundary is
  "non-temp writes denied; reads, process-exec and network unrestricted". The recorded posture
  says exactly that rather than implying isolation, and the containment test targets a path
  outside the temp roots — inside them it would have passed while proving nothing. Also fixed a
  design flaw the tests caught: the wrapper re-derived availability per call, so the posture we
  *recorded* and the posture we *applied* were independent judgements; the resolved value is now
  threaded through. 18 tests, including a real denied-write proof on macOS and a negative control
  that genuine pytest exit codes still return results.
  A second pass hardened the result further. The fuzz driver in the gaming audit executed the
  candidate through its own subprocess, so the flag promised confinement the harness's primary
  execution did not give — every in-worktree execution now goes through one `confine()` seam.
  Signal deaths (negative exit codes) were being misdiagnosed as containment failures, which on
  macOS alone would have dropped OOM-killed organisms from the campaign denominator; only
  positive non-pytest codes escalate now. Write roots are resolved before interpolation, since
  the kernel matches canonical paths and `mkdtemp` returns the uncanonical form — the named root
  was granting nothing. Paths containing quote, paren or backslash are rejected outright rather
  than interpolated, because SBPL cannot escape them and a crafted path could otherwise append
  allow rules of its own. Containment failures now raise a distinct `ContainmentError` so the
  campaign's skip handler cannot absorb a systemic failure as a fleet of skipped organisms, and
  each entry point checks the policy once at startup rather than discovering it per candidate
  (which also closed a tempdir leak per refusal). The posture is recorded for the campaign as
  well as the single-tool evolver, and surfaced in the human-review PR body, where it had been
  computed and then dropped. Also corrected there: the regression-floor line read a key that does
  not exist, so every PR body claimed the floor FAILED — including runs that deployed because it
  was green. 31 tests, full non-slow suite green (1794 passed, +31), ruff clean.

- **2026-08-31** — **Gate integrity: a pytest run that could not answer was scored as "nothing
  failed"** (found while reviewing the containment change; not an upstream item). `failing_tests`
  discarded the run's exit code and returned whatever the failure parser produced, and that parser
  yields an **empty set** for any output it does not recognise. `run_code_oracle_gate` consumes
  only that seam, so an empty set read as "nothing failed". Demonstrated against the real gate with
  a deliberately wrong repair: a **timed-out** run, a **usage-error (exit 4)** run whose
  `ERROR: not found:` line the parser does not match, and a **signal-killed** run each returned
  `decision='correct', deploy=True`. The timeout path is the most reachable of the three — the
  oracle scope runs the whole fix-commit test file while `fixed` was established on narrow bug
  tests, so an LLM-introduced hang or complexity blowup in a sibling path lands exactly here, and
  an introduced infinite loop is among the commonest repair defects.
  Fixed by making the seam refuse: only exit 0, 1 and 5 make a complete statement about what
  failed, and anything else raises rather than returning a set. Exit 5 stays authoritative because
  callers already reason about "no tests collected" explicitly. `harvest._failures` turned out to
  re-parse the output itself rather than use the seam, so the campaign's own bug-test computation
  bypassed the check entirely — it now delegates, which removes the duplicate parse as well. The
  refusal has its own type so the campaign ledger records `run_inconclusive` instead of blaming
  worktree setup for a candidate that simply could not be measured. Mirrors what the SWE-bench env
  already did: an id it cannot account for is treated as failing so it cannot certify as fixed.
  Review of that first pass corrected the rule and widened it. The rule was a proxy for the wrong
  invariant: exit 2 is *already conclusive* — an import failure exits 2 while naming the file it
  could not import — so refusing every code outside 0/1/5 would have dropped every candidate whose
  buggy parent fails at import, an unremarked change to the instrument's population in the
  direction that flatters the rate. The invariant is now **no failure evidence and no authoritative
  exit**: named failures count whatever the exit code, a clean exit 0 is a complete answer, and
  everything else refuses. That also closed a path where exit 5 could still certify, since the gate
  records `bug_tests_passed` as the negation of an empty set.
  The same defect turned out to live in the **regression floor**, on the product deploy path, where
  it is more reachable than anywhere else: the floor runs the whole `tests/tools` subset under a
  600s timeout on every deploy decision, and a floor that hung returned `deploy=True` with reason
  "regression floor green" while the guard recorded `repaired_failure_count: 0` next to
  `duration_seconds: 600.0`. The baseline half had it in the opposite direction — a hung baseline
  makes every pre-existing failure look introduced, rejecting a correct repair and naming it as the
  cause. Both are guarded, as is the held-out check, which was filing a hang as
  "teaching-to-the-test": an accusation of gaming recorded against a run that produced no verdict.
  Two further corrections. An inconclusive run *while scoring a repair* now counts as a failed seed
  rather than skipping the organism — by that point the repair has already passed its bug tests, so
  a hang over the wider oracle scope is the repair's own doing, and dropping it would inflate the
  rate exactly as the historical bias does. And the failure parser split node ids on the first
  `" - "`, so two parametrized ids containing that separator collapsed into one key, letting a
  newly introduced failure hide behind an unrelated pre-existing one — it now splits at bracket
  depth zero.
  19 tests, full non-slow suite green (1823 passed, +19), ruff clean.
  **Effect on earlier numbers — measured, not assumed.** The three Hermes code campaigns (156
  scored organisms, 468 seeds, 344 seeds true, 113/156 deploy-reachable, across 90 unique fix
  commits) were checked against every route by which this defect could have inflated them, including the
  node-id collapse fixed in the same change (none of the 1823 collected ids contain the separator,
  so that route is empty here too).
  *Two routes are structurally excluded.* The regression floor never ran: `run_code_oracle_gate`
  defaults `floor_paths=None`, the campaign passes none, and the floor body is gated on
  `if floor_paths:` — that hazard only ever applied to the held-out gate in the single-tool
  evolver. And a repair that hangs its **own** bug tests cannot reach the gate as fixed, since
  `fixed=True` requires `run.passed` — so it scores as a failed seed, not a false success.
  *The replayable route measured zero.* All **90/90** fix commits collect cleanly (exit 0) and
  execute authoritatively (86 exit-0, 4 exit-1) — that is a property of the repository, so it
  replays exactly and rules the class out for every oracle-side run. The seed-time runs are not
  covered by that replay, since a repair that breaks the tool's import changes collection; they are
  ruled out separately, because an import failure exits 2 while still printing an `ERROR` line, so
  the pre-fix parse returned a non-empty set and rejected rather than certified. The exit-2/4/5
  class therefore fired on **0 of 156 organisms and 0 of 468 seeds**.
  *One residual is unquantifiable from retained data.* A repair that passed its bug tests and then
  hung only the sibling tests in the same file would have been scored `correct`. The repaired
  sources were never retained — the campaigns kept only the ledger and the report, with no exit
  codes, durations, or per-seed gate decisions — so this cannot be replayed. It is narrow: baseline
  runtimes for those files are a median of 1.79s and a maximum of 10.98s, so reaching the 600s
  timeout needs a **55x to 334x** slowdown, i.e. a non-terminating loop rather than incidental
  slowness. Wall clock bounds it loosely from above: the campaigns ran 3.24h, 2.24h and 1.73h, and
  a single timeout consumes several times the average per-seed budget (5.8x, 7.1x and 20.1x by
  campaign), so at most **43 of 468 seeds (9.2%)**
  could have timed out even had the campaigns done nothing else.
  Net: the published deploy-reachable figures are better supported than the original caveat
  implied — two routes excluded by construction, the replayable one measured at zero, and the
  remainder capped at 9.2% of seeds by an argument that assumes the campaigns did nothing but hang.
  **Retention lesson:** per-seed exit codes are a few bytes and would have made this a grep instead
  of an inference; the repaired sources are gone for good.

- **2026-08-31** — **Minimum detectable effect** (from #162's statistics, rebuilt) **added**. A gate
  could certify a win, or enforce a regression floor, while its sample size was never capable of
  detecting the effect it claimed to police — the verdict said nothing about that, and neither did
  the run's evidence. One pure function in `stats.py` now states it, for the continuous regime
  (judge scores), surfaced as a `power_diagnostics.json` beside the decision plus a console line.
  A paired-binary companion was written and withdrawn before release (below).
  Three choices worth recording. α and sidedness are **derived from the bootstrap's own
  `confidence`** rather than hardcoded, because the gate consumes only the interval's lower bound —
  a one-sided decision; hardcoding a two-sided 0.05 against the default 0.90 interval would inflate
  the figure by about 13% (the z-terms differ by 19%, but the power term is common to both). The
  withdrawn binary version had been parameterised by **discordance rate, not marginal pass rate** —
  paired power
  depends on how often the arms disagree, and closed-loop pass counts are strongly correlated by
  construction, exactly where a marginal model reads optimistic. And the figure claims **no bound**: these use the normal approximation while the correct quantile at n of 8-20 comes
  from a noncentral t and is larger, and understating is the unsafe direction for a diagnostic whose
  purpose is admitting what a sample cannot see.
  Diagnostics only — nothing reads them, and that is checked rather than asserted: a structural test
  requires the diagnostic's values to reach nothing but the console line, mutation-verified by
  feeding one into a gate variable and watching it fail.
  Review then **withdrew half of it before release**. The paired-binary companion returned values
  above the algebraic maximum: `|p01 - p10| <= p01 + p10` bounds the effect, and the normal
  approximation violates that bound whenever `n * discordance < 6.18` — this project's entire
  operating range. Both the worked example in the docs and a test described as hand-verified pinned
  an impossible number, because the hand check recomputed the same wrong formula instead of checking
  the bound. Its lower-bound flag was wrong-signed as well (overstating by ~14% at n=8 rather
  than understating), and the discordance feeding it came from continuous judge differences, which
  are almost never exactly equal — so the rate drifted to 1.0 and the figure was `2.4865/√n`
  restated, carrying nothing about the run. Deferred with those reasons; doing it properly needs the
  Connor form and real pass/fail counts. The continuous half was verified against an exact
  noncentral-t computation, including the direction of its lower-bound claim (low by ~11% at n=8,
  ~5% at n=16).
  A second review round caught the sharper version of the same mistake in the half that shipped.
  The lower-bound direction had been verified against an exact paired **t-test** — but the gate does
  not run one. `paired_bootstrap` returns a *percentile* interval whose spread is the divisor-n
  resample sd with no t-correction, so rejecting on its lower bound is equivalent to requiring
  `t > z * sqrt((n-1)/n)`: 1.5386 at n=8, against a nominal 1.6449. That rule is **anti-conservative**
  (real one-sided error ≈0.08 where 0.05 is claimed), so its true detectable effect is *below* the
  reported figure and `is_lower_bound: True` was wrong-signed for the decision it sat beside — the
  very defect that got the binary regime withdrawn, surviving in the continuous half. The arithmetic
  had been right and the conclusion wrong, because the number was checked against a test this
  codebase never runs. The diagnostic now models the gate's own rule (reporting the effective
  critical multiplier) and claims no bound in either direction.
  Two further corrections from the same review: `ddof` was recorded but never used while the caller
  hardcoded the spread — a knob that looked like a parameter and changed nothing, letting the
  payload misreport its own provenance — so the function now takes the raw differences; and the
  first invariance test guarded the *code* evolver's payload, which this work never touches, proving
  something true and irrelevant. Exact paired tests stay deferred. 15 tests; full non-slow suite
  green (1828 passed), ruff clean.

- **2026-08-31** — **Importer and dataset-builder hardening** (from #154's JSON half and #179's
  residual) **fixed**. Three narrow places where a malformed input crossed a boundary the
  surrounding code did not expect.
  Two dataset-builder sites pulled a JSON substring out of prose and then parsed it unguarded, so a
  bracketed-but-invalid payload escaped as a raw decode error past the `ValueError` the surrounding
  code raises. Both now route through shared helpers rather than repeating the pattern, and the
  helpers also check **shape**: a payload can be valid JSON and still unusable, and a list of
  scalars would otherwise fail much later at a `.get()` far from the cause. The proposed
  JSON-repair dependency was declined — the fix needs no new package.
  Both decode sites were widened, not just the reported one. `UnicodeDecodeError` derives from
  `ValueError`, not `OSError`, so it escaped the legacy session read's guard; and the Claude Code
  history log decodes during line *iteration*, outside the per-line JSON guard, so a single bad
  byte sequence aborted the whole read. That log is long-lived and the likelier of the two sources
  to be mixed-encoding, so fixing only the rarer site would have over-claimed. The first attempt
  used replacement-character decoding and review caught why that is worse: bad bytes *inside* a
  JSON string still parse under it, so the line is admitted with corrupted text rather than
  dropped — trading a loud failure for a quiet one. Decoding now happens per line inside the
  existing guard, so an undecodable line is skipped and the rest of the read continues.
  The MIPROv2 fallback now receives the held-out split, which GEPA passes and it silently did not.
  Ours is a genuine named split rather than a slice of the trainset, so passing it replaces the
  optimizer's internal trainset-derived split rather than feeding training data back. Guarded with
  `valset or None`: the optimizer rejects a non-None empty valset, and passing one through would
  convert the path that exists to survive a GEPA failure into a hard crash. One existing test's fake
  optimizer was widened to accept the new keyword — the single existing test edited here, and
  called out rather than slipped in. Deploy integrity is unaffected either way; this changes the
  optimizer's internal candidate selection, not the deploy gate, which runs its own held-out
  behavioural validation downstream.
  8 tests, full non-slow suite green (1836 passed, +8), ruff clean.

- **2026-11-29** — Quarterly sweep. Backlog **92 → 108 open**: 25 opened (#192 opened *and*
  closed inside the window), 9 closed — 8 of them previously tracked (#112, #142, #146, #157, #168,
  #176, #179, #180). Upstream merged nothing; this fork is **162 ahead, 0 behind**. Of the **24 new
  open PRs** (#184–#211): **6** carry an idea worth rebuilding, **1** goes to a measure-first
  investigation, **15** SKIP, **2** do-not-merge. Unlike recent cycles, the yield is not gaps
  upstream built that we skipped — three are **defects in our own deploy path** that upstream
  contributors happened to describe while fixing upstream's tree. Four reviewers ran in parallel
  (cluster confirmation, data/importers, gates/guards, compat/providers); the two gate facts below
  were re-verified in code before being recorded.
  - **Correction to the 2026-07-06 #147 disposition.** #184 (and #209, independently) propose
    rejecting a run whose optimizer returned the skill unchanged. We skipped #147's version of this on
    the grounds that "our behavioral deploy gate won't deploy it." That is false on the default path:
    the closed-loop gate decides only in the `weak_signal` band or under `--closed-loop-gate-primary`
    (`_should_use_cl_primary`), and an unchanged body has zero growth, so the synthetic gate reduces to
    `mean >= 0` (or a non-inferiority bound) — which a zero delta clears. Reproduced against the real
    `evolve()` flow: a verbatim, whitespace-padded, or frontmatter-mimicking copy of the baseline body
    each recorded `decision: deploy` in the `healthy` band. Promoted to an action item; the skill path
    is fixed in the same PR as this entry (below). The tools and prompt-section evolvers have no
    equivalent check either; the prompt gate's `decide()` passes on `n_losses == 0`, so an identical
    section would likely deploy after a full closed-loop run.
  - **#211** (sunghunkwag, keep mined conversation turns in the same split) — **verified leakage.**
    Importers record a session id per message, but `filter_and_score` builds `EvalExample` without
    it (the dataclass has no field for one) and `split_examples` shuffles row by row — on both the
    skill and the tool mining paths. Simulated through the real filter and splitter: all 12 sessions
    of 4 turns spanned more than one split, 8 had turns in both train and holdout. GEPA can learn
    session-specific detail from train that scores on the sibling holdout turns, and the paired
    bootstrap treats correlated holdout rows as independent, so the interval is too narrow. Scope is
    the sessiondb source (not the default). REBUILD: group-aware split on `(source, session_id)`, a
    blank id treated as missing, falling back to `(source, task_input)`, which also closes the
    duplicate-prompt leak; keep our configured ratios rather than the PR's fixed 50/25/25.
  - **#206** (MaxFreedomPollard, harden relevance-scoring JSON) — **verified, wider than the PR.**
    `parse_scoring_json` was untouched by the 2026-08-31 hardening: a string `"relevant": "false"` is
    truthy and admits irrelevant messages; a stray `{` before the payload discards valid JSON; and on
    the tool path a non-string `correct_tool` reaches `.strip()` unguarded and **crashes the mining
    run** (reproduced). REBUILD: strict boolean reader shared by both paths, an object scan instead of
    first-`{` trust, type checks at the validator.
  - **#205** (MaxFreedomPollard, harden synthetic test-case extraction) — the crash half is already
    fixed here; the remainder is the opposite failure: a greedy first-`[`-to-last-`]` match rejects
    valid output when prose around a fenced payload contains brackets, a `{"test_cases": [...]}`
    wrapper fails the list-shape check, and one `null` item fails the whole list — each aborting the
    run after its single expensive generation call. REBUILD, bundled with #206.
  - **#201** (Mrtcdq, content-retention guard) and **#202** (sunghunkwag, lesson probes), both from
    upstream issue #200 ("optimizer deletes critical incident-lesson content and scores higher") —
    **the issue's premise holds here.** A candidate that *shrinks* the skill falls into the
    zero-required-improvement branch of `resolve_decision_rule`, and in the `healthy` band its only
    deploy evidence is the judge's holdout mean, where the default `balanced` profile weights
    conciseness at 0.2. Our lesion finding shows the behavioral gate would catch a load-bearing
    deletion — but only when that gate decides *and* the suite exercises the deleted content.
    #201's hard ≥60%-retained floors are not the fix: they block legitimate compression, are
    gameable by keeping a paragraph's distinctive tokens, and test text rather than behavior (the
    family of the Jaccard check rejected under #133). REBUILD #201 as a verdict-neutral deletion
    report in the dossier and `gate_decision.json`. #202's lesion-validated probe is our own
    methodology, but its implementation is circular (a single LM call with the skill text in
    context can echo a `must_include` phrase back), single-rep, and substring-graded. REBUILD the
    idea on our harness: a lesion arm in `suite_discrimination.classify_task` with reps and a flip
    floor labels `guards` tasks, which are re-run on every candidate — even in the `healthy` band —
    and veto on regression. Pilot before building.
  - **#207** (oluxid, routing evaluation), from upstream issue #186 — issue's premise does not apply
    to skills here (`reassemble_skill` preserves frontmatter, so we never mutate a description and
    cannot cause description competition; tool competition is already measured through
    `expected_tools`/`forbidden_tools` with the full toolset). The PR itself is a single-`Predict`
    selector stand-in with point-estimate acceptance and a core→skills layering violation. But
    discovery is non-inferable — an agent knows a skill exists only through its description — which
    is exactly where our findings say text moves behavior. INVESTIGATE with a kill-gate: ~30
    hand-labelled queries over a real catalog through `claude -p --plugin-dir`, scored on the `Skill`
    call; kill if baseline routing is already high, as with #132.
  - **DSPy pin** (#189, #190, #210 are on dspy 3.4/3.5). Their fixes are all upstream's pre-3.x
    API — the settled compat cluster. But probing a bump surfaced breaks the mocked suite does not
    see. On **3.4.1** the full non-slow suite passes, yet the new default `engine="auto"` routes
    OpenAI/OpenRouter/Anthropic calls past litellm, so the litellm callbacks behind `CostLedger`,
    the `--max-cost-usd` kill switch and the auth abort stop firing at every `dspy.LM(...)` site that
    passes neither `request_timeout` nor `num_retries`. On **3.5.0**: 7 failures; `LM.forward` is
    gone, so the Codex/Nous OAuth-refresh subclasses become dead code while calls still succeed; the
    default adapter moves to XML, so judge and proposer scores are not comparable across the bump;
    and `openai/*` with a custom `api_base` goes to `/v1/responses`. `uv lock` also resolves dspy 3.5
    against our gepa SHA despite the version conflict. Disposition: do not bump yet; have Dependabot
    ignore `dspy`/`gepa` so the bump stays a planned migration (3.4 ≈ a day: `engine="litellm"` at
    `instantiate_lm`, route direct `dspy.LM(` sites through it, drop the gepa override for 0.1.4, a
    test that the callback fires, a live smoke; 3.5 adds the OAuth rewrite, `model_type="chat"`, and
    an adapter decision with re-baselining).
  - **#187** (EmilianoCuti) — validate-full cluster, but commits two run-output directories and a
    script carrying a credential-shaped value and a contributor's local home path. Do-not-merge.
  - **#209** (baz2024, "Set up DevCo") — a third-party orchestration template applied to a divergent
    fork and opened upstream: an 8k-line parallel package, sprint ledgers and docs under the fork's
    internal codes, and a `.claude/settings.json` registering a repo-supplied `PreToolUse` hook that
    would run on every Bash/Write/Edit for anyone using Claude Code in the repo. No credentials found
    (6 large test files exceeded the diff API and were not scanned). Do-not-merge, next to #69. Its
    one relevant idea — a `skill_changed` flag — corroborates #184.
  - **Remaining SKIPs**, by cluster: validate-full / extraction / "make the loop evolve" #185, #188,
    #191, #193, #194, #204, #208 (#193's host-repo pytest run was removed here on purpose in favor
    of closed-loop validation); GEPA/DSPy compat #189, #190, #210 (#210's "GuardedProposer" reverts
    to the parent on a missing marker, which our proposers deliberately refuse — a revert manufactures
    a candidate identical to its parent); providers #195, #197, #198, #203 (#195/#198 are identical
    diffs keyed to one model name; #203's class-wide `supports_response_schema` override addresses a
    path we barely reach — every output field is `str` and JSONAdapter already retries with plain
    `json_object`); #196 (`--skill-source-dir <parent> --skill <name>` already evolves any
    `<dir>/<name>/SKILL.md`, verified with a dry-run).

- **2026-11-30** — #184 (reject an unchanged skill candidate) **fixed** on the skill path.
  `_is_unchanged_candidate` runs immediately after the optimizer's candidate is reassembled and
  compares it with the baseline body put through the same `reassemble_skill`, so the comparison is
  between deployable files rather than raw optimizer output: surrounding whitespace counts as
  unchanged, while any internal edit counts as a change. (A mimicked frontmatter block also counted
  as unchanged until the reassembly strip was removed on purpose — see review log, 2026-12-04.)
  A match writes a `reject` decision with `reason: unchanged_candidate` and returns
  before static checks, holdout scoring and any closed-loop run, so the check also saves the judge
  calls (and, in `weak_signal`, the closed-loop spend) that previously went into scoring a copy of
  the baseline. The payload mirrors the static-failure variant, including
  `decision_signal: "synthetic"`, rather than introducing a new signal value consumers do not
  handle. Tests drive the real `evolve()` flow: three unchanged variants rejected in `healthy` with
  the holdout scorer never called, the `weak_signal` case rejected without `force_run`, and a
  negative control where a one-character internal change under the same zero-delta setup still
  reaches the gate and deploys. Red before the fix: all three `healthy` variants recorded
  `deploy`. Tools and prompt-section paths remain an open action item.
  Review of the first pass found that the short-circuit **blocked the compiled-floor fallback**:
  `resolve_floor_fallback` is documented to deploy the floor even when GEPA produced a no-op
  candidate — common on saturated baselines, exactly where the floor matters — and the early
  return fired before the floor was ever evaluated, turning a `floor_fallback` deploy into a
  reject. Nothing exercised the floor through `evolve()`, so the suite stayed green. Now the
  short-circuit applies only when no floor compiled; otherwise the run continues and the unchanged
  candidate is vetoed at the fallback decision, so the outcome is the floor or a reject, never the
  copy — which also covers a closed-loop re-run of the baseline's own text scoring a gain by chance.
  The same review caught two record-keeping gaps: the early return skipped the search ledger,
  dropping precisely the seed-win runs the ledger exists to measure (a bias, not just sparsity),
  and it omitted `pr_created` and the `--apply`/`--patch` stderr notices, leaving a `--patch`
  caller with empty stdout and no reason. All three fixed; the notices are now one helper shared
  with the normal reject path. 9 tests, the floor veto mutation-verified (removing it ships the copy
  with `reason: passed`); full non-slow suite green (1866 passed), ruff clean.

- **2026-11-30** — #211 (session-grouped split for mined data) **fixed** on both the skill and tool
  `sessiondb` paths. `EvalExample` gains an optional `split_group`; both relevance filters set it
  with one shared helper, `mined_split_group` — `{source}:session:{id}` for a non-blank string id,
  otherwise `{source}:prompt:{sha256 of the stored, truncated task_input}`, so a blank id never
  pools every id-less row into one group and two rows that persist as the same text group together.
  `split_examples` gathers rows by key in first-seen order, shuffles the groups with the seed, and
  assigns each whole group by how many rows were placed before it against the existing row-count
  cut points; a val-empty guard moves the first holdout group to val. An ungrouped row is its own
  group, so the shuffle consumes the RNG identically and synthetic/golden splits are **unchanged** —
  proved by an oracle test against a verbatim copy of the old algorithm (n=0–120, fixed ratio sets
  including `1/0/0`, `0/1/0`, `0/0/1`, plus 500 random ratio draws with zeros); the guard provably
  cannot fire there, since val is only empty when train took every row. The key is persisted to
  dataset JSONL only when set, so ungrouped files are byte-identical; old files load as ungrouped,
  while an older checkout re-saving a newer file drops the key (read-compatible, not round-trip).
  Upstream's version was not adopted: it hardcodes 50/25/25 and seed 0, always places the largest
  session in train, and covers only the skill importer.
  `gate_decision.json` now records `dataset.split_groups` (distinct groups per split, an ungrouped
  row counting as one) when a dataset is grouped, and both evolvers warn when the holdout has fewer
  independent groups than `min_holdout_size` and more rows than groups, since the paired bootstrap
  resamples correlated rows as independent. The warning leaves the decision rule unchanged; making
  it a gate belongs with a session-level bootstrap. The holdout-too-small exit now notes that
  session grouping can shorten the holdout, and the skill path exits before optimization if a
  grouped split leaves val empty — reachable under `--closed-loop-gate-primary`, which skips the
  holdout exit.
  Both reviews of the plan changed it before any code: the first caught a val guard that crashed
  on degenerate ratios, a key hashing the raw rather than stored prompt, a truncated 64-bit hash,
  and an unstated effective-sample problem; the second caught planned tests that a wrong
  implementation would pass (an unpinned guard target, alphabetical first-seen order hiding key
  sorting, helpers never shown to print, a key-set check standing in for byte identity).
  Branch review then tightened the warning: it had fired when every holdout row was its own group
  (no correlation to warn about) and printed "0 rows from 0 sessions" for an empty holdout, and it
  called distinct groups "sessions" although an ungrouped row counts as one.
  54 tests across the core splitter, both mining paths end to end through the real filters and
  dataset builders, both payloads, and both CLIs. Mutation-checked: reverting to a row shuffle,
  cutting by group count, dropping the key at either importer, hashing the raw prompt on either
  path, counting rows instead of distinct groups, and appending the exit hint unconditionally each
  fail at least one test. No existing assertion changed (one test import was widened); full
  non-slow suite green (1920 passed), ruff clean.
  **Residuals, each its own future item:** (a) the paired bootstrap still treats correlated holdout
  rows as independent — the warning surfaces it, a session-level bootstrap would fix it; (b) the
  filters' caps select by message, so a session can be kept in part (no leakage once grouped, but
  more rows per session); (c) Hermes `parent_session_id` is not read, so a compression child could
  group apart from its parent (all local rows are NULL today); (d) split directories already on disk
  and reused via `--eval-source golden` carry no keys and are loaded as split; (e)
  `scripts/generate_large_holdout.py` already misdescribes `0/0/1` ratios; (f) duplicate-example
  leakage — an identical prompt in two sessions or sources still gets two keys.

- **2026-11-30** — #184 follow-up (unchanged candidate on the **tool and prompt-section** paths)
  **fixed**. Reproduced first through the real `evolve()`: an identical `search_files` description
  recorded `decision: deploy` in the `healthy` band under the `non-inferiority`, `default` and
  `off` presets, a +1 closed-loop flake deployed it in `weak_signal`, and `--apply` then rewrote
  the source (and on a Hermes f-string description raised after the recorded deploy). The prompt
  path's no-regression gate let an identical section tie 0/0 and deploy, let one noisy flip record
  it as an improvement that beat a clearing floor, and first spent a full deploy-gate run on it.
  One core helper, `quality_gate.text_unchanged`, defines unchanged as differing only by leading or
  trailing whitespace — chosen over raw or per-target equality because a whitespace-only edit
  carries no signal on any target and declining one loses only a cosmetic variant. The tool path
  checks it after its static constraints and before every spend or side effect. The prompt path
  rejects before the deploy gate when no compiled floor exists, and otherwise runs the gate but
  vetoes the section at `resolve_floor_fallback`, so a clearing floor can still deploy and the copy
  never ships. The `--apply`/`--patch` stderr notices moved into core and are shared by all three
  evolvers; the prompt path's existing `closed_loop_gate` reject now prints its `--apply` notice too.
  Tests drive the real evolvers through the real MCP-JSON, Hermes `*_SCHEMA`, Hermes prompt and
  Claude `CLAUDE.md` sources, with tripwires proving the benchmark hook, PR creation and the source
  writers never run on a reject and the files stay byte-identical; a floor deploy is checked by
  reading back baseline + floor from the live file. Mutation-checked: raw equality, letting
  unchanged win over a static failure, removing the prompt early return, removing the floor veto,
  and hard-coding the prompt `pr_created` block each fail at least one test.
  Found along the way: `tests/core/test_nous_provider.py` hardcoded OAuth expiries of
  `2026-12-01T00:00:00Z`; once that passed, two tests attempted a real token refresh and failed
  on every machine and in CI. The fixture dates moved to 2099.
  Residuals: core still imports `evolution.skills.budget_aware_proposer` (pre-existing layering
  violation); `apply_evolved` still raises on a Hermes f-string description for *changed*
  candidates; the tool `weak_signal` reject of a changed candidate is still labelled
  `growth_quality_gate` when it was the `cl_primary_gate` that failed.

- **2026-11-30** — #206 + #205 (scorer and generation JSON) **fixed**. Reproduced first: the strings
  `"false"`, `"no"` and `"0"` were truthy, so the skill and tool relevance filters admitted the very
  messages their scorer had rejected; the scorer parser tried only the first `{`, so a brace in
  surrounding prose discarded a valid reply; on the tool path a non-string `correct_tool` hit an
  unguarded `.strip()` and a non-string reply was parsed outside the scorer's exception boundary —
  either one aborted the whole mining run; the skill error rate divided by every candidate even
  after an early stop. On the generation side, a greedy first-opener-to-last-closer regex rejected
  valid output whenever the prose held a bracket, a `test_cases` wrapper and a single `null` item
  each failed the whole list, and tool buckets crashed on `"tasks": null` and on items missing
  `task` — each after the run's single expensive generation call.
  One scanner, `_iter_top_level`, now yields the top-level JSON values in a reply via
  `raw_decode`. It resumes past each decoded value, and when an opener fails to decode but its
  brackets close it skips the whole malformed container, so a valid object buried in a broken one
  can't pose as the reply; an opener that never closes (a stray brace in prose) is stepped past, so
  a reply after it is still found. It is capped at 256 decode attempts, successful or not, so a
  long malformed reply stays cheap (uncapped, a 200 000-brace reply took about 11 s); hitting the
  cap or nesting too deep to decode is logged. A value nested in a *truncated* malformed container
  can still surface — that container never closes. The extractors keep their "Could not parse" and
  "shape" errors, scan past a container of the wrong contents, pass over an empty-list decoy, and
  the object extractor also accepts an object that is a direct element of a top-level list (a model
  that wraps its answer in a list does so every time). `parse_scoring_json` takes the top-level
  objects, or failing those the objects inside a top-level list; if the ones carrying `"relevant"`
  agree, that is the reply, and if they differ it logs the ambiguity and returns `None`. The
  `relevant` flag is read strictly — a boolean or `"true"`/`"false"` in any case, with anything
  else, including a missing key, counted as malformed — and before any other field, so a bare
  `{"relevant": false}` stays a legitimate rejection. The required field is checked per path: on
  the skill path a rubric that is missing or not a string is counted as an error while an empty or
  whitespace string stays an uncounted drop, as existing tests pin; on the tool path a
  `correct_tool` that is missing, not a string, or blank is a `judge_error`. Wrong-typed optional
  fields fall back to their defaults; a boolean, non-finite or overflowing confidence is treated as
  0.0, as a non-numeric string already was. Generation skips non-object items and unusable rows
  with a logged count, still raising "shape" when a non-empty list contains no objects at all; the
  generator unwraps only its own `test_cases` key, tool buckets take only the object carrying
  `"tasks"` and validate items on the retry reply too, and the 30% retry trigger is measured
  against every item the reply sent, so unusable items count toward it. An empty LM response list
  and a generator result without `test_cases` now raise our "Could not parse" error instead of an
  `IndexError` / `AttributeError`. No new drop key and no new dependency.
  114 tests; each defect reproduction fails on the pre-change code and the rest pin behaviour that
  must not change. Mutation-checked: scanning inside decoded values, dropping the ambiguity rule,
  removing the attempt cap, reading the flag by truthiness on either path, dropping the rubric or
  `correct_tool` type checks, the old error-rate denominator, rejecting the whole list, removing
  the wrapper unwrap, dropping the `"tasks"` key requirement, skipping validation on the retry
  reply, and catching only positive infinity each fail at least one test. No existing test line
  changed; full non-slow suite green (2069 passed), ruff clean.
  Residuals: the memory-guidance row parser (new open row — it needs row-schema validation, not
  just the scanner); a nested value inside a truncated malformed container; a bucket whose items
  are all unusable, or the single-tool branch, returning an empty bucket without the combined-empty
  error; no retry when the one generation call can't be parsed; and the pre-existing import of
  `evolution.tools` inside core's `_filter_trivial_tasks`.
- **2026-11-30** — DSPy pin (keep dspy and gepa bumps out of Dependabot) **done**. Dependabot's
  `uv` ecosystem supports `versioning-strategy`, and its default widens or raises an upper bound,
  so it could open the green-CI 3.4/3.5 PR the probe warned about; none had been opened yet. The
  `uv` entry now ignores dspy `>=3.3.dev0` (the exact complement of `<3.3`, covering the `3.3.0b1`
  pre-release; in-pin 3.2.x patches still arrive) and every gepa version (guaranteed for version
  updates; whether a bare rule also blocks security updates is ambiguous). A first draft scoped the
  dspy rule with `update-types`; review showed dependabot-core skips `update-types` for
  security-only updates, so a security PR could still cross the pin, while an explicit `versions`
  range holds on both paths. Checked via the API on this date: Dependabot alerts and automated
  security updates are both disabled on the fork, so no security PR can open today either way.
  PyPI shows dspy 3.2.x pins `gepa[dspy]==0.0.27`, 3.3.1–3.4.1 pin `==0.1.4` and 3.5.0 requires
  `gepa>=0.1.4,<0.2`, so the gepa override retires with the dspy bump, not before; the stale "swap
  gepa to PyPI when 0.1.2 ships" statements in `docs/dependencies.md` and `pyproject.toml` were
  corrected. `docs/dependencies.md` now records the breakages and a migration checklist, and
  `tests/test_repo_config.py` pins both rules and checks the ignored floor against the upper bound
  of every dspy requirement in `pyproject.toml` (11 mutations behave as expected). The migration
  itself is a new open row.
- **2026-12-01** — #201 (deletion report for skill candidates) **done, as observability only**. The
  hazard behind upstream issue #200 holds here and is still open: a shrinking skill candidate needs no
  improvement to deploy, and in the `healthy` band the judge's holdout mean is its only deploy
  evidence. Rather than #201's retention floors, `evolution/core/deletion_report.py` lists what the
  live baseline body has that the written artifact doesn't, and changes no verdict:
  - **What it lists:** headings and code matched on normalised text; paragraphs, each list item, table
    row and blockquote by content-word recall, flagged below half as "low lexical retention".
  - **Where it appears:** `gate_decision.json` (`deletion_report`), a console line, a capped, fence-safe
    `--create-pr` body section, and the dossier.
  - **Which artifact it describes:** it is computed on the body of `deployed_full` after the benchmark
    hook, so it describes exactly what lands in `evolved_skill.md` or `evolved_FAILED.md`. That is the
    compiled floor when the floor deploys or a floor deploy fails the benchmark.
  - **How neutrality is proven:** a flow test runs the same candidate with the real report and a stubbed
    empty one and gets identical decision, reason, failed constraints, growth and files.

  Properties that matter for trusting it:
  - list items and table rows are separate units, so one dropped step is caught;
  - prose uses stopword-filtered recall, so shared function words don't count as retention;
  - a comment block hides content only when it starts a line and closes, so a stray `<!--` can't
    blank the comparison;
  - the PR-body caps add whole items, so a section never ends mid-fence;
  - a failure to build the report is logged and recorded as `null` and never costs the gate decision.

  A pre-existing gap is fixed along the way: on a floor deploy, the dossier's deploy diff now shows
  the floor that shipped instead of the GEPA candidate. Tools are a new open row (the hazard applies,
  since a tool description has no length limit). The behavioural fix remains #202.
- **2026-12-01** — #202 (behavioural guard against load-bearing deletions) **core done, opt-in; pilot
  pending**. The triage line said "lesion-labelled guards, pilot before building". The owner chose to
  build the protective core first and pilot it through the shipped flag. The reasoning:
  - a task the baseline reliably passes and the candidate reliably fails is a regression whatever
    passage caused it;
  - lesion labels only narrow which tasks to re-run (cost) and attribute a guard to a passage
    (diagnosis);
  - the one lesion experiment on a skill (codebase-summary, Sonnet) already showed the 1.00 → 0.00
    separation with zero A/A flip.

  `--closed-loop-regression-guard` re-runs the whole suite at `--regression-guard-reps` (default 3)
  on the baseline body and the body that would ship (the floor when it ships). It works as follows:
  - it rejects with `regression_guard` when the candidate fails every rep of a task the baseline
    passes every rep;
  - partial drops are reported, and an abstained rep makes a task inconclusive;
  - it runs in every band, because the closed-loop gate's net-gain rule can hide one lost task behind
    a win;
  - it only runs on a candidate that would deploy;
  - it uses a dedicated validator, because the compile-floor cache is holdout-scoped and its split
    suites share the parent sha.

  `TaskResult` now keeps `n_passed`/`n_scored`, because the old rate-only result couldn't tell 1/2
  scored from 2/4. Exploration also found that the skill closed-loop installer delivers the body
  without frontmatter. Claude Code then falls back to the directory name and first line, so skill
  closed-loop runs measure a degraded trigger. That gets its own row, to be fixed before the pilot.
  This entry also repairs two action rows that a row deletion in the previous entry's PR had fused
  onto one line.
- **2026-12-03** — skill closed-loop installs (the #202 follow-up) **fixed**. Every cache-backed
  skill closed-loop path passed the skill *body* to the cache's writer (the regression guard already
  wrote whole files), and the installer copied it over the
  staged SKILL.md, so the agent saw a skill with no frontmatter. Claude Code then named it after its
  directory and took its description from the first body line. Affected: the saturation band, GEPA's
  behavioural signal, the closed-loop deploy gate and the compiled-floor probe; all measured a degraded
  trigger. The cache now gets a writer that installs `reassemble_skill(frontmatter, text)`, the deploy
  form, with the frontmatter `load_skill` parsed once. It is a required builder argument and never
  re-read from disk. Bodies stay the cache key, so GEPA, caching and reflection are unchanged.
  `closed_loop_artifact_format: "whole_file"` marks runs after the fix, in `run_inputs` and on the
  saturation-ledger row (which aborted pre-flights write without any decision file); skill closed-loop
  numbers without it are not directly comparable. A ~$3 before/after canary was skipped by owner
  decision: the fix aligns measurement with what ships whatever it would show, and the pilot exercises
  whole files. A pre-existing parser quirk (a quoted `---` in YAML) gets its own row.
- **2026-12-03** — regression-guard pilot (the #202 follow-up) **run; all four arms as pre-registered**.
  A guard-kernel pilot. It called the shipped `_build_closed_loop_validator_skill` and
  `_run_regression_guard` directly, with no GEPA, judge or OpenAI. Setup:
  - **Skill and agent:** the saved codebase-summary skill, Claude Sonnet via `--plugin-dir`, whole
    SKILL.md files.
  - **Suite:** the 5-task suite with its zero-LM presence oracle (≥ 6 of 7 docs under `.sop/summary/`
    or `.summary/`), 3 reps per task.
  - **Wrappers:** a bounded retry for API overloads and a per-run recorder.
  - **Pre-registered:** the arms, gates and stop rules were fixed before any paid run. The compression
    candidate was written, gated and hashed first.

  Results:
  - **No-op arm, at the start and again at the end:** 5 guards, no veto.
  - **Gutted arm** (the lesioned skill, missing the `.sop/summary/` convention): all 5 guards vetoed,
    every candidate rep 0/3. The agent still wrote 2–6 of the 7 docs somewhere. 13 of 15 reps put none
    at the mandated path and 2 put 2–3 there, all below the oracle's threshold of 6.
  - **Legitimate compression arm** (57 % shorter; every unit containing a convention literal kept):
    5 guards, no veto, 7/7 docs at the mandated path.
  - **Run quality:** baseline passed 60 of 60 reps across arms (zero flips); 0 retries, 0
    inconclusive; skill fired in 120 of 120 runs; no tool call referenced the oracle.
  - **Cost and time:** runs took 16–24 s, against the shipped 300 s default timeout. $10.69 for 120
    runs, about $2.7 and 10 minutes per guarded deploy candidate.

  Scope: what this shows and does not show.
  - **Kernel only.** It tests the guard kernel, not `evolve()`'s candidate selection, growth gate or
    decision persistence (those are covered by the flow tests).
  - **Narrow.** One skill, one model, one convention replicated across five fixtures, one compression
    candidate, one run per arm.
  - **Veto by construction.** The gutted arm's lesion removes exactly what the oracle checks, so its
    veto is expected by design.
  - **Not measured.** It shows the veto machinery works on this skill, model and convention. It does
    not estimate false-veto rates or say anything about documentation quality.

  Decisions:
  - Lesion labelling is parked, since the cost case for it is gone.
  - Retry and timeout behaviour stays untested: neither was exercised in this capacity window, and
    529s did swamp an earlier run on these assets.
  - The guard stays opt-in. Making it the default for skill runs with a suite is a separate decision
    (since made: on by default — see review log, 2026-12-05).

- **2026-12-04** — frontmatter parsing (found under the frontmatter fix) **fixed; latent, never
  observed**. `split_frontmatter` cut the text at the first two occurrences of the substring `---`,
  so a `---` inside a header value, a `----` line or an indented `---` in a YAML block scalar ended
  the header early. Evidence before building:
  - **Corpus:** on the 359 distinct SKILL.md files installed locally, a line-anchored parser and the
    old split agree on every file; 54 bodies contain a `---` rule, none start with one.
  - **Runs:** no `run.log` under `output/` records the reassembly strip firing (the run log captures
    WARNING lines).
  - **Consumer:** Hermes' `parse_frontmatter` opens on a leading `---` and closes on the next whole
    `---` line; everything after is body.

  Fix: a header is now a first line of `---` and the next line of `---` (trailing whitespace and CRLF
  allowed; leading whitespace before the opener still tolerated, as before). Old and new agree on all
  359 files, the reassembly round trip holds on all of them, and Hermes agrees on all of them. On
  synthetic inputs the only differences from Hermes are the leading-whitespace tolerance, a `---x`
  opener (Hermes opens on it) and a closer at end of file with no newline (Hermes needs one). Lines
  are split on `\n` only, as Hermes does, so a Unicode line separator inside a value never makes a
  delimiter line.

  **#104 reversed.** `reassemble_skill` also stripped a leading `---…---` block from an evolved body,
  adopted from #104/#140 to avoid a "double frontmatter" file. Once the real header is closed, an
  agent reads such a block as body text, so the strip never protected a consumer. It only changed
  what shipped: a body opening with a horizontal rule lost everything up to the next rule, and the
  deployed and closed-loop-installed file differed from the body GEPA and the holdout judge scored.
  The body now ships as scored (only leading whitespace is trimmed), and a body carrying a copy of the header counts as a change, not an
  unchanged candidate. Owner decision; don't re-adopt the strip.

  Parked (below): `load_skill`'s line-prefix `name`/`description` scan, the static structure check's
  acceptance of an unterminated header, and BOM / `...` closers.

- **2026-12-04** — exact-prompt dedup of mined examples (the #211 follow-up) **fixed**. Session grouping kept a
  conversation on one side of the split, but the same prompt typed in two sessions, or mined from two sources, got two
  groups. Evidence (aggregate counts only):
  - **Cached datasets (local, gitignored):** all 19 skill datasets are synthetic and clean. The one tool dataset,
    `tools/search_files` (mined before session grouping), has 31 of its 35 holdout rows repeating a train prompt.
  - **Live tool pool:** 9 of 20 distinct prompts appear in both of its two sessions.
  - **Live skill pool:** 742 of 5,149 raw messages repeat an earlier prompt; in one skill's candidate pool 10
    prompts spanned more than one session group.

  Fix: one key, `prompt_dedup_key` (stored 2000-character prefix, whitespace collapsed, casefolded). The skill miner
  keeps one message per key before ranking, preferring a copy with an assistant response (the scorer reads it), so
  repeats no longer use candidate slots or scoring calls. The tool miner reads every session, keeps the first copy in
  walk order (`sessiondb_drops.duplicate`), drops every copy of a prompt mined with more than one manifest
  tool (`conflicting_tool`), then applies its cap. The legacy Hermes JSON path now strips the model-switch note as the
  `state.db` path does, so Hermes copies match. Both evolvers record `dataset.cross_split_duplicate_prompts` for every
  dataset and warn when it is non-zero; it flags `search_files` (15 distinct train/holdout prompts). Replay on local
  data: no surviving tool prompt spans two sessions; the skill pool's spanning prompts go from 10 to 0. Owner
  decisions: casefold key; drop multi-tool prompts; audit every dataset. Not done: near-duplicate (fuzzy) matching,
  and session-level bootstrap (its own row).

- **2026-12-05** — regression guard **on by default** for skill runs with a closed-loop suite (owner decision
  after the pilot). `--closed-loop-regression-guard` is now an on/off pair, unset by default; `evolve()` turns an
  unset guard on exactly when a suite is given. `--no-closed-loop-regression-guard` opts out, recorded as
  `run_inputs.regression_guard: false` on every decision (absent when there is no suite), so an opt-out is
  distinguishable from a run without a suite. The orchestrator's skills adapter passes a spec's
  `closed_loop_regression_guard: false` as `--no-closed-loop-regression-guard` (it used to drop a false flag,
  which would now leave the guard on). Owner decisions: a guard crash still aborts the run
  (`regression_guard_failed`); the opt-out is recorded. Basis: the pilot (no false veto on a no-op or a 57%
  compression, 5/5 vetoes on a gutted candidate, ≈ $2.7 and ≈ 10 min per guarded candidate), and a noise-only
  false-veto bound of p³(1−p)³ ≤ 1/64 per task. Unchanged and documented: an agent timeout or runner error in a rep is
  an abstention, so it makes the task inconclusive rather than vetoing (a timeout of the suite's own test command
  counts as a fail); a `--max-total-cost-usd` cap can abort a run
  on the guard's extra spend. Possible follow-up, not done: the guard re-reads the suite file, so a suite edited
  or deleted mid-run makes the guard fail (and the run abort).

- **2026-12-05** — deletion report on the tool path (the #201 follow-up) **done**. The tool evolver records,
  prints, PRs and dossiers what the target description candidate no longer contains, on every main-path
  decision (deploy, gate reject, benchmark failure, closed-loop reject); early returns carry none, and it changes
  no decision. The fit check reshaped it: 73 of 82 real descriptions (52 Hermes schemas, 30 fixture tools) are a
  single paragraph, so the skill report's paragraph units listed a single dropped sentence only 17–20% of the
  time. `build_deletion_report` gained `prose_units="sentence"` (paragraphs and list items split into sentences
  on both sides; tables and blockquotes whole; no split inside code, parentheses or after an abbreviation), which
  the tool path uses; the skill path's output is unchanged. Pre-registered gate (owner-approved): ship sentence
  units if they flag ≤ 25% of 25 hand-written meaning-preserving paraphrases and catch ≥ 90% of single-sentence
  drops. Result on the final code: 4/25 (16%) flagged — all short sentences whose few content words were reworded —
  and 96/90/90% caught (paragraph units: 1/25 and 20/17/19%). A short sentence merged into a longer one counts as
  kept (review finding: joining "Read a file. Write it back." otherwise flagged both). Past tool runs held only 5 distinct changed descriptions, too few
  to measure on real candidates. Parked: quoted tokens as code units.

- **2026-12-06** — regression guard on the tool path (the #202 follow-up) **done**. Before a tool-description
  candidate deploys, the closed-loop suite is re-run at `--regression-guard-reps` (default 3) on the baseline
  and candidate descriptions, and a candidate that fails every rep of a task the baseline passes every rep is
  rejected (`regression_guard`). On by default whenever `--closed-loop-during-evolution` is given, matching the
  skill path (owner decision); `--no-closed-loop-regression-guard` opts out and is recorded; the orchestrator's
  tools adapter now passes that off switch. The skill path's runner moved into `core/regression_guard.py` with
  a pluggable artifact writer, because the tool installer dispatches on file suffix: tool arms are staged as
  single-tool manifests (`.json`) and spliced into the live Hermes tool file, which the validator backs up and
  restores. Verification was $0 by owner decision (Hermes's built-in tools are name-inferable, so a
  gutted-description arm likely could not show a veto): fake-validator
  tests cover every outcome, and the real validator plus the real installer, run against a temp two-tool
  Hermes repo with a stub agent, prove each arm reaches the live file, the neighbouring tool is untouched, and
  the file is restored byte-identical, including after an agent crash; a stale backup or a function-built
  schema aborts with `regression_guard_failed`. False-veto exposure, if the agent flips a task 15–20% of the
  time and the candidate is truly no worse: roughly 2–6% of deploy candidates on a 7-task suite (upper bound).
  Historical tool runs used a closed-loop gate once in 222, so there is no field data to calibrate against;
  a tool-path pilot needs a non-inferable tool. Also fixed a path-dependent orchestrator test.

- **2026-12-06** — memory-guidance row parser (the #206 follow-up) **done**. Exploration showed the builder
  (`build_memory_guidance_dataset`) has no caller and no generated rows exist (PLAN.md defers its funded run;
  owner chose to fix it rather than delete it), and that the real defect sat one layer down, in the task
  loader every closed-loop suite goes through: a bare-string tool list was split into characters (the task
  could never pass), a dict became its keys, a number or boolean raised a bare `TypeError` with no file or
  line, and non-string ids and messages were accepted. `task_from_dict` (now public) rejects those, a
  non-object row, a repeated `task_id`, fixture paths that are absolute, escape the fixture dir, are blank
  or contain a backslash or NUL, and non-string fixture contents, each as a `ValueError` naming `path:line`
  and the field; `null` list fields and a
  `null`/empty `command_tool` keep their defaults. Blast radius measured first: all 133 rows in the 20 real
  task-suite files (repo and local spikes) still load. The builder now collects every candidate object in
  a reply via the shared scanner, validates each with `task_from_dict` and its category's exact shape (the
  one the prompt asks for and all 12 curated rows use: save → `expected_tools == ["memory"]`, nothing
  forbidden, a rubric; don't-save → nothing expected, `forbidden_tools == ["memory"]` — without it a
  don't-save row passes for every agent; a row that sets a field selecting another verdict mode, such as
  `test_command`, is dropped too, since `score_task` would score it on that instead), keeps a row only
  when exactly one distinct candidate passes, and logs drops as `unparseable` / `invalid_row` /
  `category_contract` / `ambiguous` with one summary. Still open (the scanner residual already listed
  above): an object nested inside a reply whose outer container never closes can be recovered as a
  candidate; it must still pass the schema and the category's exact shape to be kept.

- **2026-12-06** — session-level (cluster) bootstrap (the #211 follow-up) **done**. Evidence first: 0 of 498
  recorded runs had a grouped holdout (all synthetic), so no past decision changes and the within-session
  correlation could not be estimated; and the default `no_regression` rule reads only the mean, so only
  session-mined runs under non-inferiority or growth above the free threshold can see a different verdict.
  Built anyway at $0 (owner decision): `paired_bootstrap` takes per-row groups and, when some session holds
  more than one row, resamples sessions (pooled row mean, so the point estimate is unchanged; the mean of
  session means is recorded as a sensitivity number). Codex's design review showed a session interval
  over few sessions also undercovers, so a minimum was set by a simulation pre-registered before any code
  (53 rows, within-session correlation 0.3, one session holding ~25% of rows, nominal 90%): the smallest G in
  {10, 15, 20, 30} with session coverage ≥ 0.85 while the row interval stays below it. Result: 15 (session
  0.862, row 0.715; at 10 sessions the session interval reached only 0.828). Below 15 sessions there is no
  interval (`null` bounds) and those rules fail closed with the session count (owner decision). Ungrouped
  runs are unchanged, pinned by an oracle test against a verbatim copy of the old function and by a
  serialized-payload check. Also: `dataset.holdout_group_index` (per-row session ordinals, no keys) makes a
  grouped run replayable; the power diagnostic says it treats rows as independent; `calibrate_saturation`
  keeps session-resampled runs out of its row-interval strata; `generate_report` renders a missing
  interval as N/A; docs now say percentile (not "basic"), `>=` for non-inferiority, and the 0.05 preset.
  Parked: the PR body's dead CI line.

- **2026-12-06** — reviewer-surface cleanup (parked items from this cycle) **done**. (1) The `--create-pr`
  body's interval section looked for keys `paired_bootstrap` never returned, so it never rendered; it now
  shows the bounds with the decision's confidence, `N/A` with the session counts when a grouped holdout had
  no interval, and whether the decision read it (used by non-inferiority / growth above the free threshold;
  informational under the mean-only rule and the closed-loop gate — Codex's review added the label).
  (2) Reject dossiers on all three evolvers said "deployed"; `write_dossier` now takes the decision and
  labels a reject "rejected candidate" or "rejected compiled floor" (a floor the benchmark or guard
  rejected), deploy dossiers stay byte-identical (goldens), and `lineage.json` records `decision`. Also
  fixed: the prompt-section floor deploy's dossier diffed the GEPA candidate instead of baseline + floor.
  (3) Skill and tool lineage recorded `suite_sha256: ""` even with a suite; it now records the feedback
  cache's suite hash (the bytes it scored, not a re-read). (4) The few-sessions warning claimed which rules
  would reject before the gate was known; it now names no rule. Parked: loading the suite once per run.

- **2026-12-07** — #207 skill-routing probe, Stage 1 (pre-registered kill-gate) **run; outcome
  INVALID-INFRASTRUCTURE by the rule, but KILL is excluded**. Setup: a 45-skill public catalog (30
  `fullstack-dev-skills` skills chosen for confusable clusters + the 15 `superpowers` skills, whole
  frontmatter) delivered through `claude -p --plugin-dir` with only the `Skill` tool; 14 built-in Claude Code
  skills were also visible (several overlap the catalog, e.g. `code-review`, `security-review`); 48 hand-written
  queries (24 natural, 16 vague, 8 negatives) labelled blind by a separate model, 95.8% exact agreement, the two
  differences widened to the union; queries, labels, catalog and config hashed before the first run. Stage 0
  confirmed all 45 skills listed by both models and the `Skill` input key. Rule (pre-registered): KILL if Sonnet's
  positive first-selection accuracy (abstentions as failures) is ≥ 0.90 with a query-clustered 90% lower bound
  ≥ 0.80; PROCEED if the upper bound < 0.90; INVALID if abstentions exceed 5% or a cost goes uncaptured. Run:
  191 of 240 runs, $12.26 (Stage 0 ≈ $0.5). INVALID because (a) the session-limit stub detector matched "rate
  limit" inside real answers to security/API questions (10 runs, 1–11k chars; a real stub is ~62 chars) and (b)
  one 180 s timeout reported no cost. KILL is impossible under any completion: counting every flagged run and
  every unrun Sonnet query as correct, Sonnet reaches at most 0.63. Post-hoc reclassification with the stub
  rule bounded to short text (descriptive, not the registered outcome): Sonnet 0.51 [0.39, 0.63]; Haiku 0.03.
  The decisive split: when Sonnet invokes a skill it picks a right one 92.5% of the time (49/53, incl. against
  confusable neighbours and built-ins), but it invokes one on only 55% of the requests a skill fits (Haiku 3%) —
  it answers directly instead. Negatives: no false triggers on either model. So description text is unlikely to
  help *disambiguation*; the open question is whether text stating *when to use* a skill raises triggering.
  Owner decision: record this and design a pre-registered Stage 2 on triggering (causal, with controls) for
  separate approval. Probe code and data stay local (`spikes/skill_routing_probe/`).
- **2026-12-07** — #207 Stage 2 (pre-registered, causal) **run; outcome INCONCLUSIVE on descriptions, and the
  policy lever is large**. Sonnet, the same 40 positive queries + 16 negatives (8 new, blind-labelled "none"), 2 reps,
  arms interleaved: A baseline; B — only the query's target skill description(s) rewritten by a separate model from
  the SKILL.md body (blind to the queries, ≤ 130% length, no directives, `using-superpowers` untouched); D — baseline
  plus one appended system-prompt sentence ("When the request fits a skill in the installed candidate catalog, invoke
  the best-matching candidate skill before answering; otherwise do not invoke a candidate skill."). Everything each
  arm saw was hashed before any run; exposure audits passed for every arm and an empty append reproduced A exactly.
  Two Stage 1 instrument bugs were fixed and tested first (the stub detector only fires on short text; a timeout is an
  abstention charged $0.25). 336 runs, no abstentions, $25.37 (audits and pilots $1.78). Correct first selection: A
  0.475, B 0.575, D 0.938; when a skill was invoked it was right 97–100% of the time in every arm. B − A = +0.10
  [+0.025, +0.175] (query-paired bootstrap, 90%) — the lower bound misses GREEN's +0.05, the upper misses RED's +0.10
  — so INCONCLUSIVE; D − A = +0.46 [+0.35, +0.58], above the pre-registered +0.10 "policy is the lever" threshold,
  at the cost of 2 false triggers in 32 unrelated requests (B and A: none). Reading, as fixed in advance: richer skill
  descriptions buy at most a modest gain, while one policy sentence nearly closes the gap, so a skill-description
  evolver is not worth building; the lever belongs to prompt-section evolution (follow-up row). Probe code, data and
  results stay local (`spikes/skill_routing_probe/`).
- **2026-12-07** — hardening batch (four parked items) **done**, $0. (1) **Suite once:** each evolver parses the
  closed-loop suite once and passes that `TaskSuite` (or its compile-floor train/holdout view) to the feedback cache,
  the behavioural loader and the regression guard (always the full suite); the reflection-feedback renderer reads task
  messages from the cache instead of re-reading the file per report. (2) **Unterminated header:** frontmatter parsing
  moved to `evolution/core/frontmatter.py` (byte-identical split, pinned by an equivalence test), and
  `skill_structure` now requires the closing `---` line and reads `name:` / `description:` from inside the header, not
  anywhere in the first 500 characters. (3) **#51:** `load_skill` accepts a skill directory. (4) **#137:** a
  `no_new_credentials` check on every skill and tool candidate path (knee-point validator, final candidate, compiled
  floor, tool description) — strict key shapes only, net-new against the baseline so an artifact that already
  documents a key is never blocked, and the failure names kinds, never the key. On the installed public skills the
  patterns match 0 of 258 `SKILL.md` files. Not detected: keys split across lines or encoded. Review fixes:
  a private key needs its base64 body and is compared by content (a different key under a header the baseline
  already shows is new; a header mentioned in prose is not a key); Anthropic OAuth (`oat`/`ort`/`sid`) and
  four-part Slack user tokens are matched; a key after `:-` (a shell default) is matched; AWS's documented
  `…EXAMPLE` key is not; a rejected candidate's `evolved_FAILED.*` has each new credential redacted; and a skill
  whose baseline header no candidate could pass (unclosed or missing) aborts before any spend.
- **2026-12-08** — #207 follow-up (skill-use policy), part 1 of 2 **done**, $0. The prompt-section evolver can now
  score skill routing. (1) A `skill_select` task passes when the first skill the agent invokes (after
  `ignored_skills`, with the staged catalog's `cl-candidate:` prefix stripped) is in `acceptable_skills`, or, for an
  empty set, when it invokes none; built-ins count as calls and other namespaces never match. Rows that mix in another
  verdict field, or a namespaced skill name, are rejected at load. (2) `--skills-src` / `--agent-tools` give a
  Claude run one catalog and tool set (`--agent-tools` passes `--tools`: the runner's `--allowedTools` is only a
  permission allowlist, moot under `bypassPermissions` — so the probe's "Skill only" arms in fact had every
  built-in tool). The GEPA scorer and the deploy gate resolve each task's catalog through one function, and
  every `ClosedLoopValidator` caller refuses a routing task without a valid catalog containing its acceptable
  skills, or on a runner that emits no `Skill` calls, before any agent runs. (3) Reflection feedback names the
  skill invoked first per run. (4) A no-tool-call reply that is wholly a usage-limit/overload/auth stub abstains
  (whole-reply shapes only, because the probe's looser rule abstained 37 real answers that mentioned rate
  limits); three in a row abort the run (`agent_rate_limited`), and a gate phase with no scored task decides
  `no_evidence` instead of passing on 0 vs 0. Re-scoring the probe's 336 recorded Stage 2 runs with the
  production verdict agrees on all 336 (routing classification only; that data has no abstentions). Part 2 (the
  routing suite, a pinned split, the gate's routing summary, `--max-growth` reaching the proposer and a saturation
  ceiling) and the paid run remain.
- **2026-12-08** — #207 follow-up, part 2 of 2 **done**, $0: the routing suite and the support to run it decidably.
  (1) A suite may pin each row's `split`; `split_train_holdout` honours it (prompt-section and skill `--compile-floor`
  paths). (2) `gate_decision.json` gains `routing`: per arm/class rep counts, per-task rates, 90% paired task-level
  bootstraps of the accuracy and false-trigger deltas (only tasks both arms scored), and a validity flag (abstention
  > 5%, or > 10% of a class unpaired). (3) `--max-growth` now reaches the proposer (it only ever reached a feedback
  note, holding a one-sentence baseline to ~10% growth), and `--saturation-ceiling` is a hard pre-GEPA stop that
  replaces the threshold the prompt pre-flight actually reads; the pre-flight's score, thresholds and abstentions are
  recorded. (4) `run_inputs` can reproduce a run (it recorded `holdout_ratio` 0.5 whatever the flag said). (5) The
  suite: 56 probe rows (train) + 80 fresh holdout rows (40/40), a SKILL.md-only snapshot of the 45 MIT skills and
  the policy sentence. Holdout sizing by a $0 power simulation (v2, calibrated, positives and negatives jointly):
  40+40 gives 0.89–0.94 power for a true +0.10 accuracy gain with ≤ 0.04 false success, while the gate's own deploy
  rule misses 5–47% of real gains and passes 9–28% of no-ops — so the paid run's success is the interval rule
  (owner, D5) and it keeps every built-in tool (D2, re-decided: the probe's "Skill only" arms in fact had them all).
  Holdout labels: 112 drafts frozen before labelling; author, blind Opus and blind Codex exact-set agreement on
  107/112 (disagreements: two two-skill bug rows, three creative negatives sent to `brainstorming`); 5 agreed rows
  dropped as near-duplicates of probe rows (three were near-identical — same-model priors, caught by the check),
  replaced by the next agreed rows in draft order. Review fixes: a pre-flight that scored fewer reps than expected
  (`dspy.Evaluate` scores a raising task 0.0 silently) is invalid, and with the ceiling an invalid pre-flight
  stops the run; the ceiling can't be combined with `--skip-saturation-check`; a pinned suite's holdout is no
  longer GEPA's valset (selection on it would bias the gate's measurement); row-level catalogs are hashed too;
  the tree hash follows symlinked skill dirs; a class with no paired task is invalid.
- **2026-12-13** — upstream consolidation batch (#166, #214–#220) **triaged**. Upstream merged its own MIT `LICENSE`
  and a seven-PR batch. **#166** (add an MIT LICENSE) — ADOPTED: the fork now ships `LICENSE` (both copyright
  holders) and a `NOTICE`. **#216** (Hermes home isolation in tests, Python 3.14 in CI) — REBUILD partial: the home
  isolation lands in the session-importer hygiene row below; Python 3.14 is parked, untested on dspy 3.2.
  **#214** (skill-evolution rewrite) — SKIP, covered: instructions-as-skill, GEPA wiring, reflection
  `max_tokens=32000`, the judge, optional skill lookup, exit statuses, frontmatter-aware constraints and the
  unchanged-candidate guard all exist here, and our paired bootstrap does the job of its permutation test.
  **#215** (importer and dataset fixes) — SKIP, covered by #102, #211 and #206. **#217** (Lean toolchain support) —
  SKIP: a new dependency, unrelated to our Tier 4. **#218** (holdout scoring) — REBUILD: scoring must fail closed
  when the holdout cannot be scored (new row below); its units and dedup are covered by the session-level
  bootstrap and exact-prompt dedup already in the fork. **#219** (benchmark hook and retention floor) — SKIP:
  `--benchmark-cmd` already receives `EVOLVED_PATH` (`run_benchmark_hook` in `evolution/core/quality_gate.py`), and
  the retention floor was rejected by design in favour of the verdict-neutral deletion report plus the
  behavioural regression guard; the nested-frontmatter residual is parked. **#220** (session importer hardening) —
  REBUILD partial: the importer-hygiene row and the Hermes-home row below; its session-data consent flag is
  parked as an owner policy decision. Upstream's `dspy>=3.5` floor — SKIP: see the DSPy migration row below.
  Upstream also closed 67 tracked PRs unmerged since 2026-11-29; #221–#237 are untriaged for the next cycle.
- **2026-12-13** — fail-closed holdout scoring (upstream #218's idea, rebuilt) **done**. The hazard: a holdout row
  that failed to score was counted as 0.0. On the cached pre-flight baseline that deflated the baseline and could
  produce a false deploy; on the evolved arm it produced a false reject. Every holdout now goes through one shared
  scorer on dspy's `ParallelExecutor` that leaves a terminal record per row, and any unscored row, including an
  unparseable judge reply, raises `HoldoutIncomplete`: skill and tool runs abort without a verdict, with reason
  `holdout_incomplete` and a `holdout_failure` record in `gate_decision.json`. A short executor result fails closed
  the same way instead of being padded. The band re-evaluation records failures per candidate, the abort record
  carries `cost_summary`, and each failed row logs a warning with its traceback in `run.log`. Left out: the
  prompt-section pre-flight keeps its `score_zero` behaviour, aborted runs still exit 0, and GEPA's own valset
  scoring still counts a failed row as 0.0 during candidate selection.
- **2026-12-13** — session-importer hygiene (ideas from upstream #220 and #216, rebuilt) **fixed**. A present but
  unusable `state.db` now stops instead of falling back to the legacy JSON files, which are request-error dumps
  and mine to nothing useful. The reader returns a status and decides absence by `lstat`/`stat`, so a dangling
  symlink or a non-regular file counts as unreadable and a FIFO is never opened; the warning names the cause and
  hints when the database is busy. The f-string read-only URI, which for a path containing `?` dropped `mode=ro`
  and created a stray database, is replaced by `as_uri()`. Malformed `tool_calls` and non-text content rows are
  skipped rather than crashing the miner. The secret filter gains the GitHub token families, all Slack `xox?`
  families, any `PRIVATE KEY` header and header-anchored `(Proxy-)Authorization` schemes, with left boundaries on
  token prefixes; the known misses (`X-Api-Key`, `HF_TOKEN`-style names, URL credentials, bare JWTs) are pinned as
  strict expected failures. The suite no longer reads the real Hermes home: fixtures pin `HOME`, `SESSION_DIR` and
  `STATE_DB`, and CI runs pytest under a runner-temp `HOME`. Left out: Hermes profile resolution and the
  provider/importer home mismatch move to their own change (the Hermes-home row), and the session-data consent
  flag stays parked as an owner policy decision.
- **2026-12-13** — Hermes home resolution (upstream #220's profile idea, rebuilt) **fixed**. One stdlib resolver, a
  port of the `hermes` CLI's own pre-resolution, now feeds the LM provider, both session miners, the importer CLI's
  skills dir and the closed-loop runner's config copy, so they cannot disagree about where the home is. Order:
  `HERMES_HOME` (literal; a root still follows its `active_profile`), then `active_profile`, then the platform
  default. A whitespace-only `HERMES_HOME` makes Hermes ignore the profile, and a warning says so when a non-default
  `active_profile` exists; an empty value counts as unset. Profile names are lowercased and the reserved names are
  refused. A missing, invalid or reserved profile stops the run as `hermes` does, including when model resolution
  hits it first, and every CLI that reaches it exits 2: `evolve_skill` and `evolve_tool` title their panel "Hermes
  home", `evolve_prompt_section`, `evolve_code`, the code campaign and the monitor's `--attempt-top` print a red
  "Hermes home:" line, and the closed-loop and importer CLIs print the message on one red line. The resolved home stays out of `run_inputs`, and provider and resolution messages show it with `~`. The
  test suite now blocks live LM calls and runs with `HERMES_HOME` cleared and `HOME` at a decoy. Left out:
  credential handoff into the agent sandbox (`auth.json`/`.env`, parked), Hermes-managed OAuth credentials not being
  copied into the closed-loop sandbox (parked), Hermes's in-process ContextVar override, `-p/--profile` and
  `SUDO_USER` (deliberate non-parity), and the session-data consent flag (still parked). A `HERMES_HOME` nested
  under the default follows the default root's active profile, exactly as Hermes does.

- **2026-12-14** — upstream's integration batch (#221–#239, merged as #240) **triaged**. Upstream's raised dspy
  requirement (`dspy>=3.5,<4`) stays SKIP under the DSPy migration row. #40 was closed unmerged in the same sweep;
  its Claude-transcript idea lives on in #228. #240 is the wrapper and carries no disposition. Each PR gets one
  primary disposition (bold); parked items and #230's monitor are sub-ideas under it.
  REBUILD (10): **#226** → the abstention row (the sidecar probes are not built). **#228** → the lineage row (rank-before-cap and
  secret coverage are already covered; opt-in Claude project transcripts are a parked sub-idea). **#233** → the
  cost-ceiling row, idea only (the module needs `dspy>=3.5`; endpoint scoping and forced chat mode are not taken).
  **#223**, **#229**, **#221**, **#238** and **#230** → the hardening row: #223's structure pre-check is covered; #229's
  diversity sampling and packaged rows are not taken; #221's pip dependabot entry and pre-commit are covered; #238's
  permutation test and order randomization are covered or irrelevant; of #230 only the artifact-hash idea is taken,
  and its `evolution/monitor/` library inspector is skipped for layering (a sub-idea). **#231** → the neighbour-loss row
  (the lexical proxy and label-contract prompt sections are not taken; exact-match chosen-tool scoring is a parked
  sub-idea). **#225** → the holdout row (the performance `pair_gate` CLI is not taken).
  SKIP covered (2): **#224** (the skill-source walk already follows links and is cycle-safe), **#236** (our
  inline-code scanner has no length threshold).
  SKIP research (5): **#222** (the launcher is superseded by our CLI), **#227** (no trusted second party for a sealed
  hidden set; the look-accounting point lands in the holdout row), **#232** (offline BM25 proxy; selection was
  near-ceiling in our real-agent probe, 92.5–100% right when Sonnet invoked a skill, with the gap in triggering, per
  the dated entry for upstream #207 and jramos#176; the per-skill confusion table is a parked sub-idea), **#234**
  (population search is already settled negatively here), **#237** (a research instrument with no consumer).
  SKIP conflicts (1): **#235** (a Lean toolchain dependency and the wrong Tier 4 workflow).
  Parked probe (1): **#239** (judge rubric-echo calibration; owner approval needed before any spend).
  Split: 10 R + 8 S + 1 parked probe = 19 primary dispositions, sub-ideas not counted. The 8 S are #222, #224,
  #227, #232, #234, #235, #236, #237.

- **2026-12-14** — Tool neighbour-loss gate **shipped report-only**. A recorded deploy (`vellum_set`) had routed
  every holdout row to the target: neighbour accuracy fell from 7/9 to 0/9 behind a +0.25 mean. Synthetic
  neighbour labels are LM-written and support is about 7–11 baseline-correct rows, so the block reports and does not
  veto. A pre-registered A/A probe (≤ $5, after merge) decides the follow-up veto's tolerance.
- **2026-12-14** — small hardening batch (#223, #229, #221, #238, the hash idea from #230) **fixed**. A skill
  candidate is held to `max(max_skill_size, baseline length)`, so an over-cap manual can shrink but never grow past
  its current size; tool and parameter limits, the growth gate and the absolute ceiling are unchanged, and the
  baseline warning now says a candidate may shrink it. The golden loader validates each row and raises
  `GoldenCaseError` naming `file:line` for bad JSON, a non-object row, a missing, blank or non-string field, an
  unknown `difficulty`, a non-string `expected` list element, a non-string `category`/`source`/`split_group`, or
  bytes that are not UTF-8; `input`/`expected`/`group` rows load as the native keys and an `expected` list is joined
  with newlines, and a malformed golden row now exits the skill CLI with a red `file:line` message. The workflow moves to `actions/checkout@v7` and
  `astral-sh/setup-uv@v10.4.2` (no floating `v10` tag exists) with `persist-credentials: false` in both jobs.
  `paired_bootstrap` raises `ValueError` naming the array and index on a NaN, infinite or `None` score, on the
  grouped path too. Skill and tool `metrics.json` carry `baseline_sha256`/`evolved_sha256`, the sha256 of the bytes
  written to the sibling artifact files. Left out: `gate_decision.json` stamping, defaulting golden `source`, diversity
  sampling and packaged golden rows (skipped); near-duplicate and ID-reference linking of related golden cases
  (deferred).
- **2026-12-14** — Hermes lineage grouping **fixed**. `parent_session_id` is read behind a column
  check and resolved to the topmost ancestor (cycles collapse to the smallest member; no depth
  cap), so one conversation is one split group on both miners. Fewer independent holdout sessions
  can leave the interval unavailable, so the importer logs the merge count; legacy JSON and
  datasets saved earlier remain per-session, and Hermes' own prune nulls links irrecoverably.
- **2026-12-14** — closed-loop abstentions (upstream NousResearch/hermes-agent-self-evolution#226's idea, narrow slice,
  rebuilt) **done**. The hazard: an abstention was counted as a tie, so a candidate that timed out where the
  baseline passed decided `pass`, and the regression guard filed such a task as inconclusive. A pre-flight baseline
  timeout scored as a failure handed the closed-loop-primary gate a free pass and skewed the saturation band. The
  fix: the gate completes the abstained reps both ways and returns a verdict only when the two completions agree,
  else `incomplete`; a prompt-section run with an incomplete gate aborts as `cl_eval_incomplete`. The guard separates
  `undecided` tasks (the missing reps could still complete a veto) from inconclusive ones, and a veto left open
  aborts a skill or tool run as `regression_guard_incomplete`. A baseline task that abstained in the pre-flight
  aborts the run before the band is acted on and before GEPA/optimization spend (`baseline_closed_loop_errored_tasks`);
  the pre-flight's own spend has already happened. `gate_decision.json` records the abstention counts. Left out:
  retrying abstained reps, and the probe sidecar.
- **2026-12-14** — gate holdout hygiene (upstream NousResearch/hermes-agent-self-evolution#225's idea, rebuilt) **done**. Three leaks let a deploy verdict
  lean on data that had already shaped the winner. (a) On a ratio-split prompt-section suite GEPA's valset was the
  gate's own holdout, so the candidate was selected on the rows that then certified it. (b) `--closed-loop-gate-primary`
  without `--compile-floor` gated in-sample: the evolved arm was the cached draw that selected the winner, scored
  against an unpaired pre-flight baseline. (c) A rerun replays the same holdout and nothing counted the looks. The fix:
  prompt-section GEPA selects on the train split for every suite, deliberately in-sample, with a guard that its trainset
  and valset are the same split and a budget of `max_full_evals × 2·n_train`. `--closed-loop-gate-primary` now splits
  the closed-loop suite like `--compile-floor`; GEPA learns on train, and the gate is one fresh draw on the holdout
  side with both arms read from the same report, so the baseline is paired (`baseline_cl_pairing: "gate_paired"`). A
  baseline abstention in that draw aborts as `cl_eval_incomplete`, and a compiled floor is judged against its own
  draw's baseline or skipped. Every deploy or reject verdict on the skill, tool and prompt-section paths records
  `holdout_looks`: a digest of the scored holdout plus the count of earlier verdicts on it from `output/holdout_looks.jsonl`,
  warn-only. The reps=1 `+1` rule is not changed; its null false-pass rate is measured exactly and recorded per run as
  `cl_gate_null_false_pass`: 5/16 to 793/2048 (31% to 39%) for 2 to 6 gate tasks at worst-case p=0.5, so the console
  warning fires on every gate-primary verdict. Left out: the reps ≥ 3 rule change that would replace the +1 rule,
  the tool path's cold CL-primary gate (provenance flags only), and cross-machine look counting (the ledger is
  per-machine and POSIX-only).
- **2026-12-14** — cost-ceiling coverage (upstream NousResearch/hermes-agent-self-evolution#233's idea, rebuilt)
  **fixed**. The hazard: a call litellm could not price recorded $0, so a local or unpriced endpoint never reached
  the ceiling, and `evolve_code` run directly and the standalone closed-loop CLI armed none. Unpriced in-process calls
  now count as uncaptured with a once-per-model warning, and under an armed ceiling a remote unpriced model
  (including Nous Portal `Hermes-4-*` and custom OpenAI-compatible gateways) is refused at preflight (exit 2, no gate)
  or aborts after its first call (`reason: "unpriced_model"`) unless `--allow-unpriced-models`; loopback, private and
  link-local endpoints are exempt, `0.0.0.0`, `::` and DNS names are not, and Codex/Nous factory bases are
  classified. Cost is now recorded by the `BaseLM` guard from the response in the calling thread (async included,
  cache hits free), with litellm's background callback limited to direct litellm calls; records carry a run
  generation and overlapping runs are unsupported. The ceiling is documented as best-effort (one in-flight call per
  worker plus one agent run per runner). `evolve_code` (`--max-cost-usd`, aborted gate, exit 1) and `closed_loop`
  (`--max-cost-usd`, `validation_aborted.json`, exit 3) gained ceilings; `--allow-pr` code phases now require one;
  every phase CLI accepts both ceiling spellings; closed-loop and guard cost include agent spend. Left out: the
  call-count and wall-clock caps and upstream's endpoint scoping, parked with the DSPy migration row.
- **2026-12-14** — upstream's individually merged PRs (#241–#291; 50 merged, #262 open) **triaged**.
  Upstream stopped using integration batches: each change merges on its own, so this cycle is a numeric range. Each
  change gets one primary disposition (bold); sub-ideas are listed under it and never counted. Cursor for the next
  cycle: commit `7f3df8a8` (#291, a squash or linear commit); `git fetch upstream` first.
  REBUILD (23): **#273**, **#276**, **#290** → the code-gate outcome row (#273's call-phase coverage half is not
  taken: our bug tests are already the parent-versus-fix differential on the tool file; #276's required-case ratchet
  and #290's roster equality fold in; the benchmark-hook pipeline half rides along). **#245** → the
  stable-split row. **#278**, **#279** → the agent-run row (#279's failed-attempt charging is already covered: a
  response is recorded before it is parsed). **#265** → the deploy-target row (idea only; the evolved side already
  verifies). **#263**, **#264**, **#267** → the exact-comparison row (#263's units half is the parked tolerance-units
  item; #267 only through the knee-point band). **#247**, **#251**, **#260**, **#261**, **#266**, **#268**, **#272** →
  the LM-output row (#247's executed-prefix half has no analogue; #248's truncation idea joins here; upstream's
  request-config quirks are dspy 3.5 specifics). **#262**, **#242**, **#252**, **#243**, **#275**, **#269** → the
  small-batch row (#242's literal-JSON half is already correct here; #243's other defaults and #275's `checks: null`
  and dotted-bytecode items are not taken).
  Parked (1): **#270** (`co_changed_sources`; the import and bytecode half is covered by the authoritative-import
  guard and fresh worktrees). The count is primary dispositions only; two further parked bullets are sub-ideas of other PRs.
  SKIP covered (5): **#256** (our identity rule is the prompt dedup key; no optimizer vote rule to audit), **#258**
  (our dataset warnings carry counts and `file:line` only), **#271** (both arms already run the same predeclared
  checks; an optional raise on mismatched task-id sets is not taken), **#274** (the repair loop already runs only the
  bug-test nodes), **#281** (we never reorder and the full-file oracle re-run covers subset-versus-full).
  SKIP no analogue (22): **#241**, **#244**, **#246** (no exact-contract concept in our golden loader), **#249**,
  **#250**, **#253** (our judge degrades by design on a malformed reply), **#254**, **#255**, **#257** (our exact
  binomial takes integer counts), **#259** (no restricted-builtins runner), **#277** (population search settled
  negatively), **#280**, **#282**, **#283**, **#284**, **#285**, **#286**, **#287**, **#288**, **#289**, **#291** (one
  environment per comparison; the scratch probe passes under our sandbox profile), and **#248** (its transport fix is
  a dspy 3.5 behaviour; the truncation idea is a sub-idea of the LM-output row). Counts: 5 covered + 22 no analogue =
  27, every number listed once.
  Limitation: the code-evolution campaign kept no per-seed repaired sources, so the published 0.74 cannot be audited
  for the skip vector, and no rerun is proposed.
  Split: 23 R + 1 parked + 27 S = 51 primary dispositions. Merged 50, open 1 (#262: a gap in our code regardless of
  its upstream state).
- **2026-12-15** — **Exact comparisons at gate thresholds** done: judge-score gate thresholds follow one stated
  score-tie policy (`SCORE_TIE_TOLERANCE` = 1e-12, exact for ties up to 4,000 rows and for real differences while
  n·10^(d+1) ≤ 10^11), so a shuffled tie now passes `no_regression` and the gate-primary synthetic sanity record agrees
  with the gate; closed-loop wins, losses, the aggregate rule and the noise floor compare exact fractions, so a
  one-rep move equal to the tolerance always ties and an integer floor requires strictly more; a noise sidecar is
  used only for the suite, reps and agent model it measured, with a positive integer `runs` its flips are recoverable
  from, and only over the gated task ids, otherwise the legacy gate runs with a recorded reason; per-task tolerances
  applied at reps > 1 now add a warning reason while the units redesign stays parked.

- **2026-12-15** — stable mined split (upstream NousResearch/hermes-agent-self-evolution#245's idea, rebuilt) **done**.
  A grouped row's split is now a pure function of its group key, the seed and the ratios, so a conversation no longer
  moves when other conversations are added or filtered out, and the cut no longer keeps large conversations out of
  the holdout. A prompt whose copies fall on both sides of the split is dropped instead of switching sides through
  dedup, and the tool path stops on an empty mined val instead of letting GEPA select on train. Each mined directory
  keeps `mined_split.json` (prompt digests only, locked while saving); a rebuild that would move a recorded prompt
  across the holdout boundary, an unreadable or incompatible record, or the first mined build over a saved mined
  split stops before anything is written until `--accept-split-drift`. Not taken: upstream's per-partition rankers
  and its fixed 50/25/25 split. Parked: group-level look counting (`rebuild_drift.holdout_kept` is the continuity
  signal meanwhile).
- **2026-12-15** — deploy-target drift check (upstream NousResearch/hermes-agent-self-evolution#265's idea, baseline side)
  **done**. Four defects: a `--create-pr` whose base had advanced mid-run silently reverted the upstream edit; the
  tool PR copied a canonical re-serialised manifest, so every PR dropped keys it omits (`annotations`, a top-level
  `server`) and reverted neighbour edits; a Hermes `*_SCHEMA` `--apply` spliced at read-time offsets with no parse
  guard, so a line added above the schema mid-run corrupted the file; and every `--apply` writer overwrote edits
  made since the read. Each writer now hashes its scored unit when the run reads it and checks it again just before
  writing: the whole SKILL.md for skills, the selector surface (sorted name and description of every tool) for tools,
  the live section for prompt sections, and the gated base file for code. `--create-pr` checks the same unit on
  `origin/<base>`'s checkout form and builds the PR file from it, so the tool PR is the base manifest with only the
  target description spliced in. A changed target writes nothing; the decision stays `deploy`, `deploy_target`
  records `refused`, the run artifacts are kept, the CLI exits 4 and the orchestrator fails the phase. `--apply` and
  `--create-pr` are mutually exclusive for skills and tools; Hermes deploys hold the validator's lock. Code
  evolution was only half affected (git's checkout safety already blocked the revert); its PR outcome and base check
  are now recorded in `gate_decision.json`, written once after the PR step. Best-effort drift detection, not a
  compare-and-swap: an edit inside the millisecond read-to-replace window is still lost. Left out: multi-file PRs for
  Hermes `*_SCHEMA` tools (skipped with `pr_unsupported_source`), a section-scoped prompt PR, `create_pr` leaving the
  checkout on the PR branch, and other PR failures still exiting 0 (**done**, see the next entry).
- **2026-12-15** — `--create-pr` isolation and failed-PR exit **done**. Two defects: `create_pr` switched the user's
  checkout to the PR branch, committed there and left it behind (a dirty tree was refused to limit the damage), and
  every PR failure after the gate still exited 0, so a pipeline saw success with no PR. The commit is now built in a
  detached temporary worktree at the pinned `origin/<base>` sha, populated with `--no-checkout` plus `reset --hard`
  so no checkout hook runs and the user's sparse checkout is overridden for that worktree only. The target is written
  as a fresh file through directory fds, the mode comes from the base tree entry (so a script keeps its exec bit),
  and the commit is verified (one parent, exactly one path, the rendered blob, the mode) before its sha is pushed;
  a hook that stages or re-modes anything fails the PR before the push. `create_pr` and `WorktreeEnv.destroy` never
  run a repo-wide `git worktree prune`, because it would also drop the user's own worktrees on an unmounted volume;
  cleanup removes only the `evolve_pr_*/wt` entry the run made. The guarantee is precise: `create_pr` changes no ref,
  index or checkout state other than `refs/remotes/origin/<base>` and `FETCH_HEAD`, `refs/remotes/origin/<branch>`
  for the branch it pushes, and its own transient worktree entry, and `gh pr create` runs with
  `GIT_OPTIONAL_LOCKS=0`; hooks, filters, signing programs and credential helpers still run with the user's
  privileges, so a before-and-after fingerprint of HEAD, the current branch, the index, local branches and the stash
  warns when one changed. The dirty-tree check is gone and `--pr-allow-dirty` is deprecated with no effect. A failed
  PR that `create_pr` returns exits 5 on the skill, tool and code CLIs, keeps `decision: deploy` and the run
  artifacts, records an `error` check, and reports `pushed` as `yes`, `no` or `unknown` (settled by `ls-remote`);
  the panel prints the `gh pr create` command to open the PR by hand only when the branch was or may have been
  pushed, and otherwise says nothing was pushed. An exception raised by or around `create_pr` is recorded the same
  way and re-raised (exit 1). The orchestrator marks the phase `failed`, lists it under `pr_not_opened`, and
  `--resume` does not re-run it. A PR skipped for a non-drift reason (not git-backed, `pr_unsupported_source`, a
  deferred prompt-section PR) still exits 0; a `base_changed` skip exits 4. Left out: narrowing `prune_orphan_worktrees`, which still runs a repo-wide prune at the start of a campaign or monitor attempt, and a
  `--retry-pr` flag (the PR is retried by hand from the run dir).
- **2026-12-15** — small hardening batch (upstream NousResearch/hermes-agent-self-evolution#262, #242, #252, #243, #275
  and #269's ideas, rebuilt) **done**. Six defects. o-series and gpt-5+ models reject a custom `temperature` and need a
  larger token budget, so a Hermes default of that family could not run the judge, dataset or relevance roles:
  `reasoning_safe_lm_kwargs` now drops `temperature` and raises a passed `max_tokens` to 16000 for them (exempting
  `gpt-5-chat*` and Azure's `gpt-35*`), `instantiate_lm` applies it on both branches and every other `dspy.LM` site
  passes through it (pinned by a structural test); the session-mining relevance LMs build through `instantiate_lm`, so
  the Codex and Nous factories apply there. Hermes stores structured content as a `\x00json:` envelope that was mined
  as raw text: the readers and the runner now decode it, and a user turn carrying an image, another non-text part or a
  malformed envelope becomes an empty turn (a boundary, not a prompt) instead of being dropped. A cost-ceiling trip
  after the search lost the candidate; the skill, tool and prompt CLIs now write this run's candidate (new credentials
  redacted for skills and tools) and record `candidate_preserved` and `candidate_sha256`, while an unchanged candidate
  or a trip inside GEPA records false and writes nothing, and a save that fails or raises is logged and keeps the abort
  with `candidate_preserved: false`. The importer's `--model` defaults to the judge role from the Hermes config,
  resolved once, inside scoring, after mining finds messages, and prints the model and its source. Duplicate JSON keys
  are rejected, with file and line, in suite JSONL, the noise sidecar, golden JSONL, pre-split dataset directories and
  run-spec YAML. Tasks are rejected when, in the active mode, `expected_tools` overlaps `forbidden_tools` (tool mode)
  or a forbidden command substring matches a required one (convention mode). Not taken: runtime temperature retry;
  factory routing for the judge, dataset and proposer roles; tool-manifest and `_evolution_metadata.json` duplicate
  keys.

- **2026-12-15** — agent-run attribution and cache-aware agent cost (upstream NousResearch/hermes-agent-self-evolution#278
  and NousResearch/hermes-agent-self-evolution#279, rebuilt) **done**. Two defects: Hermes runs were scored on the
  most recently started session row, which for a delegating run is the delegate, so the parent's calls, answer and
  spend were lost (tool calls `['search_files']` instead of `['delegate_task']`, cost $0.000195 against a lineage
  total of $0.001350) and a compacted run counted its preserved tail twice; and agent cost was cache-blind and
  main-loop-only (Claude `usage` is the main loop's, so computed cost was 8.9x under in the probe, and cache tokens
  were never priced). Both runners now separate the agent's own top-level calls from nested delegate or subagent
  calls: nested calls count only as negative evidence (forbidden tools, convention forbidden commands), so a
  delegate's forbidden call still fails the task while expected tools, wrapper adherence, routing and patch/edit
  evidence read the agent's own calls. The Hermes runner reads the root session, its continuations and its delegates;
  the Claude runner reads `parent_tool_use_id` and prices the last result's `modelUsage` per model. Cost is
  cache-aware, summed over every delegate and billed model, and a partly priced run adds its known dollars and
  counts as uncaptured. Counters and reported dollars are validated at parse time, so a string counter no longer
  raises, a boolean no longer prices as a token, and an infinite reported cost is ignored. Left out: a subagent's own
  subagents are not forwarded by `claude -p`; work after the last result is unmetered; 1h cache writes are priced at
  the 5m rate (a lower bound); the cross-arm model comparison is a separate row.

- **2026-12-15** — **Code gates must see every test's outcome** (#273, #276, #290) done. Both code gates now read a
  run-root pytest plugin's per-node outcomes instead of the exit code plus parsed prose, so a skipped, xfailed,
  deselected, unreported or vanished test is never a pass. Repros closed against the real gates: a repair that makes the
  bug test `pytest.skip` (was `correct` through the oracle gate and `deploy=True` through the product gate), an
  inherited `-rs` hiding `FAILED` lines, an inherited `-x` stopping both floor arms at a pre-existing failure, and a
  benchmark-hook pipeline whose failing stage was masked by the last stage's exit code (the hook now runs under
  `bash -o pipefail`). New findings from review: a candidate calling `os._exit(0)` or `pytest.exit(..., returncode=0)`
  ended the run with status 0 and read as `correct`/`deploy`, and any evidence produced in-process is forgeable by tool
  code that patches pytest's report machinery; the plugin, the forced `--maxfail=0`, the source check by read
  comparison and the tampering screen close the first and narrow the second. The oracle gate's legacy (SWE-bench)
  failure-set branch is selected by an explicitly passed `oracle_failures`, not by a non-empty pass-to-pass set, so a
  SWE-bench instance with empty PASS_TO_PASS keeps its earlier behaviour. A skip the unrepaired run also had does not
  block a repair round; a path target still needs at least one passed test. The bug-test population at harvest is now
  oracle-observed passes only (`parent_failures - fix_failures` no longer admits a test the oracle skips), and the
  held-out split also runs on base. Floors compare full outcome sets, allowing roster growth and symmetric repo
  filtering; campaign ledgers refuse a schema mismatch. Builds on the **Authoritative failure sets** entry (2026-08-31),
  which made an unanswerable run non-passing; this makes a run that answered for fewer tests non-passing too.
  Limitation: the published 0.74 and the SWE-bench 0.43 are unaudited for these vectors, since no per-seed repaired
  sources were kept, and no rerun is proposed. Out of scope: the SWE-bench repair loop's skip residual, and obfuscated
  tampering that evades the screen.

- **2026-12-15** — **Truncated or unverified LM output is never used silently** (#247, #251, #260, #261, #266, #268,
  #272) done. Every in-process LM response is classified `complete`, `truncated` or `unknown` from its finish reason
  (chat) or status (Responses API), cache hits included, and a role scope decides what an incomplete reply costs:
  reflection skips the proposal, a task or judge reply leaves the example unscored, dataset generation and relevance
  scoring stop or drop the candidate, and the memory-save judge abstains the rep. Hazards closed: a truncated
  reflection fragment was admitted as a candidate (in compression mode, as a successful shrink); a truncated
  `gpt-5*` reasoning-model call raised `KeyError('max_tokens')` inside dspy after three billed retries the ledger never
  saw, so it was invisible to `--max-cost-usd` (the dspy check is neutralised behind an import-time seam check); a
  Responses-API reply with `status="incomplete"` was scored as whole; usage counters were coerced, so a missing,
  negative or boolean count flowed into sums (it is now `malformed_usage`, adding $0 without being priced and never aborting); and a
  closed-loop task whose baseline and evolved arms ran on different agent models was compared as if they matched (it
  now abstains both arms, in the decision, the regression guard and the A/A probe). `gate_decision.json` gains
  `lm_integrity`, `reflection_proposals` and `reflection_incomplete`, and `run_inputs` records
  `reflection_max_tokens`. Served-model mismatch is recorded and warned once at remote endpoints, never an abort.
  Out of scope: Anthropic and Bedrock stop reasons litellm does not map (`pause_turn`,
  `model_context_window_exceeded`) arrive as plain `stop` and are invisible, as is a missing `finish_reason`, which
  litellm defaults to `stop`; there is no `--reflection-max-tokens` flag; the Tier 4 repair LM keeps its own cap,
  observed in `lm_integrity.by_role.unscoped` rather than recorded in `run_inputs`.
- **2026-12-15** — provider factory bypass **fixed**. The eleven raw `dspy.LM` sites (judge, dataset generation ×2, tool judge, memory-save judge, six repair proposers) build through `instantiate_lm`, so Codex and Nous Portal resolutions keep their endpoint and credentials for every role; the proposer paths share `build_proposer_lm`, which checks the unpriced policy before building, after the ledger reset; `CodexLM` passes each role's `request_timeout` as the HTTP timeout; an AST guard fails on any LM built or litellm entry point called outside the seam and pins every call's role contract. Out of scope and documented: no output cap reaches the Codex backend, and dspy's cache is shared across accounts and endpoints.

## Action items (open)

Disposition lens: against our diverged tree, these are "rebuild the idea/mechanism
ourselves," never "merge the PR" — we do not apply upstream diffs. Our-code anchors point at where the change would land.

| # | What | Why we'd benefit | Our-code anchor | Disposition | Status |
|---|---|---|---|---|---|
| #132 | **Parameter-description evolution** — AST reader/writer for `parameters.properties.{name}.description`; dot-labeled `[[tool.param]]` GEPA targets | A genuinely missing evolution axis. We have the constraint stub but no evolver touches param descriptions. | `evolution/core/constraints.py:112` (`max_param_desc_size` stub), `evolution/tools/tool_source.py` (treats `input_schema` read-only), `tool_module.py` | **Investigated → NULL** (axis saturated — param-description text doesn't move agent value-selection; see review log, 2026-06-28) | ✅ |
| #102 (+ #26) | Skill importer reads Hermes **`state.db`** (SQLite) + filters machine-generated user messages; #26 adds a 3-stage relevance filter (LLM keyword expansion + full-corpus scan) | Our skill importer reads stale `~/.hermes/sessions/*.json`; our own validation path proves `state.db` is canonical. The skill path lags the tool path on data quality + recall. | `evolution/core/external_importers.py` (`HermesSessionImporter`, `RelevanceFilter`); cf. `evolution/validation/hermes_runner.py` (`parse_session_from_db`) | **DONE** — `iter_hermes_sessions` now reads `state.db`, falling back to the JSON files only when `state.db` is absent; both skill + tool paths fixed (importer 0 → real pairs). #26 recall improvement deferred. | ✅ |
| #134 | Graduated / class-aware skill-size cap (soft target + hard ceiling + ramp) | Premise was a **pre-cap length-penalty cliff** in fitness that docks under-cap skills — but on our fork that penalty is dead code (no caller passes the size it needs, so it is always 0.0). Length pressure is handled deliberately by the proposer's length budget + two hard deploy ceilings. | `evolution/core/fitness.py` (the dead `length_penalty`), `evolution/core/constraints.py` (`_check_size`, `effective_absolute_char_ceiling`) | **Investigated → not applicable** (dead-code premise; removed the vestigial penalty rather than build the ramp; see review log, 2026-06-28) | ✅ |
| #106 | `.github/dependabot.yml` + `.pre-commit-config.yaml` | Missing infra hygiene; we have neither. | `.github/`, repo root; reconcile with `.github/workflows/tests.yml` (py3.10–3.13 matrix) | **DONE** — added `dependabot.yml` (uv + github-actions) + `.pre-commit-config.yaml` (hygiene hooks); ruff **linter** later adopted as a follow-up (see review log, 2026-06-28); ruff-format + gitleaks (#107) deferred | ✅ |
| #133 | Cross-phase orchestrator + unified `evolve_all` CLI — **shape only** (dependency-ordered phases, fault isolation, JSONL run history) | We had no unified driver sequencing skills→tools→prompts→code; only per-subsystem. | `evolution/orchestrator/` (new); borrows upstream's shape, keeps our gated evolvers + propose-only boundary | **DONE** — built native `python -m evolution.orchestrator` (subprocess-isolated phases, gate-grounded verdicts, JSONL history); rejected upstream's in-process coupling + bundled cruft + auto-scheduler | ✅ |
| #127 | Broad-benchmark-regression-as-a-gate, applied to the **skill** path | We have the regression-floor/oracle analogue for **code** only. | `evolution/code/gate.py` (the code analogue); skill deploy gate in `evolution/skills/evolve_skill.py` | **Investigated → already covered** (the broad-benchmark gate is the `--benchmark-cmd` hook, symmetric with the code evolver's full-suite tier via the shared `run_benchmark_hook`; code's automatic `tests/tools` floor has no cheap analogue for scoped skill artifacts — see review log, 2026-06-28) | ✅ |
| #85 | Claude Code **subscription** backend — FastAPI OpenAI-compatible shim over `claude-agent-sdk` | A new capability: our OAuth backends cover OpenAI-Codex + Nous, not Claude-subscription. Plugs in as `provider: custom` + `base_url`, no code-layer change → cheaper evolution. | `evolution/core/hermes_provider.py` (`resolve_default_lm`); standalone `scripts/` proxy | **Investigated → SKIP (ToS-prohibited)** — re-exposing Pro/Max subscription OAuth via an OpenAI shim / the Agent SDK violates Anthropic's Consumer Terms (clarified 2026-02-19/20) and is server-side-blocked since 2026-01-09; the sanctioned `claude -p` + `CLAUDE_CODE_OAUTH_TOKEN` backend is already present, but it doesn't give cheap subscription inference for the GEPA roles (see review log, 2026-06-28) | ✅ |
| #142 (partial) | **Symlink-aware skill resolver** — `find_skill` traversal follows symlinked skill directories | `Path.rglob("SKILL.md")` doesn't descend into symlinked dirs on Python <3.13; a Hermes layout that symlinks user-installed skills into the framework tree would silently resolve "not found." Real latent bug in a path we own. | `evolution/core/skill_sources.py` (`HermesSkillSource`, was 3 `rglob("SKILL.md")` sites) | **DONE** — replaced the three `rglob` sites with one cycle-safe `_iter_skill_files` helper (`os.walk(followlinks=True)` + `(st_dev, st_ino)` visited-set + sorted deterministic order); only `HermesSkillSource` touched (flat ClaudeCode/LocalDir sources already follow symlinks via `is_file()`). 9 new symlink tests, full non-slow suite green (1763) — see review log, 2026-07-06 | ✅ |
| #149 (+ #26) | **Rank importer pre-filter candidates by relevance** before the LLM-scoring cap — graded score replacing the boolean predicate, strongest-first ordering | `RelevanceFilter` qualifies candidates with a boolean predicate and then truncates at `max_examples * 3` in source-then-import order, so the strongest matches past the cap never reach the LLM scorer. The scoring loop's early break means order decides the output set on every run, not only on overflow. Closes the #26 recall follow-up. | `evolution/core/external_importers.py` (`_is_relevant_to_skill`, `RelevanceFilter.filter_and_score`) | **DONE** — `_relevance_score` returns a tiered tuple `(name_match, name_words, keyword_overlap)`; `_is_relevant_to_skill` is now `any(...)` over it, so the qualifying set is unchanged; candidates sort strongest-first (stable, ties keep import order) ahead of both caps — see review log, 2026-08-31 | ✅ |
| #162 (partial) | **Confine code-evolution test execution** and record the containment posture | `WorktreeEnv.run_test` executes pytest against an LLM-modified worktree through a bare subprocess, while the agent runner refuses to run unconfined at all — an asymmetry in our own doctrine. The adversarial gaming harness runs through the same path. | `evolution/code/worktree.py` (`run_test`), `evolution/validation/claude_runner.py` (the existing profile), `evolution/code/gate.py` (failure parsing) | **DONE** — shared `evolution/core/sandbox.py` (profile + availability + `wrap_argv`); `run_test` confines writes to the run root, records the posture in `repair_trace.json`, and raises rather than returning a non-pytest exit code from a confined run; `--require-sandbox` on all three LLM-loop entry points — see review log, 2026-08-31 | ✅ |
| #162 (partial), #136 | **Minimum detectable effect** as a gate-adjacent diagnostic | A gate can certify a win, or enforce a regression floor, without ever stating that its sample size could not detect the effect it claims to police. Absorbs the parked exact-test item. | `evolution/core/stats.py` (currently `paired_bootstrap` only) | **DONE (continuous only)** — `min_detectable_effect_paired` in `stats.py`, surfaced as `power_diagnostics.json` beside the decision; α and sidedness derived from the bootstrap's own confidence, the figure labelled a lower bound (verified against exact noncentral t). The paired-binary companion was written and **withdrawn** — it violated `|p01-p10| <= p01+p10` across our whole operating range; it needs the Connor form and real pass/fail counts. Exact paired tests still deferred — see review log, 2026-08-31 | ✅ |
| #154, #179 | **Importer and dataset-builder hardening** — malformed JSON raises our own error; non-UTF8 session files are skipped instead of crashing the importer | Two sites extract a JSON substring and then parse it unguarded, so a bracketed-but-malformed payload escapes as a raw decode error. Separately, `UnicodeDecodeError` is uncaught where legacy session files and the Claude Code history log are decoded — and the history log is the likelier of the two to be mixed-encoding. | `evolution/core/dataset_builder.py`, `evolution/core/external_importers.py` | **DONE** — both extract-then-parse sites route through shared guarded helpers that also check element shape; both decode sites widened (`UnicodeDecodeError` on the legacy read, `errors="replace"` on the history log, where decoding happens during iteration outside the per-line guard); no new dependency — see review log, 2026-08-31 | ✅ |
| — (found in review) | **Authoritative failure sets** — a pytest run that could not answer must not be scored as "nothing failed" | `failing_tests` discarded the exit code, and the failure parser returns an empty set on unrecognised output, so a timed-out, killed or uncollectable run certified a wrong repair as `correct` through the oracle gate. Demonstrated against the real gate. | `evolution/code/worktree.py` (`failing_tests`), `evolution/code/harvest.py` (`_failures`), `evolution/code/gate.py` (the parser) | **DONE** — the seam refuses a run that produced **no failure evidence and no authoritative exit**; the same guard added to both regression floors and the held-out check; `harvest._failures` delegates instead of re-parsing; a distinct error type keeps the ledger honest, and an inconclusive run while scoring counts as a failed seed rather than a dropped organism — see review log, 2026-08-31 | ✅ |
| #174 (partial) | **MIPROv2 fallback receives the held-out valset** | The fallback optimizer compiles without `valset` while the primary path passes it, so a fallback run loses its held-out set for internal candidate selection. Narrow: deploy integrity is unaffected, since the deploy gate runs its own held-out behavioral validation downstream. | `evolution/skills/evolve_skill.py` (`_default_mipro_runner`) | **DONE** — the fallback receives the held-out split, with `valset or None` so an empty split keeps the optimizer's internal behaviour rather than crashing the path that exists to survive a GEPA failure. `num_trials` stays excluded (mutually exclusive with the `auto` preset) — see review log, 2026-08-31 | ✅ |
| #184 (+ #147, #209) | **Reject a skill candidate identical to the baseline** before any gate scores it | An unchanged body has zero growth, so the synthetic gate reduces to `mean >= 0` / non-inferiority, which a zero delta passes; the behavioral gate decides only in `weak_signal`. Reproduced: verbatim, whitespace-padded and frontmatter-mimicking copies each recorded `deploy`. Reverses the 2026-07-06 #147 skip. | `evolution/skills/evolve_skill.py` (post-GEPA, before `validate_static`) | **DONE** — `_is_unchanged_candidate` compares the reassembled deploy file with the baseline put through the same reassembly; a match writes `reason: unchanged_candidate` and returns before static checks, holdout scoring and any closed-loop run when no compiled floor exists; with a floor, the unchanged candidate is vetoed at the fallback decision instead so the floor can still deploy — see review log, 2026-11-30 | ✅ |
| #184 (follow-up) | **Same check for the tools and prompt-section evolvers** | Neither compares the candidate to the baseline; the prompt gate's `decide()` passes on `n_losses == 0`, so an identical section likely deploys after a full closed-loop run. The prompt path needs a decision about the `--compile-floor` fallback when the evolved text is unchanged. | `evolution/tools/evolve_tool.py`, `evolution/prompts/evolve_prompt_section.py` (`evolved_text`) | **DONE** — `quality_gate.text_unchanged` (edge-whitespace equality); the tool path returns early after its static checks; the prompt path returns early when no floor exists and otherwise vetoes the section at the floor fallback; shared `--apply`/`--patch` notices — see review log, 2026-11-30 | ✅ |
| #211 | **Group-aware split for mined data** — whole sessions go to one split | Mined turns from one conversation land in train and holdout (simulated: 8/12 sessions straddled the boundary); inflates holdout and narrows the bootstrap interval. Both skill and tool mining paths. | `evolution/core/dataset_builder.py` (`EvalExample`, `split_examples`), `evolution/core/external_importers.py` (`filter_and_score`), `evolution/tools/session_mining.py` | **DONE** — `split_group` set by both miners via `mined_split_group`; `split_examples` assigns whole groups by cumulative rows (ungrouped splits proved unchanged); `dataset.split_groups` + a few-sessions warning; residuals (a)–(f) recorded — see review log, 2026-11-30 | ✅ |
| #206 (+ #205) | **Relevance-scoring and test-case JSON hardening** | String `"false"` admitted as relevant; a stray `{` discards valid JSON; non-string `correct_tool` crashes tool mining; greedy `[…]` match, `test_cases` wrapper and one `null` item each abort synthetic generation after its expensive call. | `evolution/core/external_importers.py` (`parse_scoring_json`, `_validate_eval_example`), `evolution/tools/session_mining.py`, `evolution/core/dataset_builder.py` (`_extract_json_list` / `_extract_json_object`) | **DONE** — one bounded top-level `raw_decode` scanner behind the extractors and `parse_scoring_json`; strict `relevant` flag read first on both scorer paths; a missing or wrong-typed rubric / `correct_tool` is counted as malformed (an empty skill rubric stays an uncounted drop), optional fields default; generation skips bad items and rows with a logged count and unwraps only its own key — see review log, 2026-11-30 | ✅ |
| #206 (follow-up) | **Memory-guidance row parser** — scan + row-schema validation | `_parse_memory_task_row` still uses a greedy brace regex, and accepts rows whose fields later fail in `Task` (e.g. `expected_tools: 123`). Half-fixing the extraction without the schema would mislead. | `evolution/core/dataset_builder.py` (`_parse_memory_task_row`, `build_memory_guidance_dataset`) | **DONE** — the task loader rejects malformed rows with the file and line; the builder parses with the shared scanner and keeps only rows that pass the loader and their category's exact shape — see review log, 2026-12-06 | ✅ |
| #201 | **Deletion report** — commands and paragraphs the candidate dropped | Shrinking candidates deploy on the judge mean alone in the `healthy` band; a reviewer should see what was removed. Verdict-neutral by design — a retention floor would fight legitimate compression and is gameable. | `evolution/core/dossier.py`, `gate_decision.json` (+ `TestGrowthGateDecisionSchema`) | **DONE** (skill path, observability only) — `evolution/core/deletion_report.py`; `gate_decision.json` `deletion_report`, console line, `--create-pr` body, dossier; the hazard stays open pending #202 — see review log, 2026-12-01 | ✅ |
| — (#201 follow-up) | **Deletion report on the tool path** | Tool descriptions have no length limit, and in `healthy` a shrinking tool candidate also deploys on the judge mean alone. The module is artifact-agnostic. | `evolution/tools/evolve_tool.py` (gate path), `pr_automation`, dossier call | **DONE** — the tool evolver records the report on every main-path decision, comparing the description sentence by sentence — see review log, 2026-12-05 | ✅ |
| #202 (idea) | **Lesion-labelled guard tasks, re-run on every candidate** | Closes the deletion gap behaviorally: tasks that fail when a passage is lesioned out are re-run on each candidate, even in `healthy`, and veto on regression. Costs k tasks, not the suite. | `evolution/validation/suite_discrimination.py` (`classify_task`), `evolution/validation/task.py`, skill deploy gate | **DONE** (core, skill path; opt-in at first, on by default since 2026-12-05) — `--closed-loop-regression-guard`: unanimity veto over the full suite at R reps, every band; lesion labelling deferred to the pilot — see review log, 2026-12-01 | ✅ |
| — (#202 follow-up) | **Regression-guard pilot** | The guard is built but unmeasured: what does a legitimate compression cost in false vetoes, and does a gutted candidate get caught, on a real skill and agent? Run through the shipped flag on the saved codebase-summary assets: intact A/A, a gutted candidate, a legitimate compression (~$30, owner-approved spend). Do the frontmatter fix below first. | `--closed-loop-regression-guard`, main checkout `spikes/codebase_summary_coupling/` | **DONE** — 4/4 arms as pre-registered (no-op ×2 and compression: no veto; gutted: 5/5 guards vetoed), 120 Sonnet runs, $10.69; lesion labelling parked as a result — see review log, 2026-12-03 | ✅ |
| — (#202 follow-up) | **Skill closed-loop installs the body without frontmatter** | `SkillFileInstaller.install` writes the candidate *body* as SKILL.md, so Claude Code falls back to the directory name and the body's first line as the description; skill closed-loop runs measure a degraded trigger, not production behaviour (Hermes untested). Same for baseline and candidate, so gates stay internally consistent. Changes every skill closed-loop run, so it lands on its own. | `evolution/validation/artifact_installer.py` (`SkillFileInstaller`), `evolution/skills/evolve_skill.py` (cache + guard bodies) | **DONE** — the skill cache's writer installs `reassemble_skill(frontmatter, body)` (the deploy form) with the run's frontmatter snapshot; `run_inputs.closed_loop_artifact_format: "whole_file"` marks new runs — see review log, 2026-12-03 | ✅ |
| — (found under the frontmatter fix) | **Frontmatter split on any `---`** | `split_frontmatter`/`load_skill` split on the first two `---` anywhere in the file, so a quoted `---` inside a YAML value mis-parses the frontmatter. Shared by deploy and closed-loop alike, so it doesn't make them diverge, but it can corrupt a skill's metadata on reassembly. | `evolution/skills/skill_module.py` (`split_frontmatter`) | **DONE** — a header is a first line of `---` and the next line of `---`; `reassemble_skill` no longer strips the evolved body — see review log, 2026-12-04 | ✅ |
| — (pilot follow-up) | **Regression guard on by default** | The pilot showed the guard vetoes a gutted candidate, passes a no-op and a legitimate compression, and costs ≈ $2.7 per guarded candidate; opt-in left the default path unprotected. | `evolution/skills/evolve_skill.py` (flag, `evolve()`), `evolution/core/run_inputs.py` | **DONE** — on whenever `--closed-loop-during-evolution` is given; `--no-closed-loop-regression-guard` opts out, recorded as `run_inputs.regression_guard: false` — see review log, 2026-12-05 | ✅ |
| — (#202 follow-up) | **Regression guard on the tool path** | Same healthy-band hazard and the same net-gain closed-loop rule in `evolve_tool`. | `evolution/tools/evolve_tool.py` | **DONE** — on by default with a closed-loop suite, same unanimity rule; each arm is spliced into the live Hermes tool file — see review log, 2026-12-06 | ✅ |
| #207 | **Skill-routing headroom probe** | Discovery is non-inferable (the description is the only signal), so it may couple where other axes saturated. | `evolution/validation/claude_runner.py` (`--plugin-dir`), `evolution/validation/report.py` (new `skill_select` scorer) | **Investigated → don't build a description evolver** — routing headroom is triggering, not selection; richer target descriptions moved correct routing +0.10 [+0.025, +0.175] (INCONCLUSIVE) while one policy sentence moved it +0.46 [+0.35, +0.58]; follow-up row below — see review log, 2026-12-07 | ✅ |
| — (#207 follow-up) | **Skill-use policy as a prompt-section target** | One appended system-prompt sentence raised Sonnet's correct skill routing from 0.48 to 0.94 (6% false triggers on unrelated requests); skill descriptions barely moved it. That is a prompt-section lever, which the Claude `CLAUDE.md` backend already evolves. | `evolution/prompts/` (Claude backend), a routing suite from `spikes/skill_routing_probe/` | **IN PROGRESS** — instrument complete ($0): verdict, catalog/tools, feedback, stub abstention, pinned split, routing summary, ceiling and the committed routing suite; the paid run remains — see review log, 2026-12-08 (parts 1 and 2) | open |
| — (DSPy pin) | **Keep dspy/gepa bumps manual**; record the migration map | A 3.4 bump passes CI while cost metering silently stops; 3.5 also disables OAuth refresh and changes the prompt format. | `.github/dependabot.yml` (`ignore`), `pyproject.toml`, `evolution/core/hermes_provider.py` (`instantiate_lm`) | **DONE** — Dependabot version updates ignore dspy from 3.3 and every gepa version; the breakages and the migration checklist are in `docs/dependencies.md`; the migration is its own row — see review log, 2026-11-30 | ✅ |
| — (DSPy migration) | **Bump dspy past 3.2 as a planned migration** (3.4 first; 3.5 adds the OAuth rewrite and the adapter decision) | Upstream fixes and newer GEPA land on 3.4/3.5; staying on 3.2 forgoes them. The checklist in `docs/dependencies.md` lists what breaks silently. | `evolution/core/hermes_provider.py` (`instantiate_lm`), direct `dspy.LM(` sites, `evolution/core/codex_lm.py` / `nous_lm.py`, `pyproject.toml` + `uv.lock`, `.github/dependabot.yml` floor | **REBUILD (migration)** | open |
| #211 (follow-up) | **Exact-prompt dedup of mined examples** — duplicate-example leakage | An identical prompt mined from two sessions, or from two sources, gets two `split_group` keys and can land in train and holdout. Union-find over session + prompt was rejected: a generic repeated prompt would chain many sessions into one group. | `evolution/core/external_importers.py` (`filter_and_score`), `evolution/tools/session_mining.py` | **DONE** — both miners keep one copy per prompt before the split (the tool miner drops a prompt mined with two tools); `dataset.cross_split_duplicate_prompts` audits every dataset — see review log, 2026-12-04 | ✅ |
| #211 (follow-up) | **Session-level (cluster) bootstrap** | `paired_bootstrap` resamples holdout rows as independent; grouped mined holdouts are correlated within a session, so the interval is too narrow. The few-sessions warning surfaces it but does not change the decision. | `evolution/core/stats.py` (`paired_bootstrap`), both deploy gates | **DONE** — grouped holdouts resample sessions; below 15 sessions there is no interval and the interval rules reject — see review log, 2026-12-06 | ✅ |
| — (#218) | **Fail-closed holdout scoring** — a holdout that could not be scored must not read as a pass or a zero-delta | A skipped or failed holdout evaluation can otherwise reach the gate as an empty or neutral result and certify a deploy on no evidence. | `evolution/core/holdout_eval.py` (new), `evolve_skill.py` / `evolve_tool.py` holdout helpers, `saturation_check.py` | **DONE** — holdout rows that could not be scored now abort skill and tool runs with reason holdout_incomplete (any unscored row, including unparseable replies and a short executor result); band re-evaluation records failures per candidate; the prompt-section pre-flight is unchanged — see review log, 2026-12-13 | ✅ |
| — (#216, #220) | **Session-importer hygiene (state.db boundary, secret coverage, test isolation)** | Importers and their tests must not read the real `~/.hermes`; `state.db` access needs a clear boundary; the secret patterns used on mined sessions need coverage; CI should run the suite against an isolated home. | `evolution/core/external_importers.py` (`iter_hermes_sessions`, `SECRET_PATTERNS`), test fixtures, `.github/workflows/tests.yml` | **DONE** — a present but unusable `state.db` (unreadable, locked, malformed or empty) yields no sessions and one warning naming the cause instead of stale legacy files; the read-only URI uses `as_uri()`; `SECRET_PATTERNS` covers `gh[pousr]_`, `github_pat_`, Slack `xox?` tokens, any `PRIVATE KEY` header and `(Proxy-)Authorization: Bearer|Basic|Token|Digest`, with left boundaries on token prefixes; tests pin `HOME`/`SESSION_DIR`/`STATE_DB` and CI runs pytest under a runner-temp `HOME` — see review log, 2026-12-13 | ✅ |
| — (#220) | **Hermes home resolution shared by session mining and the LM provider** | Session mining and the provider each decide where the Hermes home is, and they disagree: the provider takes a `hermes_home` parameter defaulting to `~/.hermes`, the importer hardcodes `~/.hermes`, and neither follows `HERMES_HOME` or Hermes's active profile. One resolver keeps them from drifting (and keeps tests isolatable). | `evolution/core/hermes_home.py` (new), `evolution/core/external_importers.py` (`HermesSessionImporter.SESSION_DIR` / `STATE_DB`, `_load_skill_text` default `skills_dir`), `evolution/core/hermes_provider.py` (`resolve_default_lm`, `hermes_home` default), `evolution/validation/hermes_runner.py` | **DONE** — one resolver is shared by the LM provider, both session miners and the closed-loop agent's config copy; `HERMES_HOME` (a root still follows its `active_profile`) comes first, then `active_profile`, then the platform default; a refused profile exits 2; the test suite blocks live LM calls and runs under a decoy home — see review log, 2026-12-13 | ✅ |
| — (#226) | **Closed-loop abstentions fail closed** — a candidate's abstention must not read as a pass | `ClosedLoopValidator` scores a task over its non-abstained reps only (`pass_rate = n_pass / n_scored`) and marks it abstained only when every rep abstained, so a candidate with 1 pass and 4 timeouts scores 1.0 and `decide()` reads `pass`; `compute_win_loss` ties fully abstained tasks, and `evaluate_regression_guard` marks a task `inconclusive` when any candidate rep abstained. A candidate abstention on a task the baseline fully scored should block the deploy with its own reason or re-run once; baseline-side abstention stays inconclusive. | `evolution/validation/validator.py` (`ClosedLoopValidator`, its rep aggregation into `TaskResult.pass_rate`), `evolution/core/regression_guard.py` (`evaluate_regression_guard`), `evolution/validation/report.py` (`compute_win_loss`, `decide`), `evolution/prompts/evolve_prompt_section.py` (deploy decision), the guard blocks in `evolve_skill.py` / `evolve_tool.py` | **DONE** — a closed-loop verdict now stands only when every outcome of the abstained reps agrees (else incomplete, which aborts prompt-section runs with cl_eval_incomplete); a regression-guard veto left open by abstentions aborts skill and tool runs with regression_guard_incomplete; a baseline task that abstained in the pre-flight aborts before the band is acted on and before GEPA/optimization spend (the pre-flight's own spend has already happened); retries stay out of scope until the recorded abstention counts justify them — see review log, 2026-12-14 | ✅ |
| — (#228) | **Hermes session lineage grouping in the split** — a compressed or forked conversation is one group | A compressed conversation or `/branch` fork is N physical sessions and so N split groups, scattering one conversation across train and holdout on both mining paths. Resolve `parent_session_id` to the root (column-existence check, cycle guard, no depth cap, missing parent = root) and key the split group by it. Read, not run; frequency on real `state.db` files is unmeasured. | `evolution/core/external_importers.py` (`_read_hermes_state_db`, `iter_hermes_sessions`, `HermesSessionImporter.extract_messages`), `evolution/core/dataset_builder.py` (`mined_split_group`), `evolution/tools/session_mining.py` | **DONE** — mined Hermes examples are keyed on the session lineage root (compression continuations, forks and delegate children share one split group) on the skill and tool paths; databases without `parent_session_id` and legacy session files keep per-session keys, the latter with one warning; pruned parents and datasets saved earlier stay per-session — see review log, 2026-12-14 | ✅ |
| — (idea from #233) | **Cost ceiling covers every LM path** — an unpriced model must not run unbounded | The USD ceiling records $0 when litellm cannot price a model (`_log_litellm_cost` swallows `completion_cost` failures), so a local or unpriced endpoint is never stopped, and `evolve_code` when run directly (the monitor's `evolution/monitor/attempt.py` already arms one around it) and the standalone closed-loop CLI arm no ceiling. Slice: extend the existing uncaptured counter (`CostLedger._n_cost_uncaptured`, today agent runs only) to the litellm callback path, with a loud warning, a call-count and wall-clock cap on `CostLedger` reusing the existing abort path, and arming the ledger in both. Upstream's endpoint scoping and forced chat mode are 3.5 workarounds and are not taken; revisit with the DSPy migration row. | `evolution/core/lm_timing_callback.py` (`CostLedger`, `_log_litellm_cost`), `evolution/code/evolve_code.py`, `evolution/validation/closed_loop.py` | **DONE** — unpriced calls count as uncaptured (warned once per model) and, under a USD ceiling, a remote unpriced model is refused before spend or aborts after its first call unless `--allow-unpriced-models` (loopback/private/link-local endpoints exempt; wildcard addresses and DNS names are not); the cost guard records each call from its response before it returns, tagged with its run generation (dspy seam pinned); `acall` guarded; Codex/Nous endpoints classified; `evolve_code` and `closed_loop` gained ceilings; the orchestrator requires one on code PR phases; spend telemetry reads the combined total — see review log, 2026-12-14 | ✅ |
| — (#223, #229, #221, #238, #230) | **Small hardening batch (large-skill shrink, golden loader, CI pins, finite bootstrap input, artifact hashes)** — five independent small items | (a) A candidate that shrinks an over-limit baseline but stays above `max_skill_size` (15,000 chars at the time of writing) can never deploy, so make the skill size limit baseline-aware. (b) Structured golden rows raise a raw `TypeError` / `JSONDecodeError` with no file or line, and hand-written golden sets get no related-case linking before the split; report the file and line and link related cases (near-duplicate and diversity sampling not taken). (c) `.github/workflows/tests.yml` runs Node-20 action majors with credentials persisted; pin Node-24 versions and set `persist-credentials: false` (upstream's pip dependabot entry is not taken, ours is uv). (d) `paired_bootstrap` returns NaN on non-finite input and fails closed only by accident; raise `ValueError`. (e) Stamp `baseline_sha256` / `evolved_sha256` into `metrics.json` and `gate_decision.json` so a hand-edited `evolved_skill.md` is detectable before `--apply` (only the prompt-section path stamps one today). Each is its own commit, or split if the owner prefers. | `evolution/core/constraints.py` (`_check_size`, `validate_candidate_static`), `evolution/core/dataset_builder.py` (`GoldenDatasetLoader.load`), `.github/workflows/tests.yml`, `evolution/core/stats.py` (`paired_bootstrap`), `evolution/skills/evolve_skill.py`, `evolution/prompts/evolve_prompt_section.py` | **DONE** — the skill size limit is `max(max_skill_size, baseline length)`, so an over-cap manual can shrink but not grow; the golden loader reports `file:line` (`GoldenCaseError`) and loads `input`/`expected`/`group` rows; the workflow runs `actions/checkout@v7` and `astral-sh/setup-uv@v10.4.2` with `persist-credentials: false`; `paired_bootstrap` raises `ValueError` on non-finite scores; skill and tool `metrics.json` carry `baseline_sha256`/`evolved_sha256` (`metrics.json` only, not `gate_decision.json`); related-case linking deferred — see review log, 2026-12-14 | ✅ |
| — (#231) | **Tool neighbour-loss gate** — a candidate that captures neighbours' rows must not deploy on a pooled mean | The tool deploy gate is a pooled mean, so a candidate that pulls k neighbour rows onto the target tool and wins k target rows deploys; per-row `win_loss` is recorded but never gated, and the judge composite gives partial credit for a wrong tool. Slice: record the parsed `chosen_tool` per holdout row in both arms and report victims and captured rows per neighbour in `gate_decision.json`, report-only first, then calibrate a tolerance with an A/A run before any veto (a stochastic selector would false-veto at upstream's zero tolerance). Read end to end, not run; latent on name-inferable tools, real on novel MCP tools. | `evolution/core/holdout_eval.py` (`score_holdout`), `evolution/tools/tool_judge.py` (`_parse_chosen_tool`), the holdout block in `evolution/tools/evolve_tool.py`, `TestGrowthGateDecisionSchema` | **DONE** — report-only: every growth-gate decision on the tool path writes a neighbor_routing block to gate_decision.json (neighbour rows lost to any tool and to the target, captured, recovered, baseline-correct support, label source) from the existing holdout predictions, with no new LM calls and no decision change; the veto is deferred until a pre-registered A/A probe sets its tolerance and support floor (10 baseline-correct neighbour rows) — see review log, 2026-12-14 | ✅ |
| — (#225) | **Gate never selects on its own holdout** — three independent leaks | (a) The holdout replays across reruns (dspy disk cache plus a fixed split seed, or golden files) and nothing counts the looks; record `holdout_sha256` and a prior-looks count in `gate_decision.json` and the search ledger, advisory and $0. (b) On unpinned prompt-section suites GEPA's valset is the gate's own holdout. (c) `--closed-loop-gate-primary` without `--compile-floor` gates in-sample on the draw that selected the winner. (b) and (c) need an owner decision. Upstream's standalone performance `pair_gate` CLI is not taken, since we have no such surface. | `evolution/skills/evolve_skill.py` (`_dataset_payload`, the gate-cache wiring), `evolution/core/search_telemetry.py`, `evolution/prompts/evolve_prompt_section.py` (the valset line) | **DONE** — prompt-section GEPA selects on the train split for every suite; --closed-loop-gate-primary gates on a fresh, paired, held-out closed-loop draw and records the reps=1 rule's null false-pass rate (the rule change is the next step); every verdict records holdout_looks (digest and earlier-verdict count, warn-only) — see review log, 2026-12-14 | ✅ |
| — (#273, #276, #290) | **Code gates must see every test's outcome** — a skipped, deselected, truncated or never-finished run must not read as a pass. | both code gates take their evidence from the pytest exit code plus parsed terminal prose, so exit 0 means "nothing failed" and the floors compare failure sets only. A test that passed on base and is skipped, xfailed, deselected or uncollected on the repair is invisible. Reproduced against the real gates on a throwaway repo (real pytest): a repair that flips a precondition so the bug test calls `pytest.skip` is `correct` through the oracle gate and `deploy=True` through the product gate; a repo `-rs` option hides the `FAILED` lines of a run that still exits 1; an inherited `-x` stops both floor arms at a pre-existing failure so a new one never runs; a candidate whose bug path calls `os._exit(0)` or `pytest.exit(..., returncode=0)` ends the run with status 0 and reads as passing; an inherited `--co` exits 0 having run nothing. Harvest also admits a bug test the oracle itself skips (`bug_tests = parent_failures - fix_failures`, the fix commit being the oracle). The benchmark hook runs `shell=True`, so a failing pipeline stage is masked by the last stage's exit code (`false \| tee` passes). Tool code that patches pytest's report machinery in-process can forge any in-process evidence; that stays out of reach of every pytest-side check. The SWE-bench path already treats a never-graded id as failing. **Limitation:** the code-evolution campaign kept no per-seed repaired sources, so whether skip-gaming, `os._exit` or any other path touched the published 0.74 (or the SWE-bench 0.43) cannot be checked without a rerun; none is proposed. Deploy-reachable is 14/19 on multi-file fixes and 20/27 on single-file fixes, so the parked co-changed-sources item does not move the headline. | `evolution/code/worktree.py` (`run_test`, `failing_tests`), `evolution/code/gate.py` (`_AUTHORITATIVE_EXITS`, `run_code_gate`, `run_code_oracle_gate`), `evolution/code/repair.py` (`RepairEngine`), `evolution/code/campaign.py` (`run_organism`; the monitor calls it unchanged), `evolution/code/harvest.py`, `evolution/core/quality_gate.py` (`run_benchmark_hook`). | **DONE** — code gates read a run-root pytest plugin's per-node outcomes; a skipped, xfailed, deselected, unreported or vanished test is never a pass; the held-out split also runs on base; floors compare full outcome sets (roster growth allowed, symmetric repo filtering allowed); --maxfail=0 forced, -rfE dropped; source check by read comparison; tampering screen; benchmark hook under bash -o pipefail; campaign ledgers refuse a schema mismatch — see review log, 2026-12-15 | ✅ |
| — (#245) | **Stable split for mined conversations across rebuilds** — a held-out conversation must not move into train, and the split must not be biased against large conversations. | `split_examples` shuffles the surviving groups and cuts by cumulative row count, so a conversation's split depends on which other conversations survived. Every `--eval-source sessiondb` run rebuilds and overwrites the saved split, and a synthetic skill run overwrites the same `datasets/skills/<name>/` files with no record of what they hold. Reproduced: dropping 25% of groups moved 64.0% of survivors, with 13.0% going holdout to train; adding 10% new groups moved 35.6%. The holdout-look ledger keys on a digest of the holdout rows, so a reshuffled holdout is a new digest and prior looks reset to 0, and `cross_split_warning` compares one dataset only. Also found: the cut is tested before a group is placed, so a group larger than the rows left can never be held out (a session holding 40% of 50 rows: mean holdout 12.5 rows against a 17.9 target); the tool miner has no empty-validation guard, and in dspy 3.2 `GEPA.compile` fills an empty valset from the trainset, so selection silently runs on train; a prompt kept by exact-prompt dedup can switch copies, and with it its group key, between runs; the no-session-id fallback key hashes raw text while prompt dedup collapses whitespace and case; loading a saved split raises `AttributeError`/`TypeError` on a null, list or `task_input`-less row. | `evolution/core/dataset_builder.py` (`split_examples`, `mined_split_group`, `EvalDataset`), `evolution/core/external_importers.py` (`build_dataset_from_external`, `dedupe_mined_messages`), `evolution/tools/session_mining.py`, `evolution/tools/evolve_tool.py`, `evolution/core/holdout_looks.py`. | **DONE** — a grouped row's side is a SHA-256 hash of its group key and the seed against the ratio cuts, so a conversation keeps its side as the mined pool changes and large conversations are held out at their share; a prompt whose copies fall on different sides is dropped (counted as `cross_split` on the tool path); the no-session-id key hashes the dedup key; the tool path exits on an empty mined val; `mined_split.json` records prompt digests per mined directory, and a rebuild that would move a recorded prompt across the holdout boundary, or whose record is unreadable, incompatible or missing for a saved mined split, stops before writing unless `--accept-split-drift`. Group-level look counting is parked. | ✅ |
| — (#278, #279) | **Agent-run attribution and cache-aware agent cost** — nested and child agent activity must not be scored as the agent's own behaviour, and all billed tokens must be priced. | (a) the Hermes runner reads only the most recently started session row; Hermes writes a delegate as a later-started child row (and in `-z` the child is cut off at exit), so a delegating run is scored on its delegate and the parent's calls, final answer and spend are lost. Reproduced: tool calls `['search_files']` instead of `['delegate_task']`, cost $0.000195 against a lineage total of $0.001350. In-place compaction re-inserts the preserved tail as new active rows, so a compacted run counts those calls twice. (b) The Claude runner appends every assistant event's tool calls, so subagent calls count as the agent's own (probe: `['Agent', 'Bash']`, with the convention scorer seeing the subagent's command); `parent_tool_use_id` is read nowhere. (c) `modelUsage` is read nowhere; it is the cumulative per-model usage and cost including subagents and Claude Code's side-call models, while the parsed `usage` is the main loop's, so computed cost priced from it is 8.9x under in the probe. (d) Both runners price only input and output tokens although the Claude parse already captures cache tokens, and on OAuth that computed figure is what meters `--max-cost-usd`; passing Anthropic-style counters straight to litellm prices the input negative, because litellm expects `prompt_tokens` to include cache. (e) Counters are coerced, not validated: a string counter raises `TypeError` inside the parse before the run is metered, a boolean prices as one token, a negative or NaN counter degrades the run to `uncaptured` silently, and `total_cost_usd: Infinity` is recorded as an `actual` cost of infinity. | `evolution/validation/hermes_runner.py` (`parse_session_from_db`, `_price_from_tokens`), `evolution/validation/claude_runner.py` (`_parse_stream_json`, `_price_from_tokens`, `ClaudeCodeAgentRunner`). | **DONE** — agent runs are scored on the agent's own top-level calls (a delegate's forbidden calls still fail the task), every delegate and billed model is metered with cache tokens priced, and malformed usage counters no longer crash or inflate the meter — see review log, 2026-12-15 | ✅ |
| — (idea from #265) | **Deploy targets must still match the scored baseline** — `--apply` and `--create-pr` must not write over text the gate never scored. | the evolved side is verified end to end (the scored body is the deployed body); the baseline side is not. `create_pr` copies the evolved artifact over `origin/<base>` without comparing it with what was scored, so a base that advanced mid-run silently loses its edits (skill: the PR deletes an upstream step; reproduced with a temp bare origin and a mocked `gh`). The tool path copies a canonical re-serialization of the whole manifest, so it also reverts a neighbour tool's edit and drops every key the canonical form omits (per-tool `annotations`, a top-level `server`) on every PR, even without drift. For Hermes `*_SCHEMA` sources `apply_evolved` splices at the byte offsets recorded when the run read the tree, with no parse guard: a line added above the schema mid-run makes it write into the wrong bytes and the file stops parsing; and `--create-pr` always fails there (`manifest_path` is a directory), raised after the user's checkout has moved to the new branch. Every `--apply` writer overwrites edits made since the read (skill file, MCP description, Claude region, Hermes constant); the MCP tool writer returns with only a log warning on a plugin-cache path while the CLI prints that it wrote. Code evolution is only half affected: a conflicting upstream change makes `git checkout -b` refuse, so there is no silent revert, but the refusal is an opaque reason, the gate decision is written before the PR so the PR outcome is never recorded, and the exit status is 0. `HermesToolDescriptionInstaller.install` is a second caller of the tool splice that is deliberately unchecked (the validator owns its integrity). Tool `baseline_sha256` hashes the canonical manifest while deployment reads raw source, so the recorded hash cannot be compared with a file as it stands. | `evolution/core/pr_automation.py` (`create_pr`), `evolution/skills/evolve_skill.py` (`_apply_in_place`), `evolution/tools/tool_source.py` (`MCPManifestSource`, `apply_evolved`), `evolution/tools/hermes_source.py` (`HermesToolSource`), `evolution/tools/evolve_tool.py`, `evolution/prompts/claude_prompt_source.py`, `evolution/prompts/hermes_prompt_source.py`, `evolution/code/evolve_code.py`, `evolution/validation/artifact_installer.py` (`HermesToolDescriptionInstaller`). | **DONE**: `--apply` and `--create-pr` write only into the baseline the gate scored (skill file, tool selector surface, prompt section, code base file); a changed target is refused, recorded in `deploy_target`, and exits 4; the tool PR is spliced into the base manifest; see review log, 2026-12-15 | ✅ |
| — (#263, #264, #267) | **Exact comparisons at gate thresholds** — a tie or a tolerance edge must not be decided by float rounding. | (a) the default `no_regression` gate rejects exact ties: two arms with the same total of judge composites on different rows give a float mean near -1e-17, and 632 of 2,000 shuffled ties (seed 0, `tie.py`) came out negative; one sent through the real gate returned "regression — mean -0.000". It fails closed, on the default path, against the documented rule that a zero delta passes. Exact arithmetic on the floats settles only shuffled ties: decimal ties with different sub-score breakdowns still differ (1,324 of 3,000 negative under an exact sum of the floats). (b) The CL-primary synthetic sanity check compares `synth_delta >= -synth_tolerance` in floats and rejects an exact -0.05 delta in 910 of 2,000 trials; its recorded payload recomputes the check from raw means while the gate neutralizes the evolved mean, so a gate-primary deploy can record `synthetic_sanity_check.passed: false` beside a passing gate. (c) Closed-loop win/loss and the aggregate rule compare float pass-rate differences with a sidecar float tolerance: at reps=5 and tolerance 0.2, 3/5 to 4/5 scores a win while 0 to 1, 1 to 2, 2 to 3 and 4 to 5 tie, and a case of exactly one win and one loss decides `pass`. (d) `_cl_required_gain` floors a float sum, so the required gain is one short in 1,231 of 80,000 random sidecars on Python 3.10/3.11 (411 on 3.12/3.13) and a +1 gain deploys where the documented rule requires 2. (c) and (d) fail open and only on the opt-in `--noise-aware-gate`. (e) On a split suite the aggregate tolerance comes from the whole sidecar, so a noisy train-only task widens the holdout gate's tolerance (the prompt path; the skill floor is already scoped and the tool floor scores the whole suite). (f) A noise sidecar is used without checking its `suite_sha256`, `reps`, agent model (a mismatch only warns in the validator; unchecked on the skill/tool gain path) or task roster; the tool path takes a partial or degenerate sidecar silently. (g) The non-default `--knee-point-strategy smallest` band excludes a candidate exactly one example behind in 214 of 1,770 (n, k) cases below n=60; selection only. Parked, not in this row: the per-task tolerance is a verdict-flip rate compared with rep-rate movement. | `evolution/core/constraints.py` (`_check_growth_with_quality_gate`), `evolution/core/stats.py` (`paired_bootstrap`), `evolution/core/quality_gate.py` (`_cl_required_gain`, `_check_cl_primary_gate`), `evolution/validation/report.py` (`compute_win_loss`, `decide`), `evolution/validation/noise_calibration.py`, `evolution/validation/validator.py` (`_resolve_noise_tolerances`), `evolution/skills/knee_point.py`. | **DONE** — judge-score gates (no-regression, dual-check, non-inferiority, the CL-primary synthetic sanity check and its record) count a mean within `SCORE_TIE_TOLERANCE` (1e-12) of the threshold as meeting it; closed-loop rates, the aggregate rule, A/A tolerances and the noise floor compare as exact fractions (flips recovered with `limit_denominator(2*runs)`); a sidecar is used only for the suite, reps and agent model it measured, with a positive integer `runs` its flips are recoverable from, over the gated task ids, else the legacy gate runs and the reason is recorded; the knee-point band keeps a candidate one example behind. The units redesign stays parked; reps > 1 now records a warning — see review log, 2026-12-15 | ✅ |
| — (#247, #251, #260, #261, #266, #268, #272) | **Truncated or unverified LM output is never used silently** — a reply cut at the token limit, or from a model nobody verified, must not be scored or kept as complete. | (a) a reply cut at `finish_reason == "length"` is only a log warning in dspy 3.2, and our guard never reads it, so a truncated completion parses as a valid `improved_instruction` (in compression mode as a successful shrink) and a cut-off agent answer is judged as complete. (b) On OpenAI reasoning models dspy stores `max_completion_tokens` instead of `max_tokens`, so its own truncation check raises `KeyError('max_tokens')` inside `LM.forward` before the guard sees the response: a truncated `gpt-5-mini` call made 3 billed requests (ChatAdapter, JSON-structured, JSON mode) and the ledger recorded none, so it is also invisible to `--max-cost-usd`; a `gpt-5*` eval model turns each truncated holdout row into `HoldoutIncomplete`. (c) `CodexLM` uses the Responses API, where dspy skips the truncation check entirely: `status="incomplete"` returns its text with no warning. (d) A cached truncated response replays as truncated. (e) GEPA swallows any `Exception` a proposer raises (gepa 0.1.1), so a raising proposer is skipped rather than failing the run. (f) No served-model identity is recorded: the ledger keys on the requested model, and agent-run arms are never compared for the model that served them (a noise-sidecar model mismatch only warns). (g) Usage counters are coerced with `or 0` and `int()`, so a missing cache field is indistinguishable from none and a negative or boolean count flows into sums. (h) The reflection output budget is a literal `32000` in three entrypoints and recorded nowhere in `run_inputs`. Upstream's `provider_data` and request-config quirks are dspy 3.5 specifics, owned by the DSPy migration row. | `evolution/core/lm_timing_callback.py` (`CostLedger`, `_extract_usage_fields`), `evolution/core/codex_lm.py` (`CodexLM`), `evolution/skills/budget_aware_proposer.py` (`BudgetAwareProposer`), `evolution/tools/tool_proposer.py`, `evolution/prompts/prompt_proposer.py`, `evolution/core/fitness.py`, `evolution/core/run_inputs.py` (`build_run_inputs`), `evolution/core/quality_gate.py` (`write_gate_decision`), `evolution/validation/validator.py`, `evolution/validation/claude_runner.py` (`_parse_stream_json`). | **DONE** — every in-process LM reply is classified complete/truncated/unknown; reflection, task, judge, dataset and relevance roles refuse incomplete output; served models, caps and cost status recorded in gate_decision.json; closed-loop arms on different agent models abstain — see review log, 2026-12-15 | ✅ |
| — (#262, #242, #252, #243, #275, #269) | **Small hardening batch (reasoning-model parameters, Hermes content envelope, candidate kept on a ceiling trip, importer default model, duplicate JSON keys, contradictory tasks)** — six independent small defects. | (a) #262 — `dspy.LM("openai/gpt-5-mini", temperature=0.0, max_tokens=4000)` raises at construction (probed), and at 16000 it constructs but forwards `temperature=0.0`, which litellm rejects for those models; so a Hermes setup whose default model is an o-series or gpt-5 model cannot run the judge, dataset generation or relevance roles. The call sites are `evolution/core/fitness.py`, `evolution/tools/tool_judge.py`, `evolution/prompts/prompt_judge.py`, `evolution/core/external_importers.py`, `evolution/tools/session_mining.py`, `evolution/core/dataset_builder.py` (two sites), and the Tier 4/5 repair LM in `evolution/code/evolve_code.py`, `evolution/code/campaign.py`, `evolution/code/audit_gaming.py`, `evolution/code/swebench/campaign.py` and `evolution/monitor/attempt.py`; only the helper-built reflection path is fine. (b) #242 — Hermes stores structured message content as `"\x00json:" + json.dumps(parts)` (`_CONTENT_JSON_PREFIX` in Hermes' `hermes_state.py`); the importer passes the tagged payload, image base64 included, through as task text. Plain strings that merely look like JSON are already kept literally. (c) #252 — a cost-ceiling trip after GEPA throws away the optimized candidate on the skill path (`evolved_FAILED.md` is never written; `BaseException` bypasses every writer) and the tool path (`evolved_FAILED.json`), and existing tests lock the loss. The prompt path already keeps `evolved_section.txt` when the trip happens in the deploy gate; only a trip in the opt-in `--compile-floor` probe loses it. (d) #243 — the standalone importer's `--model` defaults to `openrouter/google/gemini-2.5-flash`, so session text goes to OpenRouter with no choice made; and the importer's relevance LM (like the tool miner's) is built as a stock `dspy.LM`, bypassing the Codex and Nous factories, so a Codex or Nous user would get no OAuth token or base URL if the default moved to the Hermes-configured model. (e) #275 — duplicate JSON keys are last-wins in suite JSONL, the noise sidecar, golden and dataset loaders and the orchestrator YAML (a row with two `split` keys parses as the second) while the suite sha256 audits the bytes; no `object_pairs_hook` exists. (f) #269 — the task loader rejects an `acceptable_skills`/`ignored_skills` overlap but accepts a tool in both `expected_tools` and `forbidden_tools` and a required command substring that is also forbidden; a task whose expected tools are all forbidden can never pass and only lowers pass rates. Not taken from these PRs: #243's other defaults (our roles resolve from the user's Hermes config), #275's `checks: null` and dotted-bytecode items (the worktree is a fresh checkout and tests run with `PYTHONDONTWRITEBYTECODE=1`). | `evolution/core/hermes_provider.py` (`instantiate_lm`), `evolution/core/external_importers.py` (`_read_hermes_state_db`, `RelevanceFilter`), `evolution/core/quality_gate.py` (`write_cost_ceiling_abort`), `evolution/skills/evolve_skill.py`, `evolution/tools/evolve_tool.py`, `evolution/prompts/evolve_prompt_section.py`, `evolution/validation/task.py` (`task_from_dict`, `TaskSuite`), `evolution/validation/noise_calibration.py`, `evolution/orchestrator/spec.py`. | **DONE**: reasoning-model kwargs helper applied in `instantiate_lm` and at every `dspy.LM` site, with the session-mining relevance LMs honouring the Codex and Nous factories; Hermes `\x00json:` content decoded, with image and malformed user turns blanked rather than dropped and the runner's final text decoded; a cost-ceiling trip after the search writes this run's candidate and records `candidate_preserved` / `candidate_sha256`; importer `--model` resolves the judge role once, lazily; duplicate keys rejected in suite, noise sidecar, golden, pre-split and run-spec inputs; active-mode contradiction rules for tasks; see review log, 2026-12-15 | ✅ |

## Optional / low-value (parked)

- **Quoted tokens as code units in the deletion report** (tool-path follow-up) — a removed parameter name or example token inside a kept sentence (`'@e5'`) is listed only 38% of the time, at either granularity, because only backticked spans count as code. Needs its own false-positive check before it ships.

- **`load_skill` name/description scan** (frontmatter-split follow-up) — a line-prefix scan reads
  `description: >` or `|` (9 of the 359 installed skills) as `>` / `|`, and a nested `name:` key can
  win over the top-level one. Its only consumer is two console lines in `evolve_skill`, so it is
  cosmetic; revisit if anything starts reading `name` or `description` for a decision.
- **BOM and `...` closers** (frontmatter-split follow-up) — no installed skill uses either, and
  `split_frontmatter` supports neither.

- **Lesion labelling for guards** (#202 follow-up) — restrict the regression guard to the tasks that depend on the passages a candidate changed, and say which passage each guard protects (a `suite_discrimination` skill arm plus a passage → task sidecar). Parked by the pilot (review log, 2026-12-03): a full guard re-run cost ≈ $2.7 and ≈ 10 min per deploy candidate (baseline and candidate bodies, 5 tasks × 3 reps), so the cost case is gone. Revisit for attribution, or for a suite large enough that a full re-run is expensive.

- **#136** — its exact-paired-test half is now tracked as the minimum-detectable-effect action
  item above; what remains parked here is the **BCa interval** as an optional
  *diagnostic* into `evolution/core/stats.py` (our code even notes "BCa is the upgrade
  path once N≥20"). **Not** as the deploy gate — our CI-lower-bound non-inferiority gate
  is deliberately tuned for the small-N holdout regime and stays.
- **#69** — its only salvageable idea is a ~50-line TF-IDF/embedding "purpose-drift" gate.
  Reimplement against our `quality_gate.py`/`constraints.py` if ever wanted —
  **do not merge the PR** (see do-not-merge below).
- **Nested frontmatter in an evolved body** (#219 residual) — a candidate body that itself opens with a `---` block is not caught by the reassembly or the structure check. Anchors: `evolution/skills/evolve_skill.py` (reassembly), `evolution/core/constraints.py` (structure check).
- **Python 3.14 in CI** (#216 residual) — not attempted; whether dspy 3.2 / gepa run on 3.14 is untested — revisit with the
  DSPy migration row.
- **Session-data consent flag** (#220; upstream `--allow-session-data`) — owner policy decision on whether mining local sessions should need an explicit opt-in.
- **#190** — a Codex CLI session-history importer (`~/.codex/*.sqlite`), a source we lack; low
  priority given how little usable supply our earlier mining found. Its parallel relevance scoring
  is performance-only, and a naive pool would undo the #149 ordering fix (the early stop makes
  order decide the output set).
- **#197** — our `copilot` provider sends `GITHUB_TOKEN` straight to `api.githubcopilot.com` with no
  token exchange or integration headers, so it may not work; needs the same terms-of-service check
  as #85 before any fix. Also: no per-role base URL, so two LM roles cannot use two different
  OpenAI-compatible endpoints.
- **#196** — evolving a skill file not named `SKILL.md` (the one case `--skill-source-dir` does not
  cover).

- **Judge keyword-stuffing calibration probe** (#239) — whether the LLM judge rewards rubric-echo output is
  unmeasured. Plan: about 30 holdout rows, three outputs each (real, rubric-echo, real plus appended rubric
  phrases); kill criterion: echo scores well below real and appended is not above real. Costs a few cents and
  **needs owner approval before any spend**. Anchors: `evolution/core/fitness.py`,
  `evolution/core/saturation_check.py`.
- **Opt-in Claude project transcripts** (#228, and the closed #40) — prompt-and-reply pairs from
  `~/.claude/projects`, where `history.jsonl` has prompts only. Far more sensitive content, so it needs a consent
  flag and scrub-before-judge. Only if there is demand, and after the lineage row; joins the parked session-data
  consent flag.
- **Per-skill confusion table in the routing summary** (#232) — a `top_confusions` table from
  `TaskResult.skill_calls_per_rep` in `_arm_stats` (`evolution/validation/routing.py`), to show an evolved policy
  sentence over-routing to one catch-all skill. $0, low value, no defect exposed.
- **Exact-match chosen-tool scoring** (#231) — score holdout correctness as exact match against the gold tool name
  instead of the judge's lenient "defensibly equivalent" (`_parse_chosen_tool` in `evolution/tools/tool_judge.py`).
  It changes fitness, so a calibration run comes first; follows the neighbour-loss row.
- **Noise-aware tolerance units** (#263) — the per-task tolerance is a flip rate over majority verdicts, but the gate compares it with movement in the per-rep pass rate; the two coincide only at reps=1. A $0 simulation of an A/A probe followed by one A/A draw at reps=5 scored 53–64% of high-p tasks as wins or losses. The replacement measure is an owner decision, so it stays parked while the opt-in `--noise-aware-gate` is unused. Anchors: `evolution/validation/noise_calibration.py`, `evolution/validation/report.py` (`compute_win_loss`).
- **`co_changed_sources` per organism** (#270) — the Hermes harvest keeps any fix commit touching the tool and its test, and trial and oracle trees sit at the fix commit with only the tool file reverted, so other source files the upstream fix changed are already fixed while the "buggy" parent is repaired. 19 of the 46 organisms are multi-file fixes. Deploy-reachable is 14/19 on those and 20/27 on single-file fixes (both 0.74), so there is no evidence the hybrid state inflates the headline. Research-only, size S. Anchors: `evolution/code/harvest.py`, `evolution/code/campaign.py` (`run_organism`). The import and bytecode half of #270 is covered (`WorktreeEnv.assert_authoritative`, a fresh worktree, `PYTHONDONTWRITEBYTECODE=1`).
- **Group-level look counting** (#245) — the holdout-look ledger keys on a digest of the whole holdout, so any change in a mined holdout's membership starts `prior_looks` again at 0 and the count under-reports repeated looks at the same conversations. `dataset.rebuild_drift.holdout_kept` against `recorded_holdout` in the same `gate_decision.json` is the continuity signal for now; revisit by recording group digests in the ledger rows.

## Already covered — do not re-review (unless our code in that area changes)

- **Judge, dataset and code-repair LMs bypass the Codex and Nous factories** — DONE ✅: every role builds through `instantiate_lm`; Tier 4/5 proposers through `build_proposer_lm`, which checks the unpriced policy first; see review log, 2026-12-15.
- **Constraint-validator "validate `evolved_full` not `evolved_body`" cluster**
  (#7, #23, #50, #53, #95, #97, #104, #113, #114, #140, #154, #161, #173, #174, #177, #184, #185,
  #187, #188, #191, #193, #194, #204, #208): we validate the reassembled full skill
  at every gate; upstream's patched call site (`validate_all(evolved_body, …)`) doesn't
  exist in our tree. #140 (fixes #119) also re-fixes #104 (frontmatter strip) + #41/#105 (optuna
  dep), both already done here — see review log, 2026-06-30. #104's strip was later removed
  on purpose (review log, 2026-12-04); don't re-adopt it.
- **PR emission / last-mile automation** (#139): we already have `evolution/core/pr_automation.py`
  (`create_pr`) wired into all four evolvers behind `--create-pr`, with the orchestrator's
  propose-only `--allow-pr` boundary on top. #139 adds a skill-only subset of this — see review
  log, 2026-06-30.
- **GEPA / DSPy 3.x compat** (#13, #14, #35, #46, #48, #73, #91, #109, #137-core, #142-core,
  #153, #155, #159, #167, #168, #173, #177, #178, #183, #189, #190, #191, #210): moot —
  we pin `dspy>=3.2.0,<3.3` + a gepa git override and call the modern API
  (`max_full_evals`, `reflection_lm`, 5-arg metric); the SkillModule "GEPA mutates
  `signature.instructions`" fix is already in (`skill_module.py`).
- **Skill-text extraction** (#5, #24, #49, #146, #174, #188, #194): done — `skill_text` is a property over
  `signature.instructions`.
- **Fitness / judge** (#25, #28): superseded by our `LLMJudge` + closed-loop behavioral
  scoring; #28's deterministic text-similarity proxy is a step backward.
- **Model providers** (#8, #15, #19, #22, #92, #112, #195, #197, #198, #203): subsumed by `resolve_default_lm`
  (~20 providers, OpenAI-wire/local, two OAuth backends with token refresh the PRs lack).
  #85 (Claude subscription) looked genuinely new but is **SKIP** — re-exposing subscription
  OAuth is ToS-prohibited and server-side-blocked (see review log, 2026-06-28).
- **Session-importer reconstructions** (#40, #143, #178, #179): the canonical fix is ours —
  `iter_hermes_sessions` reads `state.db` read-only and falls back to the JSON files only when `state.db` is absent, mines all sessions
  regardless of `sessions.source`, and strips the model-switch note. Later PRs re-propose it;
  their only extras are cross-platform DB discovery. #179's test-isolation premise does not hold
  here (autouse fixtures already neutralize `STATE_DB`) — see review log, 2026-08-31.
- **Prompt-section / MIPROv2 variant reconstructions** (#158, #180): #180 never writes the evolved
  text back into the agent's prompt builder at all — it is offline-only, strictly behind our
  shipped prompt path with its splice-and-restore integration. #158 commits generated artifacts
  plus an ungated auto-deploy on any positive improvement, which is a rigor regression against our
  deploy gate, not an improvement.
- **Launchers / entrypoints** (#181): moot — `uv run python -m evolution.<module>` already resolves
  the venv interpreter uniformly across every phase, which is what the proposed shell wrapper
  solves for one phase only.
- **#126 local-first code evolver** — *hard skip*. Its fitness is
  `0.25·AST-complexity + 0.25·keyword-coverage + 0.5·self-LLM-judge` with no held-out
  split, no oracle, no regression floor, no surface freeze, and it writes to disk ungated —
  exactly the circular/gameable eval `evolution/code/gate.py` exists to prevent.
- **Phase / HSE mega-PRs** (#30, #42, #86, #98, #108, #117, #120) and **eksays #129/#130/#131**:
  parallel reconstructions of our roadmap with *synthetic-judge* gates; we use real
  `hermes -z` / `claude -p` behavioral gates + a held-out anti-gaming split they lack.
  #108 is 206 files of status-token evidence, no reusable mechanism.
- **Misc**: #101 (skill-body-as-artifact) already live via `reassemble_skill`; #100
  (registry monitor) overlaps our richer `evolution/monitor/`; #41/#105 (optuna) done;
  #76 (live smoke) duplicates our manual smoke; #20/#21 (MAD) subsumed by
  `stats.paired_bootstrap` + the A/A noise floor; #45 (SSoT) weak fit; #77–#80 (bot cases)
  have no harness here.
- **Research harnesses** (#222, #227, #232, #234, #237): a launcher our CLI supersedes, a sealed hidden-set
  protocol with no trusted second party, an offline BM25 routing proxy, population search (settled negatively
  here), and a research instrument with no consumer. None exposes a defect in a path we own.
- **Lexical-proxy routing and selection measurement** (#232, #231's offline mode): our real-agent probe already
  measured selection near ceiling, with the headroom in triggering, so a lexical stand-in adds no signal and its
  scoring would be a weaker proxy for the behavioral suite.
- **Research modules we do not have** (#241, #244, #249, #250, #253, #254, #255, #257, #259, #280, #285–#289, #291 and the pytest-ordering cluster #282–#284; #271, #274 and #281 are covered by code we own, per the review log): upstream's verification, routing, continuation, factory, targets, pair-gate, receipt-replay and local-probe modules are research harnesses over code we do not ship (BM25 shortlists, replayed receipts, an ABBA cost screen, restricted-builtins bridges). Title-match these at step 3. Reconsider only when a defect in an analogous path we own is exposed, as happened for the rows above; the pair-gate and permutation-test PRs are context for the exact-comparison row, not adoptions.
- **Optimizer and population search variants** (#277, joining the "Research harnesses" bullet above): recombining rejected repairs against current values is population search, settled negatively here (6/23 against best-of-N's 8/23 with the real tool).

## Do not merge — sensitive data

These commit material that violates our non-exposure posture; never import them:

- **#94** — embeds real client Telegram group IDs and chat names plus ~50 log/state files.
- **#17** — local repo paths and expired API-key dumps in the PR body/scripts.
- **#157** — hostile submission: deletes `evolution/core/constraints.py` outright, strips 26
  lines from `.gitignore` (removing the guardrail that keeps run output out of git), and adds
  ~1.6k lines of off-topic generated content. No credentials found, but reject on content and
  intent; do not mine it for salvage.
- **#187** — commits run-output directories and a script carrying a credential-shaped value (a
  truncated key fingerprint) and a contributor's local home path.
- **#209** — a third-party orchestration template plus a divergent fork's internal sprint output;
  registers a repo-supplied `PreToolUse` hook in `.claude/settings.json` that would run on every
  tool call for anyone using Claude Code here.
- **#69** — a fork-of-a-fork dump (parallel `*_v2` architecture + an unrelated kanban
  side-project + run-output bloat + local plan docs); ~85% noise around one small idea.

## Snapshot — 70 open PRs by group (2026-06-28)

For traceability of this cycle. Disposition key: A=adopt, R=rebuild, I=investigate,
S=skip (already covered / superseded), X=do-not-merge.

- **Constraint-validator / skill-assembly**: #7 S, #23 S, #50 S, #51 **done** (dir guard), #53 S, #95 S, #97 S, #104 S, #113 S, #114 S, #134 **n/a (investigated)**
- **GEPA / DSPy 3.x compat**: #13 S, #14 S, #35 S, #46 S, #48 S, #73 S, #91 S, #109 S, #137 S (secret-scan constraint **done**)
- **Fitness / judge / significance + skill extraction**: #5 S, #24 S, #49 S, #25 S, #28 S, #136 (parked: BCa diagnostic)
- **Model providers / backends**: #8 S, #15 S, #19 S, #22 S, #85 **SKIP (ToS, investigated)**, #92 S, #112 S
- **Session importers / discovery / guardrails**: #26 **R** (deferred follow-up), #40 S (subset of #102), #102 **done**, #94 X
- **Reliability / real-mutation / gating + code evolver**: #16 S, #17 X, #75 S, #89 S, #126 S, #127 **covered (investigated)**
- **Phase / HSE mega-PRs**: #30 S, #42 S, #86 S, #98 S, #108 S, #117 S, #120 S
- **eksays Phase 1–5**: #129 S, #130 S, #131 S, #132 **null (investigated)**, #133 **done (built native)**
- **Misc / infra / tests**: #20 S, #21 S, #45 S, #69 X, #76 S, #77 S, #78 S, #79 S, #80 S, #100 S, #101 S, #105 S, #106 **done**, #107 (parked)

### Delta — 72 open PRs (2026-06-30)

Two new since the 2026-06-28 snapshot; both **S (already covered)**, no backlog regroup needed:

- **PR emission / automation**: #139 S (skill-only subset of our `pr_automation.create_pr` + orchestrator `--allow-pr`)
- **Constraint-validator / assembly**: #140 S (fixes #119 — re-fix of the `evolved_full` cluster + #104 frontmatter strip, later removed on purpose + #41/#105 optuna dep)

### Delta — 72 open PRs (2026-07-06)

Six new (#142–#147); 5 S, 1 new action item. No backlog regroup:

- **GEPA/DSPy compat + resolver**: #142 — 5 fixes S (compat cluster + validate-full), **1 → DONE** (symlink-aware skill resolver, `skill_sources.py`; see review log, 2026-07-06)
- **Session importers**: #143 S (our #102 — state.db read-only already shipped; only cross-platform discovery extras)
- **Phase / HSE mega-PRs**: #144 S, #145 S (Sunwo0u sanitized evidence packets, report-only, no mechanism)
- **Fitness / judge / skill extraction**: #146 S (extraction cluster — our `skill_text` is a property over instructions), #147 S (compat + `material_diff` reporting subsumed by our behavioral gate)

### Delta — 92 open PRs (2026-08-31)

Twenty-six new (#149–#183). Ledger: 31 opened, 11 closed (5 opened and closed inside the
window), 6 of the previously-tracked 72 closed. Disposition split: 21 S, 1 action item,
3 rebuilt-from, 1 X.

- **GEPA/DSPy compat + validate-full** (11): #153 S, #155 S, #159 S, #161 S, #167 S, #168 S,
  #173 S, #174 S, #177 S, #178 S, #183 S
- **Session importers** (2): #149 **R (action item — relevance ranking)**, #179 S (premise
  falsified against our tree)
- **Fitness / judge / verifier** (1): #150 S (memorizable fact-table oracle)
- **Reliability / gating** (3): #163 S, #165 S, #176 S
- **Phase / HSE mega-PRs** (2): #162 S wholesale — **two ideas rebuilt natively** (test
  containment, minimum detectable effect); #182 S (canary premature; AGPL entanglement)
- **Prompt-section / MIPROv2 reconstructions** (2): #180 S (offline-only, no write-back), #158 S
  (artifacts plus an ungated auto-deploy)
- **Misc / infra** (4): #154 S (JSON-robustness half rebuilt without the proposed dependency),
  #160 S (stray committed run artifact), #166 S (surfaced a licensing question, not repo
  hygiene), #181 S
- **Do not merge** (1): #157 X — see below

Group counts: 11 + 2 + 1 + 3 + 2 + 2 + 4 + 1 = **26**, matching the ledger above.

### Delta — 108 open PRs (2026-11-29)

Twenty-four new open PRs (#184–#211; #192 opened and closed inside the window). Ledger: 25 opened,
9 closed, 8 of the previously-tracked 92 closed (#112, #142, #146, #157, #168, #176, #179, #180).
Disposition split: 6 R, 1 I, 15 S, 2 X.

- **Validate-full / extraction / "make the loop evolve"** (9): #184 **R (reject unchanged
  candidate)**, #185 S, #187 X, #188 S, #191 S, #193 S, #194 S, #204 S, #208 S
- **GEPA/DSPy compat** (3): #189 S, #190 S, #210 S — the pin itself is an action item
- **Model providers** (4): #195 S, #197 S, #198 S, #203 S
- **Session importers / datasets** (4): #196 S, #205 **R**, #206 **R**, #211 **R (group-aware split)**
- **Gates / guards** (2): #201 **R (deletion report)**, #202 **R (lesion-labelled guard tasks)**
- **New evaluation axes** (1): #207 **I (routing kill-gate)**
- **Do not merge** (1): #209 X

Group counts: 9 + 3 + 4 + 4 + 2 + 1 + 1 = **24**.

### Delta — 57 open PRs (2026-12-13)

As of 2026-12-13T23:49:50Z. Twenty-four PRs opened since the last delta (#214–#237; 17 still open and 7 merged:
#214–#220). Ledger: 24 opened, 8 merged (#166 and #214–#220), 67 closed unmerged, all 67 of them previously tracked.
Of the previously tracked 108, 1 merged, 67 closed and 40 remain open. Reconciliation: remaining-tracked 40 +
new-open 17 = **57**. Disposition split for the 8 merged: 1 A (#166), 3 R (#216, #218, #220), 4 S (#214, #215, #217,
#219). #221–#237 (17 PRs) untriaged.

Queries (list API, not search, since search lagged the index): `gh pr list --repo NousResearch/hermes-agent-self-evolution
--state open --limit 400 --json number` split at #211 (#212–#213 are issues, not PRs);
`--state closed --limit 400 --json number,closedAt,mergedAt` filtered to `closedAt >= 2026-11-29`, split by
`mergedAt` and by number (tracked ≤ #211, new > #211).

### Delta — 39 open PRs through #240 (2026-12-14)

As of 2026-12-14T15:16:48Z. Twenty-seven PRs opened since the 2026-11-29 delta (#214–#240; #238–#240 since the last one), all 27 merged and none still open. Ledger: 27
opened, 27 merged, total merged 28 (1 + 27: #166 and the new 27), 68 closed unmerged of the tracked 108. Closed since
the last delta (2026-12-13): **21 closed rows: 20 merged (#221–#240) + #40 unmerged**. Reconciliation: 57 − 17 (#221–#237, now merged) − 1 (#40) = 39 open, and
tracked 108 = 1 merged + 68 closed unmerged + 39 open. #240 is the integration wrapper and carries no disposition;
the 19 PRs #221–#239 split by primary disposition into 10 R, 8 S and 1 parked probe, with sub-ideas not counted.
#212–#213 are issues, not PRs. Upstream kept merging after the batch: 29 PRs numbered #241 and above (live
output: open [#262, #269], closed 27) are outside this triage and untriaged.

Queries (list API, not search):
`gh pr list --repo NousResearch/hermes-agent-self-evolution --state open --limit 400 --json number,title,createdAt`
and
`gh pr list --repo NousResearch/hermes-agent-self-evolution --state closed --limit 400 --json number,closedAt,mergedAt,title`
with closed rows filtered to `closedAt >= 2026-12-13T23:49:50Z` for the window and to `>= 2026-11-29` for the full
ledger, split by `mergedAt` and by number (tracked ≤ #211), all restricted to numbers ≤ #240.

### Delta — 40 open PRs through #291 (2026-12-14)

As of 2026-12-15T16:19:24Z. #241–#291 landed as individual merges (50 of 51; #262 is still open). Ledger for the new numbers: 78 opened (#214–#291), 77 merged, 1 open
(#262); total merged 78 = 1 + 77 (#166 and the new 77), and 68 closed unmerged of the tracked 108. Window from
2026-12-14T15:16:48Z: 23 closed rows since the previous as-of, all merged; the other 27 merged PRs of
#241–#290 had closed before it. Reconciliation: tracked 108 = 1 merged + 68 closed unmerged + 39 open, and open
39 + 1 (#262) = 40. The 51 PRs #241–#291 split by primary disposition into 23 R, 1 parked, 27 S, with sub-ideas not
counted. #212–#213 are issues, not PRs. Upstream kept merging after the cursor: PRs numbered above #291 (26 closed, all merged; 0 open)
are outside this triage; the next cycle starts at `7f3df8a8..upstream/main`.

Queries (list API, not search):
`gh pr list --repo NousResearch/hermes-agent-self-evolution --state all --limit 80 --json number,state,title`
(sufficient for this range),
`gh pr list --repo NousResearch/hermes-agent-self-evolution --state open --limit 400 --json number,title,createdAt`
and
`gh pr list --repo NousResearch/hermes-agent-self-evolution --state closed --limit 400 --json number,closedAt,mergedAt,title`
with closed rows filtered to `closedAt >= 2026-12-14T15:16:48Z` for the window and to `>= 2026-11-29` for the full
ledger, split by `mergedAt` and by number (tracked ≤ #211, new > #211), all restricted to numbers ≤ #291.
