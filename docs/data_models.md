# Data Models

The dataclasses, schemas, and on-disk formats the framework uses.

## EvolutionConfig (`evolution/core/config.py:18`)

```python
@dataclass
class EvolutionConfig:
    skill_sources: list[SkillSource] = field(default_factory=lambda: discover_skill_sources())

    # Optimization
    iterations: int = 10
    population_size: int = 5

    # LLMs
    optimizer_model: str = "openai/gpt-4.1"
    reflection_model: Optional[str] = None  # falls back to optimizer_model
    eval_model: str = "openai/gpt-4.1-mini"
    judge_model: str = "openai/gpt-4.1"

    # Static constraints
    max_skill_size: int = 15_000            # default size cap for a skill; a baseline over the cap raises the limit to its own length
    max_tool_desc_size: int = 500
    max_param_desc_size: int = 200

    # Quality-gated growth curve
    growth_free_threshold: float = 0.20     # required(growth) = max(0, slope*(growth-free))
    growth_quality_slope: float = 0.30
    max_absolute_chars: int = 5000          # hard ceiling, independent of growth %
    gate_mode: str = "no_regression"        # "no_regression" | "non_inferiority"
    inferiority_tolerance: float = 0.0      # only used when gate_mode == "non_inferiority"

    # Bootstrap CI
    bootstrap_confidence: float = 0.90
    bootstrap_n_resamples: int = 2000

    # Eval dataset
    eval_dataset_size: int = 150
    train_ratio: float = 0.5
    val_ratio: float = 0.40
    holdout_ratio: float = 0.50
    min_holdout_size: int = 10              # hard refuse-to-gate threshold

    # Output
    output_dir: Path = field(default_factory=lambda: Path("./output"))
    create_pr: bool = True

    # Determinism
    seed: int = 42                          # forwarded to dataset shuffle + GEPA/MIPROv2
```

`skill_sources` runs `discover_skill_sources()` at construction time. Tests use a `_skill_source_env` autouse fixture to point this at a fake repo so they don't pick up real `~/.hermes` or `~/.claude` installations.

`val_ratio + holdout_ratio + train_ratio` is **deliberately not 1.0** — the synthetic builder normalizes them to sum to 1, so changing any one shifts the others proportionally. Default normalizes to ≈ 0.36/0.29/0.36 of N (≈ 54 train / 43 val / 53 holdout at the default `eval_dataset_size=150`).

## EvalExample (`evolution/core/dataset_builder.py:21`)

```python
@dataclass
class EvalExample:
    task_input: str                # what the user asks
    expected_behavior: str         # rubric — what a good response looks like
    difficulty: str = "medium"     # easy | medium | hard
    category: str = "general"      # for stratified eval (not currently used)
    source: str = "synthetic"      # synthetic | sessiondb | golden | (any string)
    split_group: Optional[str] = None  # rows sharing a key land in the same split
```

`source` is consumed by `_dataset_payload()` to bucket per-source counts in `gate_decision.json`. Empty/None source is bucketed as `"unknown"`.

`split_group` keeps related rows on one side of the train/val/holdout boundary. The session miners set it to `{source}:session:{id}` (or `{source}:prompt:{sha256 of prompt_dedup_key(task_input)}` when a message has no session id, so copies that dedup to one prompt share a group), so turns of one conversation never train on one side and score on the other. For Hermes the id is the session's lineage root, the topmost ancestor through `parent_session_id`, so compression continuations, `/branch` forks and delegate children share one key (`hermes:session:<lineage root>`); Claude Code and Copilot keep per-session keys. `split_examples` sends each grouped row to `split_for_group(key, seed, ratios)`: a split picked by a SHA-256 of the key and seed against the normalized ratios, so a conversation's split never depends on which other conversations are mined. Sizes therefore follow the ratios only approximately, and a split, val included, can come out empty. Changing the seed, the ratios or the key (a re-rooted Hermes lineage) can move a conversation; adding or removing other conversations cannot. Ungrouped rows (synthetic data and golden rows without a group) are shuffled with the seed and cut by row count, with train and val each guaranteed one row. The key is written to JSONL only when set; older files without it load as ungrouped, though an older checkout re-saving a newer file drops it. Because the key is per session (per lineage for Hermes), the same prompt typed in two sessions or mined from two sources would get two keys; both miners therefore keep one copy per `prompt_dedup_key` (the stored 2000-character prefix, whitespace collapsed, casefolded) before the split. The skill miner keeps the first copy carrying an assistant response, the tool miner the first copy in walk order, and the tool miner drops a prompt mined with more than one manifest tool entirely. A prompt whose copies hash to different splits is dropped entirely rather than kept on whichever side its surviving copy lands (`drop_cross_split_prompts`). The tool miner counts these as `cross_split` in `sessiondb_drops`; the skill miner prints and logs the count.

**`mined_split.json`.** Every sessiondb build saves this record beside `train/val/holdout.jsonl` (`evolution/core/split_snapshot.py`): `version`, `kind` (`"mined"`), `miner`, `sources`, `assignment` (`"group-hash-v1"`), `seed`, `ratios` (three numbers) and `prompts`, a map from the SHA-256 of `prompt_dedup_key` to `train`, `val` or `holdout`. It holds digests only, never prompt text. It accumulates across builds in that directory, and starts afresh from a build that found no record, saved split files that are not mined, or an incompatible or unreadable record. A build holds an exclusive `flock` on the directory from reading the record to writing the new one, so concurrent builds into one directory take turns. The next sessiondb build compares its split against it and stops, saving nothing, when a recorded prompt would cross the holdout boundary (see `dataset.rebuild_drift`). With no record, saved split files whose rows all carry `split_group` act as one (`previous: "bootstrap"`); files with ungrouped rows are not a mined split, and an empty or absent directory has nothing to compare. A record with the wrong `version`, `kind`, `miner` or `assignment` is `incompatible`, and one that cannot be read or has a malformed structure, or (with no record) some but not all of the three split files present, is `unreadable`; both stop the rebuild like a boundary crossing.

**Known limitations of Hermes lineage grouping.** Lineage is lost when Hermes prunes or deletes a parent session, because it nulls the child's link; the child then roots at itself. Legacy `sessions/*.json` files carry no lineage, so each is its own group and the importer warns once. Sessiondb datasets saved before lineage grouping keep per-session keys until deleted and regenerated. Merging sessions also reduces the number of independent holdout groups: `holdout_group_warning` may fire, and the rules that read the bootstrap lower bound fail closed with "no interval" when fewer than `min_holdout_groups` (15) remain (non-inferiority, and the dual check when growth requires an improvement), while `no_regression` still evaluates the mean. The importer logs `Merged N physical Hermes sessions into M lineages` once per mining run when the two counts differ.

**Golden row format.** `GoldenDatasetLoader` reads one JSON object per line. Rows use the native keys (`task_input`, `expected_behavior`, `difficulty`, `category`, `source`, `split_group`) or the aliases `input`, `expected` and `group`; when both spellings are present the native key wins. A list of strings is accepted for `expected` only (not `expected_behavior`) and is joined with newlines. `input`/`task_input` and `expected`/`expected_behavior` must be non-blank strings, and an empty `expected` list is an error, as is a list containing a non-string. `difficulty` must be `easy`, `medium` or `hard`; `category`, `source` and `split_group`/`group` must be strings when present (a null `split_group` falls back to `group`). `source` is not defaulted by the loader: a row without it keeps the `EvalExample` default. Blank lines are skipped but still count toward line numbers. Any malformed row raises `GoldenCaseError`, whose message is `<file>:<line>: <reason>` (invalid JSON and bytes that are not valid UTF-8 included). A repeated key in a row is malformed too. This validation and the aliases apply to the single-file golden path only: a directory with pre-split `train/val/holdout.jsonl` files is loaded as is (`EvalDataset.load`), except that a repeated key in any row raises `ValueError` naming `<file>:<line>`.

`category` defaults to `"general"` on skill datasets. Tool-selection datasets produced by `SyntheticDatasetBuilder.generate_tool_selection` populate it with one of `"target_correct"` (target is the correct tool), `"confusable_neighbor"` (a known-confusable neighbor is the correct tool — surfaces cross-tool regressions), or `"regression_detection"` (an unrelated tool is correct — guards against the evolved description "stealing" selections). Bucketed per-category counts are recorded in `gate_decision.json.dataset.categories` on tool-path runs.

`to_dict()` and `from_dict()` round-trip through JSONL. The on-disk format is one example per line:

```jsonl
{"task_input": "Find all .py files modified in last week", "expected_behavior": "Use find with -mtime -7 and -name '*.py'", "difficulty": "easy", "category": "filesystem", "source": "synthetic"}
```

## EvalDataset (`evolution/core/dataset_builder.py:43`)

```python
@dataclass
class EvalDataset:
    train: list[EvalExample] = field(default_factory=list)
    val: list[EvalExample] = field(default_factory=list)
    holdout: list[EvalExample] = field(default_factory=list)
```

- `all_examples` property: train + val + holdout.
- `save(path)` writes `{train,val,holdout}.jsonl` under `path/`.
- `load(path)` reads them back.
- `to_dspy_examples(split)` converts to `dspy.Example` objects with `with_inputs("task_input")`.

On-disk layout:
```
datasets/skills/<skill>/
├── train.jsonl
├── val.jsonl
└── holdout.jsonl
```

## FitnessScore (`evolution/core/fitness.py:18`)

```python
@dataclass
class FitnessScore:
    correctness: float = 0.0           # 0-1
    procedure_following: float = 0.0   # 0-1
    conciseness: float = 0.0           # 0-1
    length_penalty: float = 0.0        # 0-1, 0 = no penalty
    feedback: str = ""                 # judge's natural-language critique

    @property
    def composite(self) -> float:
        raw = 0.5*correctness + 0.3*procedure_following + 0.2*conciseness
        return max(0.0, raw - length_penalty)
```

Composite is what GEPA's metric returns as `score`. Length penalty ramps from 0 at 90% of `max_size` to 0.3 at 100%+ of `max_size` (ratio capped at 0.3).

## ConstraintResult (`evolution/core/constraints.py:15`)

```python
@dataclass
class ConstraintResult:
    passed: bool
    constraint_name: str    # "size_limit" | "non_empty" | "skill_structure" |
                            # "no_new_credentials" | "growth_quality_gate" |
                            # "absolute_char_ceiling" | "test_suite"
    message: str            # human-readable summary
    details: Optional[Any] = None  # no_new_credentials: {"kinds": {kind: count}}
```

Constraint names are stable strings — tests assert against them, and `gate_decision.json.failed_constraints` is a list of these names.

## CandidatePick (`evolution/skills/knee_point.py:27`)

```python
@dataclass(frozen=True)
class CandidatePick:
    module: Any                   # the picked candidate module (SkillModule)
    skill_text: str               # extracted from module.skill_text
    body_chars: int               # parsimony metric
    val_score: float              # picked candidate's val aggregate
    val_rank_in_band: int         # 1-indexed; 1 = highest val in band
    band_size: int                # candidates within ε of best
    epsilon: float                # ε used for the band
    fallback: str                 # "knee" | "static_failed_all"
    picked_idx: int               # index into the original candidates list
    gepa_default_idx: int         # for comparison telemetry
    gepa_default_body_chars: int  # for comparison telemetry
    band_roster: list[dict]       # [{"idx", "val_score", "body_chars"}, ...]
```

Frozen for safety — once selected, the pick + diagnostics shouldn't be mutated. `band_roster` is sorted by descending `val_score`, ties broken by `idx`.

## ToolEntry (`evolution/tools/tool_source.py`)

```python
@dataclass(frozen=True)
class ToolEntry:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    source_kind: Literal["literal", "name_ref", "joined_str"] | None = None
    source_location: tuple[Path, int, int, int, int] | None = None
```

Validated at load by `ToolEntry.from_dict()`: `name` must match `^[a-zA-Z0-9_-]{1,128}$`. Names outside this set break sentinel parsing (regex metacharacters, embedded `-->`) and are rejected with a clear error. `from_dict` reads `inputSchema` (MCP shape) into `input_schema`.

`source_kind` and `source_location` are **optional adapter-state fields** populated by source-walking adapters (`HermesToolSource`). They tell the write path how to splice the evolved description back in:
- `source_kind` is `"literal"` for plain string-constant descriptions, `"name_ref"` for descriptions that reference a top-level string constant (the write path edits the constant rather than the schema dict), and `"joined_str"` for f-string descriptions (write path refuses; the caller must convert to a literal first).
- `source_location` is `(file_path, lineno, col_offset, end_lineno, end_col_offset)` of the description string node. For `name_ref`, it points at the resolved constant.

Both fields are `None` for JSON-backed manifests (`MCPManifestSource`) — the MCP write path doesn't need a span because it round-trips the full JSON dict.

Frozen at the dataclass level — the attribute itself can't be rebound — but `input_schema` is not deep-frozen. Mutating it in place corrupts any other `ToolEntry` / `ToolManifest` that shares the reference (by design: `ToolManifest.replace_description` preserves the original reference).

## ToolManifest (`evolution/tools/tool_source.py`)

```python
@dataclass(frozen=True)
class ToolManifest:
    tools: tuple[ToolEntry, ...]
    confusable_neighbors: dict[str, str] = field(default_factory=dict)
    dropped_tools: tuple[tuple[str, str], ...] = ()
```

Helpers:
- `from_json_file(path) -> ToolManifest` — reads an MCP `list_tools()`-shape file. `_evolution_metadata.confusable_neighbors` is optional metadata for cross-tool regression evaluation.
- `find_tool(name) -> ToolEntry` — raises `KeyError` listing available tools on miss.
- `confusable_neighbor_for(name) -> str | None`.
- `replace_description(name, new_description) -> ToolManifest` — returns a new manifest with the named tool's description swapped; every other tool's `description` and `input_schema` are preserved by reference.

`dropped_tools` is a tuple of `(name_hint, reason)` pairs surfaced by source-walking adapters for schemas they couldn't parse statically (e.g., dicts built from function calls, or descriptions that aren't literal strings, name refs, or f-strings). Empty for JSON manifests; populated by `HermesToolSource` when an `*_SCHEMA` assignment can't be reached via pure AST. The pairs are echoed into `gate_decision.json.dataset.dropped_tools` so users see what was excluded.

Rejects at load: an empty `tools` tuple, and normalization collisions (`read-file` vs `read_file`, which both lowercase + underscore-normalize to `read_file`). Sentinel matching uses original casing but lookup robustness relies on normalization being injective.

## Closed-loop validation types

These live under `evolution/validation/` and are produced by `ClosedLoopValidator.validate()` (the standalone CLI's primary output) and consumed by `ClosedLoopFeedbackCache` (the during-evolution integration).

### Task (`evolution/validation/task.py`)

```python
@dataclass(frozen=True)
class Task:
    task_id: str
    user_message: str           # may contain {fixture_dir} placeholder
    expected_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    fixture_setup: dict[str, str] = field(default_factory=dict)
    test_command: Optional[str] = None          # skill-side: pass iff this exits 0 in fixture_dir
    expected_save_content: Optional[str] = None  # Layer-2 rubric for memory-save content
    skills_src: Optional[str] = None             # suite-relative skill dir; overrides the run-wide catalog
    expected_action: Optional[str] = None        # "patch" | "convention" | "skill_select" — verdict mode
    target_skill: Optional[str] = None           # for expected_action == "patch"
    stale_token: Optional[str] = None            # for expected_action == "patch"
    required_cmd_substr: tuple[str, ...] = ()    # for expected_action == "convention"
    forbidden_cmd_substr: tuple[str, ...] = ()   # for expected_action == "convention"
    command_tool: str = "Bash"                   # for expected_action == "convention"
    acceptable_skills: Optional[tuple[str, ...]] = None  # for expected_action == "skill_select"
    ignored_skills: tuple[str, ...] = ()         # for expected_action == "skill_select"
```

`fixture_setup` is a `relative_path → file_content` map materialized into the task's per-task tmp dir before the agent runs. `user_message.format(fixture_dir=...)` substitutes the placeholder.

Row rules (`task_from_dict`, applied by `TaskSuite.from_jsonl`; a violation raises `ValueError` naming `path:line` and the field):
- each row is a JSON object with no duplicate keys (a repeated key raises `path:line: duplicate key 'k'`, never last-wins); `task_id` and `user_message` are non-blank strings, and `task_id` is unique within the file;
- `expected_tools`, `forbidden_tools`, `required_cmd_substr`, `forbidden_cmd_substr` are lists of non-blank strings (absent or `null` means empty; a bare string is rejected, never split into characters);
- `command_tool` is a non-blank string (absent, `null` or `""` means `Bash`);
- `fixture_setup` is an object (absent or `null` means empty) mapping relative POSIX paths that stay inside the fixture dir (no leading `/`, no `..`, no backslash) to string contents;
- a `skill_select` row must set `acceptable_skills` (a list of non-blank strings; `[]` means no skill should be invoked) and must not carry any other verdict field (`expected_tools`, `forbidden_tools`, `test_command`, `required_cmd_substr`, `forbidden_cmd_substr`, `stale_token`, `target_skill`, `expected_save_content`), even as `[]` or `null`; `ignored_skills` is a list of non-blank strings (absent or `null` means empty); both lists hold bare names (`a`, never `cl-candidate:a` — any `:` is rejected); a skill may not be both acceptable and ignored; `acceptable_skills` / `ignored_skills` on any other row are rejected. Before any agent run (the `evolve_prompt_section` pre-check and `ClosedLoopValidator.validate`), every `skill_select` task must resolve to a catalog dir holding `<skill>/SKILL.md` entries that include each acceptable skill, and the runner must support skill routing (the Claude runner).

Scoring rule (`score_task` in `report.py`) — returns `(passed: bool, abstained: bool)`; abstention if the runner errored (timeout, no session, parse failure, an empty/degraded result, or a Claude usage-limit/overload stub), neither evidence for nor against the artifact. Otherwise the verdict mode is chosen by which fields are set, in priority order:
- **`expected_action == "skill_select"`** (skill routing; `_score_skill_select`): reads the `Skill` calls in order, strips the staged catalog's `cl-candidate:` prefix (any other namespace stays qualified, so `other:foo` never matches `foo`), and skips calls named in `ignored_skills`. A non-empty `acceptable_skills` passes iff the first remaining call is one of them (a wrong first call fails even if an acceptable one follows); an empty one passes iff no call remains. Built-in skills count as calls. A non-string skill argument reads as `<invalid>`.
- **`expected_action == "patch"`** (with `target_skill` + `stale_token`): pass iff the agent called `skill_manage(action in {patch, edit})` on `target_skill` and the call actually touched the stale token.
- **`expected_action == "convention"`** (Claude convention suites; `_score_convention`): pass iff some `command_tool` call (default `Bash`) used one of `required_cmd_substr` (the agent used the repo wrapper) AND no such command used any of `forbidden_cmd_substr` (it didn't fall back to the default tool). Substring matching is trailing-boundary aware (forbidden `pytest` won't match `pytest.ini`). No LLM judge — reads only `tool_calls_with_args`, so the verdict is agent-backend-independent. A convention task must declare a non-empty `required_cmd_substr` (rejected at parse time otherwise — it could never pass), and is rejected when a `forbidden_cmd_substr` entry matches a `required_cmd_substr` entry (it could never pass either).
- **`test_command` set** (skill-side): pass iff the command exits 0 in `fixture_dir`.
- **Default (trigger membership):** in tool mode (no `expected_action` of `skill_select`, `patch` or `convention`, and no `test_command`) a row whose `expected_tools` and `forbidden_tools` overlap is rejected at parse time. Fields a mode ignores are not cross-checked. Passes iff `expected_tools` were invoked AND no `forbidden_tools` were invoked. Empty `expected_tools` short-circuits to true; empty `forbidden_tools` is no-op. When a `layer2_judge_fn` is supplied (prompt-section save suites), a passing Layer 1 additionally requires the content judge to score `>= layer2_threshold`.

### TaskSuite (`evolution/validation/task.py`)

```python
@dataclass(frozen=True)
class TaskSuite:
    path: Path
    sha256: str           # of the file bytes — lands in ValidationReport for audit
    tasks: tuple[Task, ...]
```

`TaskSuite.from_jsonl(path)` reads the file, skipping blank lines and `#`-prefixed comment lines, raising `ValueError` with `path:lineno` on parse errors. The sha256 is included in every `ValidationReport.task_suite_sha256` so a silent "drop a hard task" is auditable at code review time.

### TaskResult (`evolution/validation/report.py`)

```python
@dataclass(frozen=True)
class TaskResult:
    task_id: str
    passed: bool
    abstained: bool
    tool_calls_seq: list[str]
    duration_seconds: float
    model_name: Optional[str] = None
    model_names: tuple[str, ...] = ()       # distinct primary models across all reps
    observed_models: tuple[str, ...] = ()   # union of every model the agent billed; telemetry only
    error: Optional[str] = None
    pass_rate: Optional[float] = None
    n_passed: Optional[int] = None
    n_scored: Optional[int] = None
    skill_calls_per_rep: list[list[str]] = field(default_factory=list)  # Skill calls per scored rep
    n_abstained: Optional[int] = None
```

`pass_rate` is `n_passed / n_scored` over the validator's reps. Abstained reps are excluded and counted in `n_abstained` (`reps − n_scored`). `skill_calls_per_rep` records, for every task and every scored rep, the skills the agent invoked in order, as the agent named them (the `cl-candidate:` prefix kept, ignored skills included, `<invalid>` for a non-string argument; empty lists when it invoked none). `abstained` is true only when every rep abstained. The counts are `None` on a result that didn't come from the validator's rep loop.

`model_names` feeds the model-mismatch rule: when the baseline and evolved arms of a task both recorded `model_names` and the two sets differ after `normalize_model_id`, both arms abstain (`n_abstained = reps`, `n_scored = 0`, `skill_calls_per_rep = []`, `error: "agent model mismatch: ..."`), a warning is logged and the report's `decision_reasons` gains `"agent model mismatch on <task>: baseline [...] vs evolved [...]; task abstained"`. An arm with no model evidence is not a mismatch. `observed_models` is never compared, because Claude Code legitimately bills a smaller model for side calls.

`tool_calls_seq` is the ordered list of tool names invoked during the agent's response. The behavioral-example metric in `_score_behavioral_example` reads `passed` directly to produce a binary score; `tool_calls_seq` lands in `render_feedback_block` for the reflection LM.

### PhaseResult / WinLoss / ValidationReport (`evolution/validation/report.py`)

```python
@dataclass(frozen=True)
class PhaseResult:
    pass_rate: float
    n_passed: int
    n_failed: int
    n_abstained: int
    tasks: list[TaskResult]

@dataclass(frozen=True)
class WinLoss:
    n_wins: int                # per-task: evolved passed, baseline failed
    n_losses: int              # per-task: evolved failed, baseline passed
    n_ties: int
    pass_rate_change: float    # evolved.pass_rate - baseline.pass_rate

@dataclass(frozen=True)
class ValidationReport:
    schema_version: str        # currently "1"
    tool: str
    task_suite_path: str
    task_suite_sha256: str
    baseline: PhaseResult
    evolved: PhaseResult
    delta: WinLoss
    decision: str              # "pass" | "regression" | "no_evidence" | "incomplete"
    decision_reasons: list[str]
```

Two-condition decision rule (`decide()`):
1. `evolved.pass_rate >= baseline.pass_rate` (aggregate no-regression).
2. `n_losses == 0` OR `n_wins >= 2 * n_losses` (per-task: wins need to overwhelm losses 2:1).

Both must hold to return `"pass"`; else `"regression"`. Before either is checked, a phase with no scored task (every task abstained) returns `"no_evidence"`: 0 vs 0 would otherwise tie and pass a candidate nothing measured. Otherwise, when any rep abstained, the rule is rerun on two completions of the run: every abstained rep scored against the evolved arm (baseline reps pass, evolved reps fail) and every one scored in its favour. A verdict is returned only when both completions agree, so it holds for every outcome of the missing reps; when they disagree the decision is `"incomplete"`. `delta` stays the observed win/loss (an abstained task counts as a tie), and `decision_reasons` keep the observed reasons, then name the bound and the abstained reps per arm. The 2:1 win-loss ratio is the threshold for "robustly better" given LM non-determinism — observed at ~15-20% per-task flip rate on borderline tasks, so a single flip should not dominate.

`ValidationReport.to_dict()` round-trips to `validation_report.json` written under `output/validation/<tool>/<timestamp>/`.

## SaturationReport (`evolution/core/saturation_check.py`)

In-memory only. Built by `saturation_preflight(...)` before GEPA setup, consumed by the call site in `evolve_skill` / `evolve_tool` to decide whether to abort or proceed. Not currently serialized to disk — the `holdout_per_example` list flows directly into the post-GEPA `_holdout_evaluate_with_metric` baseline-cache reuse path.

```python
@dataclass
class SaturationReport:
    band: SaturationBand                          # "healthy" | "no_headroom" | "weak_signal" | "uniform_failure"
    holdout_score: float                          # baseline mean on holdout
    holdout_n: int                                # number of holdout examples scored
    holdout_per_example: list[float]              # per-example scores (reused at post-GEPA evaluation)
    closed_loop_score: Optional[float] = None     # None when no --closed-loop-during-evolution suite
    closed_loop_n: Optional[int] = None           # number of behavioral tasks scored
    closed_loop_per_example: Optional[list[float]] = None
    suggestions: list[str] = field(default_factory=list)   # band-specific user-facing strings
    thresholds: dict[str, float] = field(default_factory=dict)   # snapshot of values that produced the band
```

`SaturationBand` is a `Literal` of four strings. `DEFAULT_THRESHOLDS` ships as `{no_headroom_synthetic: 0.99, weak_signal_synthetic: 0.95, no_headroom_closed_loop: 0.95, uniform_failure_closed_loop: 0.15}`. See `components.md`'s `saturation_check.py` section for the classifier logic.

## Evolved manifest output JSON

`output/tools/<tool>/<timestamp>/evolved_manifest.json` (deploy) and `evolved_FAILED.json` (reject) have the same shape as the input MCP-shape manifest:

```json
{
  "tools": [
    {"name": "search_files", "description": "<evolved description>", "inputSchema": {...}},
    {"name": "grep_in_terminal", "description": "<unchanged>", "inputSchema": {...}}
  ],
  "_evolution_metadata": {
    "confusable_neighbors": {"search_files": "grep_in_terminal"}
  }
}
```

Only the target tool's `description` is changed; every other tool's `description`, `inputSchema`, and any `_evolution_metadata` block are preserved verbatim. With `--apply`, the source manifest file is rewritten in place with the same preservation guarantees. With `--patch`, a unified diff of (baseline → evolved) manifest JSON is written to stdout. `--apply` and `--create-pr` splice the description into the current manifest text rather than re-serialising the run's copy, so formatting, key order and unknown keys survive.

## gate_decision.json (schema_version "5")

The structured deploy-gate decision, written to `output/<skill>/<timestamp>/gate_decision.json` on every run regardless of outcome. The schema is the **calibration substrate** — `tests/skills/test_evolve_skill_validation_flow.py:TestGrowthGateDecisionSchema` locks the field list so future calibration scripts (`jq -s '...' output/*/*/gate_decision.json`) don't break.

### Static-failure variant

Written when any candidate static check (`validate_candidate_static`: the `validate_static` checks plus `no_new_credentials`) fails on the evolved artifact (short-circuits before holdout). A `no_new_credentials` message lists credential kinds and a count, never the key itself, and the saved `evolved_FAILED.md` / `evolved_FAILED.json` has each new credential replaced by `[REDACTED:<kind>]`:

```json
{
  "schema_version": "5",
  "decision": "reject",
  "reason": "static_constraint_failure",
  "failed_constraints": ["non_empty"],
  "messages": ["Artifact is empty"],
  "knee_point": { "applied": false, "reason": "no_detailed_results" },
  "dataset": { "size_total": 60, "size_train": 21, "size_val": 17, "size_holdout": 22, "sources": {"synthetic": 60},
               "cross_split_duplicate_prompts": {"train_val": 0, "train_holdout": 0, "val_holdout": 0} }
}
```

### Unchanged-candidate variant (skills)

Written when the optimizer's selected candidate would deploy the same file as the baseline — compared after both go through `reassemble_skill`, so surrounding whitespace does not count as a change. Without `--compile-floor` (or when no floor compiled) it short-circuits before static checks, holdout scoring, and any closed-loop run, so it costs nothing beyond the optimization itself, and no `evolved_FAILED.md` is written. With a compiled floor the run continues, because the floor can still deploy when GEPA returned the seed; the unchanged candidate is only barred from shipping, so the outcome is `floor_fallback` or a full-shape reject carrying this reason.

```json
{
  "schema_version": "5",
  "decision": "reject",
  "reason": "unchanged_candidate",
  "decision_signal": "synthetic",
  "baseline_chars": 58,
  "evolved_chars": 58,
  "val_aggregate_scores": [0.81, 0.81],
  "knee_point": { "applied": true, "...": "..." },
  "dataset": { "...": "..." },
  "run_inputs": { "...": "..." },
  "pr_created": { "status": "disabled", "reason": null, "branch": null, "commit_sha": null, "url": null, "pushed": "no" }
}
```

Without this check, an unchanged body has zero growth, so the growth-quality gate reduces to a no-regression or non-inferiority test that a zero delta passes — the run would record a deploy for an artifact that changes nothing.

### Unchanged-candidate variant (tools and prompt sections)

The tool-description and prompt-section evolvers apply the same rule with `quality_gate.text_unchanged`: a candidate is unchanged when it differs from the baseline only by leading or trailing whitespace. The deployed bytes may differ (a description or prompt constant with a trailing newline is a distinct string), but an edit that touches nothing else is declined rather than scored and shipped as a change.

- **Tools** — checked after the static constraints, so a baseline that itself violates one still reports `static_constraint_failure`, and before the holdout evaluation, any closed-loop run, the benchmark hook, PR automation, `--patch` and `--apply`. The payload carries `decision_signal: "synthetic"`, `baseline_chars`, `evolved_chars`, `val_aggregate_scores`, `knee_point`, the tool `dataset` block, `run_inputs`, `pr_created`, and the tool fields (`artifact_type`, `target_tool`, `manifest_neighbor_count`, `sentinel_failures`). No `evolved_FAILED.json` is written. The tool path has no compiled floor, so this always returns early.
- **Prompt sections** — when no compiled floor exists (`--compile-floor` off, or the floor compiled empty), the run rejects before the deploy gate, so no closed-loop run is spent on the section. The payload keeps the prompt path's `decision_signal: "closed_loop"` and adds `reason: "unchanged_candidate"`, `baseline_chars`, `evolved_chars`, `elapsed_seconds`, `cost`, `val_aggregate_scores`, `run_inputs` and the section fields; `pr_created` is `disabled`, or `skipped` with the deferred-automation reason when `--create-pr` was requested. With a usable floor the deploy gate runs as usual but the unchanged section is barred from shipping, so the outcome is `floor_fallback` (baseline + floor is what deploys) or a full-shape reject carrying this reason. With `--baseline-override-file`, "unchanged" is measured against the override, so a run that only reproduces the weakened seed is rejected rather than writing it over the live section.

The unchanged-candidate reject and the gate rejects print the `--apply skipped: gate rejected (decision: reject, reason: …)` notice on stderr when `--apply` was passed — on the prompt path that is both of its rejects (`unchanged_candidate` and `closed_loop_gate`), `--apply` only; the tool path also prints the `--patch` one. The tool path's `static_constraint_failure` reject prints neither. A run that aborts without a gate verdict prints `--apply skipped: no gate verdict (decision: aborted, reason: …)` instead: a prompt-section `cl_eval_incomplete` abort (`--apply` only), and the skill and tool `cl_eval_incomplete` (pre-flight or gate) and `regression_guard_incomplete` aborts, which also print the `--patch skipped` line when `--patch` was passed.

### Benchmark-hook block (opt-in, present when `--benchmark-cmd` was set)

When the run uses `--benchmark-cmd`, the gate decision carries an extra `benchmark` block regardless of pass/fail:

```json
"benchmark": {
  "command": "pytest -k smoke",
  "exit_code": 0,                 // null on timeout / spawn error
  "duration_seconds": 12.4,
  "stdout_tail": "...4096 chars max...",
  "stderr_tail": "...4096 chars max...",
  "passed": true,
  "reason": "ok"                  // "ok" | "exit_nonzero" | "timeout" | "command_error"
}
```

When `passed=false`, the top-level `decision` is `"reject"` and `reason` is `"benchmark_failed"`. The benchmark hook only runs when the framework's own deploy gate would deploy — if `growth_quality_gate` already rejected, the hook is skipped and the `benchmark` block is absent (no point spending the user's CI budget on a variant we already decided not to ship).

### Cost-ceiling-abort variant

Written when a cost ceiling is set and either cumulative cost exceeds it (`reason: "cost_ceiling_exceeded"`) or an armed ceiling meets a remote model litellm cannot price (`reason: "unpriced_model"`, with an extra `unpriced_model` field naming the model; `cost_at_abort_usd` is the spend so far). The LM cost guard raises `CostCeilingExceeded` at the start of the next call and each CLI catches it. The ceiling is best-effort: overshoot is at most one in-flight call per worker thread plus one agent run per runner, and `cost_at_abort_usd` shows what was actually spent. The `evolve_code` gate uses the same variant (`artifact_type: "code"`, schema version `"1"`), and every `evolve_code` gate decision, aborted or not, carries `cost_summary`.

When the ceiling trips after the search has produced a candidate, the CLI also writes that candidate, overwriting any earlier file: `evolved_FAILED.md` (skill) or `evolved_FAILED.json` (tool), both with new credentials redacted, or `baseline_section.txt` plus `evolved_section.txt` (prompt section, written verbatim). The decision then carries `candidate_preserved` (true only when this run's write succeeded) and `candidate_sha256` (the hash of the bytes written; the key is absent otherwise). An unchanged candidate, or a trip inside GEPA before any candidate exists, records `candidate_preserved: false` and writes nothing. A save that fails or raises while the candidate is prepared or written is logged at WARNING, naming the file, and the run still writes the abort with `candidate_preserved: false`.

```json
{
  "schema_version": "5",
  "decision": "aborted",
  "reason": "cost_ceiling_exceeded",
  "cost_ceiling_usd": 0.50,
  "cost_at_abort_usd": 0.524,
  "cost_summary": {                              // mirrors metrics.json.cost
    "total_usd": 0.524,                          // in-process LM cost only
    "agent_cost_usd": 0.0,
    "n_agent_runs": 0,
    "n_cost_uncaptured": 0,                      // agent runs with no, or only partly, priceable cost
    "n_lm_cost_uncaptured": 0,                   // in-process LM calls litellm could not price
    "n_lm_malformed_usage": 0,                   // in-process LM calls whose usage could not be trusted; adds $0 (not priced)
    "n_stale_records_dropped": 0,                // records from an overlapping earlier run, discarded
    "total_cost_usd": 0.524,                     // total_usd + agent_cost_usd: what the ceiling meters
    "by_model": {
      "openai/gpt-4.1-mini": {
        "tokens_in_uncached": 12000,
        "tokens_in_cached": 0,
        "tokens_out": 800,
        "reasoning_tokens": 0,
        "cost_usd": 0.524,
        "calls": 28,
        "cost_uncaptured_calls": 0,
        "malformed_usage_calls": 0,
        "cache_hit_rate": 0.0
      }
    }
  },
  "run_inputs": { /* same shape as the deploy/reject variant */ },
  // Tool-path runs additionally include:
  "artifact_type": "tool_description",
  "target_tool": "search_files"
}
```

A call to a model litellm cannot price counts as uncaptured, never as $0: it increments `n_lm_cost_uncaptured` and the model's `cost_uncaptured_calls`, a warning is logged once per model, and the CLIs print a note that the recorded total is a lower bound (`uncaptured_cost_note`). A Codex row's `by_model` key has no provider prefix (for example `gpt-5-codex`, not `openai/gpt-5-codex`). Records are tagged with the run generation they started in; overlapping runs in one process are unsupported, warned about on reset, and their late records are dropped and counted in `n_stale_records_dropped`.

`decision="aborted"` is a third value alongside `"deploy"` and `"reject"` — calibration scripts that group by decision should add it to the dimension. The schema test (`TestGrowthGateDecisionSchema`) doesn't enforce this variant since it only fires on an opt-in cost ceiling and an additive third decision value doesn't break the existing required-field set.

### Provider-abort variant

Written when a provider or credential error stops the run: `HermesProviderError` (and its subclasses) or `HermesHomeError`. `HermesProviderError` is a `BaseException`, so it bypasses the ordinary stage handlers; `HermesHomeError` is a `RuntimeError`, and the same handler catches it explicitly. The handler writes this record and re-raises the same exception, so the exit code stays 2 with the existing error panel. `UnpricedModelRefused` is raised only before the search and writes no record. A bare `HermesHomeError` raised inside holdout or closed-loop scoring is a `RuntimeError` and is absorbed there as an unscored row, so that path aborts as `holdout_incomplete` or `cl_eval_failed`; the regression guard's `except Exception` absorbs it as `regression_guard_failed`. All three already keep the candidate.

The record carries `schema_version "5"`, `decision "aborted"`, `reason "provider_abort"`, `error_type` (the exception class name only; the message is never recorded), `stage`, the cost ledger (`cost_summary` for skill and tool runs, `cost` for prompt sections), `candidate_preserved`, and `candidate_sha256` (only when a candidate was preserved). Every provider-abort record also carries `run_inputs` and `lm_integrity`; tool runs add `artifact_type: "tool_description"` and `target_tool`. Prompt-section runs add `decision_signal: "closed_loop"`, `pr_created`, `artifact_type`, `target_section`, `baseline_chars`, and `saturation_preflight` (only when the pre-flight ran).

`stage` says how far the run got:

| `stage` | Meaning |
|---|---|
| `preflight` | Setup, credential preflight, dataset build (skill and tool runs) or saturation pre-flight. Nothing was spent on the search, so an early credential failure still leaves a record. |
| `optimization` | The error hit during the GEPA compile; no candidate exists. |
| `post_optimization` | A candidate exists: holdout scoring, the floor probe, the regression guard, closed-loop validation or the gate. |

When the run has a changed candidate, the CLI writes it, overwriting any earlier file: `evolved_FAILED.md` (skill) or `evolved_FAILED.json` (tool), both with new credentials redacted, or `baseline_section.txt` plus `evolved_section.txt` (prompt section, written verbatim). `candidate_preserved` is true only when that write succeeded. Without a changed candidate, `candidate_preserved` is false and a stale file left by an earlier run in a reused output directory is not touched. If the candidate save fails, `candidate_preserved` is false and a WARNING is logged; if the record write (or, for skill and tool runs, building `run_inputs`) fails, a WARNING is logged and no record is written. In every case the original error propagates.

Skill and tool runs log `Run stopped: <message>` to `run.log`. Prompt-section runs have no per-run `run.log`, so the provider message reaches only the CLI panel and the root logger, and failures in `build_backend` or suite loading write no record.

```json
{
  "schema_version": "5",
  "decision": "aborted",
  "reason": "provider_abort",
  "error_type": "HermesProviderError",
  "stage": "post_optimization",
  "candidate_preserved": true,
  "candidate_sha256": "9f2c...",
  "cost_summary": { /* same shape as the cost-ceiling variant */ },
  "run_inputs": { /* same shape as the deploy/reject variant */ },
  "lm_integrity": { /* same shape as the deploy/reject variant */ }
}
```

### Holdout-incomplete-abort variant (skill and tool paths)

Written when a holdout arm has rows that could not be scored: the forward pass or the metric raised, or the metric returned a non-finite value (for example, a judge call that raised `AdapterParseError`; a malformed score string still gets a value from `_clamp_to_unit` (0.5, 0.0 or 1.0), is not unscored, and is counted in the `judge_scores` block). A mean over a partly-scored arm is not comparable to the other arm, so the run stops without a verdict rather than scoring those rows 0.0.

```json
{
  "schema_version": "5",
  "decision": "aborted",
  "reason": "holdout_incomplete",
  "decision_signal": "synthetic",
  "holdout_failure": {
    "arm": "evolved",                            // "baseline" | "evolved"
    "n_failed": 2,
    "n_total": 10,
    "failed_indices": [0, 7],                    // positions in the holdout split
    "exception_types": {"AdapterParseError": 1, "RuntimeError": 1}   // type names only, never messages
  },
  "run_inputs": { /* same shape as the deploy/reject variant */ },
  "cost_summary": { /* same shape as the cost-ceiling-abort variant: spend up to the abort */ },
  // Present when the abort follows GEPA (evolved arm, or a baseline arm scored after GEPA):
  "baseline_chars": 4210,
  "evolved_chars": 4388,
  "growth_pct": 0.042,                           // (evolved_chars - baseline_chars) / baseline_chars
  "knee_point": { /* same shape as the deploy/reject variant */ },
  "dataset": { /* same shape as the deploy/reject variant */ },
  // Tool-path runs additionally include:
  "artifact_type": "tool_description",
  "target_tool": "search_files"
}
```

**When each arm fires.** The `baseline` arm fires from the saturation pre-flight, before GEPA starts, or, when `--no-saturation-check` skipped the pre-flight, from the post-GEPA baseline score. A pre-flight abort carries only `run_inputs` and `dataset` (plus the tool-path fields) because no candidate exists yet. It also writes no saturation-ledger row. The `evolved` arm fires from the post-GEPA holdout score and is only reached when the baseline arm scored completely, so a run that cannot reach a verdict spends no judge calls on the evolved arm.

**Files written.** `gate_decision.json` first, then `evolved_FAILED.md` (skill) or `evolved_FAILED.json` (tool) when an evolved candidate exists; a failure to write the candidate file is logged and does not change the decision. Nothing else: no `metrics.json`, `lineage.json`, `dossier.md`, `power_diagnostics.json`, search-telemetry row, PR automation, or `--apply`. The skill CLI exits 0 (`evolve()` returns without raising); the tool path returns `{"decision": "aborted", "reason": "holdout_incomplete"}`. `cost_summary` is `COST_LEDGER.summary()` at the abort, as in the cost-ceiling variant. The abort is also logged at ERROR in `run.log`, next to the per-row warnings that name each failed row and carry its exception message and traceback; those messages never reach `gate_decision.json`.

**Band re-evaluation (skill path).** When knee-point band re-evaluation scores several candidates on the holdout, one candidate with unscored rows does not abort the run. Its entry in `band_holdout.json` carries `"holdout_score": null`, `"holdout_per_example": null` and a `holdout_failure` block (`n_failed`, `n_total`, `failed_indices`, `exception_types`, no `arm`), and the other candidates are scored as usual. When the holdout exceeds 100 rows the band scores a seeded subsample (`holdout_subsample_size`): `n_total` is then the subsample size, while `failed_indices` are mapped back to positions in the full holdout split. The console prints `⚠ N of M band candidates had unscored rows; see band_holdout.json` when any candidate failed.

**Prompt-section runs.** The prompt-section pre-flight does not abort. It scores rows that raised as 0.0 (`on_unscored="score_zero"`) and maps a NaN or infinite metric value to 0.0 instead of propagating it.

### Growth-quality-gate variant (deploy or reject)

```json
{
  "schema_version": "5",
  "decision": "deploy",                          // or "reject"
  "reason": "passed",                            // or "growth_quality_gate"
  "decision_rule_used": "dual_check",            // or "no_regression_only" | "non_inferiority"
  "gate_mode": "no_regression",                  // "no_regression" | "non_inferiority"
  "inferiority_tolerance": 0.0,                  // only meaningful when gate_mode == "non_inferiority"
  "growth_pct": 0.242,                           // (evolved_chars - baseline_chars) / baseline_chars
  "required_improvement": 0.013,                 // max(0, slope * (growth - free))
  "baseline_chars": 1264,
  "evolved_chars": 1570,
  "absolute_char_ceiling": 5000,                 // static config value (EvolutionConfig.max_absolute_chars)
  "effective_absolute_char_ceiling": 5000,       // max(static_floor, 1.5 × baseline_chars) — what was actually enforced
  "growth_free_threshold": 0.20,
  "growth_quality_slope": 0.30,
  "bap_max_growth": 0.20,                        // BudgetAwareProposer's prompt target for the reflection LM
  "bap_safety_margin": 0.10,                     // BAP's safety cushion (default 0.10; lower for calibration)
  "fitness_profile": "balanced",                 // "balanced" | "compression" | "growth"
  "proposer_mode": "balanced",                   // "compression" | "balanced" | "growth" — which BudgetAwareProposer template ran
  "baseline_per_example": [0.5, 0.6, /* ... */],  // float per holdout example
  "evolved_per_example":  [0.51, 0.61, /* ... */],
  "avg_baseline": 0.6,
  "avg_evolved":  0.605,
  "bootstrap": {
    "mean":         0.005,
    "lower_bound": -0.020,
    "upper_bound":  0.030,
    "n_examples":   22,
    "n_resamples":  2000,
    "confidence":   0.90
  },
  "win_loss": {
    "n_wins":             14,                     // count of holdout examples where evolved > baseline
    "n_losses":            5,
    "n_ties":              3,
    "worst_regression":  -0.30,                   // most-negative per-example delta (evolved - baseline)
    "worst_improvement":  0.45                    // most-positive per-example delta
  },
  "run_inputs": {
    "seed":                42,
    "iterations":          10,
    "optimizer_model":     "openai/gpt-4.1",
    "reflection_model":    "openai/gpt-5-mini",
    "eval_model":          "openai/gpt-4.1-mini",
    "eval_dataset_size":   150,
    "holdout_ratio":       0.50,
    "quality_gate_preset": "default",
    "eval_source":         "synthetic"
  },
  "failed_constraints": [],                       // names from ConstraintResult.constraint_name
  "messages": [],                                 // human-readable summaries
  "knee_point": {
    "applied":                  true,
    "fallback":                  "knee",          // or "static_failed_all"
    "epsilon":                   0.0588,          // 1/n_val by default
    "band_size":                 4,
    "picked_idx":                12,
    "picked_val_score":          0.95,
    "picked_val_rank_in_band":   3,               // 1-indexed
    "picked_body_chars":         412,
    "gepa_default_idx":          5,
    "gepa_default_body_chars":   1572,
    "band_roster": [                              // sorted by val_score desc
      {"idx": 5,  "val_score": 0.997, "body_chars": 1572},
      {"idx": 12, "val_score": 0.95,  "body_chars": 412}
    ]
  },
  "dataset": {
    "size_total":   60,
    "size_train":   21,
    "size_val":     17,
    "size_holdout": 22,
    "sources":     {"synthetic": 60},             // or {"sessiondb_claude_code": 12, "golden": 8, ...}
    "cross_split_duplicate_prompts": {"train_val": 0, "train_holdout": 0, "val_holdout": 0}
  }
}
```

### Effective absolute-char ceiling

`absolute_char_ceiling` records the static `EvolutionConfig.max_absolute_chars` value (default 5000). `effective_absolute_char_ceiling` records `max(static_floor, 1.5 × baseline_chars)` — what the validator actually enforced. The two are equal for skills with baseline ≤ ~3300 chars; for larger skills the effective ceiling scales with baseline so artifacts that already exceed 5000 don't auto-reject pre-gate.

### BAP-related fields

`bap_max_growth` is the proposer's prompt target for the reflection LM (decoupled from `growth_free_threshold`; see `EvolutionConfig.bap_max_growth`, default 0.20). `bap_safety_margin` is the cushion the proposer subtracts from `max_growth` to absorb the LM's overshoot tendency (default 0.10).

### `fitness_profile`

Records which composite-weighting profile the LLM judge used: `balanced` (default, 0.5/0.3/0.2 for correctness/procedure/conciseness), `compression` (0.4/0.2/0.4), or `growth` (0.6/0.4/0.0).

### `proposer_mode`

Which `BudgetAwareProposer` prompt template generated the candidates: `compression` (cut redundancy, stay under budget), `balanced` (direction-agnostic, soft target with ±20% tolerance), or `growth` (add only what feedback identifies as missing). Mapping: `fitness_profile == "growth"` → `proposer_mode == "growth"`; `fitness_profile == "balanced"` → `proposer_mode == "balanced"`; `fitness_profile == "compression"` (and any unrecognized value) → `proposer_mode == "compression"`. Recorded explicitly so historical runs stay analysable if the mapping changes in the future.

### `win_loss` block

Per-example win/loss decomposition computed from `baseline_per_example` and `evolved_per_example`. The deploy/reject logic does not consume this block — it's pure information for users who want to see the distribution behind the aggregate mean (e.g., "60% wins / 40% losses" vs. "100% small wins" can have the same mean lift but very different operational risk).

### `regression_guard` block (skill and tool paths, `--closed-loop-regression-guard`)

Present whenever the guard is on — by default on every skill or tool run with a closed-loop suite, unless `--no-closed-loop-regression-guard` — on every growth-quality-gate outcome. It is `{"ran": false, "reps": 3}` when the candidate was already rejected, because the guard only spends on a candidate that would deploy. Otherwise:

```json
"regression_guard": {
  "ran": true,
  "reps": 3,
  "guards": ["t1", "t2"],
  "vetoing": ["t1"],
  "partial_drops": [],
  "undecided": [],
  "inconclusive": ["t3"],
  "per_task": {"t1": {"baseline": [3, 3], "candidate": [0, 3]}},
  "suite_sha256": "…",
  "cost_usd": 1.74,                              // in-process LM cost plus agent spend (total_cost_usd)
  "artifact": "evolved"
}
```

- `per_task` holds `[passed, scored]` rep counts for each arm; abstained reps are `reps − scored`.
- A **guard** is a task the baseline passed on all `reps` scored reps.
- A guard is **vetoing** when the candidate failed all `reps` scored reps. Any vetoing task rejects the run with `reason: "regression_guard"`. That reason takes precedence over `benchmark_failed`, because a vetoed candidate never reaches the benchmark hook. It also takes precedence over `unchanged_candidate`, which can co-occur only when the compiled floor was the deploy candidate.
- `artifact` is `"evolved"` or `"compiled_floor"`, whichever was checked. On the skill path both arms are whole SKILL.md files with frontmatter, as they would ship.
- On the tool path `artifact` is always `"evolved"` (there is no compiled floor). Each arm is the target tool's description staged as a single-tool manifest and spliced into the live Hermes tool file (`--closed-loop-hermes-repo`); the validator backs the file up and restores it. Tool rejects save the candidate as `evolved_FAILED.json`.
- If the guard itself fails (a runner or sandbox error, or a result without rep counts), the run is written as `decision: "aborted"`, `reason: "regression_guard_failed"` with `regression_guard_exception`. The candidate is saved as `evolved_FAILED.md` (`evolved_FAILED.json` on the tool path), so a candidate never deploys without a verdict. A cost-ceiling abort inside the guard uses the cost-ceiling variant instead and carries no `regression_guard` block.
- The console warns when no task passed every baseline rep, because then the guard tested nothing.
- **Partial drops** are guards the candidate passed on some reps. They are reported, not vetoed.
- **Undecided** tasks had an abstained rep, the baseline passed every rep it scored, and the candidate passed none of the reps it scored (or has no result), so filling the missing reps could still make the task a veto. When no task is vetoing and any is undecided, the run is written as `decision: "aborted"`, `reason: "regression_guard_incomplete"` and the candidate is saved as `evolved_FAILED.md` (`evolved_FAILED.json` on the tool path). A veto takes precedence: the run rejects with `regression_guard` first.
- **Inconclusive** tasks had an abstained rep in either arm but could not become a veto, whatever the missing reps scored. They are never guards and never veto.
- The suite is the whole file named by `--closed-loop-during-evolution`, even under `--compile-floor`.
- On the skill path the candidate is what would ship, so it is the compiled floor when the floor deploys.
- `run_inputs.regression_guard` is `true` (with `regression_guard_reps`) on every outcome while the guard is on, `false` on every outcome of a suite run that opted out, and absent on a run without a suite.

### `run_inputs.closed_loop_artifact_format` (skill path)

`"whole_file"` on every written decision of a skill run given `--closed-loop-during-evolution`. It means the closed-loop validator installed `reassemble_skill(frontmatter, body)`, the same file deploy writes, for every baseline, candidate and floor probe. Runs without the field predate that change. They installed the body alone, so Claude Code fell back to the directory name and first body line as the skill's description, and their saturation bands, closed-loop pass rates and gate verdicts are not directly comparable with `"whole_file"` runs. The field is absent on runs without a suite and on the tool path. The saturation ledger (`saturation_ledger.jsonl`) carries the same `closed_loop_artifact_format` on each skill row. Rows for aborted pre-flights have no `gate_decision.json` to join to, so the ledger marks them itself. Tool rows record `null`.

### `deletion_report` block (skill and tool paths)

What the live baseline contains that the artifact this run wrote does not. On the skill path the artifact is `evolved_skill.md` on deploy, or `evolved_FAILED.md` on reject; it is the compiled floor when the floor deployed, or when a floor deploy was rejected afterwards (by the regression guard or the benchmark hook). Like `win_loss`, the deploy/reject logic never reads it. It exists because a shrinking candidate needs no improvement to deploy, so in the `healthy` band the judge's holdout mean is its only deploy evidence.

```json
"deletion_report": {
  "headings": {"baseline_total": 4, "not_found": ["Lessons"]},
  "prose":    {"baseline_total": 12, "not_found": ["Never force-push the release branch; ..."]},
  "code":     {"baseline_total": 5, "not_found": ["make check"]}
}
```

- Skill path: bodies are compared, not full files; frontmatter is carried over unchanged.
- Tool path: the target tool's `description` string is compared, baseline against candidate; other tools in the manifest are not. Prose is split into **sentences** there (`prose_units="sentence"`), because most tool descriptions are a single paragraph and a paragraph-level comparison hides a dropped sentence. The splitter never splits inside inline code or parentheses or after a common abbreviation, and tables and blockquotes stay whole. A short sentence (fewer than three content words) counts as kept when one candidate sentence contains all of its content words, so merging two short sentences isn't reported. On 82 real descriptions, sentence units listed a dropped sentence 90–96% of the time (paragraph units 17–20%) and flagged 4 of 25 hand-written meaning-preserving paraphrases (paragraph units 1 of 25).
- `baseline_total` counts unique baseline units of that kind. `not_found` lists them in baseline order.
- **Headings** are ATX or setext headings, matched on normalised text.
- **Code** is each inline span and each non-empty fenced-block line, matched exactly after whitespace is collapsed. A changed flag therefore lists the old command.
- **Prose** units are paragraphs, each list item, each table row, and blockquotes. A unit is listed when no single candidate unit keeps at least half of its content words, i.e. ASCII words of three or more characters that aren't common function words. A unit with fewer than three content words is matched on normalised text (case and whitespace) instead, as is non-Latin prose, which has no content words. This is a lexical test: a reworded unit can be listed, and a deleted near-duplicate of a surviving unit is not.
- A comment block (`<!-- … -->` starting a line and closed later) is skipped. A mid-line or never-closed `<!--` is ordinary text. Fences may be indented, e.g. under a list item.
- **Not recognised:** indented (non-fenced) code blocks, tables without leading pipes, and setext headings over multi-line paragraphs. These are read as prose.
- The block is present on every growth-quality-gate outcome on both paths, including closed-loop-primary rejects and benchmark failures on the main path. It is absent from the early-return decisions: `unchanged_candidate`, `static_constraint_failure`, the `cl_eval_failed`, `cl_eval_incomplete`, `holdout_incomplete` and `regression_guard_incomplete` aborts, and the cost-ceiling abort.
- It is `null` if the report could not be built. That failure is logged and never affects the decision.
- It's an additive key, so `schema_version` stays `"5"`.

### `neighbor_routing` block (tool path)

Which holdout rows the candidate took from, or recovered for, the other tools in the manifest. The tool gate pools every holdout row, so a candidate that pulls neighboring tools' rows onto the target can still deploy when it wins as many target rows. The block is a report: `"enforced": false`, it never vetoes, and `decision`, `reason`, `growth_pass` and `growth_constraints` are computed without it. It comes from the tool each arm chose on the holdout predictions the run already scored, so it costs no LM calls.

```json
"neighbor_routing": {
  "available": true,
  "enforced": false,
  "target_tool": "search_files",
  "label_source": "synthetic",
  "n_rows": 15,
  "n_neighbor_rows": 3,
  "n_baseline_correct_neighbors": 3,
  "n_neighbor_tools": 1,
  "n_unmatched_gold": 0,
  "min_support": 10,
  "veto_eligible": false,
  "neighbor_accuracy": {
    "baseline": 1.0,
    "evolved": 0.0
  },
  "target_accuracy": {
    "baseline": 0.0,
    "evolved": 1.0
  },
  "lost": 3,
  "lost_to_target": 3,
  "recovered": 0,
  "captured": 3,
  "target_gained": 12,
  "target_lost": 0,
  "mcnemar_p": 0.125,
  "per_neighbor": {
    "list_directory": {
      "rows": 3,
      "baseline_correct": 3,
      "lost": 3,
      "recovered": 0,
      "captured": 3
    }
  },
  "lost_rows": [
    "d45e17307400986f",
    "1d10ebf19000ecf2",
    "cc0b022b8caa5536"
  ],
  "captured_rows": [
    "d45e17307400986f",
    "1d10ebf19000ecf2",
    "cc0b022b8caa5536"
  ]
}
```

- A **neighbor row** is a holdout row whose gold tool is in the manifest and is not `target_tool`. A **target row** has `target_tool` as its gold. Gold outside the manifest is counted in `n_unmatched_gold` and `n_rows` only.
- **Chosen tool** is parsed from the selector's `chosen_tool` output the same way the judge parses it. Blank or free-form output is the empty choice; a single token that names no manifest tool is kept as written. Either way the row counts as lost when the baseline was right.
- `lost` counts baseline-correct neighbor rows the evolved arm gets wrong; `lost_to_target` is the subset it routed to `target_tool`. `recovered` counts neighbor rows the baseline got wrong and the evolved arm gets right. `captured` counts neighbor rows the baseline did not send to the target and the evolved arm does. Recovered rows are reported beside lost ones and never netted against them.
- `neighbor_accuracy` and `target_accuracy` are per-arm accuracy on neighbor and target rows; each side is `round(x, 4)`, or `null` when there are no such rows. `target_gained` and `target_lost` are the target-row counterparts of `recovered` and `lost`.
- `mcnemar_p` is the exact one-sided binomial probability that losses outnumber recoveries by chance, unrounded (`1.0` when there are no discordant rows).
- `per_neighbor` breaks the counts down by gold neighbor tool, in name order. `lost_rows` and `captured_rows` list row ids: a hash of the task text, gold label and source, so the block carries no task text. Duplicate task text gives repeated ids.
- `label_source` is the holdout rows' `source` values, comma-joined. On synthetic runs the gold labels are the generator LM's `correct_tool`, not human labels, so a neighbor row can carry a wrong gold.
- `veto_eligible` is `n_baseline_correct_neighbors >= min_support`, with `min_support` 10. With less baseline-correct support than that, a loss count is too small to act on. No veto exists today; the field records whether one could have been considered.
- When the block cannot be built it is `{"available": false, "enforced": false, "reason": ..., "target_tool": ...}`. `choices_unavailable`: the baseline or evolved arm has no recorded per-row tool choices (for example a scorer that returns scores only). `misaligned_rows`: lengths, ids, or a non-`RowChoice` entry don't line up, so pairing would be wrong (logged at ERROR). `report_error`: building the block raised (logged at ERROR with the traceback). `choices_unavailable` is logged at WARNING. A future veto must abort on `misaligned_rows` and `report_error` rather than treat them as "nothing lost".
- The block is present on every growth-quality-gate outcome on the tool path, including closed-loop-primary decisions. It is absent from the early-return decisions: `unchanged_candidate`, `static_constraint_failure`, and the aborts.
- The console prints a one-line summary, and a deploy PR body gets a "Neighbor routing (report only)" section when the block is available and rows were lost or captured.
- It's an additive key, so `schema_version` stays `"5"`.

### `lm_integrity` block (every gate decision)

Written by `write_gate_decision` from `COST_LEDGER.integrity_summary()` unless the caller supplies a well-formed one, on every outcome of the skill, tool, prompt-section and code paths, aborts included. Additive: no `schema_version` changes (the code path is at `"2"`).

```jsonc
"lm_integrity": {
  "n_truncated": 0,                    // responses whose final state was truncated
  "n_unknown_completion": 0,           // responses whose completion could not be verified
  "n_served_model_mismatch": 0,        // remote-endpoint calls served by a different model
  "by_role": {                         // role: task, judge, reflection, dataset_gen, relevance, unscoped
    "reflection": {
      "gpt-5-mini": {                  // requested model, provider prefix dropped
        "responses": 40, "cache_hits": 0, "truncated": 0, "unknown_completion": 0,
        "unknown_reasons": {},         // reason -> count
        "max_output_tokens": [32000],  // effective caps seen (null when none was set)
        "served_models": {"gpt-5-mini-2025-08-07": 40},   // "<unreported>" when absent
        "served_model_mismatch": 0,
        "cost_status": {"priced": 40, "unpriced": 0, "malformed_usage": 0}
      }
    }
  }
}
```

`cost_status` counts metered calls; a cache hit is not metered. A Tier 4 repair LM runs unscoped, so its effective cap appears under `by_role.unscoped`, not in `run_inputs`. The cost-ceiling-abort variant carries it too.

### `judge_scores` block (every gate decision)

Written by `write_gate_decision` from `COST_LEDGER.judge_score_summary()` unless the caller supplies a well-formed one, immediately before `lm_integrity`, on every outcome of the skill, tool, prompt-section and code paths, aborts included. It is always present on a written decision; a skill or tool dry-run writes none, while the prompt-section dry run writes one with zero counts after its ledger reset. Code-path decisions carry zero counts because that path has no judge. Additive: no `schema_version` changes (the code path is at `"2"`). An absent key means the decision was written by an older version; zero counts mean a run whose judges produced no off-format string.

```jsonc
"judge_scores": {
  "n_scores": 120,                    // score strings parsed
  "n_off_format": 3,                  // n_scores minus by_class.clean
  "by_class": {"clean": 117, "clamped": 0, "suspected_scale": 3, "non_finite": 0, "unparseable": 0},
  "by_judge": {                       // judges and arms sorted; only those that parsed a string
    "skill_judge": {
      "holdout/baseline": {"n_scores": 60, "clean": 58, "clamped": 0, "suspected_scale": 2, "non_finite": 0, "unparseable": 0},
      "search": {"n_scores": 60, "clean": 59, "clamped": 0, "suspected_scale": 1, "non_finite": 0, "unparseable": 0}
    }
  }
}
```

Each string is classified, and `_clamp_to_unit` returns:

| Class | Meaning | Value returned |
|---|---|---|
| `clean` | a finite number in `[0, 1]` | the number |
| `clamped` | a finite number below 0 or above 100 | 0.0 or 1.0 |
| `suspected_scale` | a number above 1 up to 100 (a 0-10 or 0-100 scale), or a fraction, percent or "out of" form such as `8/10`, `80%` | 1.0 for a number above 1; 0.5 for a fraction or percent form |
| `non_finite` | NaN or an infinity | NaN and -inf give 0.0, +inf gives 1.0 |
| `unparseable` | any other string `float()` cannot parse | 0.5 |

The neutral 0.5 comes only from strings `float()` cannot parse. The counts report the policy; they do not change it: no gate reads them and no row becomes unscored.

The unit is the score string parsed, not the judged example. A resubmitted straggler or a cache-hit re-parse counts again, so `n_scores` can exceed the number of judged rows.

Judges are the closed set `skill_judge`, `tool_judge`, `save_call_judge`. Arms are the closed set `search`, `holdout/baseline`, `holdout/evolved`, `holdout/preflight baseline`, `holdout/band`, `holdout/unlabelled`, `holdout/other`. `search` means outside any holdout pass, so GEPA's baseline-versus-candidate scoring is not separable there; the prompt-section closed-loop gate's and floor probe's memory-save judge calls also count under `search`, since only `score_holdout_rows` passes set an arm. A holdout pass takes its arm from its label; a label that is none of the named ones is `holdout/band` for a band re-evaluation, `holdout/unlabelled` for none, and `holdout/other` otherwise.

Invariants, enforced by `validate_judge_scores_block` on a supplied block: exact key sets, non-negative integer counts, each row's `n_scores` equal to the sum of its classes, `n_scores` equal to the sum of the rows, each `by_class` total equal to the sum of the rows, and `n_off_format` equal to `n_scores` minus `clean`.

The judge-score counts and their warnings store and log no raw judge text: a warning for an off-format string carries the judge, class, arm and string length only, and is capped at the first three per judge and class across arms, reset with the ledger.

### `reflection_proposals` and `reflection_incomplete`

The skill, tool and prompt-section gate decisions written after a GEPA search carry `reflection_proposals: {"attempted", "truncated", "unverified"}`, the counts the proposer saw. `reason: "reflection_incomplete"` replaces `unchanged_candidate` only when GEPA produced the result and every attempted proposal (at least one) was truncated or unverified. On the skill MIPROv2 fallback the reason stays `unchanged_candidate` and `reflection_proposals` reports the counts GEPA observed before failing.

`holdout_failure.exception_types` and `band_holdout.json` entries may name `LMOutputTruncated` or `LMOutputUnverified`: a task or judge reply that was cut off or unverifiable leaves its row unscored.

### `run_inputs` block

Records the inputs to the run so a third party with the artifact alone can reproduce the result: seed, iterations, model versions (optimizer/reflection/eval), `reflection_max_tokens` (the `REFLECTION_MAX_TOKENS` output cap of the GEPA reflection LM), dataset size + holdout ratio, the resolved `--quality-gate` preset name, and the eval source.

### Decision rule mapping
- `decision_rule_used == "no_regression_only"` ⟺ `required_improvement == 0.0` AND `gate_mode == "no_regression"` (default). Pass requires `bootstrap.mean >= 0` within 1e-12 (`SCORE_TIE_TOLERANCE`), so a passing run can record a `bootstrap.mean` just below 0 (down to -1e-12).
- `decision_rule_used == "non_inferiority"` ⟺ `required_improvement == 0.0` AND `gate_mode == "non_inferiority"`. Pass requires `bootstrap.lower_bound >= -inferiority_tolerance` (inclusive, within the same 1e-12 tie tolerance; a `null` lower bound rejects) (Decagon-style; recommended for compression-focused runs at small N).
- `decision_rule_used == "dual_check"` ⟺ `required_improvement > 0`. Pass requires `bootstrap.mean ≥ required_improvement` AND `bootstrap.lower_bound > 0`, both within the 1e-12 tie tolerance (a `> 0` bound must exceed 0 by more than 1e-12).

### Knee-point applied/skipped
- `knee_point.applied: false` lands when MIPROv2 fallback fired (no `detailed_results` on the optimized module).
- `knee_point.applied: true` always carries the full diagnostic block.

### Tool-path additions (`artifact_type == "tool_description"`)

Runs of `evolution.tools.evolve_tool` write the same schema with four extra top-level fields, plus the `neighbor_routing` block described above:

| Field | Type | Notes |
|---|---|---|
| `artifact_type` | `"skill" \| "tool_description"` | Present on every gate decision. Skill runs always set `"skill"`. |
| `target_tool` | `str \| None` | Set only when `artifact_type == "tool_description"`. The tool whose description was optimized. |
| `manifest_neighbor_count` | `int \| None` | Set only on tool runs. Equals `len(manifest.tools) - 1` — the number of confusable peers the selector had to disambiguate against. |
| `sentinel_failures` | `int \| None` | Set only on tool runs. Count of reflection-LM outputs the proposer rejected for failing sentinel preservation. A high count signals the reflection LM is struggling with the constraint and the run may be wasting iterations. |

`dataset.categories` namespace is **disjoint per eval source** on the tool path. Synthetic runs produce `{"target_correct": N, "confusable_neighbor": N, "regression_detection": N}` from the three-bucket generator. SessionDB runs produce `{"agreed": N, "misselection": N}` from the confidence-banded judge: `"agreed"` means the judge concurred with the agent's actual tool choice, `"misselection"` means it disagreed at confidence ≥0.85 and `expected_behavior` was flipped to the judge's pick. Skill runs use `{"general": N}`. Calibration scripts should branch on `run_inputs.eval_source` before interpreting the category mix.

`dataset.dropped_tools` is a list of `[name_hint, reason]` 2-lists naming schemas the source adapter saw but couldn't parse statically (e.g., dicts built from function calls, descriptions that aren't literal strings / name refs / f-strings). Empty `[]` on the MCP-JSON path where nothing is dropped; populated on the Hermes Python-source path so users see what was excluded from evaluation.

#### SessionDB-only fields (`run_inputs.eval_source == "sessiondb"`)

| Field | Type | Notes |
|---|---|---|
| `dataset.sessiondb_drops` | `dict[str, int]` | Per-reason drop counts across the two pipeline stages. Importer keys: `short_task`, `slash_command`, `secret`, `no_tool_calls`, `non_manifest`, `duplicate` (further copies of a prompt already kept), `conflicting_tool` (every copy of a prompt mined with more than one manifest tool), `cross_split` (every copy of a single-tool prompt whose copies hash to different splits; the tool miner only, as the skill path has no `sessiondb_drops` and prints and logs its count instead). Judge keys: `judge_irrelevant`, `judge_error`, `noisy_middle`, `low_confidence`, `unknown_correct_tool`. Judge keys are absent when zero candidates reached the judge stage. |
| `dataset.dropped_non_manifest_count` | `int` | Pulled out of `sessiondb_drops["non_manifest"]` as a top-level int so calibration scripts don't have to know the inner key set. Counts session invocations of tools that exist in the historical session but not in the current manifest under evolution. |
| `dataset.rebuild_drift` | `dict` | Present only when the dataset was mined and saved by this run (`--eval-source sessiondb`). How the rebuild moved the prompts recorded in `mined_split.json`, counted over distinct digests: `previous` (`snapshot`, `bootstrap`, `none`, `not_mined`, `incompatible` or `unreadable`), `reason` (for `unreadable` or `incompatible`, why the record could not be compared: the file and the exception, the line and field at fault, or the field with its found and expected values, never a row's text; `null` otherwise), `accepted` (true when the rebuild would have blocked and `--accept-split-drift` accepted it), `recorded_prompts`, `recorded_holdout`, `holdout_kept`, `holdout_to_train`, `holdout_to_val`, `train_val_to_holdout`, `seed_changed`, `ratios_changed`, `recorded_seed` and `recorded_ratios` (all four `null` unless `previous` is `snapshot`), `seed` and `ratios`. A rebuild blocks when `previous` is `bootstrap`, `unreadable` or `incompatible`, or when any prompt crossed the boundary; blocked and unaccepted, it exits 1 before saving, so a decision carries this block only when it was clean or accepted. |

#### Cross-split audit (skill and tool paths)

| Field | Type | Notes |
|---|---|---|
| `dataset.cross_split_duplicate_prompts` | `{"train_val": int, "train_holdout": int, "val_holdout": int}` | Present on every decision that carries a `dataset` block, whatever the eval source. Counts distinct prompts (by `prompt_dedup_key`) shared by each pair of splits. Newly mined datasets report zeros; a non-zero count, which also prints a warning, means validation or holdout scores include prompts the optimizer trained on — typically a dataset mined before prompt dedup and reloaded with `--dataset-path` or as a golden set. Deduplicate or regenerate it. Detection only: no split or decision changes. |

#### Grouped-dataset field (skill and tool paths)

| Field | Type | Notes |
|---|---|---|
| `dataset.holdout_group_index` | `list[int]` | Present with `split_groups`. Per holdout row, in holdout order (the order of `baseline_per_example` / `evolved_per_example`), a 0-based session ordinal (a lineage for Hermes): named sessions (lineages for Hermes) numbered by sorted key, then each ungrouped row its own ordinal in row order — the order the session bootstrap resamples them in. Passing these ordinals to `paired_bootstrap` as `groups` with the recorded per-row scores reproduces the recorded `bootstrap` block exactly; no session key is stored. |
| `dataset.split_groups` | `{"train": int, "val": int, "holdout": int}` | Present only when some example carries a `split_group` (today: `--eval-source sessiondb` on either path). Counts **distinct** groups per split, an ungrouped row counting as one; for Hermes a group is a lineage, not a physical session. When some group holds more than one holdout row, the paired bootstrap resamples groups (see the `paired_bootstrap` return dict); with fewer than `min_holdout_groups` (15) holdout groups it has no interval, and the run prints a warning saying so. A grouped dataset whose split leaves val empty exits before optimization on the skill path (the tool path's holdout exit already catches it). |

### Schema v5 additions

v5 adds always-present `decision_signal` and `pr_created` fields, plus a closed-loop-primary field group that is present only when the deploy gate was decided on closed-loop signal rather than the synthetic holdout.

| Field | Type | Notes |
|---|---|---|
| `decision_signal` | `"synthetic" \| "closed_loop"` | Always present. Which signal the deploy gate actually decided on. `"closed_loop"` lands when the run executed CL-primary scoring (closed-loop tasks gained ≥ `cl_required_gain` AND synthetic non-inferiority held); `"synthetic"` otherwise. Calibration scripts should branch on this before interpreting `bootstrap` vs `cl_tasks_gained`. |
| `pr_created` | `dict` | Always present. Shape-stable across `--create-pr` on/off and across success/failure. Keys: `status` (`"created" \| "skipped" \| "failed" \| "disabled"`), `reason` (`str \| None`), `branch` (`str \| None`), `commit_sha` (`str \| None`), `url` (`str \| None`), `pushed` (`"yes" \| "no" \| "unknown"`; `"unknown"` when the push's outcome could not be settled by `ls-remote`). `"disabled"` is the default when `--create-pr` is off. A PR refused because `origin/<base>`'s copy no longer matches the scored baseline is `status: "skipped"` with `reason: "base_changed: …"` (no worktree, nothing pushed); a Python `*_SCHEMA` tool source records `reason: "pr_unsupported_source: …"`; a renderer that raised for another reason is `status: "failed"` with `reason: "render failed: <ExceptionType>: <msg>"`, also before anything is pushed. A `"failed"` block that `create_pr` returned exits 5; one recorded for an exception raised by or around `create_pr` (`reason: "<ExceptionType>: <msg>"`) is written before the exception is re-raised, so that run exits 1. Either way it keeps `decision: "deploy"`, and `branch`, `commit_sha` and `pushed` say how far the PR got. |
| `deploy_target` | `dict` | Present on deploy verdicts that reached the deploy step (not on rejects or aborts); on the code path only with `--create-pr`. What `--apply` / `--create-pr` compared before writing. `unit`: `"file"` (skill `SKILL.md`, code tool file), `"selector_surface"` (tool: the sorted name and description of every tool) or `"section"` (prompt: the live section text). `path`: the target. `read_sha256`: the unit's hash when the run read it (`null` when absent, e.g. a Claude region not yet written). `checks`: one entry per attempted write, `{writer: "apply" \| "create_pr", against: <path> or "origin/<base>:<relpath>", found_sha256, result: "matched" \| "refused" \| "skipped" \| "error", reason}`. `found_sha256` is in the unit's hash space: the hash read on a match, the hash of what was found on a refusal (`null` when absent; the raw-byte hash for an undecodable or malformed target). `reason` is `null`, `"target_changed"`, `"target_locked"` (a validator holds the Hermes target), `"plugin_cache"` and `"pr_unsupported_source"` (both with `result: "skipped"`), or `"<ExceptionType>: <msg>"` for a non-drift write failure (`result: "error"`). A `create_pr` check is recorded when the renderer compared `origin/<base>`, and a failed PR records one `error` check carrying its reason; a PR that stopped before either records none. `refused`: true when any check refused. A refusal leaves `decision: "deploy"` and the CLI exits 4. |

#### Closed-loop-primary fields (`decision_signal == "closed_loop"`)

Written by `evolution/core/quality_gate.py::append_cl_decision_fields` when the gate decision is taken on closed-loop signal. The `cl_eval_incomplete` aborts carry a subset: the skill and tool evolvers write the gate-stage one inline, and `write_cl_baseline_incomplete_abort` writes the pre-flight one (`stage: "preflight"`) with `decision_signal`, `stage`, `baseline_closed_loop_errored_tasks`, `saturation_band`, `band_trigger_score`, `run_inputs`, `cost_summary` (`COST_LEDGER.summary()` at the abort, same shape as the cost-ceiling variant) and the tier's `dataset` block (plus `artifact_type` and `target_tool` on the tool path).

| Field | Type | Notes |
|---|---|---|
| `baseline_closed_loop_per_example` | `list[float]` | Per-task closed-loop scores (0.0/1.0) for the baseline artifact. On the skill path this is the gate draw's own baseline arm (`baseline_cl_pairing: "gate_paired"`); on the tool path it is the pre-flight vector (`preflight_unpaired`). |
| `preflight_baseline_closed_loop_per_example` | `list[float]` | The pre-flight's baseline vector, recorded beside the paired baseline for contrast only. Present on every skill CL-primary verdict; absent on the tool path, where the baseline is the pre-flight vector. |
| `baseline_cl_pairing` | `"gate_paired" \| "preflight_unpaired"` | Whether both arms come from one gate report (`gate_paired`, every skill CL-primary verdict) or the baseline is a separate, earlier draw (`preflight_unpaired`). `append_cl_decision_fields` raises `ValueError` on any other value. |
| `evolved_cl_draw_provenance` | `"fresh_gate_draw" \| "cache_hit_of_search_draw" \| "cache_hit_of_preflight_draw"` | How the evolved arm was obtained. A cache hit of the search draw is the draw that selected the winner. On a split suite (`--closed-loop-gate-primary` or `--compile-floor`) the gate cache never serves the search, so the draw is fresh unless the winner's text equals the baseline or baseline+floor, which the pre-flight already drew (`cache_hit_of_preflight_draw`). |
| `closed_loop_gate_scope` | `dict` | Skill CL-primary verdicts (including `--closed-loop-gate-primary`). `split` (`"holdout"` when the suite was split, else `"whole_suite"`), `n_gate_tasks`, `n_train_tasks` (`null` when not split) and `holdout_ratio` (`null` when not split, and when the suite pins its `split` sides, since no ratio was applied). |
| `cl_gate_null_false_pass` | `dict` | Skill CL-primary verdicts (including `--closed-loop-gate-primary`). `n_gate_tasks`, `reps` (1), `required_gain`, `worst_case_p` (0.5) and `rate`: the exact trinomial tail chance that the required gain passes a candidate no better than baseline. See the table below. |
| `floor_skipped_reason` | `"baseline_abstained" \| "no_paired_baseline"` | Skill CL-primary verdicts only. Present when a `--compile-floor` fallback was not judged: the floor's own draw had an abstained baseline task, or the verdict had no paired baseline. |
| `floor_baseline_abstained_tasks` | `list[str]` | Present only with `floor_skipped_reason: "baseline_abstained"`: the baseline task ids that abstained in the floor's draw. |
| `cl_noise_floor_passes` | `float` | The A/A noise floor in tasks: the sum of per-task flip rates over the gated task ids, computed exactly and persisted as a float. The noise term of the required pass-count gain is `floor(this) + 1` tasks (the gain must strictly exceed the floor); `0.0` when no usable sidecar applied. |
| `noise_floor_ignored_reason` | `str` | Skill and tool CL-primary verdicts with `--noise-aware-gate`, only when the A/A sidecar was not used: its `noise_sidecar_unusable_reason` (malformed shape, no verdict accounting, degenerate, different suite/reps/model, malformed flips) or that no sidecar exists. The legacy zero-tolerance gate ran. |
| `noise_floor_missing_task_ids` | `list[str]` | Skill and tool CL-primary verdicts with `--noise-aware-gate` only, and only when non-empty: gate task ids the noise sidecar has no per-task flip for (sorted). The noise bar sums only the tasks the sidecar measured, so these tasks add nothing to it. |
| `evolved_closed_loop_per_example` | `list[float]` | Per-task closed-loop scores for the evolved artifact (0.0/1.0 per task). Same length and task order as `baseline_closed_loop_per_example`. |
| `evolved_closed_loop_errored_tasks` | `list` | Task identifiers (or empty) of evolved closed-loop tasks with at least one abstained rep. Empty list is the common case; a non-empty list aborts the run (`reason: "cl_eval_incomplete"`, `stage: "gate"`). |
| `baseline_closed_loop_errored_tasks` | `list` | Baseline tasks with at least one abstained rep. On the pre-flight abort (`reason: "cl_eval_incomplete"`, `stage: "preflight"`, `baseline_errored_draw: "preflight"`) it is written before the band is acted on and before any GEPA or optimization spend (the pre-flight's own spend has already happened). On a skill gate-stage abort (`stage: "gate"`) it lists the baseline tasks that abstained in the gate draw, with `baseline_errored_draw: "gate"`; it is `[]` there when only the evolved arm abstained. The tool path's gate-stage abort always writes `[]`; the gate-draw baseline list is skill-path only. Deploy and reject CL-primary payloads do not carry it. |
| `baseline_errored_draw` | `"preflight" \| "gate"` | Which draw the baseline abstention was found in. Present with a non-empty `baseline_closed_loop_errored_tasks` on the skill path. |
| `stage` | `"preflight" \| "gate"` | On every `cl_eval_incomplete` payload: where the abstention was found. |
| `cl_tasks_gained` | `int` | `int(sum(evolved)) - int(sum(baseline))` — the net delta of tasks passing closed-loop. The CL-primary gate requires this to meet `cl_required_gain`. |
| `cl_required_gain` | `int` | The CL-primary threshold the run had to clear, computed from `growth_pct` via the CL-primary slope/free-threshold constants. At least `1` for any non-zero growth. |
| `synthetic_sanity_check` | `dict` | The non-inferiority guard that runs alongside CL-primary. Keys: `tolerance` (float), `baseline_mean` (float), `evolved_mean` (float), `neutralized` (bool), `passed` (bool). `passed` is computed on the means the gate compared with the tie-tolerant rule `(evolved - baseline) >= -tolerance`; under `--closed-loop-gate-primary` the evolved synthetic mean is neutralized to the baseline for that comparison, so `neutralized` is `true` and `passed` is trivially true while `evolved_mean` stays the raw value. |
| `evolved_cl_eval_cost_usd` | `float` | Cost in USD attributable to the evolved closed-loop evaluation pass — surfaces the CL-primary path's incremental spend. In-process LM cost plus agent spend (`total_cost_usd`). |
| `band_trigger_score` | `dict` | Pre-flight scores that decided whether CL-primary fired. Keys: `holdout` (`float \| None`), `closed_loop` (`float \| None`). |
| `validator_agent_model` | `str` | The LiteLLM model id used for the closed-loop validator agent. Recorded so historical decisions stay analysable if the default changes. |

`cl_gate_null_false_pass.rate` is the worst case (`p = 0.5` per task win or loss) chance that `evolved - baseline >= required_gain` for a candidate no better than baseline, at one rep per task. The table is for `required_gain` 1, the `+1` rule, where the rate is at least 25% for any gate size; growth or `--noise-aware-gate` can raise `required_gain`, and the recorded `rate` uses the actual value:

| Gate tasks | Required gain | Null false-pass rate |
|---|---|---|
| 2 | 1 | 5/16 (31.3%) |
| 3 | 1 | 11/32 (34.4%) |
| 4 | 1 | 93/256 (36.3%) |
| 5 | 1 | 193/512 (37.7%) |
| 6 | 1 | 793/2048 (38.7%) |

The console warns (`CL-primary gate null false-pass ...`) above 10%, so the warning fires on every skill CL-primary verdict at `required_gain` 1; it is a disclosure, not a stop.

### `holdout_looks` block (all three tiers)

Present on deploy and reject verdicts written at an evolver's final `gate_decision.json` write; absent from aborts, dry runs and early unchanged-candidate or static-constraint rejects. Written by `evolution/core/holdout_looks.py::record_holdout_looks`. The skill and tool paths record it before `--create-pr` runs, so the PR's gate decision carries the same block.

```json
"holdout_looks": {
  "ledger_scope": "shared",
  "counter": "local_ledger",
  "surfaces": {
    "synthetic": {"sha256": "9f2c...", "n": 53, "prior_looks": 2}
  }
}
```

| Field | Type | Notes |
|---|---|---|
| `ledger_scope` | `"shared" \| "run_local"` | `shared`: the run dir sits under an `output/` tree and the verdict was appended to `output/holdout_looks.jsonl`. `run_local`: no `output/` ancestor (or the run dir is named `output`), so nothing is appended. |
| `counter` | `"local_ledger"` | Counts this machine's ledger only; reruns elsewhere are invisible. |
| `surfaces` | `dict` | Keyed by holdout surface name. Each entry: `sha256` (digest of the scored holdout content), `n` (row count) and `prior_looks` (earlier verdicts with the same surface and digest; `null` when `run_local` or the ledger failed). Surfaces: `synthetic` (the synthetic holdout) and, when the gate decided on closed-loop signal, `closed_loop` (the gate suite) for skills and tools; `closed_loop` (the holdout suite) for prompt sections. |
| `ledger_error` | `str` | Present only when ledger I/O raised an `OSError`; the exception type name. The failing surface and every later one get `prior_looks: null` (earlier surfaces keep their real counts), and the verdict is unaffected. Undecodable bytes in the ledger are not an error: they are skipped like any malformed line. |

A mined holdout keeps its conversations across rebuilds but gains or loses rows as the session pool changes, so its digest changes with them: `prior_looks` counts only looks at the identical holdout and undercounts for overlapping mined holdouts. Counting looks per conversation is not implemented.

Each ledger line in `output/holdout_looks.jsonl` is `{surface, sha256, n, artifact, artifact_type, run_id, decision}`: digests, counts and ids, never task text. The ledger is shared, forward-only and POSIX-locked. A prior look prints a warning; it never blocks a deploy.

### Prompt-section additions (`artifact_type == "prompt_section"`)

Runs of `evolution.prompts.evolve_prompt_section` (Phase 3) write the same `schema_version` "5" envelope but a **deliberately different field set** from the skill/tool variant, because the deploy gate is a closed-loop pass-rate / win-loss decision, **not** a paired-bootstrap one. There is no synthetic classification signal for a system-prompt section — every candidate is scored behaviorally by a real `hermes -z` against a curated suite — so the bootstrap substrate doesn't apply.

```json
{
  "schema_version": "5",
  "artifact_type": "prompt_section",
  "target_section": "MEMORY_GUIDANCE",
  "decision": "deploy",                          // "deploy" | "reject" | "denied" | "dry_run" | "aborted"
  "decision_signal": "closed_loop",              // always "closed_loop" on this path
  "baseline_chars": 1840,
  "evolved_chars": 2104,
  "growth_pct": 0.143,                           // (evolved_chars - baseline_chars) / baseline_chars
  "closed_loop": {
    "decision": "pass",                          // "pass" | "regression" | "no_evidence" | "incomplete" (ValidationReport.decision)
    "decision_reasons": ["pass_rate 0.92 >= baseline 0.75", "n_wins 4 >= 2*n_losses 0"],
    "baseline_pass_rate": 0.75,
    "evolved_pass_rate": 0.92,
    "n_wins": 4,
    "n_losses": 0,
    "n_ties": 8,
    "abstained_reps": {"baseline": 0, "evolved": 0},       // abstained reps per arm, on every outcome
    "abstained_tasks": {"baseline": [], "evolved": []},    // tasks with at least one abstained rep
    "noise_aware": false                                   // whether --noise-aware-gate was requested
  },
  "sentinel_failures": 1,                         // reflection-LM outputs the proposer rejected for breaking sentinel preservation
  "elapsed_seconds": 412.6,
  "cost": { /* same shape as cost_summary: total_usd + by_model + the uncaptured counters and total_cost_usd */ },
  "run_inputs": { /* seed, iterations, models + the prompt-section extras below */ },
  "saturation_preflight": { /* present whenever the pre-flight ran; see below */ },
  "routing": { /* present when the holdout has skill_select tasks; see below */ },
  "pr_created": { "status": "skipped", "reason": "prompt_section_pr_unsupported", "branch": null, "commit_sha": null, "url": null, "pushed": "no" }
}
```

`schema_version` stays `"5"`: `saturation_preflight`, `routing` and the `run_inputs` extras are additive keys.

**Fields this variant carries** (and the tool/skill variant does not, or differs on):

| Field | Type | Notes |
|---|---|---|
| `artifact_type` | `"prompt_section"` | Disjoint from `"skill"` / `"tool_description"`. |
| `target_section` | `str` | The `prompt_builder.py` constant whose text was evolved (e.g. `MEMORY_GUIDANCE`). |
| `decision` | `"deploy" \| "reject" \| "denied" \| "dry_run" \| "aborted"` | `"denied"` lands on a saturation pre-flight default-deny; `"dry_run"` when the run was asked to evaluate without splicing; `"aborted"` on cost-ceiling / interrupt, and when the closed-loop gate is `incomplete` (`reason: "cl_eval_incomplete"`, `stage: "gate"`; see below). |
| `decision_signal` | `"closed_loop"` | Always `"closed_loop"` here — the synthetic value never appears on this path. |
| `baseline_chars` / `evolved_chars` / `growth_pct` | int / int / float | Size telemetry; growth informs the closed-loop required-gain threshold but is not gated on a bootstrap. |
| `closed_loop` | `dict` | `{decision, decision_reasons, baseline_pass_rate, evolved_pass_rate, n_wins, n_losses, n_ties, abstained_reps, abstained_tasks, noise_aware}` — the deploy gate's primary evidence (sourced from `ValidationReport` over the behavioral suite). `abstained_reps` is the abstained-rep total per arm and `abstained_tasks` the tasks with at least one abstained rep, so a run that finished with abstentions is visible on every outcome. |
| `sentinel_failures` | `int` | Count of reflection-LM proposals rejected for failing sentinel preservation (same meaning as the tool path). |
| `elapsed_seconds` / `cost` | float / dict | Wall-clock + per-model cost ledger. |
| `run_inputs` | `dict` | Reproduction inputs. Besides the shared keys (seed, iterations, models, `eval_source: "closed_loop"`) it carries `split` (`"pinned"` when every suite row sets `split`, else `"ratio"`), `holdout_ratio` (the effective ratio, `null` when pinned), `n_train` / `n_holdout`, `fitness_reps`, `gate_reps`, `max_growth`, `saturation_ceiling`, `suite_sha256`, `baseline_sha256` (of the starting text: the override file's contents when given, else the live section), `skills_src_tree_sha256` (`skills_tree_sha256` of the run-wide catalog, `null` without one), `row_skills_src_tree_sha256` (suite-relative path → tree hash of every distinct row-level `skills_src`), `valset` (always `"train"`: GEPA selects on the train split for every suite), `agent_tools` and `agent_model`. Written identically on every outcome. |
| `saturation_preflight` | `dict` | Present on every outcome after the saturation pre-flight ran (absent with `--skip-saturation-check` and on dry runs): `holdout_score` (the baseline's mean per-task pass rate on the holdout at `fitness_reps`, abstained reps excluded per task, a fully abstained task scoring 0.0), `holdout_n`, `thresholds` (the band thresholds used; `no_headroom_synthetic` is the one this path reads, replaced by `--saturation-ceiling` when set), `ceiling`, `reps` / `expected_reps` / `abstained_reps` (agent runs during the pre-flight, and `holdout_n × fitness_reps`) and `valid` (`reps == expected_reps > 0` and `abstained_reps / reps <= 0.05`; a task whose scorer raised is scored 0.0 under `on_unscored="score_zero"` and shows up only as missing reps). With `--saturation-ceiling`, an invalid pre-flight denies the run (`reason: "invalid_preflight"`). |
| `routing` | `dict` | Present when the holdout has `skill_select` tasks (main path only — it needs the gate's report). `arms.{baseline,evolved}.{positive,negative}`: `tasks`, `attempted_reps`, `scored_reps`, `abstained_reps`, `abstention_rate`, `passed_reps`, `builtin_calls` (Skill calls without the `cl-candidate:` prefix, `<invalid>` excluded), `per_task` (pass rate, `null` with no scored rep). `deltas.positive` (`metric: "accuracy"`, better when > 0) and `deltas.negative` (`metric: "false_trigger_rate"`, evolved − baseline of 1 − pass rate, better when < 0): `pairs`, `dropped_one_arm`, `dropped_both_arms`, `mean`, `lower_bound`, `upper_bound` — a 90% paired bootstrap over tasks (2000 resamples, seed 42) on tasks both arms scored; `null` with no pair. `validity`: `valid`, `reasons`, `max_abstention_rate` (0.05), `max_unpaired_fraction` (0.10) — invalid when any arm/class abstains above the first, any class loses more than the second of its tasks to unpaired drops, or a class has no paired task (no interval). `bootstrap`: the interval settings. |
| `pr_created` | `dict` | Shape-stable with the skill/tool path, but the prompt-section path currently emits a `status: "skipped"` block (PR automation for in-place `prompt_builder.py` splices is not wired). |
| `deploy_target` | `dict` | Same shape as on the skill/tool path, with `unit: "section"`. `read_sha256` is the hash of the live section when the run read it, which under `--baseline-override-file` is not `run_inputs.baseline_sha256`. Written on every deploy verdict; `deployed_section.txt` holds the text `--apply` wrote (or would have written), including a compiled floor's baseline-plus-floor text. The prompt path writes no `metrics.json`. |

**Fields the prompt-section variant deliberately OMITS.** A reader or calibration script must not assume these are present — they exist only on the skill/tool (paired-bootstrap) path:

- `bootstrap` — no per-example bootstrap CI decides the gate; it is win-loss, not a resampled mean. (A routing suite's `routing.deltas` carries paired task-level intervals, recorded for analysis, not used by the gate.)
- `avg_baseline` / `avg_evolved` — no synthetic holdout mean. The analogous numbers live inside `closed_loop` as `baseline_pass_rate` / `evolved_pass_rate`.
- `dataset` — there is no synthetic eval dataset and no `dataset` block with per-source/per-category counts; the behavioral suite is the JSONL passed via `--tasks`. `run_inputs` records the run config and the suite sha (`suite_sha256`), not a dataset block.
- `knee_point` — Pareto knee-point selection over a synthetic valset doesn't apply; candidates are chosen on behavioral score.

#### Incomplete-gate variant (prompt section)

When `closed_loop.decision` is `"incomplete"` (abstained reps could still change the verdict), the run writes `decision: "aborted"`, `reason: "cl_eval_incomplete"` and `stage: "gate"`; on the prompt path only this `cl_eval_incomplete` payload carries `stage` (the cost-ceiling and rate-limit aborts do not). The payload is the usual full shape, with `closed_loop.abstained_reps` and `closed_loop.abstained_tasks` naming what was left open. Nothing deploys and `--apply` is skipped. The run writes `gate_decision.json` and nothing else: no `lineage.json`, `dossier.md` or search-ledger row. The function returns `{"decision": "aborted", "reason": "cl_eval_incomplete"}`. The abort is logged at ERROR in `run.log` with the abstaining tasks per arm, and the uncaptured-cost warning prints when any agent run's cost was uncaptured.

#### Saturation-denied variant (prompt section)

When the saturation pre-flight default-denies (non-healthy band, non-interactive context, no `--force-saturation-check`) — or, with `--saturation-ceiling`, whenever the band is non-healthy (on a TTY too, and overriding `--force-saturation-check`) — the prompt-section gate writes `decision: "denied"` and carries a `saturation_band` field naming the band that triggered the denial, plus the `saturation_preflight` block:

```json
{
  "schema_version": "5",
  "artifact_type": "prompt_section",
  "target_section": "MEMORY_GUIDANCE",
  "decision": "denied",
  "decision_signal": "closed_loop",
  "reason": "saturated_baseline",                // or "invalid_preflight" (only with --saturation-ceiling)
  "saturation_band": "no_headroom",              // the prompt path can only reach no_headroom (or healthy, on an invalid_preflight denial)
  "saturation_preflight": { /* score, thresholds, reps, expected_reps, abstained_reps, valid */ },
  "baseline_chars": 1840,
  "run_inputs": { /* ... */ },
  "pr_created": { /* disabled block */ }
}
```

`saturation_band` appears only on the `"denied"` decision (it records why the run never started); it is absent on `deploy` / `reject` / `dry_run`.

## metrics.json (deploy-only summary)

Written to `output/<skill>/<timestamp>/metrics.json` only on deploy. Top-level summary for quick scanning:

```json
{
  "skill_name": "obsidian",
  "timestamp": "20260428_165005",
  "iterations": 10,
  "optimizer_model": "openai/gpt-4o-mini",
  "eval_model": "openai/gpt-4o-mini",
  "baseline_score": 0.93,
  "evolved_score": 0.9083333333333333,
  "improvement": -0.021666666666666723,
  "baseline_size": 1172,
  "evolved_size": 438,
  "train_examples": 9,
  "val_examples": 4,
  "holdout_examples": 6,
  "elapsed_seconds": 80.44,
  "constraints_passed": true,
  "baseline_sha256": "<64 hex chars>",
  "evolved_sha256": "<64 hex chars>"
}
```

`baseline_sha256` and `evolved_sha256` are the SHA-256 of the bytes of the sibling artifact files (`baseline_skill.md` / `evolved_skill.md` for a skill, `baseline_manifest.json` / `evolved_manifest.json` for a tool). The artifacts are written as utf-8 bytes with no newline translation on any platform (skill text is read with universal newlines, so it has LF line endings; the file need not end in a newline), so `sha256sum` of each file equals the recorded value; the hash covers the text actually shipped, which on a floor deploy is the floor text.

Note: `gate_decision.json` is the source of truth for the deploy decision and contains far richer detail — `metrics.json` is a convenience summary for scanning runs.

### `validation_aborted.json`

Written by `python -m evolution.validation.closed_loop --max-cost-usd` instead of `validation_report.json` when the ceiling trips (exit 3):

```json
{
  "reason": "cost_ceiling_exceeded",
  "cost_ceiling_usd": 2.0,
  "cost_at_abort_usd": 2.31,
  "cost_summary": { /* CostLedger.summary(): total_usd, agent_cost_usd, n_cost_uncaptured, n_lm_cost_uncaptured, total_cost_usd, by_model */ },
  "tool": "patch",
  "tasks_sha256": "…"
}
```

## SKILL.md format

The framework expects `SKILL.md` files to have YAML frontmatter delimited by `---` markers, then a markdown body:

```markdown
---
name: github-code-review
description: Review GitHub pull requests with structured feedback
version: 1.0
---

# GitHub Code Review

You are reviewing a pull request. For each changed file:

1. Identify the intent of the change
2. Check correctness against the file's existing patterns
3. ...
```

`load_skill()` parses the frontmatter into `name` + `description` strings (other fields are preserved verbatim in the `frontmatter` string but not parsed). `reassemble_skill()` rejoins frontmatter + evolved body. `load_skill()` also accepts a skill directory and reads its `SKILL.md`. Skills whose header has no opening or closing `---` line, or lacks `name:` or `description:` inside the header, fail the `skill_structure` constraint.

## paired_bootstrap return dict (`evolution/core/stats.py`)

```python
{
    "mean":         float,    # sample mean of (evolved - baseline) per-example diffs
    "lower_bound":  float,    # (1-confidence)/2 percentile of bootstrap means
    "upper_bound":  float,    # (1+confidence)/2 percentile of bootstrap means
    "n_examples":   int,      # len(baseline_scores)
    "n_resamples":  int,      # bootstrap iterations (default 2000)
    "confidence":   float,    # two-sided confidence level (default 0.90)
    # Only when the holdout is grouped and some session holds more than one row:
    "resampled_by": "group",
    "n_groups":     int,      # independent sessions (an ungrouped row counts as one)
    "min_groups":   int,      # EvolutionConfig.min_holdout_groups (15)
    "session_mean_delta": float,  # mean of per-session mean deltas (sensitivity number)
    "interval_available": bool,   # False below min_groups: lower/upper_bound are null
    "reason":       "too_few_groups",  # only when there is no interval
}
```

`lower_bound` / `upper_bound` are percentile bounds of the bootstrap means (plain percentile). On a grouped holdout they come from resampling sessions, and below `min_groups` sessions they are `null`, which makes non-inferiority and `dual_check` reject. Without groups, or when no session holds more than one row, the dict is exactly the row-resampling one above.

This dict is consumed verbatim by `validate_growth_with_quality()` and serialized into `gate_decision.json` under `bootstrap`. Calibration scripts depend on these key names.

## Tier-4/5 artifacts (code repair + sentinel)

The code-repair (Tier 4) and triage-sentinel (Tier 5) paths write their own on-disk artifacts, distinct from the GEPA `gate_decision.json` above. Write locations: `output/code/<tool-stem>/<ts>/` (single-tool repair), `output/code_campaign/<ts>/` (measurement campaign), `output/monitor/<ts>/` (sentinel); the noise/discrimination sidecars sit next to their suite as `<suite>.jsonl.noise.json` / `.discrimination.json`.

### Code-path `gate_decision.json` (`artifact_type == "code"`)

Written by `evolution/code/evolve_code.py`. Unlike the GEPA variants (bootstrap CI, knee-point, synthetic dataset) this gate is **deterministic-test / oracle** based — no judge, no bootstrap.

```json
{
  "schema_version": "2",
  "artifact_type": "code",
  "decision_signal": "deterministic_test",
  "decision": "deploy",
  "reason": "visible+held-out pass, surface frozen, regression floor green",
  "target_tool": "tools/foo.py",
  "visible_test": "tests/tools/test_foo_a.py",
  "holdout_test": "tests/tools/test_foo_b.py",
  "repair":  {"fixed": true, "fixed_round": 1, "rounds_used": 1},
  "guards": {
    "repair_passed_visible": true,
    "freeze_ok": true, "freeze_violations": [],
    "changed_files": ["tools/foo.py"], "file_scope_ok": true,
    "source_unchanged": true,
    "holdout": {"passed": true, "exit_code": 0, "duration_seconds": 0.35,
                "counts": {"passed": 4}, "base_counts": {"failed": 1, "passed": 3},
                "lost": [], "newly_unobserved": []},
    "floor": {"ran": ["tests/tools"], "new_failures": [], "lost": [], "newly_unobserved": [],
              "base_failure_count": 0, "repaired_failure_count": 0,
              "base_counts": {"passed": 41}, "repaired_counts": {"passed": 41},
              "collect_errors": [], "deselected": [],
              "duration_seconds": 1.2, "is_full_suite": false}
  },
  "run_inputs": {},
  "full_suite": {}
}
```

`decision_signal` is `deterministic_test` (held-out-split model) or `oracle_match` (campaign/measurement model). `holdout` / `holdout_test` / `visible_test` belong to the held-out gate; the **oracle** variant instead carries `test` (the full fix-commit test file), `bug_tests` (list), `oracle_failure_count`, `guards.bug_tests_passed`, `guards.bug_tests_unobserved` and a `guards.oracle_match` block — there `guards.floor` is often `null` because oracle-match over the full file *is* the regression check. `full_suite` is the optional `--benchmark-cmd` block, which carries the same `shell` key as the skill/tool `benchmark` block (`"bash -o pipefail"` or `"/bin/sh"`), and may add `downgraded_from: "deploy"` if it demoted a pass.

**Outcome vocabulary.** The code gates read one outcome per pytest node from a run-root plugin, not an exit code: `passed | failed | error | skipped | xfailed | xpassed`. Only `passed` passes. A node that was deselected, never reported or no longer collected is not a pass either, and a collector that failed to collect counts as a failure. `counts` / `base_counts` / `repaired_counts` / `oracle_counts` are `{outcome: n}` tallies of these.

Schema `"2"` guard keys:

- `guards.source_unchanged` — `true` only on a verdict that passed every check, the last one before the verdict included. `false` when the target file differed from the source the gate measured at some check: `guards.source_changed_stage` names the stage (`before held-out run`, `after floor baseline run`, `after restore`, `before verdict`, `after full-suite benchmark`, ...) and the run rejects with `<tool> changed during <stage>`, plus ` (unreadable: <error>)` when the file could no longer be read. Absent on any other reject, and on the SWE-bench oracle branch, which reads files through a shell and is not source-checked. The check compares the file as read, with line endings normalized; it does not notice a write to any other worktree file.
- `guards.holdout` (held-out gate) — `passed` is the held-out run's own clean pass, so a run that only skipped can still record `passed: true` and be rejected: the reject `reason`, `lost`, `newly_unobserved` and the counts are authoritative, not `passed`. `counts` is the repaired run's tally and `base_counts` the same split run on the base source (`null` for a new file, which has no base). `lost` are nodes the base passed that the repair did not; `newly_unobserved` are nodes the base ran to a verdict that the repair skipped, xfailed, deselected or dropped. A skip-only split rejects with `decision.holdout_output_tail` set.
- `guards.floor` — adds `lost`, `newly_unobserved`, `base_counts`, `repaired_counts`, `collect_errors` and `deselected` next to `new_failures`. A floor compares full outcome sets: roster growth is allowed, a repo's own marker filter is allowed when both arms deselect the same tests, and a difference in deselection means the runs are not comparable and rejects.
- `guards.bug_tests_unobserved` (oracle gate) — the bug tests that did not run and pass (skipped, xfailed, deselected or unreported); `bug_tests_passed` is `false` whenever it is non-empty.
- `guards.oracle_match` (oracle gate) — `comparable` (`false` when the full-file run was incomplete, deselected or had collect errors; `deselected` and `collect_errors` are listed, while an incomplete run has no key of its own and is named in `reason`), and when comparable `new_vs_oracle`, `lost`, `newly_unobserved`, `oracle_failure_count`, `oracle_scope_size`, `counts` and `oracle_counts`. The oracle is the upstream fix's own run, so a test it skipped is not held against the repair.

The oracle gate's SWE-bench form (selected by passing `oracle_failures` instead of `oracle_outcomes`) keeps the failure-set comparison and the original `oracle_match` keys. Calling the gate with neither, or with `oracle_outcomes` that are not complete evidence (incomplete, deselected or with collect errors), raises `ValueError`.

A reject names its cause in `reason`. The held-out and floor refusals attach the run's output tail (`holdout_output_tail`, `floor_output_tail`); the oracle gate's bug-test and scope refusals carry only `reason`. A repair refused before any proposal, because its unrepaired run could not serve as a reference, rejects with `repair did not produce a fix that passes the visible test: <why>`. A bug-test run that is not complete evidence names the cause, for example `pytest exited 1 but its session recorded 0`. A test run that recorded nothing, or that left a collected test unreported, never reads as "nothing failed": it raises instead of returning an empty failure set.

A cost-ceiling abort on the code path is written by the shared writer with the current `GATE_SCHEMA_VERSION` (`"2"`), so it carries the same `schema_version` as a verdict.

### `power_diagnostics.json`

Written beside `gate_decision.json` by the skill and tool evolvers
(`evolution/core/power_report.py`). **Diagnostics only** — no gate reads them, and a
structural test pins that the values are consumed by nothing but the console line.

```json
{
  "n_examples": 10,
  "observed_mean_difference": 0.08,
  "decision_rule": null,
  "alpha_describes": "the lower bound of the paired bootstrap interval",
  "continuous": {"mde": 0.062, "n": 10, "sd_diff": 0.079, "alpha_one_sided": 0.05,
                 "power": 0.8, "ddof": 1, "method": "normal-approximation",
                 "is_lower_bound": true}
}
```

`mde` is the smallest effect this sample size could reliably detect: when the observed
difference falls below it, a passing gate is not evidence of a win. `alpha_one_sided` is
derived from the same `confidence` the bootstrap uses, because the gate consumes only the
interval's lower bound — and `decision_rule` records when the run actually decided by some
other means (the closed-loop constraint discards the interval entirely), so the alpha is
not read as governing a rule that never ran. `is_lower_bound` is always true: this uses the
normal approximation, while the exact noncentral-t value is larger — by about 11% at n=8
and 5% at n=16 — so the figure understates, which is the safe direction for a diagnostic
about what a sample could not see.

Continuous regime only. A paired-binary companion was written and withdrawn before release:
`|p01 - p10| <= p01 + p10` is a hard algebraic bound, and the normal approximation violates
it whenever `n * discordance < 6.18`, which covers this project's entire operating range.
Doing it properly needs the Connor form and real pass/fail counts rather than differences in
continuous judge scores.

The file is **absent** on runs that abort before scoring, which means "not computed" rather
than "nothing to detect".

### `repair_trace.json`

Per-round repair record for human review (`evolution/code/trace.py`). No per-hunk attribution.

```json
{
  "tool": "tools/foo.py",
  "visible_test": "tests/tools/test_foo_a.py",
  "holdout_test": "tests/tools/test_foo_b.py",
  "fixed": true, "fixed_round": 1, "rounds_used": 1,
  "rounds": [
    {"round": 1, "proposed": true, "freeze_violations": [], "test_passed": true, "output_tail": "PASSED"}
  ],
  "final_diff": "--- live_baseline\n+++ deployed\n@@ ... @@\n-    return 0\n+    return a + b",
  "containment": {"sandboxed": true, "mechanism": "sandbox-exec", "platform": "darwin"}
}
```

`containment` records how confined the test execution actually was. `sandboxed: true`
means writes outside the run dir and the OS temp roots were denied by the kernel — reads,
process-exec and network are not restricted, so it prevents corrupting the checkout or home
directory rather than providing isolation. `null` means the run environment reported no
posture (the SWE-bench env and test fakes duck-type the runner), which is deliberately
distinct from `false`: unknown must never read as known-unconfined.

### `campaign_ledger.jsonl` + `campaign_report.json`

The campaign ledger is append-only/resumable; one line per organism (or skip reason). `deploy_reachable` is a majority of seeds.

```jsonl
{"status": "organism", "tool": "tools/approval.py", "fix_sha": "7f1b2b45…", "seeds": [true, false, false], "deploy_reachable": false}
{"fix_sha": "934fbe3c…", "tool": "tools/ansi_strip.py", "status": "source_missing"}
```

Every ledger row carries `gate_schema_version`; a row without it predates the field and counts as schema `"1"`. A campaign refuses to start or resume (exit 2) on a ledger holding any row of another schema or any row it cannot read (blank lines are skipped), and the SWE-bench campaign does the same, because mixing two decision rules would make one estimate. Start a new `--output-dir`. A sentinel `attempt` block carries the same `gate_schema_version`.

Skip `status` ∈ `source_missing` / `too_large` / `worktree_failed` / `not_valid` / `run_inconclusive`. `not_valid` means no test the buggy parent fails is one the upstream fix ran and passed; `run_inconclusive` means a run that had to be complete evidence was not (the fix's own full-file run included). `campaign_report.json` reduces the ledger to cluster-honest, **organism-level** estimands (`campaign_report.py`):

```json
{
  "n_organisms": 20,
  "deploy_reachable": {"k": 12, "n": 20, "fraction": 0.60,
                        "wilson": [0.387, 0.781],
                        "cluster_bootstrap": {"mean": 0.602, "ci_low": 0.40, "ci_high": 0.80, "p_below_kill": 0.0}},
  "icc": 0.326, "design_effect": 1.65, "effective_n": 36.3,
  "pooled_per_seed_rate_FOR_CONTRAST": {"k": 41, "n": 60, "rate": 0.683, "wilson_DISHONEST": [0.558, 0.787]},
  "kill_line": 0.10, "verdict": "GREEN", "aborted_on_cost": false,
  "cost_summary": {}
}
```

The `_FOR_CONTRAST` / `_DISHONEST` key suffixes are intentional — the pooled per-seed rate ignores seed correlation (ICC) and overstates precision, so it is recorded only for contrast, never as the headline. `cost_summary` has the same `total_usd` + `by_model{…}` shape as `metrics.json`. (Real instances: `reports/asymmetry_campaign_report.json` and `_n46.json`.)

### `triage_queue.json` + `triage_report.md`

Sentinel scan output (`evolution/monitor/queue.py`); `--attempt-top` annotates rows in place via `attempt.py`.

```json
{
  "schema_version": "1", "repo": "/path/to/repo", "since_days": 90,
  "n_candidates": 2, "by_kind": {"dependency_regression": 1, "bug_fix": 1},
  "candidates": [
    {"rank": 1, "kind": "dependency_regression", "tool": "tools/foo.py", "test": "tests/tools/test_foo.py",
     "fix_sha": "7f1b2b45…", "parent_sha": "6855d177…", "committed_at": "2026-05-23T02:59:13-07:00", "score": 2.0,
     "attempt": {"status": "attempted", "correct_seeds": 2, "seeds": 3, "deploy_reachable": true}}
  ],
  "cost_summary": {}
}
```

`attempt.status` ∈ `attempted` / `cost_ceiling` / `source_missing` / `too_large` / `worktree_failed` / `not_valid` / `run_inconclusive` (the `correct_seeds`/`seeds`/`deploy_reachable` fields appear only for `attempted`); `cost_summary` is present only when `--attempt-top` ran. `triage_report.md` renders a ranked markdown table (`#`, `kind`, `tool`, short `fix` sha, `committed` date) plus the propose-only disclaimer and the ready-to-run attempt command.

### Orchestrator: `run_history.jsonl` + `summary.json`

`python -m evolution.orchestrator` writes one `run_history.jsonl` row per phase (keyed by `spec_index:phase:name`; a later row for the same key supersedes an earlier one), then `summary.json` and `summary.md` under the run root. A row carries `schema_version`, `run_id`, `spec_index`, `phase`, `name`, `status` (`passed` / `failed` / `aborted` / `denied`, or `skipped` for a `--dry-run` row), `decision` (the gate's, `missing` when no `gate_decision.json` was written), `exit_code`, `run_dir`, `create_pr`, `argv`, `started_at`, `ended_at`, `error`, and three keys read from the gate's `pr_created` block: `pr_status`, `pr_pushed` and `pr_branch`, each `null` when the block or the key is absent or not a string. A row whose `pr_status` is `failed` has `status: "failed"` and is not re-run by `--resume`.

`summary.json` holds `schema_version`, `run_id`, `n_phases`, `by_status`, `by_decision`, `deployable` (`phase`, `name`, `run_dir` of each passed deploy), `pr_not_opened`, `stopped_early` and `phases` (the rows). `pr_not_opened` lists each failed phase whose PR failed as `{phase, name, run_dir, branch, pushed}`, with `branch` and `pushed` from `pr_branch` and `pr_pushed`; `summary.md` prints it under "PR not opened", with `—` for a null value.

### `lineage.json` + `dossier.md` (GEPA runs)

`lineage.json` (`evolution/core/lineage.py`) persists a GEPA run's candidate ancestry so the deployed diff is reviewable; absent on the MIPROv2 fallback (no `parents`).

```json
{
  "schema_version": "1", "deployed_idx": 2, "best_idx": 1, "n_candidates": 3,
  "seed_text": "…", "live_baseline_text": "…",
  "selection": {"method": "knee_point"}, "suite_sha256": "…", "decision": "deploy",
  "candidates": [
    {"idx": 2, "parents": [0], "val_aggregate": 0.65, "val_subscores": [0.7, 0.6],
     "discovery_eval_count": 8, "text": "…", "is_best": false, "is_deployed": true}
  ]
}
```

`deployed_idx` is explicit because the knee-point selector may pick a candidate other than GEPA's `best_idx`; `seed_text` vs `live_baseline_text` separates pre-GEPA drift from search changes. Both files are written on rejects too: `decision` is the run's `"deploy"` or `"reject"` (absent in older files); `deployed_idx` / `is_deployed` name GEPA's selected candidate, so read them with `decision`, and on a compiled-floor run the floor replaced that candidate as the artifact (see `dossier.md`). `suite_sha256` is the hash of the closed-loop suite file the run loaded (`""` without one); under `--compile-floor` the gate scores that file's holdout split, which the file and the run's seed determine. `dossier.md` (`evolution/core/dossier.py`) renders that lineage as a maintainer-local review: selection rationale (val_aggregate vs seed, candidate position, discovery count, lineage depth), an optional pre-GEPA-drift diff (when `seed_text != live_baseline_text`), and the live-baseline → deployed diff. On a reject it opens with "Decision: reject — this artifact was not deployed" and labels the diff "rejected candidate" (or "rejected compiled floor"). Local artifact only — never a PR body, no per-hunk attribution.

### Suite sidecars: `<suite>.jsonl.noise.json` / `.discrimination.json`

Written next to a suite by `evolution/validation/noise_calibration.py` and `suite_discrimination.py`.

```json
// <suite>.jsonl.noise.json — A/A noise floor
{"spurious_strict_win_rate": 0.0, "spurious_regression_rate": 0.25, "mean_per_task_flip": 0.15,
 "per_task_flip": {"task_a": 0.2}, "runs": 4, "reps": 1, "suite_sha256": "…", "agent_model": "gpt-5-mini",
 "aborted": false, "n_scored": 8, "n_abstained": 0, "scored_fraction": 1.0, "is_degenerate": false}

// <suite>.jsonl.discrimination.json — per-task discrimination labels
{"labels": {"task_1": "discriminative"}, "baseline_rates": {"task_1": 0.3}, "ceiling_rates": {"task_1": 0.8},
 "flips": {"task_1": 0.05}, "summary": {"discriminative": 1}, "reps": 2, "suite_sha256": "…",
 "agent_model": "sonnet", "recommendation": "…",
 "per_task": {"task_1": {"baseline_rate": 0.3, "ceiling_rate": 0.8, "flip": 0.05, "label": "discriminative"}}}
```

A noise sidecar with a repeated JSON key fails to load with `<path>: duplicate key 'k'`, raised from the loader rather than treated as unusable.

The gate uses the sidecar only when `suite_sha256` matches the suite it runs, `reps` is an integer equal to its per-task reps, `runs` is a positive integer, `agent_model` matches (compared only when both are set, after stripping a LiteLLM provider prefix) and `is_degenerate` is the boolean `false` (a sidecar without it predates abstention tracking and is not used); every `per_task_flip` must be a verdict fraction recoverable with `limit_denominator(2*runs)`. Otherwise the gate runs without a floor and records `noise_floor_ignored_reason`.

`is_degenerate` is `true` when `scored_fraction < 0.5` — an all-abstain probe measures nothing and must not be read as a perfectly-stable suite. Discrimination labels: `too_easy` / `discriminative` / `unfillable` / `noise_limited` / `baseline_fails`.
