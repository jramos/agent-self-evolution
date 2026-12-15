"""Constraint validators for evolved artifacts.

Every candidate variant must pass ALL constraints before it can be
considered valid. Failed constraints = immediate rejection.
"""

from dataclasses import dataclass
from typing import Any, Optional

from evolution.core.config import EvolutionConfig
from evolution.core.credentials import find_credentials
from evolution.core.frontmatter import parse_frontmatter
from evolution.core.stats import SCORE_TIE_TOLERANCE, above, at_least


@dataclass
class ConstraintResult:
    """Result of constraint validation."""
    passed: bool
    constraint_name: str
    message: str
    details: Optional[Any] = None


# How much the absolute-char ceiling scales with baseline size. The
# effective ceiling is max(config.max_absolute_chars, multiplier ×
# baseline_chars). A 1.5× multiplier matches the lenient preset's
# growth_free_threshold (0.30) plus headroom for the bootstrap to land
# on a slightly larger evolved variant — empirically: linear at 11185
# chars needs ~16778 to fit observed +30% compression-direction
# variants without auto-rejecting on absolute size.
_BASELINE_CEILING_MULTIPLIER = 1.5


def _fmt_score(x: float) -> str:
    """Format a judge-score mean or bound: a score tie prints ``+0.000``, and a
    nonzero value too small for three places prints in scientific notation."""
    if abs(x) <= SCORE_TIE_TOLERANCE:
        return "+0.000"
    fixed = f"{x:+.3f}"
    if fixed in ("+0.000", "-0.000"):
        return f"{x:+.1e}"
    return fixed


def effective_absolute_char_ceiling(static_ceiling: int, baseline_chars: int) -> int:
    """Per-run ceiling: the larger of the static config floor and a
    baseline-relative scale. The static value remains a backstop for
    skills with tiny baselines; scaling kicks in for larger skills."""
    return max(static_ceiling, int(_BASELINE_CEILING_MULTIPLIER * baseline_chars))


def resolve_decision_rule(config: EvolutionConfig, growth_pct: float) -> str:
    """Single source of truth for which gate decision rule applies.

    Both ``_check_growth_with_quality_gate`` and ``quality_gate.write_gate_decision``
    must agree on the rule name; computing it in one place avoids the float-equality
    drift that otherwise creeps in between the constraint and the payload writer.
    """
    required = max(
        0.0,
        config.growth_quality_slope * (growth_pct - config.growth_free_threshold),
    )
    if required > 0.0:
        return "dual_check"
    if config.gate_mode == "non_inferiority":
        return "non_inferiority"
    return "no_regression_only"


class ConstraintValidator:
    """Validates evolved artifacts against hard constraints."""

    def __init__(self, config: EvolutionConfig):
        self.config = config

    def validate_static(
        self,
        artifact_text: str,
        artifact_type: str,
        *,
        baseline: str | None = None,
    ) -> list[ConstraintResult]:
        """Static checks that don't need a holdout signal: size, non-empty,
        structural integrity. Runs first in the evolve flow so broken
        artifacts short-circuit before judge-call spend. ``baseline`` lets a
        skill shrink an over-cap original without tripping the size limit; it
        affects only ``skill`` artifacts (tool and parameter limits are fixed).
        """
        results = [self._check_size(artifact_text, artifact_type, baseline)]
        results.append(self._check_non_empty(artifact_text))
        if artifact_type == "skill":
            results.append(self._check_skill_structure(artifact_text))
        if artifact_type == "tool_description":
            results.append(self._check_no_leading_whitespace(artifact_text))
        return results

    def validate_candidate_static(
        self,
        candidate_text: str,
        artifact_type: str,
        baseline: str,
    ) -> list[ConstraintResult]:
        """``validate_static`` plus checks that compare an evolved candidate with
        its baseline: no newly introduced credential."""
        return self.validate_static(candidate_text, artifact_type, baseline=baseline) + [
            self._check_no_new_credentials(candidate_text, baseline)
        ]

    def _check_no_new_credentials(self, candidate: str, baseline: str) -> ConstraintResult:
        """Fail when the candidate holds a credential-shaped string the baseline
        doesn't (moving or repeating a baseline one passes). Reports kinds and
        counts only, never the matched text."""
        known = {token for _, token in find_credentials(baseline)}
        new = sorted((kind, token) for kind, token in find_credentials(candidate) if token not in known)
        if not new:
            return ConstraintResult(
                passed=True, constraint_name="no_new_credentials",
                message="No new credential-shaped strings",
            )
        kinds: dict[str, int] = {}
        for kind, _ in new:
            kinds[kind] = kinds.get(kind, 0) + 1
        return ConstraintResult(
            passed=False, constraint_name="no_new_credentials",
            message=f"Candidate adds {len(new)} credential-shaped string(s): kinds={sorted(kinds)}",
            details={"kinds": kinds},
        )

    def validate_growth_with_quality(
        self,
        artifact_text: str,
        baseline_text: str,
        bootstrap_result: dict,
    ) -> list[ConstraintResult]:
        """Bootstrap-gated growth check + absolute-char ceiling.

        bootstrap_result is the dict returned by
        evolution.core.stats.paired_bootstrap on the per-example
        holdout improvement scores. The growth check uses a continuous
        curve where required holdout improvement scales linearly with
        growth above the free threshold; the gate passes when both the
        sample mean meets the requirement AND the bootstrap lower bound
        is positive (no-regression). The absolute-char ceiling is
        independent of growth — applies even when the curve passes — to
        backstop runaway absolute size.
        """
        return [
            self._check_growth_with_quality_gate(
                artifact_text, baseline_text, bootstrap_result
            ),
            self._check_absolute_chars(artifact_text, len(baseline_text)),
        ]

    def _check_size(
        self, text: str, artifact_type: str, baseline: str | None = None
    ) -> ConstraintResult:
        size = len(text)
        raised = False
        if artifact_type == "skill":
            limit = self.config.max_skill_size
            if baseline is not None and len(baseline) > limit:
                limit = len(baseline)
                raised = True
        elif artifact_type == "tool_description":
            limit = self.config.max_tool_desc_size
        elif artifact_type == "param_description":
            limit = self.config.max_param_desc_size
        else:
            limit = self.config.max_skill_size

        if size <= limit:
            return ConstraintResult(
                passed=True,
                constraint_name="size_limit",
                message=f"Size OK: {size}/{limit} chars"
                + (" (limit raised to the baseline's size)" if raised else ""),
            )
        else:
            return ConstraintResult(
                passed=False,
                constraint_name="size_limit",
                message=f"Size exceeded: {size}/{limit} chars ({size - limit} over"
                + ("; limit raised to the baseline's size)" if raised else ")"),
            )

    def _check_growth_with_quality_gate(
        self,
        text: str,
        baseline: str,
        bootstrap_result: dict,
    ) -> ConstraintResult:
        """Bootstrap-gated quality check on the holdout improvement.

        Required improvement scales linearly with growth above the free
        threshold:
            required_improvement(growth) = max(0, slope * (growth - growth_free))

        Three decision rules (resolved by ``resolve_decision_rule``):
          - ``dual_check`` (required > 0): pass when both the sample mean
            meets the requirement AND the bootstrap lower bound is positive
            (Statsig "guardrail" pattern: effect size + no-regression).
          - ``no_regression_only`` (required == 0, gate_mode="no_regression"):
            pass on mean ≥ 0 alone. The optimizer doesn't need to justify a
            decrease in length, only that the candidate doesn't regress on
            average.
          - ``non_inferiority`` (required == 0, gate_mode="non_inferiority"):
            pass when bootstrap.lower_bound >= -inferiority_tolerance — i.e.
            we have ``confidence`` confidence the evolved isn't worse than
            baseline by more than ``inferiority_tolerance``. Necessary at
            small N where the bootstrap CI swamps tiny effects.

        Negative growth (the LM produced a shorter artifact) always falls
        into the required==0 branch.
        """
        baseline_len = len(baseline)
        growth = (len(text) - baseline_len) / baseline_len if baseline_len else 0.0

        rule = resolve_decision_rule(self.config, growth)

        mean = bootstrap_result["mean"]
        lower = bootstrap_result["lower_bound"]
        n = bootstrap_result["n_examples"]
        conf = bootstrap_result["confidence"]
        n_groups = bootstrap_result.get("n_groups")
        sessions = f" from {n_groups} independent sessions" if n_groups is not None else ""
        no_interval = (
            f"Growth {growth:+.1%}: no interval: only {n_groups} independent sessions "
            f"(at least {bootstrap_result.get('min_groups')} needed), so the lower bound "
            f"can't show the candidate is safe (n={n})"
        )

        if rule == "non_inferiority":
            tol = self.config.inferiority_tolerance
            if lower is None:
                return ConstraintResult(
                    passed=False, constraint_name="growth_quality_gate", message=no_interval,
                )
            if at_least(lower, -tol):
                return ConstraintResult(
                    passed=True,
                    constraint_name="growth_quality_gate",
                    message=(
                        f"Growth {growth:+.1%}: non-inferior — lower-bound "
                        f"{_fmt_score(lower)} ≥ -{tol:.3f} tolerance (n={n}, conf={conf:.2f})"
                    ),
                )
            return ConstraintResult(
                passed=False,
                constraint_name="growth_quality_gate",
                message=(
                    f"Growth {growth:+.1%}: lower-bound {_fmt_score(lower)} < "
                    f"-{tol:.3f} tolerance (n={n}, conf={conf:.2f})"
                ),
            )

        if rule == "no_regression_only":
            if at_least(mean, 0.0):
                return ConstraintResult(
                    passed=True,
                    constraint_name="growth_quality_gate",
                    message=(
                        f"Growth {growth:+.1%}: no improvement required; "
                        f"mean {_fmt_score(mean)} ≥ 0 (n={n}{sessions})"
                    ),
                )
            return ConstraintResult(
                passed=False,
                constraint_name="growth_quality_gate",
                message=(
                    f"Growth {growth:+.1%}: regression — mean {_fmt_score(mean)} < 0 "
                    f"(n={n}{sessions})"
                ),
            )

        # rule == "dual_check"
        required = max(
            0.0,
            self.config.growth_quality_slope * (growth - self.config.growth_free_threshold),
        )
        mean_ok = at_least(mean, required)
        if lower is None and mean_ok:
            return ConstraintResult(
                passed=False, constraint_name="growth_quality_gate", message=no_interval,
            )
        lower_ok = lower is not None and above(lower, 0.0)

        if mean_ok and lower_ok:
            return ConstraintResult(
                passed=True,
                constraint_name="growth_quality_gate",
                message=(
                    f"Growth {growth:+.1%}: mean {_fmt_score(mean)} ≥ required {required:+.3f}; "
                    f"lower-bound {_fmt_score(lower)} > 0 (n={n}, conf={conf:.2f})"
                ),
            )
        if not mean_ok:
            return ConstraintResult(
                passed=False,
                constraint_name="growth_quality_gate",
                message=(
                    f"Growth {growth:+.1%}: mean {_fmt_score(mean)} < required {required:+.3f} "
                    f"(n={n})"
                ),
            )
        return ConstraintResult(
            passed=False,
            constraint_name="growth_quality_gate",
            message=(
                f"Growth {growth:+.1%}: lower-bound {_fmt_score(lower)} ≤ 0 "
                f"(regression risk; n={n}, conf={conf:.2f})"
            ),
        )

    def _check_absolute_chars(self, text: str, baseline_chars: int) -> ConstraintResult:
        """Hard absolute-char ceiling on the evolved artifact.

        Independent of growth. Backstops runaway absolute size that the
        relative growth curve can't catch (e.g., a 200-char baseline
        growing to 1500 chars is +650% but only 1500 chars absolute).

        Ceiling scales with baseline size — a 10000-char baseline gets
        a 15000-char effective ceiling, not the static 5000 floor. The
        static config value remains a hard backstop for tiny baselines
        where 1.5× would shrink below the floor.
        """
        size = len(text)
        ceiling = effective_absolute_char_ceiling(
            self.config.max_absolute_chars, baseline_chars,
        )
        if size <= ceiling:
            return ConstraintResult(
                passed=True,
                constraint_name="absolute_char_ceiling",
                message=f"Size {size} ≤ {ceiling} chars (absolute ceiling)",
            )
        return ConstraintResult(
            passed=False,
            constraint_name="absolute_char_ceiling",
            message=f"Size {size} exceeds absolute ceiling {ceiling} chars ({size - ceiling} over)",
        )

    def _check_non_empty(self, text: str) -> ConstraintResult:
        if text.strip():
            return ConstraintResult(
                passed=True,
                constraint_name="non_empty",
                message="Artifact is non-empty",
            )
        else:
            return ConstraintResult(
                passed=False,
                constraint_name="non_empty",
                message="Artifact is empty",
            )

    def _check_no_leading_whitespace(self, text: str) -> ConstraintResult:
        if text and text[0].isspace():
            return ConstraintResult(
                passed=False,
                constraint_name="no_leading_whitespace",
                message="Tool description starts with whitespace",
            )
        return ConstraintResult(
            passed=True,
            constraint_name="no_leading_whitespace",
            message="No leading whitespace",
        )

    def _check_skill_structure(self, text: str) -> ConstraintResult:
        """Check that a skill file has a closed ``---`` header holding name and
        description lines — the same header rule the skill loader uses, so a
        file it would read as headerless fails here too."""
        parts = parse_frontmatter(text)
        header_lines = [line.strip() for line in parts.frontmatter.split("\n")]
        has_frontmatter = parts.has_opening and parts.has_closing
        has_name = any(line.startswith("name:") for line in header_lines)
        has_description = any(line.startswith("description:") for line in header_lines)

        if has_frontmatter and has_name and has_description:
            return ConstraintResult(
                passed=True,
                constraint_name="skill_structure",
                message="Skill has valid frontmatter (name + description)",
            )
        else:
            missing = []
            if not parts.has_opening:
                missing.append("YAML frontmatter (---)")
            elif not parts.has_closing:
                missing.append("closing --- line")
            if not has_name:
                missing.append("name field")
            if not has_description:
                missing.append("description field")
            return ConstraintResult(
                passed=False,
                constraint_name="skill_structure",
                message=f"Skill missing: {', '.join(missing)}",
            )
