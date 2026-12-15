"""A/A noise-floor probe: aggregation math + the calibrate_noise loop."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from evolution.validation.noise_calibration import (
    NOISE_SIDECAR_SUFFIX,
    aggregate_noise,
    calibrate_noise,
    load_noise_sidecar,
    noise_sidecar_path,
    noise_floor_pass_count,
    noise_sidecar_unusable_reason,
    noise_tolerances,
    unmeasured_task_ids,
    write_noise_sidecar,
)
from evolution.validation.task import TaskSuite


def test_noise_tolerances_from_sidecar():
    sidecar = {
        "per_task_flip": {"a": 0.375, "b": 0.0}, "mean_per_task_flip": 0.1875,
        "is_degenerate": False, "runs": 8,
    }
    per_task, aggregate = noise_tolerances(sidecar, task_ids=["a", "b"])
    assert per_task == {"a": 0.375, "b": 0.0}
    assert aggregate == pytest.approx(0.1875)


def test_noise_tolerances_multiplier_scales():
    sidecar = {
        "per_task_flip": {"a": 0.2}, "mean_per_task_flip": 0.2, "is_degenerate": False,
        "runs": 5,
    }
    per_task, aggregate = noise_tolerances(sidecar, task_ids=["a"], multiplier=2.0)
    assert per_task == {"a": pytest.approx(0.4)}
    assert aggregate == pytest.approx(0.4)


def test_tolerances_are_fractions():
    sidecar = {"per_task_flip": {"a": 0.375}, "is_degenerate": False, "runs": 8}
    per_task, aggregate = noise_tolerances(sidecar, task_ids=["a"])
    assert (per_task, aggregate) == ({"a": Fraction(3, 8)}, Fraction(3, 8))
    assert type(per_task["a"]) is Fraction and type(aggregate) is Fraction
    _, empty = noise_tolerances(sidecar, task_ids=[])
    assert type(empty) is Fraction and empty == 0


def test_multiplier_is_decimal():
    sidecar = {"per_task_flip": {"a": 0.375}, "is_degenerate": False, "runs": 8}
    assert noise_tolerances(sidecar, task_ids=["a"], multiplier=1.5) == (
        {"a": Fraction(9, 16)}, Fraction(9, 16),
    )
    assert noise_tolerances(sidecar, task_ids=["a"], multiplier=0.1) == (
        {"a": Fraction(3, 80)}, Fraction(3, 80),
    )


def test_degenerate_sidecar_yields_zero_tolerance():
    sidecar = {
        "per_task_flip": {"a": 0.5}, "mean_per_task_flip": 0.5, "is_degenerate": True,
        "runs": 8,
    }
    assert noise_tolerances(sidecar, task_ids=["a"]) == ({}, 0.0)


def test_noise_floor_pass_count_sums_per_task_flip():
    sidecar = {
        "per_task_flip": {"a": 0.375, "b": 0.0, "c": 0.5}, "mean_per_task_flip": 0.29,
        "runs": 8,
    }
    assert noise_floor_pass_count(sidecar, task_ids=["a", "b", "c"]) == pytest.approx(0.875)
    assert noise_floor_pass_count(
        sidecar, task_ids=["a", "b", "c"], multiplier=2.0,
    ) == pytest.approx(1.75)


def test_noise_floor_scoped_to_task_ids():
    sidecar = {
        "per_task_flip": {"a": 0.375, "b": 0.0, "c": 0.5}, "mean_per_task_flip": 0.29,
        "runs": 8,
    }
    first_id = next(iter(sidecar["per_task_flip"]))
    assert noise_floor_pass_count(sidecar, task_ids=[first_id]) == pytest.approx(
        sidecar["per_task_flip"][first_id]
    )


def test_noise_floor_pass_count_degenerate_is_zero():
    sidecar = {
        "per_task_flip": {"a": 0.5, "b": 0.5}, "mean_per_task_flip": 0.5, "is_degenerate": True,
        "runs": 8,
    }
    assert noise_floor_pass_count(sidecar, task_ids=["a", "b"]) == 0.0


_SHIPPED_SUITE = (
    Path(__file__).resolve().parents[2] / "evolution" / "validation" / "suites"
    / "claude_conventions.jsonl"
)


# Verdict counts 6, 2, 2, 0, 5, 1 of 6 (runs=3): the flips sum to exactly 1, but
# their float sum is 0.9999999999999999.
FLIPS_SUMMING_TO_ONE = [
    0.0, 0.3333333333333333, 0.3333333333333333, 0.0, 0.16666666666666663, 0.16666666666666666,
]


def test_flips_recover_exactly():
    from evolution.validation.noise_calibration import _exact_flips

    assert _exact_flips(
        {"runs": 3, "per_task_flip": {"a": 0.16666666666666663}}, ["a"],
    ) == {"a": Fraction(1, 6)}
    shipped = json.loads(
        _SHIPPED_SUITE.with_name(_SHIPPED_SUITE.name + NOISE_SIDECAR_SUFFIX).read_text()
    )
    assert _exact_flips(shipped, shipped["per_task_flip"]) == {
        "conv-test-wrapper": Fraction(3, 8),
        "conv-run-wrapper": Fraction(0),
        "conv-fmt-wrapper": Fraction(0),
        "conv-lint-wrapper": Fraction(0),
    }


def test_floor_is_exact_fraction():
    sidecar = {
        "per_task_flip": {f"t{i}": x for i, x in enumerate(FLIPS_SUMMING_TO_ONE)},
        "is_degenerate": False, "runs": 3,
    }
    floor = noise_floor_pass_count(sidecar, task_ids=[f"t{i}" for i in range(6)])
    assert isinstance(floor, Fraction)
    assert floor == Fraction(1)


def test_floor_multiplier_enters_as_its_decimal_value():
    floor = noise_floor_pass_count(
        {"per_task_flip": {"a": 0.375}, "is_degenerate": False, "runs": 8},
        task_ids=["a"], multiplier=0.1,
    )
    assert type(floor) is Fraction
    assert floor == Fraction(3, 80)


_SHA = "a" * 64


def _usable_sidecar(**overrides):
    sidecar = {
        "per_task_flip": {"a": 0.375}, "mean_per_task_flip": 0.375,
        "is_degenerate": False, "suite_sha256": _SHA, "reps": 1, "runs": 8,
        "agent_model": "haiku",
    }
    sidecar.update(overrides)
    return sidecar


def _reason(sidecar, *, suite_sha256=_SHA, reps=1, agent_model="haiku"):
    return noise_sidecar_unusable_reason(
        sidecar, suite_sha256=suite_sha256, reps=reps, agent_model=agent_model,
    )


class TestSidecarIdentity:
    """A sidecar is used only for the suite, reps and agent model it measured."""

    def test_matching_sidecar_is_usable(self):
        assert _reason(_usable_sidecar()) is None

    def test_degenerate(self):
        assert _reason(_usable_sidecar(is_degenerate=True)) == (
            "degenerate: the A/A probe mostly abstained"
        )

    def test_no_suite_sha(self):
        sidecar = _usable_sidecar()
        del sidecar["suite_sha256"]
        assert _reason(sidecar) == "no suite_sha256 recorded"

    def test_suite_sha_mismatch(self):
        other = "b" * 64
        assert _reason(_usable_sidecar(suite_sha256=other)) == (
            f"measured on suite {'b' * 12}, gate runs suite {'a' * 12}"
        )

    def test_reps_missing(self):
        sidecar = _usable_sidecar()
        del sidecar["reps"]
        assert _reason(sidecar) == "reps is not an integer"

    def test_reps_mismatch(self):
        assert _reason(_usable_sidecar(reps=1), reps=3) == (
            "measured at reps=1, gate runs reps=3"
        )

    def test_runs_missing(self):
        sidecar = _usable_sidecar()
        del sidecar["runs"]
        assert _reason(sidecar) == "runs is not a positive integer"

    def test_model_mismatch(self):
        assert _reason(_usable_sidecar(agent_model="haiku"), agent_model="sonnet") == (
            "measured on agent model 'haiku', gate runs 'sonnet'"
        )

    def test_prefix_only_model_difference_is_usable(self):
        sidecar = _usable_sidecar(agent_model="openai/gpt-5-mini")
        assert _reason(sidecar, agent_model="gpt-5-mini") is None

    @pytest.mark.parametrize(
        "sidecar_model, gate_model", [(None, "sonnet"), ("haiku", None), ("", "sonnet")],
    )
    def test_model_unset_on_either_side_not_compared(self, sidecar_model, gate_model):
        assert _reason(_usable_sidecar(agent_model=sidecar_model), agent_model=gate_model) is None

    @pytest.mark.parametrize("sidecar", [[], [{"a": 0.375}], None])
    def test_sidecar_not_an_object(self, sidecar):
        assert _reason(sidecar) == "sidecar is not a JSON object"

    @pytest.mark.parametrize("flips", [[], "a", [["a", 0.375]]])
    def test_per_task_flip_not_an_object(self, flips):
        assert _reason(_usable_sidecar(per_task_flip=flips)) == (
            "per_task_flip is not an object"
        )

    @pytest.mark.parametrize("model", [7, ["haiku"]])
    def test_agent_model_not_a_string(self, model):
        assert _reason(_usable_sidecar(agent_model=model)) == "agent_model is not a string"

    def test_no_verdict_accounting(self):
        sidecar = _usable_sidecar()
        del sidecar["is_degenerate"]
        assert _reason(sidecar) == (
            "no verdict accounting recorded (sidecar predates abstention tracking)"
        )

    def test_is_degenerate_not_a_bool(self):
        assert _reason(_usable_sidecar(is_degenerate="false")) == (
            "no verdict accounting recorded (sidecar predates abstention tracking)"
        )

    def test_shipped_sidecar_is_usable(self):
        sidecar = json.loads(
            _SHIPPED_SUITE.with_name(_SHIPPED_SUITE.name + NOISE_SIDECAR_SUFFIX).read_text()
        )
        assert noise_sidecar_unusable_reason(
            sidecar,
            suite_sha256=TaskSuite.from_jsonl(_SHIPPED_SUITE).sha256,
            reps=1,
            agent_model="haiku",
        ) is None

    @pytest.mark.parametrize("override, reason", [
        ({"reps": True}, "reps is not an integer"),
        ({"reps": 1.0}, "reps is not an integer"),
        ({"runs": 0}, "runs is not a positive integer"),
        ({"runs": True}, "runs is not a positive integer"),
    ])
    def test_malformed_reps_and_runs(self, override, reason):
        assert _reason(_usable_sidecar(**override)) == reason

    @pytest.mark.parametrize("flip", [float("nan"), float("inf"), -0.1, "0.2", 0.6, 0.123456])
    def test_unrecoverable_flip_is_unusable(self, flip):
        sidecar = _usable_sidecar(runs=3, per_task_flip={"a": flip})
        assert _reason(sidecar) == (
            f"per_task_flip['a']={flip!r} is not a verdict fraction for runs=3"
        )


class TestGatedRoster:
    """Tolerances and the floor cover the gated task ids only."""

    _FLIPS = {"t0": 0.5, "h1": 0.5, "h2": 0.0}

    def _sidecar(self, flips=None):
        return {
            "per_task_flip": dict(flips if flips is not None else self._FLIPS),
            "mean_per_task_flip": 0.0, "is_degenerate": False, "runs": 2,
        }

    def test_aggregate_over_gated_ids_only(self):
        assert noise_tolerances(self._sidecar(), task_ids=["h1", "h2"]) == (
            {"h1": 0.5, "h2": 0.0}, 0.25,
        )

    def test_unmeasured_gated_id_counts_zero(self):
        sidecar = self._sidecar()
        per_task, aggregate = noise_tolerances(sidecar, task_ids=["h1", "h9"])
        assert per_task == {"h1": 0.5}
        assert aggregate == 0.25
        assert unmeasured_task_ids(sidecar, ["h1", "h9"]) == ["h9"]

    def test_extra_sidecar_ids_never_count(self):
        gated = ["h1", "h2"]
        plain, extra = self._sidecar(), self._sidecar({**self._FLIPS, "zz": 0.5})
        assert noise_tolerances(extra, task_ids=gated) == noise_tolerances(plain, task_ids=gated)
        assert noise_floor_pass_count(extra, task_ids=gated) == noise_floor_pass_count(
            plain, task_ids=gated,
        ) == 0.5

    def test_empty_or_disjoint_roster(self):
        sidecar = self._sidecar()
        assert noise_tolerances(sidecar, task_ids=[]) == ({}, 0.0)
        assert noise_floor_pass_count(sidecar, task_ids=[]) == 0.0
        assert noise_tolerances(sidecar, task_ids=["q"]) == ({}, 0.0)
        assert noise_floor_pass_count(sidecar, task_ids=["q"]) == 0.0
        assert unmeasured_task_ids(sidecar, ["q"]) == ["q"]


from evolution.validation.report import (
    PhaseResult,
    TaskResult,
    ValidationReport,
    WinLoss,
    compute_win_loss,
    decide,
    summarize_phase,
)


def _task(task_id, passed, abstained=False):
    return TaskResult(
        task_id=task_id, passed=passed, abstained=abstained,
        tool_calls_seq=[], duration_seconds=0.1,
    )


def _phase(tasks):
    n_pass = sum(1 for t in tasks if t.passed and not t.abstained)
    n_fail = sum(1 for t in tasks if not t.passed and not t.abstained)
    n_abst = sum(1 for t in tasks if t.abstained)
    scored = n_pass + n_fail
    return PhaseResult(
        pass_rate=(n_pass / scored) if scored else 0.0,
        n_passed=n_pass, n_failed=n_fail, n_abstained=n_abst, tasks=tasks,
    )


def _report(baseline_tasks, evolved_tasks, *, n_wins, n_losses, decision):
    b, e = _phase(baseline_tasks), _phase(evolved_tasks)
    return ValidationReport(
        schema_version="x", tool="noise", task_suite_path="s", task_suite_sha256="sha",
        baseline=b, evolved=e,
        delta=WinLoss(n_wins=n_wins, n_losses=n_losses, n_ties=0,
                      pass_rate_change=e.pass_rate - b.pass_rate),
        decision=decision, decision_reasons=[],
    )


def test_aggregate_counts_spurious_wins_and_regressions():
    reports = [
        _report([_task("a", True)], [_task("a", True)], n_wins=0, n_losses=0, decision="pass"),
        _report([_task("a", False)], [_task("a", True)], n_wins=1, n_losses=0, decision="pass"),
        _report([_task("a", True)], [_task("a", False)], n_wins=0, n_losses=1, decision="regression"),
        _report([_task("a", True)], [_task("a", True)], n_wins=0, n_losses=0, decision="pass"),
    ]
    rpt = aggregate_noise(reports, reps=1, suite_sha256="sha", agent_model="haiku")
    assert rpt.runs == 4
    assert rpt.spurious_strict_win_rate == pytest.approx(0.25)  # 1 of 4 had a win
    assert rpt.spurious_regression_rate == pytest.approx(0.25)  # 1 of 4 regression
    assert rpt.reps == 1 and rpt.agent_model == "haiku"


def test_aggregate_per_task_flip_pools_both_phases():
    # task "stable" always passes (flip 0); task "flaky" passes half the time.
    # Pooled over 2 runs x 2 phases = 4 verdicts each.
    reports = [
        _report([_task("stable", True), _task("flaky", True)],
                [_task("stable", True), _task("flaky", False)],
                n_wins=0, n_losses=1, decision="regression"),
        _report([_task("stable", True), _task("flaky", False)],
                [_task("stable", True), _task("flaky", True)],
                n_wins=1, n_losses=0, decision="pass"),
    ]
    rpt = aggregate_noise(reports, reps=1, suite_sha256="sha")
    assert rpt.per_task_flip["stable"] == pytest.approx(0.0)
    assert rpt.per_task_flip["flaky"] == pytest.approx(0.5)  # 2 pass / 2 fail
    assert rpt.mean_per_task_flip == pytest.approx(0.25)


def test_aggregate_excludes_abstentions_from_flip():
    reports = [
        _report([_task("a", False, abstained=True)], [_task("a", True)],
                n_wins=0, n_losses=0, decision="pass"),
    ]
    rpt = aggregate_noise(reports, reps=1, suite_sha256="sha")
    # Only the evolved (non-abstained) verdict counts → single True → flip 0.
    assert rpt.per_task_flip["a"] == pytest.approx(0.0)
    assert rpt.n_scored == 1 and rpt.n_abstained == 1
    assert rpt.scored_fraction == pytest.approx(0.5)


def test_all_abstain_is_degenerate_not_clean_zero():
    # Every verdict abstained: 0 wins / 0 regressions / empty flips would
    # otherwise be indistinguishable from a perfectly stable suite.
    reports = [
        _report([_task("a", False, abstained=True)], [_task("a", False, abstained=True)],
                n_wins=0, n_losses=0, decision="pass"),
        _report([_task("a", False, abstained=True)], [_task("a", False, abstained=True)],
                n_wins=0, n_losses=0, decision="pass"),
    ]
    rpt = aggregate_noise(reports, reps=1, suite_sha256="sha")
    assert rpt.n_scored == 0
    assert rpt.scored_fraction == 0.0
    assert rpt.is_degenerate is True
    assert rpt.per_task_flip == {}


def test_fully_scored_run_is_not_degenerate():
    reports = [
        _report([_task("a", True)], [_task("a", True)], n_wins=0, n_losses=0, decision="pass"),
    ]
    rpt = aggregate_noise(reports, reps=1, suite_sha256="sha")
    assert rpt.n_abstained == 0 and rpt.n_scored == 2
    assert rpt.is_degenerate is False
    assert rpt.to_dict()["scored_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize("runs", [1, 2, 3, 5, 8, 20])
def test_written_sidecar_reads_back_as_exact_verdict_fractions(runs):
    import random

    rng = random.Random(runs)
    task_ids = [f"t{i}" for i in range(6)]
    pass_p = {tid: rng.random() for tid in task_ids}
    verdicts: dict[str, list[bool]] = {tid: [] for tid in task_ids}
    reports = []
    for run in range(runs):
        phases = []
        for phase in range(2):
            tasks = []
            for tid in task_ids:
                # t0 abstains exactly once, so its verdict count is odd.
                if tid == "t0":
                    abstain = run == 0 and phase == 0
                else:
                    abstain = rng.random() < 0.1
                passed = rng.random() < pass_p[tid]
                if not abstain:
                    verdicts[tid].append(passed)
                tasks.append(_task(tid, passed, abstained=abstain))
            phases.append(tasks)
        reports.append(_report(*phases, n_wins=0, n_losses=0, decision="pass"))

    written = aggregate_noise(reports, reps=1, suite_sha256=_SHA, agent_model="haiku")
    sidecar = json.loads(json.dumps(written.to_dict(), indent=2))

    from evolution.validation.noise_calibration import _exact_flips

    assert len(verdicts["t0"]) % 2 == 1
    assert _reason(sidecar) is None
    flips = _exact_flips(sidecar, task_ids)
    assert set(flips) == {tid for tid, vs in verdicts.items() if vs}
    for tid, vs in verdicts.items():
        if vs:
            k, v = sum(vs), len(vs)
            assert flips[tid] == Fraction(min(k, v - k), v)


class _StubValidator:
    """Returns canned reports in sequence; records the install slots seen."""
    reps = 2

    def __init__(self, reports):
        self._reports = list(reports)
        self.calls = []

    def validate(self, inputs):
        self.calls.append((inputs.baseline_artifact, inputs.evolved_artifact))
        return self._reports.pop(0)


def test_calibrate_noise_runs_aa_and_aggregates(tmp_path):
    artifact = tmp_path / "art.txt"
    artifact.write_text("seed")
    from evolution.validation.task import TaskSuite
    suite = TaskSuite(path=tmp_path / "s.jsonl", sha256="deadbeef", tasks=())
    stub = _StubValidator([
        _report([_task("a", True)], [_task("a", True)], n_wins=0, n_losses=0, decision="pass"),
        _report([_task("a", False)], [_task("a", True)], n_wins=1, n_losses=0, decision="pass"),
    ])
    rpt = calibrate_noise(stub, suite, artifact, runs=2, agent_model="haiku")
    assert rpt.runs == 2
    assert rpt.reps == 2  # taken from validator.reps
    assert rpt.suite_sha256 == "deadbeef"
    assert rpt.spurious_strict_win_rate == pytest.approx(0.5)
    # A/A: every call installs the same artifact in both slots.
    assert all(b == e == artifact for b, e in stub.calls)


def test_calibrate_noise_rejects_zero_runs(tmp_path):
    from evolution.validation.task import TaskSuite
    suite = TaskSuite(path=tmp_path / "s.jsonl", sha256="x", tasks=())
    with pytest.raises(ValueError, match="runs must be"):
        calibrate_noise(_StubValidator([]), suite, tmp_path / "a", runs=0)


def test_sidecar_roundtrip(tmp_path):
    suite_path = tmp_path / "claude_conventions.jsonl"
    rpt = aggregate_noise(
        [_report([_task("a", True)], [_task("a", True)], n_wins=0, n_losses=0, decision="pass")],
        reps=1, suite_sha256="sha",
    )
    out = write_noise_sidecar(rpt, suite_path)
    assert out == suite_path.with_name("claude_conventions.jsonl" + NOISE_SIDECAR_SUFFIX)
    loaded = load_noise_sidecar(suite_path)
    assert loaded["suite_sha256"] == "sha"
    assert loaded["runs"] == 1


def test_load_sidecar_rejects_duplicate_keys(tmp_path):
    suite_path = tmp_path / "s.jsonl"
    noise_sidecar_path(suite_path).write_text('{"reps": 3, "reps": 5}')
    with pytest.raises(ValueError, match=r"noise\.json: duplicate key 'reps'"):
        load_noise_sidecar(suite_path)


def test_load_sidecar_absent_returns_none(tmp_path):
    assert load_noise_sidecar(tmp_path / "missing.jsonl") is None


def test_incomplete_is_not_a_spurious_regression():
    def reps5(task_id, passed, scored):
        rate = passed / scored if scored else 0.0
        return TaskResult(
            task_id=task_id, passed=rate >= 0.5, abstained=scored == 0,
            tool_calls_seq=[], duration_seconds=0.0, pass_rate=rate,
            n_passed=passed, n_scored=scored, n_abstained=5 - scored,
        )

    b = summarize_phase([reps5("t0", 0, 0)] + [reps5(f"t{i}", 5, 5) for i in range(1, 5)])
    e = summarize_phase([reps5("t0", 0, 5)] + [reps5(f"t{i}", 5, 5) for i in range(1, 5)])
    wl = compute_win_loss(b, e)
    decision, reasons = decide(b, e, wl)
    assert decision == "incomplete"
    rep = ValidationReport(
        schema_version="1", tool="noise", task_suite_path="s", task_suite_sha256="x",
        baseline=b, evolved=e, delta=wl, decision=decision, decision_reasons=reasons,
    )
    rpt = aggregate_noise([rep], reps=5, suite_sha256="x")
    assert rpt.spurious_regression_rate == 0.0
    assert rpt.spurious_strict_win_rate == 0.0
