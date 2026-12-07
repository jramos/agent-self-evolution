"""Honest dossier rendering — diff + selection metadata, no attribution claims."""
from evolution.core.dossier import render_dossier, write_dossier


def _lineage(*, deployed_idx, best_idx, candidates, seed_text, live_baseline_text,
            selection=None, n=None):
    return {
        "schema_version": "1",
        "deployed_idx": deployed_idx,
        "best_idx": best_idx,
        "n_candidates": n if n is not None else len(candidates),
        "seed_text": seed_text,
        "live_baseline_text": live_baseline_text,
        "selection": selection or {},
        "suite_sha256": "sha",
        "candidates": candidates,
    }


def _cand(idx, text, parents, val_aggregate, *, disc=None, is_best=False, is_deployed=False):
    return {"idx": idx, "parents": parents, "val_aggregate": val_aggregate,
            "val_subscores": None, "discovery_eval_count": disc, "text": text,
            "is_best": is_best, "is_deployed": is_deployed}


def test_dossier_shows_deploy_diff_and_selection():
    lin = _lineage(
        deployed_idx=1, best_idx=1, seed_text="use skills.", live_baseline_text="use skills.",
        candidates=[
            _cand(0, "use skills.", None, 0.30),
            _cand(1, "use skills. patch stale ones.", [0], 0.70, disc=12, is_best=True, is_deployed=True),
        ],
        selection={"strategy": "val-best"},
    )
    out = render_dossier(lin)
    assert "Deploy diff" in out
    assert "patch stale ones." in out  # the added text appears in the diff
    assert "Δ +0.4000" in out  # val delta vs seed (0.70 - 0.30)
    assert "discovered after 12 metric calls" in out
    # Honesty guard: no per-hunk / per-task attribution language.
    low = out.lower()
    assert "attribut" not in low and "per-task" not in low and "evidence" not in low


def test_dossier_flags_deployed_not_best():
    lin = _lineage(
        deployed_idx=1, best_idx=2, seed_text="s", live_baseline_text="s",
        candidates=[
            _cand(0, "s", None, 0.2),
            _cand(1, "s v1", [0], 0.5, is_deployed=True),
            _cand(2, "s v2", [1], 0.7, is_best=True),
        ],
        selection={"strategy": "knee:smallest", "picked_idx": 1},
    )
    out = render_dossier(lin)
    assert "GEPA val-argmax was candidate 2" in out


def test_dossier_baseline_drift_bucket_only_when_live_differs_from_seed():
    drifted = _lineage(
        deployed_idx=0, best_idx=0, seed_text="seed text", live_baseline_text="DIFFERENT live",
        candidates=[_cand(0, "seed text", None, 0.5, is_best=True, is_deployed=True)],
    )
    assert "baseline drift" in render_dossier(drifted).lower()
    clean = _lineage(
        deployed_idx=0, best_idx=0, seed_text="same", live_baseline_text="same",
        candidates=[_cand(0, "same", None, 0.5, is_best=True, is_deployed=True)],
    )
    assert "baseline drift" not in render_dossier(clean).lower()


def test_dossier_counts_merge_steps():
    # deployed (3) ← merge of (1,2) ← seed (0)
    lin = _lineage(
        deployed_idx=3, best_idx=3, seed_text="s", live_baseline_text="s",
        candidates=[
            _cand(0, "s", None, 0.2),
            _cand(1, "s a", [0], 0.4),
            _cand(2, "s b", [0], 0.4),
            _cand(3, "s a b", [1, 2], 0.7, is_best=True, is_deployed=True),
        ],
    )
    out = render_dossier(lin)
    assert "merge step" in out.lower()


def test_single_line_diff_does_not_smush():
    # Single-line artifacts with no trailing newline must still render the
    # removed and added lines on SEPARATE diff rows.
    lin = _lineage(
        deployed_idx=1, best_idx=1, seed_text="use skills.", live_baseline_text="use skills.",
        candidates=[
            _cand(0, "use skills.", None, 0.3),
            _cand(1, "use skills. patch stale ones.", [0], 0.7, is_deployed=True, is_best=True),
        ],
    )
    out = render_dossier(lin)
    assert "\n-use skills." in out  # removed line on its own row
    assert "\n+use skills. patch stale ones." in out  # added line on its own row
    # the two must not be concatenated on one row
    assert "use skills.+use skills." not in out


def test_write_dossier(tmp_path):
    lin = _lineage(
        deployed_idx=0, best_idx=0, seed_text="x", live_baseline_text="x",
        candidates=[_cand(0, "x", None, 0.5, is_best=True, is_deployed=True)],
    )
    path = write_dossier(tmp_path, lin)
    assert path == tmp_path / "dossier.md"
    assert "Evolution dossier" in path.read_text()


def _missing(n: int) -> dict:
    return {
        "headings": {"baseline_total": 1, "not_found": []},
        "prose": {"baseline_total": n, "not_found": [f"unit {i}" for i in range(n)]},
        "code": {"baseline_total": 0, "not_found": []},
    }


def _one_candidate_lineage():
    return _lineage(
        deployed_idx=0, best_idx=0, seed_text="x", live_baseline_text="x",
        candidates=[_cand(0, "x", None, 0.5, is_best=True, is_deployed=True)],
    )


def test_dossier_lists_missing_content_uncapped():
    out = render_dossier(_one_candidate_lineage(), deletion_report=_missing(25))
    assert "## Content not found in the candidate" in out
    assert sum(1 for line in out.splitlines() if line.startswith("unit ")) == 25
    assert out.index("## Content not found") < out.index("_Shows what changed")
    low = out.lower()
    assert "attribut" not in low and "evidence" not in low


def test_dossier_unchanged_without_a_report():
    lin = _one_candidate_lineage()
    assert render_dossier(lin, deletion_report=None) == render_dossier(lin)
    assert render_dossier(lin, deletion_report=_missing(0)) == render_dossier(lin)


def test_dossier_diffs_the_shipped_text_when_it_is_not_the_candidate():
    lin = _lineage(
        deployed_idx=1, best_idx=1, seed_text="keep.", live_baseline_text="keep.",
        candidates=[
            _cand(0, "keep.", None, 0.3),
            _cand(1, "gutted", [0], 0.6, is_best=True, is_deployed=True),
        ],
    )
    out = render_dossier(lin, shipped_text="keep.\n\nfloor rule.")
    diff = out[out.index("## Deploy diff"):]
    assert "+floor rule." in diff
    assert "+gutted" not in diff
    assert "The compiled floor replaced candidate 1" in out
    assert "floor shipped" not in out  # it may have been rejected afterwards


def test_write_dossier_passes_the_report(tmp_path):
    path = write_dossier(tmp_path, _one_candidate_lineage(), deletion_report=_missing(2))
    assert "unit 1" in path.read_text()


# ---- decision-aware wording ----

import pytest  # noqa: E402
from pathlib import Path  # noqa: E402

_GOLDENS = Path(__file__).parents[1] / "fixtures" / "dossier_goldens"
_GOLDEN_REPORT = {
    "headings": {"baseline_total": 1, "not_found": []},
    "prose": {"baseline_total": 2, "not_found": ["Always lint."]},
    "code": {"baseline_total": 0, "not_found": []},
}


def _golden_lineage(seed, live, cand_text):
    return _lineage(
        deployed_idx=1, best_idx=1, seed_text=seed, live_baseline_text=live,
        selection={"strategy": "val-argmax"},
        candidates=[_cand(0, seed, None, 0.3), _cand(1, cand_text, [0], 0.7, disc=12,
                                                     is_best=True, is_deployed=True)],
    )


_GOLDEN_CASES = {
    "plain_deploy.md": (lambda: _golden_lineage("keep.", "keep.", "keep.\nnew rule."), {}),
    "floor_deploy.md": (lambda: _golden_lineage("keep.", "keep.", "keep.\nnew rule."),
                        {"deletion_report": _GOLDEN_REPORT, "shipped_text": "keep.\n\nfloor rule."}),
    "drift_deploy.md": (lambda: _golden_lineage("seed.", "live.", "seed.\nnew rule."), {}),
}


@pytest.mark.parametrize("golden", sorted(_GOLDEN_CASES))
@pytest.mark.parametrize("decision", [None, "deploy"])
def test_deploy_dossier_is_byte_identical_to_before(golden, decision):
    make_lineage, kwargs = _GOLDEN_CASES[golden]
    lin = make_lineage()
    report = kwargs.get("deletion_report")
    out = render_dossier(lin, report, shipped_text=kwargs.get("shipped_text"), decision=decision)
    assert out == (_GOLDENS / golden).read_text()


def _assert_no_deploy_labels(out):
    assert "## How the deployed candidate" not in out
    assert "## Deploy diff" not in out
    assert "+++ deployed" not in out


def test_reject_dossier_says_rejected_candidate():
    out = render_dossier(_golden_lineage("keep.", "keep.", "keep.\nnew rule."), decision="reject")
    assert out.startswith("# Evolution dossier (maintainer-local review)\n\n"
                          "**Decision: reject — this artifact was not deployed.**\n")
    assert "## How the candidate was selected" in out
    assert "## Diff (live baseline → rejected candidate)" in out
    assert "+++ rejected" in out
    _assert_no_deploy_labels(out)


def test_reject_dossier_names_a_rejected_compiled_floor():
    out = render_dossier(_golden_lineage("keep.", "keep.", "keep.\nnew rule."),
                         shipped_text="keep.\n\nfloor rule.", decision="reject")
    assert "## Diff (live baseline → rejected compiled floor)" in out
    assert ("The compiled floor replaced candidate 1 as this run's artifact and was rejected "
            "(saved as evolved_FAILED.md), so this diff is against the floor.") in out
    assert "+floor rule." in out
    _assert_no_deploy_labels(out)


def test_reject_drift_sentence_does_not_say_deploy():
    out = render_dossier(_golden_lineage("seed.", "live.", "seed.\nnew rule."), decision="reject")
    assert "before trusting the diff." in out
    assert "deploy diff" not in out


@pytest.mark.parametrize("decision", ["aborted", "denied", "unknown"])
def test_renderer_refuses_other_decisions(decision):
    with pytest.raises(ValueError, match="decision"):
        render_dossier(_one_candidate_lineage(), decision=decision)


def test_write_dossier_passes_the_decision(tmp_path):
    path = write_dossier(tmp_path, _one_candidate_lineage(), decision="reject")
    assert "**Decision: reject" in path.read_text()
