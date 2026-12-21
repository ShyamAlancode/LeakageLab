"""Unit tests for two-rater labelling sheet generation and Cohen's kappa scoring."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scripts.prevalence_labelling")
from scripts.prevalence_labelling import (  # noqa: E402
    prepare_labelling_sheets,
    score_labelling,
    weighted_estimates,
    wilson_ci,
)


def test_prepare_and_score_labelling_sheets(tmp_path):
    scan_rows = [
        {"repo": f"r{i}", "path": f"f{i}.py", "kinds": ["RESAMPLE_BEFORE_SPLIT"]}
        for i in range(6)
    ] + [
        {"repo": f"u{i}", "path": f"g{i}.py", "kinds": []}
        for i in range(6)
    ]
    r1_p, r2_p, key_p = prepare_labelling_sheets(
        scan_rows, tmp_path, n_flagged=4, n_unflagged=4, seed=7
    )
    r1 = pd.read_csv(r1_p)
    r2 = pd.read_csv(r2_p)
    key = pd.read_csv(key_p)

    assert len(r1) == 8 and len(r2) == 8 and len(key) == 8
    assert "scanner_flagged" not in r1.columns
    assert "scanner_kinds" not in r2.columns

    # Simulate two raters agreeing with minor disagreement on one row
    labels = ["test_leak" if flag else "clean" for flag in key["scanner_flagged"]]
    r1["label"] = labels
    r2["label"] = labels
    # test_leak vs cv_leak is a 4-class disagreement but NOT a binary (leaky/clean) one
    r2.loc[r2.index[r1["label"] == "test_leak"][0], "label"] = "cv_leak"

    res = score_labelling(r1, r2, key)
    assert res["n_rated"] == 8
    assert res["n_agreed_clear"] == 7
    assert res["kappa_binary"] == 1.0
    assert res["kappa_4class"] < 1.0
    assert res["precision"] == 1.0
    assert res["weighted_recall"] == 1.0


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(27, 228)
    assert 0.08 < lo < 0.1184 < hi < 0.17


def test_weighted_recall_corrects_unequal_sampling_rates():
    """4/10 flagged sampled (all leaky), 10/100 unflagged sampled (1 leaky = ~10 missed in pool).

    Unweighted recall = 4/(4+1) = 0.8 is badly biased; truth is ~10/(10+10) = 0.5.
    """
    rows = (
        [{"stratum": "flagged", "stratum_pool_size": 10, "r1": "test_leak"}] * 4
        + [{"stratum": "unflagged", "stratum_pool_size": 100, "r1": "test_leak"}]
        + [{"stratum": "unflagged", "stratum_pool_size": 100, "r1": "clean"}] * 9
    )
    est = weighted_estimates(pd.DataFrame(rows))
    assert est["weighted_recall"] == 0.5
    assert est["prevalence_of_leakage"] == round(20 / 110, 4)
    lo, hi = est["weighted_recall_ci_95"]
    assert lo < 0.5 < hi


def test_pool_excludes_files_that_do_not_use_a_resampler(tmp_path):
    rows = (
        [{"repo": "a", "path": "a.py", "kinds": ["RESAMPLE_BEFORE_SPLIT"], "uses_resampling": True}]
        + [{"repo": "b", "path": "b.py", "kinds": [], "uses_resampling": True}]
        + [{"repo": "c", "path": "c.py", "kinds": ["FIT_BEFORE_SPLIT"], "uses_resampling": False}]
    )
    _, _, key_p = prepare_labelling_sheets(rows, tmp_path, n_flagged=5, n_unflagged=5)
    key = pd.read_csv(key_p)
    assert set(key["repo"]) == {"a", "b"}
    assert set(key["stratum_pool_size"]) == {1}


def test_scores_are_not_nan_for_realistic_sheet(tmp_path):
    rng = np.random.default_rng(0)
    rows = [{"repo": f"x{i}", "path": f"x{i}.py", "kinds": ["RESAMPLE_BEFORE_SPLIT"] if i < 8 else []}
            for i in range(40)]
    a, b, k = prepare_labelling_sheets(rows, tmp_path, n_flagged=8, n_unflagged=12, seed=1)
    r1, r2, key = pd.read_csv(a), pd.read_csv(b), pd.read_csv(k)
    r1["label"] = r2["label"] = ["test_leak" if f else rng.choice(["clean", "clean", "cv_leak"]) for f in key["scanner_flagged"]]
    res = score_labelling(r1, r2, key)
    assert 0.0 <= res["weighted_recall"] <= 1.0 and 0.0 <= res["prevalence_of_leakage"] <= 1.0
