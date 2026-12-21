"""Unit tests for two-rater labelling sheet generation and Cohen's kappa scoring."""

import pandas as pd

from scripts.prevalence_labelling import prepare_labelling_sheets, score_labelling, wilson_ci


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
    r2.loc[0, "label"] = "cv_leak"

    res = score_labelling(r1, r2, key)
    assert res["n_rated"] == 8
    assert res["n_agreed_clear"] == 7
    assert res["kappa_binary"] == 1.0 or res["kappa_4class"] < 1.0
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(27, 228)
    assert 0.08 < lo < 0.1184 < hi < 0.17
