"""Tests for the interactive rater and the no_eval / same-rater logic in the scorer."""

import pandas as pd
import pytest

from scripts.interactive_rater import label_sheet, matching_lines
from scripts.prevalence_labelling import prepare_labelling_sheets, score_labelling, weighted_estimates

CODE = "from imblearn.over_sampling import SMOTE\nXr, yr = SMOTE().fit_resample(X, y)\nXtr, Xte = train_test_split(Xr, yr)\n"


def _sheet(tmp_path, n=3):
    p = tmp_path / "sheet.csv"
    pd.DataFrame({"sample_id": [f"s{i}" for i in range(n)], "path": [f"f{i}.py" for i in range(n)],
                  "label": [""] * n, "notes": [""] * n}).to_csv(p, index=False)
    return p


def _scripted(answers):
    it = iter(answers)
    return lambda prompt="": next(it)


def test_imports_are_not_shown_but_available_with_m():
    shown = [i for i, _ in matching_lines(CODE)]
    assert shown == [2, 3]
    assert [i for i, _ in matching_lines(CODE, include_imports=True)] == [1, 2, 3]


def test_labels_saved_and_all_five_choices_work(tmp_path):
    p = _sheet(tmp_path, 5)
    df = label_sheet(pd.read_csv(p), p, "alice", input_fn=_scripted(["1", "2", "3", "4", "5"]),
                     loader=lambda _p: CODE, out=lambda *a, **k: None)
    assert list(df["label"]) == ["clean", "test_leak", "cv_leak", "unclear", "no_eval"]
    assert set(pd.read_csv(p)["rater"]) == {"alice"}


def test_back_undoes_previous_label(tmp_path):
    p = _sheet(tmp_path, 2)
    df = label_sheet(pd.read_csv(p), p, "alice", input_fn=_scripted(["2", "b", "1", "1"]),
                     loader=lambda _p: CODE, out=lambda *a, **k: None)
    assert list(df["label"]) == ["clean", "clean"]


def test_quit_saves_progress_and_resume_skips_done_rows(tmp_path):
    p = _sheet(tmp_path, 3)
    label_sheet(pd.read_csv(p), p, "alice", input_fn=_scripted(["1", "q"]), loader=lambda _p: CODE,
                out=lambda *a, **k: None)
    assert list(pd.read_csv(p)["label"].fillna("")) == ["clean", "", ""]
    seen = []
    label_sheet(pd.read_csv(p), p, "alice", input_fn=_scripted(["2", "3"]),
                loader=lambda q: seen.append(str(q)) or CODE, out=lambda *a, **k: None)
    assert seen == ["f1.py", "f2.py"]


def test_unreadable_file_raises_instead_of_looking_clean(tmp_path):
    p = _sheet(tmp_path, 1)
    with pytest.raises(FileNotFoundError):
        label_sheet(pd.read_csv(p), p, "alice", input_fn=_scripted(["1"]), loader=lambda _p: None,
                    out=lambda *a, **k: None)


def _scored(tmp_path, names=("alice", "bob")):
    rows = [{"repo": f"f{i}", "path": f"f{i}.py", "kinds": ["RESAMPLE_BEFORE_SPLIT"], "uses_resampling": True}
            for i in range(4)] + [{"repo": f"u{i}", "path": f"u{i}.py", "kinds": [], "uses_resampling": True}
                                  for i in range(12)]
    a, b, k = prepare_labelling_sheets(rows, tmp_path, n_flagged=4, n_unflagged=8, seed=3)
    r1, r2, key = pd.read_csv(a), pd.read_csv(b), pd.read_csv(k)
    lab = ["test_leak" if f else "no_eval" for f in key["scanner_flagged"]]
    r1["label"] = r2["label"] = lab
    r1["rater"], r2["rater"] = names
    return r1, r2, key


def test_no_eval_is_accepted_and_reported(tmp_path):
    res = score_labelling(*_scored(tmp_path))
    assert res["n_rated"] == 12
    # pool: 4 flagged (leaky) + 12 unflagged (all no_eval) -> share 12/16; leak prevalence 4/16
    assert res["no_eval_share"] == pytest.approx(12 / 16, abs=1e-3)
    assert res["prevalence_among_evaluated"] == pytest.approx((4 / 16) / (1 - 12 / 16), abs=1e-3)


def test_same_rater_on_both_sheets_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="same rater"):
        score_labelling(*_scored(tmp_path, names=("alice", "alice")))


def test_weighted_estimates_without_no_eval_unchanged():
    rows = ([{"stratum": "flagged", "stratum_pool_size": 10, "r1": "test_leak"}] * 4
            + [{"stratum": "unflagged", "stratum_pool_size": 100, "r1": "test_leak"}]
            + [{"stratum": "unflagged", "stratum_pool_size": 100, "r1": "clean"}] * 9)
    est = weighted_estimates(pd.DataFrame(rows))
    assert est["weighted_recall"] == 0.5 and est["no_eval_share"] == 0.0
