"""Unit tests for the pipeline-agnostic `leakagelab.audit()` API and paired reporting."""

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

import leakagelab
from leakagelab.reporting import compute_paired_summary


def _make_imbalanced_data(n=600, n_features=20, fraud_rate=0.05, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, n_features))
    y = (rng.random(n) < fraud_rate).astype(int)
    X[y == 1, :2] += 1.2
    return X, y


def test_audit_detects_pre_split_smote_leak_on_rf():
    """Pre-split SMOTE with RF on imbalanced data must show positive inflation."""
    X, y = _make_imbalanced_data(n=500, n_features=15, fraud_rate=0.06, seed=7)
    pipe = ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(k_neighbors=3, random_state=42)),
        ("clf", RandomForestClassifier(n_estimators=20, max_depth=8, random_state=42)),
    ])
    report = leakagelab.audit(pipe, X, y, cv=3, n_repeats=1, metric="pr_auc", random_state=42)
    assert report.leaky_mean > report.honest_mean
    assert "Inflation" in report.summary()
    assert len(report.fold_scores) == 3


def test_audit_detects_pre_split_feature_selection_leak():
    """SelectKBest fit on full data with high-dimensional noise inflates score vs honest CV."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(100, 250))
    y = np.array([1] * 20 + [0] * 80)
    pipe = SkPipeline([
        ("sel", SelectKBest(f_classif, k=10)),
        ("clf", LogisticRegression(max_iter=500, random_state=0)),
    ])
    report = leakagelab.audit(pipe, X, y, cv=5, n_repeats=2, metric="roc_auc", random_state=0)
    assert report.inflation_mean > 0.10
    assert report.leakage_detected is True


def test_audit_reports_duplicate_rows_warning():
    X, y = _make_imbalanced_data(n=300, n_features=8, fraud_rate=0.08, seed=1)
    X_dup = np.vstack([X, X[:5]])
    y_dup = np.concatenate([y, y[:5]])
    pipe = SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=1)),
    ])
    report = leakagelab.audit(pipe, X_dup, y_dup, cv=3, n_repeats=1)
    assert report.duplicate_rows == 5
    assert report.duplicate_warning is True
    assert report.leakage_detected is False
    assert "duplicate" in report.summary().lower()


def test_audit_supports_undersampler_and_hybrid_sampler():
    from imblearn.combine import SMOTEENN
    from imblearn.under_sampling import RandomUnderSampler

    X, y = _make_imbalanced_data(n=300, n_features=6, fraud_rate=0.15, seed=3)
    pipe_under = ImbPipeline([
        ("scaler", StandardScaler()),
        ("under", RandomUnderSampler(random_state=3)),
        ("clf", LogisticRegression(max_iter=500, random_state=3)),
    ])
    rep_under = leakagelab.audit(pipe_under, X, y, cv=3, n_repeats=1)
    assert len(rep_under.fold_scores) == 3
    assert 0.0 <= rep_under.honest_mean <= 1.0
    assert 0.0 <= rep_under.leaky_mean <= 1.0

    pipe_hybrid = ImbPipeline([
        ("scaler", StandardScaler()),
        ("smoteenn", SMOTEENN(random_state=3)),
        ("clf", LogisticRegression(max_iter=500, random_state=3)),
    ])
    rep_hybrid = leakagelab.audit(pipe_hybrid, X, y, cv=3, n_repeats=1)
    assert len(rep_hybrid.fold_scores) == 3
    assert 0.0 <= rep_hybrid.leaky_mean <= 1.0


def test_audit_supports_multiclass():
    rng = np.random.RandomState(9)
    X = rng.normal(size=(180, 6))
    y = np.array([0] * 100 + [1] * 50 + [2] * 30)
    X[y == 1, 0] += 1.5
    X[y == 2, 1] += 1.5
    pipe = SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=9)),
    ])
    rep_pr = leakagelab.audit(pipe, X, y, cv=3, n_repeats=1, metric="pr_auc")
    rep_roc = leakagelab.audit(pipe, X, y, cv=3, n_repeats=1, metric="roc_auc")
    assert 0.0 <= rep_pr.honest_mean <= 1.0
    assert 0.0 <= rep_roc.honest_mean <= 1.0


def test_t_critical_exact_for_large_df():
    from leakagelab.auditor import _t_critical

    assert _t_critical(50) > 2.00


def test_compute_paired_summary_outputs_nb_ci():
    per_seed = pd.read_csv("outputs/results_table_per_seed.csv")
    cost = pd.read_csv("outputs/cost_summary_per_seed.csv")
    paired = compute_paired_summary(per_seed, cost_df=cost)
    assert not paired.empty
    assert set(paired["comparison"]) == {
        "A' - B (Full Leak)",
        "A'-Scaler - B (Scaler Only)",
        "B0 - B (No-SMOTE vs SMOTE)",
        "B - B0 (OOF Cost USD/fold)",
    }
    rf_row = paired[(paired["comparison"] == "A' - B (Full Leak)") & (paired["model"] == "random_forest")].iloc[0]
    assert rf_row["nb_ci_lo"] > 0


def test_audit_accepts_custom_cv_splitter_and_groups():
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    X, y = _make_imbalanced_data(n=180, n_features=8, fraud_rate=0.10, seed=5)
    pipe = SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=5)),
    ])
    rep_skf = leakagelab.audit(pipe, X, y, cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=5))
    assert rep_skf.cv == 3
    assert rep_skf.n_repeats == 1
    assert len(rep_skf.fold_scores) == 3

    groups = np.repeat(np.arange(30), 6)
    rep_grp = leakagelab.audit(pipe, X, y, cv=StratifiedGroupKFold(n_splits=3), groups=groups)
    assert rep_grp.cv == 3
    assert len(rep_grp.fold_scores) == 3


def test_audit_rejects_invalid_cv():
    X, y = _make_imbalanced_data(n=100, n_features=6, fraud_rate=0.10, seed=2)
    pipe = SkPipeline([("clf", LogisticRegression(max_iter=500, random_state=2))])
    with pytest.raises(ValueError, match="split"):
        leakagelab.audit(pipe, X, y, cv="invalid")


def test_audit_supports_column_transformer_and_string_labels():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder

    rng = np.random.RandomState(13)
    n = 160
    df = pd.DataFrame({
        "num1": rng.normal(size=n),
        "num2": rng.exponential(scale=10.0, size=n),
        "cat": rng.choice(["card", "wire", "ach"], size=n),
    })
    y = np.array(["fraud" if i % 8 == 0 else "legit" for i in range(n)])

    pre = ColumnTransformer([
        ("num", StandardScaler(), ["num1", "num2"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["cat"]),
    ])
    pipe = ImbPipeline([
        ("pre", pre),
        ("smote", SMOTE(k_neighbors=2, random_state=13)),
        ("clf", LogisticRegression(max_iter=500, random_state=13)),
    ])
    rep = leakagelab.audit(pipe, df, y, cv=3, n_repeats=1, metric="pr_auc", random_state=13)
    assert len(rep.fold_scores) == 3
    assert 0.0 <= rep.honest_mean <= 1.0
    assert 0.0 <= rep.leaky_mean <= 1.0
