"""Cross-dataset leakage taxonomy benchmark using `leakagelab.audit(pipeline, X, y)`.

Measures PR-AUC inflation (A' minus B, Nadeau-Bengio 95% CIs) across four
pre-split leakage types:
1. Pre-split SMOTE oversampling (RandomForest)
2. Pre-split RobustScaler normalization (RandomForest)
3. Pre-split SelectKBest feature selection (LogisticRegression)
4. Pre-split PCA dimensionality reduction (RandomForest)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import RobustScaler

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import leakagelab  # noqa: F401
from leakagelab.data import _raw_features, load_creditcard_data


def _datasets():
    digits = load_digits()
    y_dig = (digits.target == 8).astype(int)  # 9.7% minority class
    yield "UCI Digits (8 vs rest)", digits.data, y_dig

    bc = load_breast_cancer()
    y_bc = (bc.target == 0).astype(int)  # malignant = 1 (37.3%)
    yield "UCI Breast Cancer", bc.data, y_bc

    try:
        df_cc = load_creditcard_data()
        X_cc, y_cc, _ = _raw_features(df_cc)
        yield "ULB Credit Card Fraud", X_cc.to_numpy(), y_cc.to_numpy()
    except FileNotFoundError:
        print("[taxonomy] data/creditcard.csv not found; skipping ULB Credit Card Fraud.")


def main():
    records = []
    for ds_name, X, y in _datasets():
        n_samples, n_feat = X.shape
        pos_rate = float(np.mean(y)) * 100.0
        k_best = max(2, min(10, n_feat // 2))
        n_pca = max(2, min(10, n_feat // 2))

        pipelines = [
            (
                "Pre-split SMOTE (RF)",
                ImbPipeline([
                    ("scaler", RobustScaler()),
                    ("smote", SMOTE(random_state=42)),
                    ("clf", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)),
                ]),
            ),
            (
                "Pre-split Scaling (RF)",
                SkPipeline([
                    ("scaler", RobustScaler()),
                    ("clf", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)),
                ]),
            ),
            (
                "Pre-split SelectKBest (LR)",
                SkPipeline([
                    ("scaler", RobustScaler()),
                    ("sel", SelectKBest(f_classif, k=k_best)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
                ]),
            ),
            (
                "Pre-split PCA (RF)",
                SkPipeline([
                    ("scaler", RobustScaler()),
                    ("pca", PCA(n_components=n_pca, random_state=42)),
                    ("clf", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)),
                ]),
            ),
        ]

        for leak_name, pipe in pipelines:
            rep = leakagelab.audit(pipe, X, y, cv=5, n_repeats=2, metric="pr_auc", random_state=42)
            lo, hi = rep.ci_95
            print(
                f"{ds_name:<22} | {leak_name:<26} | honest={rep.honest_mean:.4f} | "
                f"leaky={rep.leaky_mean:.4f} | delta={rep.inflation_mean:+.4f} [{lo:+.4f}, {hi:+.4f}]",
                flush=True,
            )
            records.append({
                "dataset": ds_name,
                "n_samples": n_samples,
                "pos_rate_pct": round(pos_rate, 3),
                "leakage_type": leak_name,
                "honest_pr_auc": round(rep.honest_mean, 4),
                "leaky_pr_auc": round(rep.leaky_mean, 4),
                "inflation_pts": round(rep.inflation_mean * 100.0, 2),
                "nb_ci_lo_pts": round(lo * 100.0, 2),
                "nb_ci_hi_pts": round(hi * 100.0, 2),
                "leakage_detected": rep.leakage_detected,
            })

    out_path = Path("outputs/leakage_taxonomy.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
