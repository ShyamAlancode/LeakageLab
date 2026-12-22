"""Dataset x Model inflation matrix using `leakagelab.audit()`.

Measures pre-split SMOTE PR-AUC inflation (A' minus B, Nadeau-Bengio 95% CIs)
across multiple imbalanced datasets and model families:
- LogisticRegression (linear)
- RandomForestClassifier (bagged trees)
- LGBMClassifier (boosted trees)
- MLPClassifier (neural net)
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm  # noqa: F401
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import leakagelab
from leakagelab.data import _raw_features, load_creditcard_data


def _datasets():
    digits = load_digits()
    yield "UCI Digits (8 vs rest)", digits.data, (digits.target == 8).astype(int)

    bc = load_breast_cancer()
    yield "UCI Breast Cancer", bc.data, (bc.target == 0).astype(int)

    X_syn, y_syn = make_classification(
        n_samples=5000,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        weights=[0.98, 0.02],
        flip_y=0.01,
        random_state=42,
    )
    yield "Synthetic Imbalanced (2.5%)", X_syn, y_syn

    try:
        df_cc = load_creditcard_data()
        X_cc, y_cc, _ = _raw_features(df_cc)
        yield "ULB Credit Card Fraud", X_cc.to_numpy(), y_cc.to_numpy()
    except FileNotFoundError:
        print("[matrix] data/creditcard.csv not found; skipping ULB Credit Card Fraud.")


def _models():
    return [
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("random_forest", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)),
        ("lightgbm", LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
    ]


def main() -> None:
    records = []
    for ds_name, X, y in _datasets():
        pos_rate = float(np.mean(y)) * 100.0
        for model_name, clf in _models():
            pipe = ImbPipeline([
                ("scaler", RobustScaler()),
                ("smote", SMOTE(random_state=42)),
                ("clf", clf),
            ])
            rep = leakagelab.audit(pipe, X, y, cv=5, n_repeats=2, metric="pr_auc", random_state=42)
            lo, hi = rep.ci_95
            print(
                f"{ds_name:<25} | {model_name:<20} | honest={rep.honest_mean:.4f} | "
                f"leaky={rep.leaky_mean:.4f} | delta={rep.inflation_mean*100:+.2f} pts "
                f"[{lo*100:+.2f}, {hi*100:+.2f}]",
                flush=True,
            )
            records.append({
                "dataset": ds_name,
                "n_samples": len(y),
                "pos_rate_pct": round(pos_rate, 3),
                "model": model_name,
                "honest_pr_auc": round(rep.honest_mean, 4),
                "leaky_pr_auc": round(rep.leaky_mean, 4),
                "inflation_pts": round(rep.inflation_mean * 100.0, 2),
                "nb_ci_lo_pts": round(lo * 100.0, 2),
                "nb_ci_hi_pts": round(hi * 100.0, 2),
                "leakage_detected": rep.leakage_detected,
            })

    out_path = repo_root / "outputs" / "dataset_model_matrix.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
