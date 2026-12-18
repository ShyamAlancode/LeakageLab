"""Audit common public fraud-detection pipeline recipes on ULB Credit Card Fraud.

Compares honest split-first CV (Setup B) against pre-split leaked CV (Setup A')
for four classic tutorial/Kaggle recipes using `leakagelab.audit()`:
1. StandardScaler + SMOTE + LogisticRegression
2. RobustScaler + SMOTE + RandomForest
3. StandardScaler + RandomOverSampler + RandomForest
4. RobustScaler + SMOTE + LightGBM
"""

import sys
from pathlib import Path

import lightgbm  # noqa: F401 — initialize before sklearn OpenMP on Windows
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import leakagelab  # noqa: E402
from leakagelab.data import _raw_features, load_creditcard_data  # noqa: E402


def main() -> None:
    df = load_creditcard_data()
    X_df, y_s, _ = _raw_features(df)
    X = X_df.to_numpy()
    y = y_s.to_numpy()

    recipes = [
        (
            "StandardScaler + SMOTE + LogisticRegression",
            ImbPipeline([
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=42)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
        ),
        (
            "RobustScaler + SMOTE + RandomForest",
            ImbPipeline([
                ("scaler", RobustScaler()),
                ("smote", SMOTE(random_state=42)),
                ("clf", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)),
            ]),
        ),
        (
            "StandardScaler + RandomOverSampler + RandomForest",
            ImbPipeline([
                ("scaler", StandardScaler()),
                ("ros", RandomOverSampler(random_state=42)),
                ("clf", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)),
            ]),
        ),
        (
            "RobustScaler + SMOTE + LightGBM",
            ImbPipeline([
                ("scaler", RobustScaler()),
                ("smote", SMOTE(random_state=42)),
                ("clf", LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)),
            ]),
        ),
    ]

    records = []
    for name, pipe in recipes:
        rep = leakagelab.audit(pipe, X, y, cv=5, n_repeats=2, metric="pr_auc", random_state=42)
        lo, hi = rep.ci_95
        print(
            f"{name:<50} | honest={rep.honest_mean:.4f} | leaky={rep.leaky_mean:.4f} | "
            f"inflation={rep.inflation_mean * 100:+.2f} pts [{lo * 100:+.2f}, {hi * 100:+.2f}] | "
            f"detected={rep.leakage_detected}",
            flush=True,
        )
        records.append({
            "recipe": name,
            "honest_pr_auc": round(rep.honest_mean, 4),
            "leaky_pr_auc": round(rep.leaky_mean, 4),
            "inflation_pts": round(rep.inflation_mean * 100, 2),
            "nb_ci_lo_pts": round(lo * 100, 2),
            "nb_ci_hi_pts": round(hi * 100, 2),
            "leakage_detected": rep.leakage_detected,
        })

    out_path = repo_root / "outputs" / "public_recipes_audit.csv"
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
