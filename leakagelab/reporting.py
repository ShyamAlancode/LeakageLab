"""Reporting utilities for LeakageLab: paired Nadeau-Bengio summaries and output tables."""

from math import sqrt
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .auditor import _t_critical


def compute_paired_summary(
    per_seed_df: pd.DataFrame,
    cost_df: Optional[pd.DataFrame] = None,
    n_splits_cv: int = 5,
) -> pd.DataFrame:
    """Compute paired across-fold differences with Nadeau-Bengio corrected 95% CIs.

    Covers:
    - A' - B (full matched-size pre-split leak, PR-AUC pts)
    - A'-Scaler - B (scaler-only leak, PR-AUC pts)
    - B0 - B (no-SMOTE vs SMOTE, PR-AUC pts)
    - B - B0 financial cost ($/fold at $15/FP, if `cost_df` is provided)
    """
    rows: List[Dict[str, object]] = []
    comparisons = [
        ("A' - B (Full Leak)", "A':", "B:"),
        ("A'-Scaler - B (Scaler Only)", "A'-Scaler:", "B:"),
        ("B0 - B (No-SMOTE vs SMOTE)", "B0:", "B:"),
    ]
    models = [m for m in per_seed_df["model"].unique() if m != "—"]

    for label, p1, p2 in comparisons:
        for m in models:
            s1 = per_seed_df[
                per_seed_df["setup"].str.startswith(p1) & (per_seed_df["model"] == m)
            ].set_index("seed")["pr_auc"]
            s2 = per_seed_df[
                per_seed_df["setup"].str.startswith(p2) & (per_seed_df["model"] == m)
            ].set_index("seed")["pr_auc"]
            common = s1.index.intersection(s2.index)
            if len(common) == 0:
                continue
            diffs = (s1.loc[common] - s2.loc[common]).to_numpy(dtype=float) * 100.0
            n = len(diffs)
            mean_d = float(diffs.mean())
            std_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
            se_nb = std_d * sqrt(1.0 / n + 1.0 / max(1, n_splits_cv - 1)) if n > 1 else 0.0
            t_crit = _t_critical(max(1, n - 1))
            rows.append({
                "comparison": label,
                "model": m,
                "metric": "pr_auc_pts",
                "n_folds": n,
                "n_positive_diff": int((diffs > 0).sum()),
                "mean_diff": round(mean_d, 3),
                "std_diff": round(std_d, 3),
                "nb_ci_lo": round(mean_d - t_crit * se_nb, 3),
                "nb_ci_hi": round(mean_d + t_crit * se_nb, 3),
            })

    if cost_df is not None and not cost_df.empty:
        for m, grp in cost_df.groupby("model", sort=False):
            sb = grp[grp["kind"] == "b"].set_index("seed")["oof_test_cost"]
            sb0 = grp[grp["kind"] == "b0"].set_index("seed")["oof_test_cost"]
            common = sb.index.intersection(sb0.index)
            if len(common) == 0:
                continue
            diffs = (sb.loc[common] - sb0.loc[common]).to_numpy(dtype=float)
            n = len(diffs)
            mean_d = float(diffs.mean())
            std_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
            se_nb = std_d * sqrt(1.0 / n + 1.0 / max(1, n_splits_cv - 1)) if n > 1 else 0.0
            t_crit = _t_critical(max(1, n - 1))
            rows.append({
                "comparison": "B - B0 (OOF Cost USD/fold)",
                "model": m,
                "metric": "oof_cost_usd",
                "n_folds": n,
                "n_positive_diff": int((diffs > 0).sum()),
                "mean_diff": round(mean_d, 2),
                "std_diff": round(std_d, 2),
                "nb_ci_lo": round(mean_d - t_crit * se_nb, 2),
                "nb_ci_hi": round(mean_d + t_crit * se_nb, 2),
            })

    return pd.DataFrame(rows)
