"""Rerun LightGBM only across all setups/folds and merge into existing outputs/.

Used in v0.3.0 after fixing LightGBM pre-SMOTE inner-validation tuning so that
only LightGBM rows are recomputed while Random Forest and Logistic Regression
results (which have no hyperparameter tuning) remain untouched.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import leakagelab  # noqa: F401 — must import before sklearn on Windows
from leakagelab.data import load_creditcard_data
from leakagelab.experiments import run_full_audit
from leakagelab.visualize import plot_metric_inflation_barchart, plot_precision_recall_comparison


def main():
    df = load_creditcard_data()
    seeds = [42, 0, 1, 7, 13, 17, 99, 100, 123, 999]
    audit = run_full_audit(
        df,
        models=["lightgbm"],
        seeds=seeds,
        n_bootstrap=1000,
        alert_rate=0.005,
        n_jobs=2,
        partial_dir=Path("outputs/partial_lgbm_v2"),
        resume=True,
    )

    new_lgb = audit["summary_table"]
    new_lgb = new_lgb[new_lgb["model"] == "lightgbm"].copy()

    old = pd.read_csv("outputs/results_table_per_seed.csv")
    merged = old[old["model"] != "lightgbm"].copy()
    merged = pd.concat([merged, new_lgb], ignore_index=True)

    setup_order = [
        "Baseline: Flag Nothing (all genuine)",
        "A: Leakage Trap (SMOTE Before Split)",
        "A': Leakage Trap (Matched-Size Row-Identical)",
        "A'-Scaler: Scaler-Only Leak (Row-Identical)",
        "B0: Honest Split-First (No SMOTE)",
        "B: Honest Split-First (SMOTE in Train Only)",
        "C0: Time-Ordered Split (No SMOTE)",
        "C: Time-Ordered Split (SMOTE in Train)",
    ]
    model_order = ["—", "logistic_regression", "random_forest", "lightgbm"]
    merged["_s"] = merged["setup"].map({s: i for i, s in enumerate(setup_order)})
    merged["_m"] = merged["model"].map({m: i for i, m in enumerate(model_order)})
    merged = merged.sort_values(["_s", "_m", "seed"]).drop(columns=["_s", "_m"]).reset_index(drop=True)
    merged.to_csv("outputs/results_table_per_seed.csv", index=False)

    def _fmt_ci(lo, hi):
        if np.isnan(lo) or np.isnan(hi):
            return "—"
        return f"[{lo:.3f}, {hi:.3f}]"

    def _mean_std(vals, fmt, scale=1.0):
        vals = np.asarray(vals, dtype=float) * scale
        if len(vals) > 1:
            return f"{np.nanmean(vals):{fmt}} ± {np.nanstd(vals, ddof=1):{fmt}}"
        return f"{vals[0]:{fmt}}"

    display_rows = []
    for (setup, model), g in merged.groupby(["setup", "model"], sort=False):
        r = g.iloc[0]
        pos_mean = int(round(g["test_frauds"].mean()))
        pr_ci = _fmt_ci(float(g["pr_auc_ci_lo"].mean()), float(g["pr_auc_ci_hi"].mean()))
        rec_ci = (
            "n/a (capped)"
            if r["budget_cap"] < 0.05
            else _fmt_ci(float(g["recall_ci_lo"].mean()), float(g["recall_ci_hi"].mean()))
        )
        display_rows.append({
            "Setup": setup,
            "Model": model,
            "Seeds": len(g),
            "Positives": f"{pos_mean:,}",
            "Accuracy": _mean_std(g["accuracy"], ".2f", 100) + "%",
            "ROC-AUC": _mean_std(g["roc_auc"], ".4f"),
            "PR-AUC": _mean_std(g["pr_auc"], ".4f"),
            "PR-AUC 95%CI": pr_ci,
            "Recall@Budget": _mean_std(g["recall_at_budget"], ".1f", 100) + "%",
            "Recall 95%CI": rec_ci,
            "Prec@Budget": _mean_std(g["precision_at_budget"], ".1f", 100) + "%",
            "Cap": f"{r['budget_cap']*100:.1f}%",
        })

    display_df = pd.DataFrame(display_rows)
    display_df.to_csv("outputs/results_table.csv", index=False)
    table_md = tabulate(display_df, headers="keys", tablefmt="github", showindex=False)

    b_sub = merged[merged["setup"].str.startswith("B:")]
    c_sub = merged[merged["setup"].str.startswith("C:")]
    b_alerts = int(round(b_sub["alerts_count"].mean()))
    b_pos = int(round(b_sub["test_frauds"].mean()))
    c_pos = int(round(c_sub["test_frauds"].mean()))
    b_samples = int(round(b_sub["test_samples"].mean()))
    b_ceil = (b_pos / max(1, b_alerts)) * 100
    c_ceil = (c_pos / max(1, b_alerts)) * 100

    with open("outputs/results_table.md", "w", encoding="utf-8") as f:
        f.write("# LeakageLab Audit Results\n\n")
        f.write(
            f"Version: {leakagelab.__version__} | Folds/Seeds: {len(seeds)} "
            "| Bootstrap iters: 1000 | Alert budget: 0.50%\n\n"
        )
        f.write(table_md + "\n\n")
        f.write(
            f"> **Positives & Prec@Budget ceiling**: with `{b_alerts:,}` alerts (0.50% budget on ~`{b_samples:,}` test rows), "
            f"`Prec@Budget` is bounded by `positives / {b_alerts}` (`{b_ceil:.1f}%` for B/B0/A' with `{b_pos}` frauds vs `{c_ceil:.1f}%` for C/C0 with `{c_pos}` frauds). "
            "Use `Recall@Budget` to compare B vs C.\n\n"
            "> **Cap**: maximum achievable recall given the budget (alerts / test frauds). "
            "In Setup A (~50% fraud test set), flagging 0.50% of rows caps Recall@Budget at ~1.0%, "
            "so its Recall CI is `n/a (capped)`.\n\n"
            "> **± values** are the std of point estimates across folds/seeds (A'/A'-Scaler/B0/B use disjoint RepeatedStratifiedKFold splits; C/C0 use one fixed chronological test split). "
            "**95% CIs** are test-set bootstrap intervals averaged across all folds/seeds.\n"
        )

    plot_precision_recall_comparison(
        audit, model_name="lightgbm", output_path=Path("outputs/figures/pr_curves_comparison.png")
    )
    plot_metric_inflation_barchart(
        merged, output_path=Path("outputs/figures/metric_inflation_barchart.png")
    )


if __name__ == "__main__":
    main()
