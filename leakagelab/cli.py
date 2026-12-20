"""Command-line interface for running the LeakageLab audit."""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

from . import __version__
from .data import load_creditcard_data
from .experiments import evaluate_oof_cost_across_seeds, run_full_audit
from .reporting import compute_paired_summary
from .visualize import (
    plot_cost_threshold_curve,
    plot_metric_inflation_barchart,
    plot_precision_recall_comparison,
    plot_temporal_distribution,
)


def _fmt_ci(lo, hi) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "—"
    return f"[{lo:.3f}, {hi:.3f}]"


def _audit_csv_main(argv=None) -> None:
    """Run `leakagelab.audit()` on any CSV file from the command line."""
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.preprocessing import RobustScaler, StandardScaler

    from .auditor import audit
    from .models import get_model

    parser = argparse.ArgumentParser(
        prog="leakagelab audit",
        description="Audit a pipeline on any tabular CSV dataset for pre-split leakage.",
    )
    parser.add_argument("data_path", type=str, help="Path to input CSV file.")
    parser.add_argument("--target", type=str, required=True, help="Target column name.")
    parser.add_argument(
        "--model",
        type=str,
        default="random_forest",
        choices=["logistic_regression", "random_forest", "lightgbm"],
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default="smote",
        choices=["smote", "ros", "undersample", "none"],
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default="robust",
        choices=["robust", "standard", "none"],
    )
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=2)
    parser.add_argument("--metric", type=str, default="pr_auc", choices=["pr_auc", "roc_auc"])
    parser.add_argument("--json", action="store_true", help="Output AuditReport as JSON.")
    args = parser.parse_args(argv)

    if not Path(args.data_path).is_file():
        parser.error(f"data file not found: {args.data_path}")
    df = pd.read_csv(args.data_path)
    if args.target not in df.columns:
        parser.error(f"target column {args.target!r} not found in {args.data_path}.")
    if not pd.api.types.is_numeric_dtype(df[args.target]):
        parser.error(f"target column {args.target!r} must be numeric class ids (e.g. 0/1), got {df[args.target].dtype}.")

    y = df[args.target].to_numpy()
    feats = df.drop(columns=[args.target])
    X = feats.select_dtypes(include=[np.number])
    dropped = [c for c in feats.columns if c not in X.columns]
    if dropped:
        print(f"[audit] WARNING: ignoring {len(dropped)} non-numeric column(s): {dropped}", file=sys.stderr)
    if X.shape[1] == 0:
        parser.error("no numeric feature columns found after dropping the target.")
    if X.isna().any().any():
        parser.error("numeric features contain NaN; impute or drop them first (SMOTE/scalers reject NaN).")

    steps = []
    if args.scaler == "robust":
        steps.append(("scaler", RobustScaler()))
    elif args.scaler == "standard":
        steps.append(("scaler", StandardScaler()))

    if args.sampler == "smote":
        steps.append(("sampler", SMOTE(random_state=42)))
    elif args.sampler == "ros":
        steps.append(("sampler", RandomOverSampler(random_state=42)))
    elif args.sampler == "undersample":
        steps.append(("sampler", RandomUnderSampler(random_state=42)))

    steps.append(("clf", get_model(args.model, random_state=42)))
    pipe = ImbPipeline(steps)

    report = audit(pipe, X, y, cv=args.cv, n_repeats=args.n_repeats, metric=args.metric)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.summary())


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        _audit_csv_main(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        description="LeakageLab: Credit-Card Fraud Evaluation Audit"
    )
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument(
        "--quick", action="store_true",
        help="Fast mode: single seed, 30 bootstrap iters",
    )
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--alert-rate", type=float, default=0.005)
    parser.add_argument("--cost-per-alert", type=float, default=15.0)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument(
        "--seeds", type=str, default="42",
        help="Comma-separated seeds, e.g. '42,0,1,7'. More seeds give tighter estimates of training variability.",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=1,
        help="Parallel workers over seeds for Setups B and C (each model stays single-threaded). "
             "2-4 is sensible on a laptop; each worker holds a ~450k-row SMOTE training set in memory.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse per-seed checkpoints in <output-dir>/partial instead of recomputing them. "
             "Delete the folder after changing code or settings.",
    )
    parser.add_argument(
        "--models", type=str, default="logistic_regression,random_forest,lightgbm",
        help="Comma-separated models for the main audit (default: all three).",
    )
    parser.add_argument(
        "--cost-models", type=str, default="logistic_regression,random_forest,lightgbm",
        help="Comma-separated models for 5-fold OOF financial cost analysis (default: all three).",
    )
    args = parser.parse_args()

    try:
        seeds = [int(s.strip()) for s in args.seeds.split(",")]
    except ValueError:
        parser.error(f"--seeds must be comma-separated integers, got {args.seeds!r}")
    if not 0.0 < args.alert_rate <= 1.0:
        parser.error("--alert-rate must be in (0, 1].")
    if len(seeds) > 10:
        print("[warn] only 10 RepeatedStratifiedKFold(5x2) folds exist: A'/B/B0 use the first 10; "
              "extra seeds only add (identical) C/C0 repeats.", file=sys.stderr)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cost_models = [m.strip() for m in args.cost_models.split(",") if m.strip()]
    n_boot = 30 if args.quick else args.n_bootstrap
    if args.quick:
        seeds = seeds[:1]

    out_dir = Path(args.output_dir)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  LEAKAGELAB: CREDIT-CARD FRAUD EVALUATION AUDIT")
    print("=" * 80)
    df = load_creditcard_data(args.data_path)
    n_frauds = int(df["Class"].sum())
    print(f"Transactions: {len(df):,}  |  Frauds: {n_frauds:,} ({n_frauds/len(df)*100:.3f}%)")
    print(f"Time span:    {df['Time'].min():.0f}s – {df['Time'].max():.0f}s (~48 h)")
    print(f"Seeds/Folds:  {seeds}  |  Bootstrap iters: {n_boot}")
    print("CV scheme:    B/B0/A'/A'-Scaler -> RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)")
    print("LGBM tuning:  Inner 20% validation slice of X_train (stratified for A/B; chronological last 20% for C/C0)")
    print(f"Cost models:  {cost_models}")
    print("-" * 80)

    audit = run_full_audit(
        df,
        models=models,
        seeds=seeds,
        n_bootstrap=n_boot,
        alert_rate=args.alert_rate,
        n_jobs=args.n_jobs,
        partial_dir=out_dir / "partial",
        resume=args.resume,
    )
    summary_df = audit["summary_table"]

    # ── Save full per-seed table ───────────────────────────────────────────────
    summary_df.to_csv(out_dir / "results_table_per_seed.csv", index=False)

    def _mean_std(vals, fmt, scale=1.0):
        vals = np.asarray(vals, dtype=float) * scale
        if len(vals) > 1:
            return f"{np.nanmean(vals):{fmt}} ± {np.nanstd(vals, ddof=1):{fmt}}"
        return f"{vals[0]:{fmt}}"

    # ── Display table: mean ± std across seeds; CIs averaged across all seeds ─
    display_rows = []
    for (setup, model), g in summary_df.groupby(["setup", "model"], sort=False):
        r = g.iloc[0]
        pos_mean = int(round(g["test_frauds"].mean()))
        pr_ci = _fmt_ci(float(g["pr_auc_ci_lo"].mean()), float(g["pr_auc_ci_hi"].mean()))
        if r["budget_cap"] < 0.05:
            rec_ci = "n/a (capped)"
        else:
            rec_ci = _fmt_ci(float(g["recall_ci_lo"].mean()), float(g["recall_ci_hi"].mean()))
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
    table_md = tabulate(display_df, headers="keys", tablefmt="github", showindex=False)

    with open(out_dir / "results_table.md", "w", encoding="utf-8") as f:
        f.write("# LeakageLab Audit Results\n\n")
        f.write(f"Version: {__version__} | Folds/Seeds: {len(seeds)} | Bootstrap iters: {n_boot} | Alert budget: {args.alert_rate*100:.2f}%\n\n")
        f.write(table_md + "\n\n")

        b_sub = summary_df[summary_df["setup"].str.startswith("B:")]
        c_sub = summary_df[summary_df["setup"].str.startswith("C:")]
        b_alerts = int(round(b_sub["alerts_count"].mean())) if len(b_sub) else 0
        b_pos = int(round(b_sub["test_frauds"].mean())) if len(b_sub) else 0
        c_pos = int(round(c_sub["test_frauds"].mean())) if len(c_sub) else 0
        b_samples = int(round(b_sub["test_samples"].mean())) if len(b_sub) else 0
        b_ceil = (b_pos / max(1, b_alerts)) * 100
        c_ceil = (c_pos / max(1, b_alerts)) * 100

        f.write(
            f"> **Positives & Prec@Budget ceiling**: with `{b_alerts:,}` alerts ({args.alert_rate*100:.2f}% budget on ~`{b_samples:,}` test rows), "
            f"`Prec@Budget` is bounded by `positives / {b_alerts}` (`{b_ceil:.1f}%` for B/B0/A' with `{b_pos}` frauds vs `{c_ceil:.1f}%` for C/C0 with `{c_pos}` frauds). "
            "Use `Recall@Budget` to compare B vs C.\n\n"
            "> **Cap**: maximum achievable recall given the budget (alerts / test frauds). "
            "In Setup A (~50% fraud test set), flagging 0.50% of rows caps Recall@Budget at ~1.0%, "
            "so its Recall CI is `n/a (capped)`.\n\n"
            "> **± values** are the std of point estimates across folds/seeds (A'/A'-Scaler/B0/B use disjoint RepeatedStratifiedKFold splits; C/C0 use one fixed chronological test split). "
            "**95% CIs** are test-set bootstrap intervals averaged across all folds/seeds.\n"
        )

    display_df.to_csv(out_dir / "results_table.csv", index=False)

    print("\nAUDIT SUMMARY RESULTS:")
    print(table_md)

    # ── Financial cost analysis: OOF threshold selection (+ sensitivity) ───────
    print(f"\nRunning 5-fold OOF financial cost analysis ({cost_models} + sensitivity)...", flush=True)
    cost_all_df, cost_sens_df, seed0_curves = evaluate_oof_cost_across_seeds(
        df, seeds=seeds, models=cost_models, n_splits=5,
        cost_per_investigation=args.cost_per_alert,
        partial_dir=out_dir / "partial",
        resume=args.resume,
    )
    cost_all_df.to_csv(out_dir / "cost_summary_per_seed.csv", index=False)
    cost_sens_df.to_csv(out_dir / "cost_sensitivity.csv", index=False)

    paired_df = compute_paired_summary(summary_df, cost_df=cost_all_df)
    paired_df.to_csv(out_dir / "paired_summary.csv", index=False)

    for kind, label in [("b", "B"), ("c", "C")]:
        if kind in seed0_curves:
            cdf = seed0_curves[kind]
            cdf.to_csv(out_dir / f"financial_cost_curve_lgbm_setup{label}.csv", index=False)
            oof_row = cdf[cdf["oof_selected"]].iloc[0]
            lgb_rows = cost_all_df[(cost_all_df["kind"] == kind) & (cost_all_df["model"] == "lightgbm")]
            fn_loss = float(lgb_rows.iloc[0]["flag_nothing_loss"])
            plot_cost_threshold_curve(
                cdf,
                total_fraud_loss=fn_loss,
                val_threshold=float(oof_row["threshold"]),
                setup_label=f"Setup {label}",
                cost_per_investigation=args.cost_per_alert,
                output_path=figures_dir / f"cost_threshold_curve_{label}.png",
            )

    # ── Write run_metadata.json for full reproducibility ───────────────────────
    import imblearn
    import joblib
    import lightgbm
    import matplotlib
    import sklearn
    meta = {
        "leakagelab_version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "imbalanced-learn": imblearn.__version__,
            "lightgbm": lightgbm.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
        "args": {
            "seeds": seeds,
            "models": models,
            "cost_models": cost_models,
            "n_bootstrap": n_boot,
            "alert_rate": args.alert_rate,
            "cost_per_alert": args.cost_per_alert,
            "n_jobs": args.n_jobs,
            "quick": args.quick,
        },
        "dataset": {
            "rows_after_dedup": int(len(df)),
            "frauds": int(n_frauds),
        },
    }
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    # ── Figures ────────────────────────────────────────────────────────────────
    print("\nGenerating figures...")
    plot_precision_recall_comparison(audit, model_name="lightgbm",
                                     output_path=figures_dir / "pr_curves_comparison.png")
    plot_metric_inflation_barchart(summary_df,
                                   output_path=figures_dir / "metric_inflation_barchart.png")
    plot_temporal_distribution(df, output_path=figures_dir / "temporal_distribution.png")

    # ── Findings summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  AUDIT FINDINGS")
    print("=" * 80)

    def _subset(setup_prefix, model):
        return summary_df[
            summary_df["setup"].str.startswith(setup_prefix) &
            (summary_df["model"] == model)
        ]

    baseline = summary_df[summary_df["setup"].str.startswith("Baseline")].iloc[0]

    # Finding 1: row-identical per-seed paired leakage gaps (A' - B) for all models
    print("1. Pre-split leakage (row-identical per-seed paired A' minus B PR-AUC):")
    for m_name in ["logistic_regression", "random_forest", "lightgbm"]:
        sub_ap = _subset("A':", m_name).set_index("seed")["pr_auc"]
        sub_b = _subset("B:", m_name).set_index("seed")["pr_auc"]
        common = sub_ap.index.intersection(sub_b.index)
        gaps = (sub_ap.loc[common] - sub_b.loc[common]).to_numpy() * 100
        if len(gaps) > 1:
            print(
                f"   - {m_name:<20}: A'={sub_ap.mean():.3f} vs B={sub_b.mean():.3f} "
                f"| paired gap = {gaps.mean():+.1f} ± {gaps.std(ddof=1):.1f} pts ({len(gaps)} seeds)"
            )
        elif len(gaps) == 1:
            print(f"   - {m_name:<20}: A'={sub_ap.iloc[0]:.3f} vs B={sub_b.iloc[0]:.3f} | gap = {gaps[0]:+.1f} pts")

    # Finding 2: No-SMOTE vs SMOTE control (B0 vs B, C0 vs C)
    print("2. No-SMOTE control (B0 vs B and C0 vs C PR-AUC):")
    for m_name in ["logistic_regression", "random_forest", "lightgbm"]:
        b0 = _subset("B0:", m_name)["pr_auc"].mean()
        b1 = _subset("B:", m_name)["pr_auc"].mean()
        c0 = _subset("C0:", m_name)["pr_auc"].mean()
        c1 = _subset("C:", m_name)["pr_auc"].mean()
        print(f"   - {m_name:<20}: B0={b0:.3f} -> B(SMOTE)={b1:.3f} | C0={c0:.3f} -> C(SMOTE)={c1:.3f}")

    # Finding 3: temporal split (underpowered on 48h window)
    sub_b_lgb = _subset("B:", "lightgbm")
    sub_c_lgb = _subset("C:", "lightgbm")
    if len(sub_b_lgb) and len(sub_c_lgb):
        b_mean, c_mean = sub_b_lgb["pr_auc"].mean(), sub_c_lgb["pr_auc"].mean()
        c_frauds = int(round(sub_c_lgb["test_frauds"].mean()))
        print(
            f"3. Time-ordered vs random split (LightGBM): mean PR-AUC {b_mean:.3f} (B) vs {c_mean:.3f} (C) "
            f"({(c_mean - b_mean)*100:+.1f} pts). With 1 split, {c_frauds} frauds, and 48h span, this dataset cannot answer long-term drift."
        )

    # Finding 4: accuracy trap
    if len(sub_b_lgb):
        b_acc = sub_b_lgb["accuracy"].mean()
        print(
            f"4. Accuracy trap: LightGBM B mean accuracy={b_acc*100:.2f}% vs "
            f"all-genuine baseline={baseline['accuracy']*100:.2f}% (0% fraud caught)."
        )

    # Finding 5: OOF cost analysis across models
    print(f"5. Financial cost (${args.cost_per_alert:.0f}/false positive, missed fraud = tx Amount USD, 5-fold OOF threshold):")
    for (m_name, setup_lbl), grp in cost_all_df.groupby(["model", "setup"], sort=False):
        oof_std = grp["oof_test_cost"].std(ddof=1) if len(grp) > 1 else 0.0
        print(
            f"   - {m_name:<20} {setup_lbl:<28}: Flag-Nothing=${grp['flag_nothing_loss'].mean():,.0f} | "
            f"Default(0.50)=${grp['default_050_cost'].mean():,.0f} | "
            f"OOF-Sel=${grp['oof_test_cost'].mean():,.0f} ± ${oof_std:,.0f} "
            f"(median=${grp['oof_test_cost'].median():,.0f}, th={grp['oof_threshold'].mean():.2f})"
        )

    print("=" * 80)
    print(f"Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
