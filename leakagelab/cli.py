"""Command-line interface for running the LeakageLab audit."""

import lightgbm  # noqa: F401 — must import before sklearn on Windows
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

from .data import load_creditcard_data
from .experiments import run_full_audit, select_cost_threshold_on_validation
from .metrics import financial_threshold_analysis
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


def main():
    parser = argparse.ArgumentParser(
        description="LeakageLab: Credit-Card Fraud Evaluation Audit"
    )
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument(
        "--quick", action="store_true",
        help="Fast mode: single seed, 30 bootstrap iters",
    )
    parser.add_argument("--n-bootstrap", type=int, default=200)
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
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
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
    print(f"Seeds:        {seeds}  |  Bootstrap iters: {n_boot}")
    print("-" * 80)

    audit = run_full_audit(
        df,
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

    # ── Display table: mean ± std across seeds; CI + cap from the primary seed ─
    display_rows = []
    for (setup, model), g in summary_df.groupby(["setup", "model"], sort=False):
        r = g.iloc[0]  # primary seed: the only row with a bootstrap CI
        pos_mean = int(round(g["test_frauds"].mean()))
        display_rows.append({
            "Setup": setup,
            "Model": model,
            "Seeds": len(g),
            "Positives": f"{pos_mean:,}",
            "Accuracy": _mean_std(g["accuracy"], ".2f", 100) + "%",
            "ROC-AUC": _mean_std(g["roc_auc"], ".4f"),
            "PR-AUC": _mean_std(g["pr_auc"], ".4f"),
            "PR-AUC 95%CI": _fmt_ci(r["pr_auc_ci_lo"], r["pr_auc_ci_hi"]),
            "Recall@Budget": _mean_std(g["recall_at_budget"], ".1f", 100) + "%",
            "Recall 95%CI": _fmt_ci(r["recall_ci_lo"], r["recall_ci_hi"]),
            "Prec@Budget": _mean_std(g["precision_at_budget"], ".1f", 100) + "%",
            "Cap": f"{r['budget_cap']*100:.1f}%",
        })

    display_df = pd.DataFrame(display_rows)
    table_md = tabulate(display_df, headers="keys", tablefmt="github", showindex=False)

    with open(out_dir / "results_table.md", "w", encoding="utf-8") as f:
        f.write("# LeakageLab Audit Results\n\n")
        f.write(f"Seeds: {seeds} | Bootstrap iters: {n_boot} | Alert budget: {args.alert_rate*100:.2f}%\n\n")
        f.write(table_md + "\n\n")
        f.write(
            "> **Positives & Prec@Budget ceiling**: with 283 alerts (0.50% budget), "
            "Prec@Budget is bounded by `positives / 283` (33.6% for B vs 26.1% for C). "
            "Use `Recall@Budget` to compare B vs C.\n\n"
            "> **Cap**: maximum achievable recall given the budget (alerts / test frauds). "
            "In Setup A (~50% fraud test set), flagging 0.50% of rows caps Recall@Budget at ~1.0%.\n\n"
            f"> **± values** are the std of point estimates across seeds (training/split noise; "
            "note C has a fixed test split while B varies test splits too). "
            f"**95% CIs** are test-set bootstrap intervals from the first seed ({seeds[0]}) only.\n"
        )

    display_df.to_csv(out_dir / "results_table.csv", index=False)

    print("\nAUDIT SUMMARY RESULTS:")
    print(table_md)

    # ── Financial cost analysis: B and C, LightGBM (val-selected threshold) ───
    cost_summaries = {}
    for setup_key, kind, label in [("setup_b", "b", "B"), ("setup_c", "c", "C")]:
        preds = audit[setup_key]["predictions"]
        if "lightgbm" in preds:
            p = preds["lightgbm"]
            val_th = select_cost_threshold_on_validation(
                df, kind, "lightgbm", seed=seeds[0],
                cost_per_investigation=args.cost_per_alert,
            )
            cost_df = financial_threshold_analysis(
                p["y_true"], p["y_prob"], p["amounts"],
                cost_per_investigation=args.cost_per_alert,
            )
            cost_df["val_selected"] = False
            val_idx = (cost_df["threshold"] - val_th).abs().idxmin()
            cost_df.loc[val_idx, "val_selected"] = True
            cost_df.to_csv(out_dir / f"financial_cost_curve_lgbm_setup{label}.csv", index=False)

            flag_nothing_loss = float(np.nansum(p["amounts"][p["y_true"] == 1]))
            def_idx = (cost_df["threshold"] - 0.5).abs().idxmin()
            cost_summaries[label] = {
                "flag_nothing": flag_nothing_loss,
                "val_th": float(cost_df.loc[val_idx, "threshold"]),
                "val_cost": float(cost_df.loc[val_idx, "total_cost"]),
                "def_cost": float(cost_df.loc[def_idx, "total_cost"]),
            }
            plot_cost_threshold_curve(
                cost_df,
                total_fraud_loss=flag_nothing_loss,
                val_threshold=val_th,
                setup_label=f"Setup {label}",
                cost_per_investigation=args.cost_per_alert,
                output_path=figures_dir / f"cost_threshold_curve_{label}.png",
            )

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

    # Finding 1: per-seed paired leakage gaps (A' - B) for all models
    print("1. SMOTE-before-split leakage (per-seed paired A' minus B PR-AUC):")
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

    # Finding 2: temporal drift (multi-seed means, CIs from primary seed)
    sub_b_lgb = _subset("B:", "lightgbm")
    sub_c_lgb = _subset("C:", "lightgbm")
    if len(sub_b_lgb) and len(sub_c_lgb):
        b_mean, c_mean = sub_b_lgb["pr_auc"].mean(), sub_c_lgb["pr_auc"].mean()
        b0, c0 = sub_b_lgb.iloc[0], sub_c_lgb.iloc[0]
        ci_overlap_bc = not (b0["pr_auc_ci_lo"] > c0["pr_auc_ci_hi"] or
                              c0["pr_auc_ci_lo"] > b0["pr_auc_ci_hi"])
        print(
            f"2. Time-ordered vs random split (LightGBM): mean PR-AUC changed by "
            f"{(c_mean - b_mean)*100:+.1f} pts (B={b_mean:.3f} vs C={c_mean:.3f}). "
            f"{'Seed-42 CIs overlap heavily — no significant temporal degradation detected.' if ci_overlap_bc else 'CIs do not overlap.'}"
        )

    # Finding 3: accuracy trap
    if len(sub_b_lgb):
        b_acc = sub_b_lgb["accuracy"].mean()
        print(
            f"3. Accuracy trap: LightGBM B mean accuracy={b_acc*100:.2f}% vs "
            f"all-genuine baseline={baseline['accuracy']*100:.2f}%. "
            f"The baseline catches 0% of fraud at higher accuracy."
        )

    # Finding 4: recall@budget and positives ceiling
    if len(sub_b_lgb) and len(sub_c_lgb):
        print(
            f"4. Alert budget ({args.alert_rate*100:.2f}%): LightGBM Recall@Budget = "
            f"{sub_b_lgb['recall_at_budget'].mean()*100:.1f}% (B, {int(sub_b_lgb['test_frauds'].mean())} frauds) vs "
            f"{sub_c_lgb['recall_at_budget'].mean()*100:.1f}% (C, {int(sub_c_lgb['test_frauds'].mean())} frauds). "
            f"Prec@Budget ceilings differ (33.6% vs 26.1%) due to test fraud counts."
        )

    # Finding 5: validation-selected cost analysis ($15/alert assumption)
    if cost_summaries:
        print(f"5. Financial cost analysis (${args.cost_per_alert:.0f}/alert assumption, threshold picked on train validation slice):")
        for lbl, cs in cost_summaries.items():
            print(
                f"   - Setup {lbl} (seed {seeds[0]}): Flag-Nothing=${cs['flag_nothing']:,.0f} | "
                f"Default(0.50)=${cs['def_cost']:,.0f} | "
                f"Val-Selected({cs['val_th']:.2f})=${cs['val_cost']:,.0f}"
            )

    print("=" * 80)
    print(f"Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
