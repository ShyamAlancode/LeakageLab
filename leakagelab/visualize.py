"""Visualization module for LeakageLab audit results."""

from pathlib import Path
from typing import Dict, Optional, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

# Styling configuration
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10


def plot_precision_recall_comparison(
    experiments_data: Dict[str, Dict],
    model_name: str = "lightgbm",
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot Precision-Recall curves comparing Setup A, B, and C for a chosen model."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

    setups = [
        ("setup_a", "Setup A: Leaked (SMOTE before split)", "#d9534f", "--"),
        ("setup_ap", "Setup A': Leaked (Original Test Rows)", "#f0ad4e", ":"),
        ("setup_b", "Setup B: Honest Split-First", "#0275d8", "-"),
        ("setup_c", "Setup C: Time-Ordered Split", "#5cb85c", "-."),
    ]

    for key, label, color, ls in setups:
        if key in experiments_data and model_name in experiments_data[key]["predictions"]:
            data = experiments_data[key]["predictions"][model_name]
            y_true = data["y_true"]
            y_prob = data["y_prob"]

            prec, rec, _ = precision_recall_curve(y_true, y_prob)
            ax.plot(rec, prec, label=label, color=color, linestyle=ls, linewidth=2.2)

    ax.set_title(f"Precision-Recall Curve Comparison ({model_name.upper()})\nLeakage Illusion vs Realistic Evaluation", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Recall (Fraud Capture Rate)", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.0, 1.05])
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
    return fig


_MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}


def plot_metric_inflation_barchart(
    summary_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Generate grouped bar chart of PR-AUC across setups (mean ± std across seeds)."""
    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=150)

    models = [m for m in summary_df["model"].unique() if m != "—"]
    x = np.arange(len(models))

    setups_meta = [
        ("A:", "Setup A (Leaked, ~50% Fraud Test)", "#d9534f"),
        ("A':", "Setup A' (Leaked, Row-Identical Test)", "#f0ad4e"),
        ("B0:", "Setup B0 (Honest, No SMOTE)", "#6c757d"),
        ("B:", "Setup B (Honest, SMOTE in Train)", "#0275d8"),
        ("C:", "Setup C (Time-Ordered, SMOTE)", "#5cb85c"),
    ]

    width = 0.16
    for idx, (setup_prefix, label, color) in enumerate(setups_meta):
        subset = summary_df[summary_df["setup"].str.startswith(setup_prefix)]
        means, stds = [], []
        for m in models:
            vals = subset[subset["model"] == m]["pr_auc"].to_numpy(dtype=float)
            means.append(float(np.nanmean(vals)) if len(vals) > 0 else 0.0)
            stds.append(float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0)
        yerr = stds if any(s > 0 for s in stds) else None

        offset = (idx - 2.0) * width
        rects = ax.bar(
            x + offset, means, width, yerr=yerr, capsize=3,
            error_kw={"elinewidth": 1.2, "ecolor": "#333333"},
            label=label, color=color, alpha=0.88, edgecolor="black", linewidth=0.5,
        )

        # Value labels above bars (offset above error bar cap)
        for rect, err in zip(rects, stds):
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height + err),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    ax.set_title(
        "PR-AUC Across Evaluation Setups (Mean ± Std Across Seeds)",
        fontsize=13, fontweight="bold", pad=42,
    )
    ax.set_ylabel("PR-AUC (Average Precision)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [_MODEL_LABELS.get(m, m.replace("_", " ").title()) for m in models],
        fontsize=11, fontweight="medium",
    )
    ax.set_ylim([0, 1.15])
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=True, fontsize=9,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.7)

    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
    return fig


def plot_cost_threshold_curve(
    cost_df: pd.DataFrame,
    total_fraud_loss: Optional[float] = None,
    val_threshold: Optional[float] = None,
    setup_label: str = "",
    cost_per_investigation: float = 15.0,
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot trade-off between manual investigation cost and dollar fraud loss.

    Draws a horizontal "Flag Nothing" baseline at total_fraud_loss if provided,
    and marks the validation-selected threshold (avoiding test-set threshold peeking).
    """
    fig, ax1 = plt.subplots(figsize=(9, 5.5), dpi=150)

    color_loss = "#d9534f"
    color_inv = "#0275d8"
    color_tot = "#292b2c"

    ax1.plot(cost_df["threshold"], cost_df["fraud_loss"], label="Missed Fraud Loss ($)", color=color_loss, linestyle="--", linewidth=2)
    ax1.plot(cost_df["threshold"], cost_df["investigation_cost"], label=f"Investigation Cost (${cost_per_investigation:.0f}/alert)", color=color_inv, linestyle=":", linewidth=2)
    ax1.plot(cost_df["threshold"], cost_df["total_cost"], label="Total Cost ($)", color=color_tot, linestyle="-", linewidth=2.5)

    if total_fraud_loss is not None:
        ax1.axhline(
            total_fraud_loss, color="#777777", linestyle="--", linewidth=1.4, alpha=0.85,
            label=f"Flag Nothing Baseline (${total_fraud_loss:,.0f})",
        )

    if val_threshold is not None:
        idx = (cost_df["threshold"] - val_threshold).abs().idxmin()
        sel_row = cost_df.loc[idx]
        sel_th = sel_row["threshold"]
        sel_cost = sel_row["total_cost"]
        th_label = f"OOF-Selected Threshold ({sel_th:.2f} → Test ${sel_cost:,.0f})"
    else:
        sel_row = cost_df.loc[cost_df["total_cost"].idxmin()]
        sel_th = sel_row["threshold"]
        sel_cost = sel_row["total_cost"]
        th_label = f"Min Cost Threshold ({sel_th:.2f} @ ${sel_cost:,.0f})"

    ax1.axvline(sel_th, color="green", linestyle="-.", alpha=0.85, label=th_label)
    ax1.scatter([sel_th], [sel_cost], color="green", s=80, zorder=5)

    prefix = f"{setup_label}: " if setup_label else ""
    ax1.set_title(f"{prefix}Financial Threshold Analysis (Investigation Triage vs. Dollar Fraud Loss)", fontsize=12, fontweight="bold", pad=12)
    ax1.set_xlabel("Decision Threshold (Probability Cutoff)", fontsize=11)
    ax1.set_ylabel("Cost in USD ($)", fontsize=11)
    ax1.legend(loc="upper center", frameon=True, fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
    return fig


def plot_temporal_distribution(
    df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot transaction and fraud event frequency over time (seconds since first transaction)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, dpi=150)

    # Hours since start
    hours = df["Time"] / 3600.0

    # Normal transactions
    ax1.hist(hours[df["Class"] == 0], bins=48, color="#5bc0de", edgecolor="white", alpha=0.8)
    ax1.set_ylabel("Normal Txns", fontsize=10)
    ax1.set_title("Transaction Volume & Fraud Arrival Across 48-Hour Dataset", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Fraud transactions
    ax2.hist(hours[df["Class"] == 1], bins=48, color="#d9534f", edgecolor="black", alpha=0.9)
    ax2.set_ylabel("Fraud Txns", fontsize=10)
    ax2.set_xlabel("Hours Since First Transaction", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Mark 80% temporal split boundary
    split_time_hours = df.sort_values("Time").iloc[int(len(df) * 0.8)]["Time"] / 3600.0
    for ax in [ax1, ax2]:
        ax.axvline(split_time_hours, color="black", linestyle="--", linewidth=1.5, label=f"80% Train/Test Split ({split_time_hours:.1f} hrs)")
    ax1.legend(loc="upper right")

    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
    return fig
