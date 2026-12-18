"""Unit tests for CLI entrypoint and visualization helpers."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from leakagelab.cli import main as cli_main  # noqa: E402
from leakagelab.visualize import (  # noqa: E402
    plot_cost_threshold_curve,
    plot_metric_inflation_barchart,
    plot_precision_recall_comparison,
    plot_temporal_distribution,
)


def _make_synthetic_csv(path, n=300, seed=11):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "Time": np.arange(n, dtype=float) * 10.0,
        **{f"V{i}": rng.normal(size=n) for i in range(1, 29)},
        "Amount": rng.exponential(scale=40.0, size=n),
        "Class": np.array([1 if i % 15 == 0 else 0 for i in range(n)]),
    })
    df.to_csv(path, index=False)
    return df


def test_cli_quick_end_to_end(tmp_path, monkeypatch):
    """CLI --quick should run end-to-end on synthetic data and write all expected outputs."""
    data_csv = tmp_path / "creditcard.csv"
    out_dir = tmp_path / "out"
    _make_synthetic_csv(data_csv)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "leakagelab",
            "--data-path", str(data_csv),
            "--output-dir", str(out_dir),
            "--quick",
            "--models", "logistic_regression",
            "--cost-models", "lightgbm",
        ],
    )
    cli_main()
    plt.close("all")

    expected_files = [
        "results_table.csv",
        "results_table.md",
        "results_table_per_seed.csv",
        "cost_summary_per_seed.csv",
        "cost_sensitivity.csv",
        "paired_summary.csv",
        "run_metadata.json",
        "financial_cost_curve_lgbm_setupB.csv",
        "financial_cost_curve_lgbm_setupC.csv",
        "figures/cost_threshold_curve_B.png",
        "figures/cost_threshold_curve_C.png",
        "figures/metric_inflation_barchart.png",
        "figures/pr_curves_comparison.png",
        "figures/temporal_distribution.png",
    ]
    for rel in expected_files:
        p = out_dir / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {rel}"

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["args"]["quick"] is True
    assert meta["dataset"]["rows_after_dedup"] == 300


def test_cli_audit_subcommand_json(tmp_path, monkeypatch, capsys):
    """`leakagelab audit <csv> --target Class --json` should output valid AuditReport JSON."""
    data_csv = tmp_path / "custom.csv"
    _make_synthetic_csv(data_csv, n=200, seed=7)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "leakagelab",
            "audit",
            str(data_csv),
            "--target", "Class",
            "--model", "logistic_regression",
            "--sampler", "smote",
            "--cv", "3",
            "--n-repeats", "1",
            "--json",
        ],
    )
    cli_main()
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["metric"] == "pr_auc"
    assert payload["cv"] == 3
    assert "inflation_mean" in payload


def test_visualize_functions_save_figures(tmp_path):
    """All four plotting functions should produce non-empty PNGs."""
    rng = np.random.RandomState(0)
    y_true = np.array([0] * 90 + [1] * 10)
    y_prob = np.clip(y_true * 0.6 + rng.uniform(0, 0.4, size=100), 0, 1)
    preds = {"lightgbm": {"y_true": y_true, "y_prob": y_prob}}
    exp_data = {
        "setup_a": {"predictions": preds},
        "setup_ap": {"predictions": preds},
        "setup_b": {"predictions": preds},
        "setup_c": {"predictions": preds},
    }
    pr_path = tmp_path / "pr.png"
    plot_precision_recall_comparison(exp_data, model_name="lightgbm", output_path=pr_path)
    assert pr_path.exists() and pr_path.stat().st_size > 0

    summary_df = pd.DataFrame([
        {"setup": "A: Leaked", "model": "lightgbm", "pr_auc": 0.95},
        {"setup": "A': Leaked", "model": "lightgbm", "pr_auc": 0.90},
        {"setup": "B0: Honest", "model": "lightgbm", "pr_auc": 0.80},
        {"setup": "B: Honest", "model": "lightgbm", "pr_auc": 0.79},
        {"setup": "C: Temporal", "model": "lightgbm", "pr_auc": 0.75},
    ])
    bar_path = tmp_path / "bar.png"
    plot_metric_inflation_barchart(summary_df, output_path=bar_path)
    assert bar_path.exists() and bar_path.stat().st_size > 0

    cost_df = pd.DataFrame({
        "threshold": [0.1, 0.5, 0.9],
        "fraud_loss": [100.0, 200.0, 500.0],
        "investigation_cost": [300.0, 60.0, 15.0],
        "total_cost": [400.0, 260.0, 515.0],
    })
    cost_path = tmp_path / "cost.png"
    plot_cost_threshold_curve(cost_df, total_fraud_loss=600.0, val_threshold=0.5, output_path=cost_path)
    assert cost_path.exists() and cost_path.stat().st_size > 0

    df_time = pd.DataFrame({
        "Time": np.linspace(0, 172800, 100),
        "Class": np.array([0] * 90 + [1] * 10),
    })
    time_path = tmp_path / "time.png"
    plot_temporal_distribution(df_time, output_path=time_path)
    assert time_path.exists() and time_path.stat().st_size > 0
    plt.close("all")
