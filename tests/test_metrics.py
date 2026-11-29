"""Unit tests for metrics, alert budget, bootstrap CI, and cost analysis."""

import numpy as np
import pandas as pd
import pytest

from leakagelab.metrics import (
    bootstrap_ci,
    calculate_metrics,
    financial_threshold_analysis,
)


def test_perfect_model():
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.1, 0.3, 0.05, 0.4, 0.2, 0.1, 0.85, 0.9])
    m = calculate_metrics(y_true, y_prob, threshold=0.5, alert_rate=0.2)
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["precision_at_budget"] == 1.0
    assert m["recall_at_budget"] == 1.0


def test_budget_cap_reported():
    """alerts_count / total_frauds gives the max achievable recall."""
    y_true = np.zeros(1000, dtype=int)
    y_true[:5] = 1   # 5 frauds
    y_prob = np.random.RandomState(0).uniform(0, 1, 1000)
    m = calculate_metrics(y_true, y_prob, alert_rate=0.005)
    # 0.5% of 1000 = 5 alerts = 5 frauds → cap = 1.0
    assert m["alerts_count"] == 5
    # recall can be at most 1.0
    assert m["recall_at_budget"] <= 1.0


def test_bootstrap_ci_ordered():
    rng = np.random.RandomState(42)
    y_true = rng.choice([0, 1], size=200, p=[0.9, 0.1])
    y_prob = rng.uniform(0, 1, size=200)
    res = bootstrap_ci(y_true, y_prob, metric_key="pr_auc", n_bootstrap=50, random_state=42)
    assert res["ci_lower"] <= res["point"] <= res["ci_upper"] or np.isnan(res["ci_lower"])


def test_cost_analysis_fp_only():
    """Investigation cost must be charged to FP only, not to TP."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    amounts = np.array([50.0, 100.0, 500.0, 1200.0])

    # At threshold ~0.75: TP=2, FP=0, FN=0
    df = financial_threshold_analysis(y_true, y_prob, amounts,
                                      cost_per_investigation=20.0, n_thresholds=10)
    # Find the row closest to threshold=0.75
    row = df.iloc[(df["threshold"] - 0.75).abs().argsort()[:1]].iloc[0]
    assert row["true_positives"] == 2, "Expected 2 true positives at threshold ~0.75"
    assert row["false_positives"] == 0, "Expected 0 false positives at threshold ~0.75"
    assert row["investigation_cost"] == 0.0, "TP rows must not incur investigation cost"


def test_flag_nothing_total_fraud_loss():
    """At the highest threshold (flag nothing), fraud_loss must equal sum of all fraud amounts."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    amounts = np.array([50.0, 100.0, 500.0, 1200.0])
    df = financial_threshold_analysis(y_true, y_prob, amounts, n_thresholds=50)
    # At the highest threshold nothing is flagged → all fraud is missed
    last = df.iloc[-1]
    expected_loss = float(amounts[y_true == 1].sum())   # 500 + 1200 = 1700
    assert last["fraud_loss"] == pytest.approx(expected_loss), (
        f"Flag-nothing fraud_loss should be {expected_loss}, got {last['fraud_loss']}"
    )
