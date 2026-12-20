"""Evaluation metrics, alert budget precision, bootstrap confidence intervals,
and financial threshold cost analysis for LeakageLab.
"""

from typing import Dict, Optional, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
)


def calculate_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_prob: Union[np.ndarray, pd.Series],
    threshold: float = 0.5,
    alert_rate: float = 0.005,
) -> Dict[str, float]:
    """Calculate standard and fraud-specific evaluation metrics.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth binary labels (0 = genuine, 1 = fraud).
    y_prob : array-like of shape (n_samples,)
        Predicted fraud probabilities for class 1.
    threshold : float, default=0.5
        Binary decision threshold for raw accuracy/precision/recall.
    alert_rate : float, default=0.005
        Operational alert budget (e.g. 0.005 = top 0.5% most suspicious transactions
        that human fraud investigators have capacity to review).

    Returns
    -------
    dict with:
        accuracy: Standard accuracy at threshold
        roc_auc: Area under ROC curve
        pr_auc: Area under Precision-Recall curve (Average Precision)
        precision_at_alert_budget: Precision among top k% flagged
        recall_at_alert_budget: Fraud capture rate among top k% flagged
        alerts_count: Number of alerts triggered under the budget
        true_positives_at_budget: Frauds caught within alert budget
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))

    # Guard ROC-AUC against single-class bootstrap resamples
    if len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    # Operational Alert Budget evaluation (Top k% transactions)
    n_samples = len(y_true)
    k_alerts = max(1, int(n_samples * alert_rate))

    # Get indices of top k highest fraud probabilities
    # Stable descending order: deterministic across numpy versions/CPUs and identical to
    # bootstrap_fast's tie-breaking (np.argsort(...)[::-1] reverses tie order and is not stable).
    top_k_indices = np.argsort(-y_prob, kind="stable")[:k_alerts]
    top_k_labels = y_true[top_k_indices]

    tp_at_budget = int(np.sum(top_k_labels))
    total_frauds = max(1, int(np.sum(y_true)))

    prec_at_budget = tp_at_budget / k_alerts
    rec_at_budget = tp_at_budget / total_frauds

    return {
        "accuracy": acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision_at_budget": float(prec_at_budget),
        "recall_at_budget": float(rec_at_budget),
        "alerts_count": k_alerts,
        "frauds_caught": tp_at_budget,
        "total_frauds": total_frauds,
    }


def bootstrap_ci(
    y_true: Union[np.ndarray, pd.Series],
    y_prob: Union[np.ndarray, pd.Series],
    metric_key: str,
    n_bootstrap: int = 500,
    ci: float = 0.95,
    random_state: int = 42,
    alert_rate: float = 0.005,
) -> Dict[str, float]:
    """Compute non-parametric percentile bootstrap confidence intervals.

    Given that credit card fraud test sets only have a few dozen to hundreds of
    positive samples, point estimates without confidence intervals can be severely
    misleading.

    Returns
    -------
    dict with:
        point_estimate: float
        ci_lower: float (e.g. 2.5th percentile)
        ci_upper: float (e.g. 97.5th percentile)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_samples = len(y_true)

    point_metrics = calculate_metrics(y_true, y_prob, alert_rate=alert_rate)
    point_est = point_metrics.get(metric_key, np.nan)

    rng = np.random.RandomState(random_state)
    boot_estimates = []

    for _ in range(n_bootstrap):
        boot_idx = rng.randint(0, n_samples, size=n_samples)
        y_b_true = y_true[boot_idx]
        y_b_prob = y_prob[boot_idx]

        if len(np.unique(y_b_true)) < 2:
            continue

        res = calculate_metrics(y_b_true, y_b_prob, alert_rate=alert_rate)
        val = res.get(metric_key, np.nan)
        if not np.isnan(val):
            boot_estimates.append(val)

    if len(boot_estimates) == 0:
        return {"point": point_est, "ci_lower": np.nan, "ci_upper": np.nan}

    alpha = (1.0 - ci) / 2.0
    ci_lower = float(np.percentile(boot_estimates, 100 * alpha))
    ci_upper = float(np.percentile(boot_estimates, 100 * (1.0 - alpha)))

    return {
        "point": point_est,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def financial_threshold_analysis(
    y_true: Union[np.ndarray, pd.Series],
    y_prob: Union[np.ndarray, pd.Series],
    amounts: Union[np.ndarray, pd.Series],
    cost_per_investigation: float = 15.0,
    n_thresholds: int = 100,
    flag_nothing_loss: Optional[float] = None,
    cost_mode: str = "fp_only",
) -> pd.DataFrame:
    """Perform financial threshold analysis using transaction amounts.

    Compare the dollar cost of missed fraud (loss = transaction amount) against
    the operational cost of false alarms (cost = cost_per_investigation for manual review).

    Parameters
    ----------
    y_true : array-like
        Ground truth binary labels (0: genuine, 1: fraud).
    y_prob : array-like
        Predicted fraud probabilities.
    amounts : array-like
        Dollar amounts for each transaction.
    cost_per_investigation : float, default=15.0
        Estimated human review cost in USD per **false positive** (a genuine
        transaction flagged for manual review). True positives — correctly
        identified fraud — are blocked or refunded and do not incur an
        extra review cost in this model.
    n_thresholds : int, default=100
        Number of probability thresholds to evaluate from 0.01 to 0.999.

    Returns
    -------
    pd.DataFrame
        Columns: [threshold, precision, recall, false_positives, false_negatives,
                  investigation_cost, fraud_loss, total_cost, fraud_prevented_dollars]
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    amounts = np.asarray(amounts, dtype=float)

    thresholds = np.linspace(0.01, 0.999, n_thresholds)
    records = []

    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)

        tp = (y_pred == 1) & (y_true == 1)
        fp = (y_pred == 1) & (y_true == 0)
        fn = (y_pred == 0) & (y_true == 1)

        fp_count = int(np.sum(fp))
        fn_count = int(np.sum(fn))
        tp_count = int(np.sum(tp))

        if cost_mode == "all_alerts":
            investigation_cost = (fp_count + tp_count) * cost_per_investigation
        elif cost_mode == "fp_only":
            # Only FALSE POSITIVES incur the review cost.
            # True positives are correctly identified fraud (blocked/refunded) —
            # they carry no extra investigation cost in this model.
            investigation_cost = fp_count * cost_per_investigation
        else:
            raise ValueError(f"Unknown cost_mode: {cost_mode!r}. Use 'fp_only' or 'all_alerts'.")
        fraud_loss = float(np.nansum(amounts[fn]))   # nansum: tolerates NaN amounts
        fraud_prevented = float(np.nansum(amounts[tp]))
        total_cost = investigation_cost + fraud_loss

        prec = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0.0
        rec = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0.0

        records.append({
            "threshold": round(float(th), 4),
            "precision": prec,
            "recall": rec,
            "false_positives": fp_count,
            "false_negatives": fn_count,
            "true_positives": tp_count,
            "investigation_cost": investigation_cost,
            "fraud_loss": fraud_loss,
            "total_cost": total_cost,
            "fraud_prevented_dollars": fraud_prevented,
        })

    return pd.DataFrame(records)


def bootstrap_fast(
    y_true: Union[np.ndarray, pd.Series],
    y_prob: Union[np.ndarray, pd.Series],
    n_bootstrap: int = 200,
    ci: float = 0.95,
    random_state: int = 42,
    alert_rate: float = 0.005,
) -> Dict[str, Dict[str, float]]:
    """Percentile-bootstrap CIs for PR-AUC, recall@budget and precision@budget.

    Same statistic as ``bootstrap_ci`` (resample test rows with replacement),
    but ~10-50x faster: the data are sorted by score ONCE, and each bootstrap
    replicate is expressed as integer row-weights (how many times each row was
    drawn) over that fixed order, so no per-replicate sort is needed.

    PR-AUC is average precision with ties grouped exactly as in sklearn's
    ``average_precision_score``. The alert budget is k = int(n * alert_rate),
    the same as ``calculate_metrics``.

    Returns {"pr_auc": {...}, "recall_at_budget": {...}, "precision_at_budget": {...}},
    each with keys "point", "ci_lower", "ci_upper".
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    if not 0.0 < alert_rate <= 1.0:
        raise ValueError(f"alert_rate must be in (0, 1], got {alert_rate!r}")
    k = max(1, int(n * alert_rate))

    order = np.argsort(-y_prob, kind="stable")
    ys = y_true[order]
    sp = y_prob[order]
    group_end = np.r_[sp[1:] != sp[:-1], True]  # last row of each tied-score group

    def _stats(w: np.ndarray) -> Optional[tuple]:
        """w = per-row multiplicities in score-sorted order."""
        tp = np.cumsum(w * ys)
        cnt = np.cumsum(w)
        total_pos = tp[-1]
        if total_pos == 0 or total_pos == cnt[-1]:
            return None  # single-class resample
        # Average precision over distinct score thresholds
        tp_e, n_e = tp[group_end], cnt[group_end]
        recall = tp_e / total_pos
        d_recall = np.diff(recall, prepend=0.0)
        prec = np.divide(tp_e, n_e, out=np.zeros_like(tp_e, dtype=float), where=n_e > 0)
        ap = float(np.sum(d_recall * prec))
        # Top-k alert budget (rows drawn w times count w times)
        pos = int(np.searchsorted(cnt, k, side="left"))
        before_n = cnt[pos - 1] if pos > 0 else 0
        before_tp = tp[pos - 1] if pos > 0 else 0
        tp_top = before_tp + ys[pos] * (k - before_n)
        return ap, float(tp_top / total_pos), float(tp_top / k)

    point = _stats(np.ones(n, dtype=np.int64))
    names = ("pr_auc", "recall_at_budget", "precision_at_budget")
    if point is None:
        return {m: {"point": np.nan, "ci_lower": np.nan, "ci_upper": np.nan} for m in names}

    rng = np.random.default_rng(random_state)
    draws = []
    for _ in range(n_bootstrap):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        res = _stats(counts[order])
        if res is not None:
            draws.append(res)

    out = {}
    alpha = (1.0 - ci) / 2.0
    arr = np.asarray(draws) if draws else None
    for j, m in enumerate(names):
        if arr is None:
            lo = hi = np.nan
        else:
            lo = float(np.percentile(arr[:, j], 100 * alpha))
            hi = float(np.percentile(arr[:, j], 100 * (1.0 - alpha)))
        out[m] = {"point": float(point[j]), "ci_lower": lo, "ci_upper": hi}
    return out
