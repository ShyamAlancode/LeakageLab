"""bootstrap_fast must agree with sklearn / calculate_metrics, including tied scores."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from leakagelab.metrics import bootstrap_fast, calculate_metrics


def _data(n=3000, tied=False, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.04).astype(int)
    p = np.clip(y * 0.4 + rng.random(n) * 0.7, 0, 1)
    return y, (np.round(p, 1) if tied else p)


@pytest.mark.parametrize("tied", [False, True])
def test_point_estimates_match_calculate_metrics(tied):
    y, p = _data(tied=tied)
    fast = bootstrap_fast(y, p, n_bootstrap=5, alert_rate=0.01)
    ref = calculate_metrics(y, p, alert_rate=0.01)
    assert fast["pr_auc"]["point"] == pytest.approx(ref["pr_auc"], abs=1e-9)
    if not tied:  # with ties, which tied rows fill the last alert slots is arbitrary
        assert fast["recall_at_budget"]["point"] == pytest.approx(ref["recall_at_budget"])
        assert fast["precision_at_budget"]["point"] == pytest.approx(ref["precision_at_budget"])


@pytest.mark.parametrize("tied", [False, True])
def test_single_replicate_matches_explicit_resample(tied):
    """One bootstrap draw (same RNG stream) must equal AP computed on the explicit resample."""
    y, p = _data(tied=tied)
    n = len(y)
    idx = np.random.default_rng(3).integers(0, n, n)
    expected = average_precision_score(y[idx], p[idx])
    got = bootstrap_fast(y, p, n_bootstrap=1, random_state=3, alert_rate=0.01)
    assert got["pr_auc"]["ci_lower"] == pytest.approx(expected, abs=1e-9)


def test_topk_replicate_matches_explicit_resample_continuous_scores():
    y, p = _data(tied=False)
    n = len(y)
    idx = np.random.default_rng(5).integers(0, n, n)
    ref = calculate_metrics(y[idx], p[idx], alert_rate=0.01)
    got = bootstrap_fast(y, p, n_bootstrap=1, random_state=5, alert_rate=0.01)
    assert got["recall_at_budget"]["ci_lower"] == pytest.approx(ref["recall_at_budget"])
    assert got["precision_at_budget"]["ci_lower"] == pytest.approx(ref["precision_at_budget"])


def test_ci_brackets_point_estimate():
    y, p = _data()
    r = bootstrap_fast(y, p, n_bootstrap=200, random_state=1, alert_rate=0.01)
    for m in ("pr_auc", "recall_at_budget", "precision_at_budget"):
        assert r[m]["ci_lower"] <= r[m]["point"] <= r[m]["ci_upper"]
