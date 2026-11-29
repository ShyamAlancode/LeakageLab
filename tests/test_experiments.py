"""Tests for experiment correctness: OOF fold ordering and checkpoint cache integrity."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path


@pytest.fixture
def small_temporal_df():
    """Minimal synthetic dataset with a clear time ordering."""
    n = 300
    rng = np.random.RandomState(7)
    return pd.DataFrame({
        "Time": np.arange(n, dtype=float),          # strictly sorted
        **{f"V{i}": rng.normal(size=n) for i in range(1, 29)},
        "Amount": rng.exponential(50, size=n),
        "Class": np.array([1 if i % 30 == 0 else 0 for i in range(n)]),  # 10 frauds
    })


# ── OOF fold ordering ──────────────────────────────────────────────────────────

def test_time_series_split_val_always_after_train(small_temporal_df):
    """In TimeSeriesSplit each validation block must be entirely AFTER every
    training block — no future rows in training, no past rows in validation.

    This is the property that StratifiedKFold (shuffled) violates for temporal
    data: a shuffled fold can include later rows in training and earlier rows
    in validation, inflating OOF scores.
    """
    from sklearn.model_selection import TimeSeriesSplit
    from leakagelab.data import split_temporal_with_scaler

    splits = split_temporal_with_scaler(small_temporal_df, train_frac=0.8)
    X_tr = splits["X_train"].to_numpy()
    n_tr = len(X_tr)

    # Time index is position in the sorted array; X_train was built from
    # the first 80% of time-sorted rows, so position == relative time.
    tss = TimeSeriesSplit(n_splits=5)
    for tr_idx, val_idx in tss.split(X_tr):
        assert max(tr_idx) < min(val_idx), (
            "TimeSeriesSplit validation block must start AFTER the last training row. "
            f"max(tr)={max(tr_idx)}, min(val)={min(val_idx)}"
        )


def test_stratified_kfold_shuffled_violates_time_order(small_temporal_df):
    """Demonstrate (as a documented known issue) that shuffled StratifiedKFold
    mixes time ordering: at least one fold will have a train row that is
    *later in time* than a validation row.

    This test is expected to PASS (the violation is real); it documents why
    we switched C/C0 from StratifiedKFold to TimeSeriesSplit.
    """
    from sklearn.model_selection import StratifiedKFold
    from leakagelab.data import split_temporal_with_scaler

    splits = split_temporal_with_scaler(small_temporal_df, train_frac=0.8)
    X_tr = splits["X_train"].to_numpy()
    y_tr = splits["y_train"].to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    has_violation = False
    for tr_idx, val_idx in skf.split(X_tr, y_tr):
        if max(tr_idx) > min(val_idx):
            has_violation = True
            break
    assert has_violation, (
        "Expected shuffled StratifiedKFold to mix time order for temporal data, "
        "but no violation found — dataset may be too small."
    )


# ── Checkpoint cache integrity ─────────────────────────────────────────────────

def test_checkpoint_setup_column_validation(tmp_path):
    """A checkpoint CSV with a wrong 'setup' label or wrong 'seed' must be rejected."""
    from leakagelab.experiments import _B_LABEL, _is_valid_checkpoint

    rows = [
        {
            "setup": "WRONG_LABEL",
            "model": "logistic_regression",
            "seed": 42,
            "accuracy": 0.99,
            "roc_auc": 0.95,
            "pr_auc": 0.80,
            "pr_auc_ci_lo": 0.75,
            "pr_auc_ci_hi": 0.85,
            "recall_at_budget": 0.6,
            "recall_ci_lo": 0.5,
            "recall_ci_hi": 0.7,
            "precision_at_budget": 0.5,
            "alerts_count": 100,
            "budget_cap": 1.0,
            "frauds_caught": 50,
            "test_frauds": 95,
            "test_samples": 56745,
        }
    ]
    csv_path = tmp_path / "b_seed42.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    cached = pd.read_csv(csv_path)
    assert not _is_valid_checkpoint(cached, _B_LABEL, 42), (
        "Checkpoint with mismatched setup label must be rejected"
    )

    # Matching setup but wrong seed must also be rejected
    cached_wrong_seed = cached.copy()
    cached_wrong_seed["setup"] = _B_LABEL
    assert not _is_valid_checkpoint(cached_wrong_seed, _B_LABEL, 99), (
        "Checkpoint with mismatched seed must be rejected"
    )

    # Matching setup, matching seed, non-NaN CIs must be accepted
    assert _is_valid_checkpoint(cached_wrong_seed, _B_LABEL, 42)


def test_config_tag_changes_with_settings():
    """Config hash in checkpoint filenames must change when settings or model params change."""
    from leakagelab.experiments import _config_tag

    t1 = _config_tag(["lightgbm"], n_bootstrap=200, alert_rate=0.005, train_frac=0.8)
    t2 = _config_tag(["lightgbm"], n_bootstrap=100, alert_rate=0.005, train_frac=0.8)
    t3 = _config_tag(["lightgbm"], n_bootstrap=200, alert_rate=0.01, train_frac=0.8)
    t4 = _config_tag(["lightgbm", "random_forest"], n_bootstrap=200, alert_rate=0.005, train_frac=0.8)
    assert len({t1, t2, t3, t4}) == 4, "Each distinct config must produce a distinct hash tag"


def test_checkpoint_validation_covers_a_and_ap(tmp_path):
    """Setup A and A' checkpoints must validate setup label and seed via _is_valid_checkpoint."""
    from leakagelab.experiments import _A_LABEL, _AP_LABEL, _is_valid_checkpoint

    row = pd.DataFrame([{
        "setup": _A_LABEL,
        "model": "lightgbm",
        "seed": 42,
        "pr_auc_ci_lo": 0.99,
    }])
    assert _is_valid_checkpoint(row, _A_LABEL, 42)
    assert not _is_valid_checkpoint(row, _AP_LABEL, 42)
    assert not _is_valid_checkpoint(row, _A_LABEL, 7)
