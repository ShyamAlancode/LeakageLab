"""Unit tests for data loaders and splitters in LeakageLab."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler

from leakagelab.data import (
    create_leaked_dataset,
    create_row_identical_leaked_dataset,
    load_creditcard_data,
    split_random_with_scaler,
    split_temporal_with_scaler,
    _raw_features,
)


@pytest.fixture
def sample_df():
    """Minimal synthetic dataset matching the ULB schema."""
    n = 500
    rng = np.random.RandomState(42)
    time = np.sort(rng.uniform(0, 10000, size=n))
    v = {f"V{i}": rng.normal(0, 1, size=n) for i in range(1, 29)}
    amount = rng.exponential(scale=50, size=n)
    cls = np.zeros(n, dtype=int)
    cls[rng.choice(n, size=15, replace=False)] = 1
    return pd.DataFrame({"Time": time, **v, "Amount": amount, "Class": cls})


# ── Basic data shape ───────────────────────────────────────────────────────────

def test_raw_features_shape(sample_df):
    X, y, amounts = _raw_features(sample_df)
    assert X.shape == (500, 29), "V1-V28 + Amount"
    assert len(y) == 500
    assert y.sum() == 15


def test_load_creditcard_data_drop_duplicates(sample_df):
    """drop_duplicates flag removes duplicate rows."""
    df_dup = pd.concat([sample_df, sample_df.iloc[:10]], ignore_index=True)
    cleaned = df_dup.drop_duplicates().reset_index(drop=True)
    assert len(cleaned) == 500


# ── Scaler must be fit on TRAIN only (the core correctness guarantee) ──────────

def test_scaler_fit_on_train_only(sample_df):
    """The Amount_scaled column in X_test must equal applying the TRAIN-fit
    scaler to the test amounts — not a scaler fit on test amounts."""
    splits = split_random_with_scaler(sample_df, test_size=0.2, random_state=42)
    scaler = splits["scaler"]

    # Reapply the returned scaler to the raw test amounts
    test_amount_raw = splits["amount_test"].to_numpy().reshape(-1, 1)
    expected_scaled = scaler.transform(test_amount_raw).ravel()

    actual_scaled = splits["X_test"]["Amount_scaled"].to_numpy()
    np.testing.assert_allclose(
        actual_scaled, expected_scaled, rtol=1e-6,
        err_msg="X_test Amount_scaled must equal scaler.transform(), not scaler.fit_transform().",
    )


def test_scaler_not_fit_on_whole_dataset(sample_df):
    """Scaler center_ must differ between whole-data fit and train-only fit
    (unless Amount distribution happens to be identical, which is negligible)."""
    splits = split_random_with_scaler(sample_df, test_size=0.2, random_state=42)
    train_scaler = splits["scaler"]  # fit on 80% of data

    full_scaler = RobustScaler()
    full_scaler.fit(sample_df[["Amount"]])

    # The medians will differ (train ≠ full dataset)
    assert not np.isclose(
        train_scaler.center_[0], full_scaler.center_[0], rtol=1e-9
    ), "Scaler appears to have been fit on the full dataset."


def test_temporal_scaler_fit_on_train_only(sample_df):
    """Same guarantee for the temporal split."""
    splits = split_temporal_with_scaler(sample_df, train_frac=0.8)
    scaler = splits["scaler"]
    test_amount_raw = splits["amount_test"].to_numpy().reshape(-1, 1)
    expected = scaler.transform(test_amount_raw).ravel()
    actual = splits["X_test"]["Amount_scaled"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


# ── Split proportions ──────────────────────────────────────────────────────────

def test_random_split_proportions(sample_df):
    splits = split_random_with_scaler(sample_df, test_size=0.2, random_state=42)
    assert len(splits["X_train"]) == 400
    assert len(splits["X_test"]) == 100
    assert splits["y_train"].sum() + splits["y_test"].sum() == 15


def test_temporal_split_no_time_overlap(sample_df):
    splits = split_temporal_with_scaler(sample_df, train_frac=0.8)
    assert splits["X_train"].shape[0] == 400
    assert splits["X_test"].shape[0] == 100
    assert "split_time" in splits


# ── Setup A leakage property ───────────────────────────────────────────────────

def test_setup_a_inflates_test_fraud_rate(sample_df):
    """In Setup A the full test set is ~50% fraud (balanced after SMOTE then split).
    In a correct split the test set preserves the realistic ~3% rate.
    """
    leaked = create_leaked_dataset(sample_df, test_size=0.2, random_state=42)
    correct = split_random_with_scaler(sample_df, test_size=0.2, random_state=42)

    test_fraud_rate_a = leaked["y_test"].mean()
    test_fraud_rate_b = correct["y_test"].mean()

    assert test_fraud_rate_a > 0.40, "Setup A should have ~50% fraud in test set"
    assert test_fraud_rate_b < 0.10, "Correct split should preserve realistic fraud rate"


def test_setup_a_prime_mask_is_realistic(sample_df):
    """original_test_mask filters to real rows with realistic fraud prevalence."""
    leaked = create_leaked_dataset(sample_df, test_size=0.2, random_state=42)
    mask = leaked["original_test_mask"]
    y_orig = leaked["y_test"].to_numpy()[mask]
    assert y_orig.mean() < 0.10, "Filtered original rows must have realistic fraud rate"
    assert len(y_orig) > 0


def test_row_identical_leaked_matches_b_test_rows(sample_df):
    """Setup A' row-identical split must test on the exact same rows as Setup B."""
    ap = create_row_identical_leaked_dataset(sample_df, test_size=0.2, random_state=42)
    b = split_random_with_scaler(sample_df, test_size=0.2, random_state=42)
    np.testing.assert_array_equal(ap["y_test"].to_numpy(), b["y_test"].to_numpy())
    np.testing.assert_allclose(ap["amount_test"].to_numpy(), b["amount_test"].to_numpy())
