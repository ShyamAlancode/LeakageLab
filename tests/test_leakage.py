"""Tests confirming the leakage property of Setup A and its isolation in A'."""

import numpy as np
import pandas as pd
import pytest
from leakagelab.data import create_leaked_dataset, split_random_with_scaler


@pytest.fixture
def small_df():
    rng = np.random.RandomState(42)
    n = 500
    v = {f"V{i}": rng.normal(size=n) for i in range(1, 29)}
    cls = np.array([1 if i % 50 == 0 else 0 for i in range(n)])
    return pd.DataFrame({
        "Time": np.arange(n, dtype=float),
        **v,
        "Amount": rng.uniform(1, 100, size=n),
        "Class": cls,
    })


def test_leakage_inflates_test_set_fraud_rate(small_df):
    """Setup A test set has ~50% fraud; correct split preserves real rate."""
    leaked = create_leaked_dataset(small_df, test_size=0.2, random_state=42)
    correct = split_random_with_scaler(small_df, test_size=0.2, random_state=42)

    assert leaked["y_test"].mean() > 0.40
    assert correct["y_test"].mean() < 0.10


def test_a_prime_mask_gives_realistic_prevalence(small_df):
    """original_test_mask preserves realistic fraud rate in filtered rows."""
    leaked = create_leaked_dataset(small_df, test_size=0.2, random_state=42)
    mask = leaked["original_test_mask"]
    y_orig = leaked["y_test"].to_numpy()[mask]
    assert y_orig.mean() < 0.10
    assert len(y_orig) >= 10  # enough rows to evaluate
