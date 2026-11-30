"""Data loading, preprocessing, and splitting utilities for LeakageLab.

Key design rule: scalers are ALWAYS fit on training data only.
Every public function that returns a split returns a fitted scaler so the
caller can apply it to test data without re-fitting.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


DEFAULT_DATA_PATHS = [
    Path("data/creditcard.csv"),
    Path("archive/creditcard.csv"),
    Path("../data/creditcard.csv"),
    Path("../archive/creditcard.csv"),
]


def load_creditcard_data(
    path: Optional[Union[str, Path]] = None,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Load credit card transactions dataset from disk.

    Parameters
    ----------
    path : str or Path, optional
        Custom path to creditcard.csv. Auto-discovered if None.
    drop_duplicates : bool, default=True
        Remove exact duplicate rows before returning. Duplicates can appear on
        both sides of a split and silently inflate test scores.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['Time', 'V1'..'V28', 'Amount', 'Class'].
    """
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found: {p}")
        df = pd.read_csv(p)
    else:
        for candidate in DEFAULT_DATA_PATHS:
            if candidate.exists():
                df = pd.read_csv(candidate)
                break
        else:
            raise FileNotFoundError(
                "creditcard.csv not found. Download from Kaggle (mlg-ulb/creditcardfraud) "
                "and place in data/ or archive/."
            )

    if drop_duplicates:
        n_before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        n_dropped = n_before - len(df)
        if n_dropped:
            print(f"[data] Dropped {n_dropped} duplicate rows ({n_before} → {len(df)}).")

    return df


def _raw_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Extract V1-V28 + raw Amount, target, and amount series (no scaling)."""
    y = df["Class"].astype(int)
    raw_amount = df["Amount"].copy().reset_index(drop=True)
    feature_cols = [c for c in df.columns if c.startswith("V")] + ["Amount"]
    X = df[feature_cols].reset_index(drop=True)
    return X, y.reset_index(drop=True), raw_amount


def split_from_indices_with_scaler(
    df: pd.DataFrame,
    idx_train: np.ndarray,
    idx_test: np.ndarray,
) -> Dict[str, object]:
    """Split by explicit train/test indices, then fit RobustScaler on training Amount only."""
    X_raw, y, raw_amount = _raw_features(df)

    X_tr_raw = X_raw.iloc[idx_train].reset_index(drop=True)
    X_te_raw = X_raw.iloc[idx_test].reset_index(drop=True)
    y_train = y.iloc[idx_train].reset_index(drop=True)
    y_test = y.iloc[idx_test].reset_index(drop=True)
    amt_train = raw_amount.iloc[idx_train].reset_index(drop=True)
    amt_test = raw_amount.iloc[idx_test].reset_index(drop=True)

    # Fit scaler on TRAINING Amount only
    scaler = RobustScaler()
    X_tr_raw = X_tr_raw.copy()
    X_te_raw = X_te_raw.copy()
    X_tr_raw["Amount_scaled"] = scaler.fit_transform(X_tr_raw[["Amount"]])
    X_te_raw["Amount_scaled"] = scaler.transform(X_te_raw[["Amount"]])  # transform only

    feat_cols = [c for c in X_tr_raw.columns if c.startswith("V")] + ["Amount_scaled"]
    return {
        "X_train": X_tr_raw[feat_cols],
        "X_test": X_te_raw[feat_cols],
        "y_train": y_train,
        "y_test": y_test,
        "amount_train": amt_train,
        "amount_test": amt_test,
        "scaler": scaler,
    }


def split_random_with_scaler(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    """Split first, then fit RobustScaler on training Amount only."""
    _, y, _ = _raw_features(df)
    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=test_size, stratify=y, random_state=random_state
    )
    return split_from_indices_with_scaler(df, idx_train, idx_test)


def split_temporal_with_scaler(
    df: pd.DataFrame,
    train_frac: float = 0.8,
) -> Dict[str, object]:
    """Chronological split, then fit RobustScaler on training Amount only.

    Sorts by Time, uses the first `train_frac` as historical train and the
    remaining as a future out-of-time test set.
    """
    df_sorted = df.sort_values("Time").reset_index(drop=True)
    n_train = int(len(df_sorted) * train_frac)

    df_train = df_sorted.iloc[:n_train]
    df_test = df_sorted.iloc[n_train:]

    X_tr_raw, y_train, amt_train = _raw_features(df_train)
    X_te_raw, y_test, amt_test = _raw_features(df_test)

    scaler = RobustScaler()
    X_tr_raw = X_tr_raw.copy()
    X_te_raw = X_te_raw.copy()
    X_tr_raw["Amount_scaled"] = scaler.fit_transform(X_tr_raw[["Amount"]])
    X_te_raw["Amount_scaled"] = scaler.transform(X_te_raw[["Amount"]])

    feat_cols = [c for c in X_tr_raw.columns if c.startswith("V")] + ["Amount_scaled"]
    return {
        "X_train": X_tr_raw[feat_cols].reset_index(drop=True),
        "X_test": X_te_raw[feat_cols].reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "amount_train": amt_train.reset_index(drop=True),
        "amount_test": amt_test.reset_index(drop=True),
        "split_time": df_sorted.iloc[n_train]["Time"],
        "scaler": scaler,
    }


def create_leaked_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    """Setup A — The Mistake: SMOTE on the ENTIRE dataset BEFORE splitting.

    Scaler is also fit on the whole dataset (a second form of leakage).
    Both leakages are intentional: this is the trap being audited.

    Returns
    -------
    dict including:
        X_train, X_test, y_train, y_test  — from the contaminated split
        amount_test_original              — raw amounts for the ORIGINAL
                                            (non-synthetic) test rows only,
                                            used by Setup A-prime
        original_test_mask               — boolean mask of size len(y_test)
                                            identifying non-synthetic rows
    """
    X_raw, y, raw_amount = _raw_features(df)

    # Fit scaler on full data (leakage #1)
    scaler = RobustScaler()
    X_raw = X_raw.copy()
    X_raw["Amount_scaled"] = scaler.fit_transform(X_raw[["Amount"]])
    feat_cols = [c for c in X_raw.columns if c.startswith("V")] + ["Amount_scaled"]
    X = X_raw[feat_cols]

    n_original = len(X)

    # SMOTE on full data (leakage #2)
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X, y)

    # SMOTE may return a DataFrame or ndarray depending on version; normalise to ndarray.
    if hasattr(X_res, "to_numpy"):
        X_res = X_res.to_numpy()
    if hasattr(y_res, "to_numpy"):
        y_res = y_res.to_numpy()
    X_res = np.ascontiguousarray(X_res, dtype=np.float64)

    # Verify imblearn's SMOTE contract: original rows must occupy [:n_original]
    np.testing.assert_array_equal(y_res[:n_original], y.to_numpy())
    np.testing.assert_allclose(X_res[:n_original], X.to_numpy(), rtol=1e-6, atol=1e-6)

    # Tag which rows are original vs synthetic so A-prime can filter
    is_original = np.zeros(len(y_res), dtype=bool)
    is_original[:n_original] = True

    # Extend raw_amount: synthetic rows get NaN (not used in cost analysis)
    amt_extended = np.full(len(y_res), np.nan)
    amt_extended[:n_original] = raw_amount.values

    idx = np.arange(len(y_res))
    idx_tr, idx_te = train_test_split(
        idx, test_size=test_size, stratify=y_res, random_state=random_state
    )

    return {
        "X_train": pd.DataFrame(X_res[idx_tr], columns=feat_cols).reset_index(drop=True),
        "X_test": pd.DataFrame(X_res[idx_te], columns=feat_cols).reset_index(drop=True),
        "y_train": pd.Series(y_res[idx_tr]).reset_index(drop=True),
        "y_test": pd.Series(y_res[idx_te]).reset_index(drop=True),
        "amount_test": pd.Series(amt_extended[idx_te]).reset_index(drop=True),
        "original_test_mask": is_original[idx_te],  # True = real transaction
        "scaler": scaler,
    }


def create_row_identical_leaked_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    idx_train: Optional[np.ndarray] = None,
    idx_test: Optional[np.ndarray] = None,
    match_train_size: bool = True,
) -> Dict[str, object]:
    """Setup A' (row-identical): SMOTE + RobustScaler on FULL data, evaluated on
    the EXACT SAME test rows as Setup B.

    When ``match_train_size=True`` (default), synthetic SMOTE rows are subsampled
    to match the exact synthetic count Setup B generates on ``idx_train``
    (``n_train_genuine - n_train_fraud``), removing the +25% training-size confound.
    """
    X_raw, y, raw_amount = _raw_features(df)
    n_original = len(X_raw)

    if idx_train is None or idx_test is None:
        idx_train, idx_test = train_test_split(
            np.arange(n_original), test_size=test_size, stratify=y, random_state=random_state
        )

    # Fit scaler on full data (leakage #1)
    scaler = RobustScaler()
    X_raw = X_raw.copy()
    X_raw["Amount_scaled"] = scaler.fit_transform(X_raw[["Amount"]])
    feat_cols = [c for c in X_raw.columns if c.startswith("V")] + ["Amount_scaled"]
    X = X_raw[feat_cols]

    # SMOTE on full data (leakage #2)
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X, y)
    if hasattr(X_res, "to_numpy"):
        X_res = X_res.to_numpy()
    if hasattr(y_res, "to_numpy"):
        y_res = y_res.to_numpy()
    X_res = np.ascontiguousarray(X_res, dtype=np.float64)

    # Verify SMOTE keeps original rows at [:n_original]
    np.testing.assert_array_equal(y_res[:n_original], y.to_numpy())
    np.testing.assert_allclose(X_res[:n_original], X.to_numpy(), rtol=1e-6, atol=1e-6)

    synth_idx = np.arange(n_original, len(y_res))
    if match_train_size:
        y_tr_orig = y.iloc[idx_train].to_numpy()
        target_synth = max(0, int((y_tr_orig == 0).sum() - (y_tr_orig == 1).sum()))
        if target_synth < len(synth_idx):
            rng = np.random.default_rng(random_state)
            synth_idx = rng.choice(synth_idx, size=target_synth, replace=False)

    train_res_idx = np.concatenate([idx_train, synth_idx])

    return {
        "X_train": pd.DataFrame(X_res[train_res_idx], columns=feat_cols).reset_index(drop=True),
        "X_test": pd.DataFrame(X_res[idx_test], columns=feat_cols).reset_index(drop=True),
        "y_train": pd.Series(y_res[train_res_idx]).reset_index(drop=True),
        "y_test": y.iloc[idx_test].reset_index(drop=True),
        "amount_test": raw_amount.iloc[idx_test].reset_index(drop=True),
        "scaler": scaler,
    }


def create_scaler_only_leaked_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    idx_train: Optional[np.ndarray] = None,
    idx_test: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Setup A'-Scaler: RobustScaler fit on FULL data (leakage #1 only),
    SMOTE fit strictly on training rows, evaluated on the exact same test rows as B.
    """
    X_raw, y, raw_amount = _raw_features(df)
    if idx_train is None or idx_test is None:
        idx_train, idx_test = train_test_split(
            np.arange(len(y)), test_size=test_size, stratify=y, random_state=random_state
        )

    scaler = RobustScaler()
    X_raw = X_raw.copy()
    X_raw["Amount_scaled"] = scaler.fit_transform(X_raw[["Amount"]])
    feat_cols = [c for c in X_raw.columns if c.startswith("V")] + ["Amount_scaled"]
    X = X_raw[feat_cols]

    X_tr_sm, y_tr_sm = SMOTE(random_state=random_state).fit_resample(X.iloc[idx_train], y.iloc[idx_train])
    return {
        "X_train": pd.DataFrame(X_tr_sm, columns=feat_cols).reset_index(drop=True),
        "X_test": X.iloc[idx_test].reset_index(drop=True),
        "y_train": pd.Series(y_tr_sm).reset_index(drop=True),
        "y_test": y.iloc[idx_test].reset_index(drop=True),
        "amount_test": raw_amount.iloc[idx_test].reset_index(drop=True),
        "scaler": scaler,
    }
