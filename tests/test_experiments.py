"""Tests for experiment correctness: OOF fold ordering, checkpoint cache, disjoint k-fold, and audit smoke tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def small_temporal_df():
    """Minimal synthetic dataset with a clear time ordering."""
    n = 400
    rng = np.random.RandomState(7)
    return pd.DataFrame({
        "Time": np.arange(n, dtype=float),
        **{f"V{i}": rng.normal(size=n) for i in range(1, 29)},
        "Amount": rng.exponential(50, size=n),
        "Class": np.array([1 if i % 20 == 0 else 0 for i in range(n)]),  # 20 frauds (5%)
    })


def test_time_series_split_val_always_after_train(small_temporal_df):
    """TimeSeriesSplit validation blocks must always follow every training row."""
    from sklearn.model_selection import TimeSeriesSplit
    from leakagelab.data import split_temporal_with_scaler

    splits = split_temporal_with_scaler(small_temporal_df, train_frac=0.8)
    X_tr = splits["X_train"].to_numpy()

    tss = TimeSeriesSplit(n_splits=5)
    for tr_idx, val_idx in tss.split(X_tr):
        assert max(tr_idx) < min(val_idx), (
            f"TimeSeriesSplit validation block must follow train: max(tr)={max(tr_idx)}, min(val)={min(val_idx)}"
        )


def test_disjoint_kfold_splits_partition_dataset(small_temporal_df):
    """RepeatedStratifiedKFold (5x2) must produce 5 disjoint test folds per repeat."""
    from leakagelab.experiments import _build_kfold_splits

    folds = _build_kfold_splits(small_temporal_df, n_splits=5, n_repeats=2)
    assert len(folds) == 10

    repeat0_test = np.concatenate([te for _, _, te in folds[:5]])
    assert len(repeat0_test) == len(small_temporal_df)
    assert len(np.unique(repeat0_test)) == len(small_temporal_df), "Folds in repeat 0 must be disjoint"


def test_matched_train_size_a_prime_equals_b(small_temporal_df):
    """Setup A' with match_train_size=True must match Setup B's SMOTE training size and test rows."""
    from imblearn.over_sampling import SMOTE
    from leakagelab.data import create_row_identical_leaked_dataset, split_from_indices_with_scaler
    from leakagelab.experiments import _build_kfold_splits

    _, idx_tr, idx_te = _build_kfold_splits(small_temporal_df, n_splits=5, n_repeats=1)[0]
    ap = create_row_identical_leaked_dataset(
        small_temporal_df, random_state=42, idx_train=idx_tr, idx_test=idx_te, match_train_size=True
    )
    b = split_from_indices_with_scaler(small_temporal_df, idx_tr, idx_te)
    _, y_b_sm = SMOTE(random_state=42).fit_resample(b["X_train"], b["y_train"])

    assert len(ap["X_train"]) == len(y_b_sm), "Matched-size A' must have exact same train row count as B"
    np.testing.assert_array_equal(ap["y_test"].to_numpy(), b["y_test"].to_numpy())
    np.testing.assert_allclose(ap["amount_test"].to_numpy(), b["amount_test"].to_numpy())


def test_checkpoint_setup_column_validation(tmp_path):
    """A checkpoint CSV with a wrong 'setup' label or wrong 'seed' must be rejected."""
    from leakagelab.experiments import _A_LABEL, _AP_LABEL, _B_LABEL, _is_valid_checkpoint

    rows = [{
        "setup": "WRONG_LABEL",
        "model": "logistic_regression",
        "seed": 42,
        "pr_auc_ci_lo": 0.75,
    }]
    csv_path = tmp_path / "b_seed42.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    cached = pd.read_csv(csv_path)
    assert not _is_valid_checkpoint(cached, _B_LABEL, 42)

    cached["setup"] = _B_LABEL
    assert not _is_valid_checkpoint(cached, _B_LABEL, 99)
    assert _is_valid_checkpoint(cached, _B_LABEL, 42)

    cached["setup"] = _A_LABEL
    assert _is_valid_checkpoint(cached, _A_LABEL, 42)
    assert not _is_valid_checkpoint(cached, _AP_LABEL, 42)


def test_config_tag_changes_with_settings():
    """Config hash in checkpoint filenames must change when settings or model params change."""
    from leakagelab.experiments import _config_tag

    t1 = _config_tag(["lightgbm"], n_bootstrap=200, alert_rate=0.005, train_frac=0.8)
    t2 = _config_tag(["lightgbm"], n_bootstrap=100, alert_rate=0.005, train_frac=0.8)
    t3 = _config_tag(["lightgbm"], n_bootstrap=200, alert_rate=0.01, train_frac=0.8)
    t4 = _config_tag(["lightgbm", "random_forest"], n_bootstrap=200, alert_rate=0.005, train_frac=0.8)
    assert len({t1, t2, t3, t4}) == 4


def test_run_full_audit_smoke_synthetic(small_temporal_df):
    """Smoke test of run_full_audit on synthetic data covering all setups."""
    from leakagelab.experiments import run_full_audit

    audit = run_full_audit(
        small_temporal_df,
        models=["logistic_regression"],
        seeds=[0],
        n_bootstrap=10,
        n_jobs=1,
    )
    tbl = audit["summary_table"]
    prefixes = ("Baseline:", "A:", "A':", "A'-Scaler:", "B0:", "B:", "C0:", "C:")
    for p in prefixes:
        assert tbl["setup"].str.startswith(p).any(), f"Missing setup {p} in summary_table"


def test_oof_cost_smote_stays_inside_folds_and_sensitivity(small_temporal_df):
    """Verify OOF cost keeps test set untouched and produces sensitivity rows ($5, $15, $50, all_alerts)."""
    from leakagelab.data import split_from_indices_with_scaler
    from leakagelab.experiments import _build_kfold_splits, evaluate_oof_cost_across_seeds

    primary_df, sens_df, curves = evaluate_oof_cost_across_seeds(
        small_temporal_df,
        seeds=[0],
        models=["logistic_regression"],
        n_splits=3,
        cost_per_investigation=15.0,
    )
    assert set(primary_df["kind"]) == {"b", "b0", "c", "c0"}
    # Verify B/B0 flag_nothing_loss matches exact original test fraud amounts (no synthetic rows in test)
    _, tr0, te0 = _build_kfold_splits(small_temporal_df, n_splits=5, n_repeats=2, max_folds=1)[0]
    sp_b = split_from_indices_with_scaler(small_temporal_df, tr0, te0)
    expected_fn_loss = float(sp_b["amount_test"][sp_b["y_test"] == 1].sum())
    b_row = primary_df[primary_df["kind"] == "b"].iloc[0]
    assert b_row["flag_nothing_loss"] == pytest.approx(expected_fn_loss)

    # Verify sensitivity scenarios ($5, $15, $50 fp_only + $15 all_alerts)
    combos = set(zip(sens_df["cost_per_alert"], sens_df["cost_mode"]))
    assert combos == {(5.0, "fp_only"), (15.0, "fp_only"), (50.0, "fp_only"), (15.0, "all_alerts")}


def test_lgbm_tuner_receives_pre_smote_data_in_b_and_c(small_temporal_df, monkeypatch):
    """tune_lightgbm_on_inner_val must receive original pre-SMOTE training rows, not 50%-SMOTE rows."""
    import leakagelab.experiments as exp_mod

    seen_calls = []

    def _spy_tuner(X_train, y_train, is_temporal=False, random_state=42):
        seen_calls.append((len(y_train), float(np.mean(y_train)), is_temporal))
        return {"n_estimators": 10, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 10, "reg_lambda": 1.0}

    monkeypatch.setattr(exp_mod, "tune_lightgbm_on_inner_val", _spy_tuner)

    _, tr0, te0 = exp_mod._build_kfold_splits(small_temporal_df, n_splits=5, n_repeats=1, max_folds=1)[0]
    exp_mod._run_seed(
        "b", small_temporal_df, seed=0, models=["lightgbm"], n_bootstrap=5,
        alert_rate=0.01, train_frac=0.8, save_preds=False, partial_dir=None,
        resume=False, idx_train=tr0, idx_test=te0,
    )
    exp_mod._run_seed(
        "c", small_temporal_df, seed=42, models=["lightgbm"], n_bootstrap=5,
        alert_rate=0.01, train_frac=0.8, save_preds=False, partial_dir=None,
        resume=False,
    )

    assert len(seen_calls) == 2
    for n_rows, pos_rate, _ in seen_calls:
        assert n_rows == 320, f"Expected 320 pre-SMOTE rows, got {n_rows}"
        assert pos_rate < 0.10, f"Expected pre-SMOTE minority rate (<10%), got {pos_rate:.2f}"
    assert seen_calls[0][2] is False
    assert seen_calls[1][2] is True


def test_config_tag_changes_with_tuning_version():
    from leakagelab.experiments import _config_tag

    t1 = _config_tag(["lightgbm"], n_bootstrap=200, alert_rate=0.005, tuning_version="v1")
    t2 = _config_tag(["lightgbm"], n_bootstrap=200, alert_rate=0.005, tuning_version="v2")
    assert t1 != t2
