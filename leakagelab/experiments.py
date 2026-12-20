"""Experiment runner for LeakageLab audit.

Setups
------
A  — Leakage trap: SMOTE + scaler fit on full data before split.
A' — Same contaminated train, but evaluate ONLY on original (non-synthetic)
     test rows. Isolates the leakage effect from the prevalence change.
B  — Honest: split first, scaler fit on train only, SMOTE in train only.
C  — Time-ordered: chronological split, scaler fit on train only, SMOTE in train.
"""

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed

from sklearn.model_selection import RepeatedStratifiedKFold

from .data import (
    create_leaked_dataset,
    create_row_identical_leaked_dataset,
    create_scaler_only_leaked_dataset,
    load_creditcard_data,
    split_from_indices_with_scaler,
    split_random_with_scaler,
    split_temporal_with_scaler,
)
from .metrics import bootstrap_fast, calculate_metrics, financial_threshold_analysis
from .models import SUPPORTED_MODELS, get_model, tune_lightgbm_on_inner_val

logger = logging.getLogger(__name__)

# Columns expected by the results table
_RESULT_COLS = [
    "setup", "model", "seed",
    "accuracy", "roc_auc", "pr_auc",
    "pr_auc_ci_lo", "pr_auc_ci_hi",
    "recall_at_budget", "recall_ci_lo", "recall_ci_hi",
    "precision_at_budget",
    "alerts_count", "budget_cap",
    "frauds_caught", "test_frauds", "test_samples",
]


def _result_row(
    setup_label: str,
    model_name: str,
    seed: int,
    base: Dict[str, float],
    boot: Optional[Dict[str, Dict[str, float]]],
    n_test: int,
) -> Dict[str, Any]:
    """Assemble one results-table row. `boot` is None when no bootstrap was run."""
    nan = float("nan")
    return {
        "setup": setup_label,
        "model": model_name,
        "seed": seed,
        "accuracy": base["accuracy"],
        "roc_auc": base["roc_auc"],
        "pr_auc": base["pr_auc"],
        "pr_auc_ci_lo": boot["pr_auc"]["ci_lower"] if boot else nan,
        "pr_auc_ci_hi": boot["pr_auc"]["ci_upper"] if boot else nan,
        "recall_at_budget": base["recall_at_budget"],
        "recall_ci_lo": boot["recall_at_budget"]["ci_lower"] if boot else nan,
        "recall_ci_hi": boot["recall_at_budget"]["ci_upper"] if boot else nan,
        "precision_at_budget": base["precision_at_budget"],
        "alerts_count": base["alerts_count"],
        # Max achievable recall given the alert count and the number of test frauds
        "budget_cap": min(1.0, base["alerts_count"] / max(1, base["total_frauds"])),
        "frauds_caught": base["frauds_caught"],
        "test_frauds": base["total_frauds"],
        "test_samples": n_test,
    }


def _run_one(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    amounts_test: np.ndarray,
    setup_label: str,
    seed: int,
    n_bootstrap: int,
    alert_rate: float,
    do_bootstrap: bool = True,
    is_temporal: bool = False,
    tune_lgbm: bool = True,
    lgbm_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Train one model, compute metrics. Returns (result_row, predictions)."""
    t0 = time.perf_counter()
    X_tr = np.ascontiguousarray(X_train, dtype=np.float32)
    y_tr = np.ascontiguousarray(y_train, dtype=np.float32)
    X_te = np.ascontiguousarray(X_test, dtype=np.float32)
    y_te = np.asarray(y_test, dtype=int)

    resolved_lgbm_params: Dict[str, Any] = {}
    if model_name.lower() == "lightgbm":
        if lgbm_params is not None:
            resolved_lgbm_params = dict(lgbm_params)
        elif tune_lgbm:
            resolved_lgbm_params = tune_lightgbm_on_inner_val(
                X_tr, y_tr, is_temporal=is_temporal, random_state=seed
            )
    model = get_model(model_name, random_state=seed, **resolved_lgbm_params)

    t_fit = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t_fit
    y_prob = model.predict_proba(X_te)[:, 1]

    base = calculate_metrics(y_te, y_prob, alert_rate=alert_rate)
    boot = None
    if do_bootstrap:
        boot = bootstrap_fast(
            y_te, y_prob, n_bootstrap=n_bootstrap,
            random_state=seed, alert_rate=alert_rate,
        )
    row = _result_row(setup_label, model_name, seed, base, boot, len(y_te))
    print(
        f"  -> {setup_label[:2]} {model_name:<20} seed={seed:<4} "
        f"fit {fit_s:6.1f}s | total {time.perf_counter() - t0:6.1f}s"
        f"{'' if do_bootstrap else ' (no bootstrap)'}",
        flush=True,
    )
    preds = {"y_true": y_te, "y_prob": y_prob, "amounts": np.asarray(amounts_test)}
    return row, preds


def _collect(rows_preds, models):
    """Turn [(row, preds), ...] (one per model) into (results_df, predictions_dict)."""
    results = [r for r, _ in rows_preds]
    predictions = {m: p for m, (_, p) in zip(models, rows_preds)}
    return pd.DataFrame(results), predictions


_A_LABEL = "A: Leakage Trap (SMOTE Before Split)"
_AP_LABEL = "A': Leakage Trap (Matched-Size Row-Identical)"
_AP_SCALER_LABEL = "A'-Scaler: Scaler-Only Leak (Row-Identical)"
_B_LABEL = "B: Honest Split-First (SMOTE in Train Only)"
_B0_LABEL = "B0: Honest Split-First (No SMOTE)"
_C_LABEL = "C: Time-Ordered Split (SMOTE in Train)"
_C0_LABEL = "C0: Time-Ordered Split (No SMOTE)"


def _build_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    n_repeats: int = 2,
    max_folds: Optional[int] = None,
    random_state: int = 42,
) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Generate (fold_id, idx_train, idx_test) from RepeatedStratifiedKFold.

    Within each repeat, the `n_splits` test folds are completely disjoint and
    partition the entire dataset once.
    """
    y = df["Class"].astype(int).to_numpy()
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    folds = [(i, tr, te) for i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y))]
    if max_folds is not None:
        folds = folds[:max_folds]
    return folds


_TUNING_VERSION = "pre_smote_v1"


def _data_fingerprint(df: pd.DataFrame, *index_arrays: Optional[np.ndarray]) -> str:
    """Short hash of the dataset (+ optional split indices) so --resume never serves stale results."""
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    h.update(str(df.shape).encode())
    for a in index_arrays:
        if a is not None:
            h.update(np.asarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()[:12]


def _config_tag(
    models: List[str],
    n_bootstrap: int,
    alert_rate: float,
    train_frac: float = 0.8,
    tuning_version: str = _TUNING_VERSION,
    data_tag: str = "",
) -> str:
    """Short deterministic hash of experiment & model hyperparameters for cache filenames."""
    model_params = {m: get_model(m).get_params() for m in models}
    payload = json.dumps(
        {
            "models": list(models),
            "n_bootstrap": n_bootstrap,
            "alert_rate": alert_rate,
            "train_frac": train_frac,
            "tuning_version": tuning_version,
            "data": data_tag,
            "params": model_params,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]


def _is_valid_checkpoint(cached: pd.DataFrame, expected_setup: str, expected_seed: int) -> bool:
    """Validate that a cached checkpoint CSV matches the expected setup, seed, and non-NaN CIs."""
    if cached.empty:
        return False
    if "setup" not in cached.columns or "seed" not in cached.columns:
        return False
    if not (cached["setup"] == expected_setup).all():
        return False
    if not (cached["seed"] == expected_seed).all():
        return False
    if cached["pr_auc_ci_lo"].isna().any():
        return False
    return True


def _run_seed_a(
    df: pd.DataFrame,
    seed: int,
    idx_train: np.ndarray,
    idx_test: np.ndarray,
    models: List[str],
    n_bootstrap: int,
    alert_rate: float,
    save_preds: bool,
    partial_dir: Optional[Path],
    resume: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[Dict], Optional[Dict], Optional[Dict]]:
    """Run Setup A, A' (matched-size row-identical), and A'-Scaler for one fold."""
    cfg = _config_tag(models, n_bootstrap, alert_rate, data_tag=_data_fingerprint(df, idx_train, idx_test))
    a_csv = ap_csv = aps_csv = a_npz = ap_npz = aps_npz = None
    if partial_dir is not None:
        partial_dir = Path(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)
        a_csv = partial_dir / f"a_{cfg}_fold{seed}.csv"
        ap_csv = partial_dir / f"ap_{cfg}_fold{seed}.csv"
        aps_csv = partial_dir / f"aps_{cfg}_fold{seed}.csv"
        a_npz = partial_dir / f"a_{cfg}_fold{seed}_preds.npz"
        ap_npz = partial_dir / f"ap_{cfg}_fold{seed}_preds.npz"
        aps_npz = partial_dir / f"aps_{cfg}_fold{seed}_preds.npz"

    if resume and a_csv is not None and a_csv.exists() and ap_csv.exists() and aps_csv.exists():
        if not save_preds or (a_npz.exists() and ap_npz.exists() and aps_npz.exists()):
            res_a = pd.read_csv(a_csv)
            res_ap = pd.read_csv(ap_csv)
            res_aps = pd.read_csv(aps_csv)
            if (
                _is_valid_checkpoint(res_a, _A_LABEL, seed)
                and _is_valid_checkpoint(res_ap, _AP_LABEL, seed)
                and _is_valid_checkpoint(res_aps, _AP_SCALER_LABEL, seed)
            ):
                print(f"  [resume] A/A'/A'-Scaler fold={seed}: loaded checkpoint", flush=True)
                preds_a = preds_ap = preds_aps = None
                if save_preds:
                    def _load_p(npz_p):
                        z = np.load(npz_p)
                        return {
                            m: {"y_true": z[f"{m}__y_true"], "y_prob": z[f"{m}__y_prob"],
                                "amounts": z[f"{m}__amounts"]}
                            for m in models
                        }
                    preds_a, preds_ap, preds_aps = _load_p(a_npz), _load_p(ap_npz), _load_p(aps_npz)
                return res_a, res_ap, res_aps, preds_a, preds_ap, preds_aps
            print(f"  [resume] A/A'/A'-Scaler fold={seed}: checkpoint invalid/stale, recomputing", flush=True)

    # Tune LightGBM once per fold on honest pre-SMOTE original training rows
    lgbm_params: Optional[Dict[str, Any]] = None
    if any(m.lower() == "lightgbm" for m in models):
        base_split = split_from_indices_with_scaler(df, idx_train, idx_test)
        lgbm_params = tune_lightgbm_on_inner_val(
            base_split["X_train"].to_numpy(),
            base_split["y_train"].to_numpy(),
            is_temporal=False,
            random_state=seed,
        )

    # Setup A: SMOTE + scaler on full data, then split (~50% fraud test set)
    splits_a = create_leaked_dataset(df, test_size=0.2, random_state=42 + seed)
    rows_a, preds_a = [], {}
    for m in models:
        row_a, p_a = _run_one(
            m,
            splits_a["X_train"].to_numpy(), splits_a["y_train"].to_numpy(),
            splits_a["X_test"].to_numpy(), splits_a["y_test"].to_numpy(),
            splits_a["amount_test"].to_numpy(),
            _A_LABEL,
            seed=seed, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
            do_bootstrap=True, is_temporal=False, lgbm_params=lgbm_params,
        )
        rows_a.append(row_a)
        preds_a[m] = p_a

    # Setup A': Matched-size row-identical test rows as Setup B
    splits_ap = create_row_identical_leaked_dataset(
        df, random_state=42 + seed, idx_train=idx_train, idx_test=idx_test, match_train_size=True
    )
    rows_ap, preds_ap = [], {}
    for m in models:
        row_ap, p_ap = _run_one(
            m,
            splits_ap["X_train"].to_numpy(), splits_ap["y_train"].to_numpy(),
            splits_ap["X_test"].to_numpy(), splits_ap["y_test"].to_numpy(),
            splits_ap["amount_test"].to_numpy(),
            _AP_LABEL,
            seed=seed, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
            do_bootstrap=True, is_temporal=False, lgbm_params=lgbm_params,
        )
        rows_ap.append(row_ap)
        preds_ap[m] = p_ap

    # Setup A'-Scaler: Scaler-only leak on full data, SMOTE on train only, row-identical test
    splits_aps = create_scaler_only_leaked_dataset(
        df, random_state=42 + seed, idx_train=idx_train, idx_test=idx_test
    )
    rows_aps, preds_aps = [], {}
    for m in models:
        row_aps, p_aps = _run_one(
            m,
            splits_aps["X_train"].to_numpy(), splits_aps["y_train"].to_numpy(),
            splits_aps["X_test"].to_numpy(), splits_aps["y_test"].to_numpy(),
            splits_aps["amount_test"].to_numpy(),
            _AP_SCALER_LABEL,
            seed=seed, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
            do_bootstrap=True, is_temporal=False, lgbm_params=lgbm_params,
        )
        rows_aps.append(row_aps)
        preds_aps[m] = p_aps

    df_a, df_ap, df_aps = pd.DataFrame(rows_a), pd.DataFrame(rows_ap), pd.DataFrame(rows_aps)
    if a_csv is not None:
        df_a.to_csv(a_csv, index=False)
        df_ap.to_csv(ap_csv, index=False)
        df_aps.to_csv(aps_csv, index=False)
        if save_preds:
            for npz_p, p_dict in [(a_npz, preds_a), (ap_npz, preds_ap), (aps_npz, preds_aps)]:
                np.savez_compressed(
                    npz_p, **{f"{m}__{k}": v for m, p in p_dict.items() for k, v in p.items()}
                )
    return (
        df_a, df_ap, df_aps,
        (preds_a if save_preds else None),
        (preds_ap if save_preds else None),
        (preds_aps if save_preds else None),
    )


def run_experiment_setup_a_and_a_prime(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    seeds: Optional[List[int]] = None,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
    kfold_splits: Optional[List[Tuple[int, np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run Setup A, Setup A' (matched-size row-identical), and Setup A'-Scaler."""
    if kfold_splits is None:
        n_folds = len(seeds) if seeds is not None else 1
        kfold_splits = _build_kfold_splits(df, n_splits=5, n_repeats=2, max_folds=n_folds)

    outs = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_run_seed_a)(
            df, fid, tr, te, models, n_bootstrap, alert_rate, i == 0, partial_dir, resume,
        )
        for i, (fid, tr, te) in enumerate(kfold_splits)
    )
    res_a = pd.concat([o[0] for o in outs], ignore_index=True)
    res_ap = pd.concat([o[1] for o in outs], ignore_index=True)
    res_aps = pd.concat([o[2] for o in outs], ignore_index=True)
    return (
        {"results": res_a, "predictions": outs[0][3], "splits": None},
        {"results": res_ap, "predictions": outs[0][4], "splits": None},
        {"results": res_aps, "predictions": outs[0][5], "splits": None},
    )


# --------------------------------------------------------------------------
# B and C: one task per seed, optionally parallel, with per-seed checkpoints
# --------------------------------------------------------------------------

def _expected_label(kind: str) -> str:
    return {
        "b": _B_LABEL,
        "b_nosmote": _B0_LABEL,
        "c": _C_LABEL,
        "c_nosmote": _C0_LABEL,
    }[kind]


def _smote_resample(X, y, random_state: int):
    """Apply SMOTE, clamping k_neighbors when minority count is small (e.g. synthetic tests)."""
    y_arr = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)
    n_pos = int((y_arr == 1).sum())
    k = min(5, max(1, n_pos - 1))
    X_res, y_res = SMOTE(k_neighbors=k, random_state=random_state).fit_resample(X, y_arr)
    y_res = y_res.to_numpy() if hasattr(y_res, "to_numpy") else np.asarray(y_res)
    return X_res, y_res


def _run_seed(
    kind: str,                     # "b", "b_nosmote", "c", "c_nosmote"
    df: pd.DataFrame,
    seed: int,
    models: List[str],
    n_bootstrap: int,
    alert_rate: float,
    train_frac: float,
    save_preds: bool,
    partial_dir: Optional[Path],
    resume: bool,
    idx_train: Optional[np.ndarray] = None,
    idx_test: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Dict[str, np.ndarray]]]]:
    """Run all models for one fold/seed of Setup B/B0/C/C0 (bootstraps every fold)."""
    cfg = _config_tag(
        models, n_bootstrap, alert_rate, train_frac=train_frac,
        data_tag=_data_fingerprint(df, idx_train, idx_test),
    )
    csv_path = npz_path = None
    if partial_dir is not None:
        partial_dir = Path(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)
        csv_path = partial_dir / f"{kind}_{cfg}_seed{seed}.csv"
        npz_path = partial_dir / f"{kind}_{cfg}_seed{seed}_preds.npz"

    expected_setup = _expected_label(kind)
    if resume and csv_path is not None and csv_path.exists():
        if not save_preds or npz_path.exists():
            cached = pd.read_csv(csv_path)
            if _is_valid_checkpoint(cached, expected_setup, seed):
                print(f"  [resume] {kind.upper()} seed={seed}: loaded checkpoint", flush=True)
                preds = None
                if save_preds:
                    z = np.load(npz_path)
                    preds = {
                        m: {"y_true": z[f"{m}__y_true"], "y_prob": z[f"{m}__y_prob"],
                            "amounts": z[f"{m}__amounts"]}
                        for m in models
                    }
                return cached, preds
            print(f"  [resume] {kind.upper()} seed={seed}: checkpoint invalid/stale, recomputing", flush=True)

    use_smote = not kind.endswith("nosmote")
    is_temporal = kind.startswith("c")
    if not is_temporal:
        if idx_train is not None and idx_test is not None:
            splits = split_from_indices_with_scaler(df, idx_train, idx_test)
        else:
            splits = split_random_with_scaler(df, test_size=0.2, random_state=42 + seed)
        label = _B_LABEL if use_smote else _B0_LABEL
    else:
        splits = split_temporal_with_scaler(df, train_frac=train_frac)
        label = _C_LABEL if use_smote else _C0_LABEL

    # Tune LightGBM on pre-SMOTE original training rows before applying SMOTE
    lgbm_params: Optional[Dict[str, Any]] = None
    if any(m.lower() == "lightgbm" for m in models):
        lgbm_params = tune_lightgbm_on_inner_val(
            splits["X_train"].to_numpy(),
            splits["y_train"].to_numpy(),
            is_temporal=is_temporal,
            random_state=seed,
        )

    if use_smote:
        X_res, y_res = _smote_resample(splits["X_train"], splits["y_train"], random_state=42 + seed)
    else:
        X_res = splits["X_train"].to_numpy()
        y_res = splits["y_train"].to_numpy()

    X_te = splits["X_test"].to_numpy()
    y_te = splits["y_test"].to_numpy()
    a_te = splits["amount_test"].to_numpy()

    rows, preds = [], {}
    for m in models:
        row, p = _run_one(
            m, X_res, y_res, X_te, y_te, a_te, label,
            seed=seed, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
            do_bootstrap=True, is_temporal=is_temporal, lgbm_params=lgbm_params,
        )
        rows.append(row)
        preds[m] = p

    rows_df = pd.DataFrame(rows)
    if csv_path is not None:
        rows_df.to_csv(csv_path, index=False)
        if save_preds:
            np.savez_compressed(
                npz_path,
                **{f"{m}__{k}": v for m, p in preds.items() for k, v in p.items()},
            )
    return rows_df, (preds if save_preds else None)


def _run_seeds(
    kind: str,
    df: pd.DataFrame,
    models: List[str],
    seeds: List[int],
    n_bootstrap: int,
    alert_rate: float,
    train_frac: float,
    n_jobs: int,
    partial_dir: Optional[Path],
    resume: bool,
    kfold_splits: Optional[List[Tuple[int, np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Run Setup B/B0/C/C0 over all folds/seeds, bootstrapping every fold."""
    if kfold_splits is not None and kind.startswith("b"):
        tasks = [(fid, tr, te) for fid, tr, te in kfold_splits]
    else:
        tasks = [(s, None, None) for s in seeds]

    outs = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_run_seed)(
            kind, df, s, models, n_bootstrap, alert_rate, train_frac,
            i == 0, partial_dir, resume, tr, te,
        )
        for i, (s, tr, te) in enumerate(tasks)
    )
    results = pd.concat([o[0] for o in outs], ignore_index=True)
    return {"results": results, "predictions": outs[0][1], "splits": None}


def run_experiment_setup_b(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    seeds: List[int] = None,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
    kfold_splits: Optional[List[Tuple[int, np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Setup B: honest pipeline — split first, scaler + SMOTE fit on train only."""
    return _run_seeds("b", df, models, seeds or [42], n_bootstrap, alert_rate,
                      0.8, n_jobs, partial_dir, resume, kfold_splits=kfold_splits)


def run_experiment_setup_b_no_smote(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    seeds: List[int] = None,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
    kfold_splits: Optional[List[Tuple[int, np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Setup B0: honest pipeline without SMOTE (plain training control)."""
    return _run_seeds("b_nosmote", df, models, seeds or [42], n_bootstrap, alert_rate,
                      0.8, n_jobs, partial_dir, resume, kfold_splits=kfold_splits)


def run_experiment_setup_c(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    seeds: List[int] = None,
    train_frac: float = 0.8,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Setup C: chronological split with SMOTE in train."""
    return _run_seeds("c", df, models, seeds or [42], n_bootstrap, alert_rate,
                      train_frac, n_jobs, partial_dir, resume)


def run_experiment_setup_c_no_smote(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    seeds: List[int] = None,
    train_frac: float = 0.8,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Setup C0: chronological split without SMOTE (plain training control)."""
    return _run_seeds("c_nosmote", df, models, seeds or [42], n_bootstrap, alert_rate,
                      train_frac, n_jobs, partial_dir, resume)


def _all_genuine_baseline(
    df: pd.DataFrame,
    alert_rate: float,
    idx_train: Optional[np.ndarray] = None,
    idx_test: Optional[np.ndarray] = None,
    random_state: int = 42,
) -> List[Dict]:
    """Compute the 'flag nothing' reference row."""
    if idx_train is not None and idx_test is not None:
        splits = split_from_indices_with_scaler(df, idx_train, idx_test)
    else:
        splits = split_random_with_scaler(df, test_size=0.2, random_state=random_state)
    y_te = splits["y_test"].to_numpy()
    n = len(y_te)
    n_fraud = int(y_te.sum())
    k = max(1, int(n * alert_rate))

    # All-genuine: predict P(fraud)=0 for every transaction
    y_prob_zero = np.zeros(n)
    base_zero = calculate_metrics(y_te, y_prob_zero, alert_rate=alert_rate)

    return [{
        "setup": "Baseline: Flag Nothing (all genuine)",
        "model": "—",
        "seed": random_state,
        "accuracy": base_zero["accuracy"],
        "roc_auc": 0.5,
        "pr_auc": float(n_fraud / n),   # AP of a constant predictor ≈ prevalence
        "pr_auc_ci_lo": np.nan,
        "pr_auc_ci_hi": np.nan,
        "recall_at_budget": 0.0,
        "recall_ci_lo": np.nan,
        "recall_ci_hi": np.nan,
        "precision_at_budget": 0.0,
        "alerts_count": k,
        "budget_cap": min(1.0, k / max(1, n_fraud)),
        "frauds_caught": 0,
        "test_frauds": n_fraud,
        "test_samples": n,
    }]


def run_full_audit(
    df: Optional[pd.DataFrame] = None,
    models: List[str] = SUPPORTED_MODELS,
    seeds: List[int] = None,
    n_bootstrap: int = 1000,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute the complete audit across disjoint RepeatedStratifiedKFold (5x2) folds and C/C0."""
    if df is None:
        df = load_creditcard_data()
    seeds = seeds or [42]
    kfold_splits = _build_kfold_splits(df, n_splits=5, n_repeats=2, max_folds=len(seeds))

    print("[1/7] Computing all-genuine baseline...", flush=True)
    _, tr0, te0 = kfold_splits[0]
    baseline_rows = _all_genuine_baseline(df, alert_rate=alert_rate, idx_train=tr0, idx_test=te0, random_state=0)

    print(f"[2/7] Running Setup A, A' (matched-size) & A'-Scaler ({len(kfold_splits)} k-folds, n_jobs={n_jobs})...", flush=True)
    res_a, res_ap, res_aps = run_experiment_setup_a_and_a_prime(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume, kfold_splits=kfold_splits,
    )
    print("[3/7] Setup A' & A'-Scaler complete.", flush=True)

    print(f"[4/7] Running Setup B: Honest Split-First, SMOTE ({len(kfold_splits)} k-folds, n_jobs={n_jobs})...", flush=True)
    res_b = run_experiment_setup_b(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume, kfold_splits=kfold_splits,
    )

    print(f"[5/7] Running Setup B0: Honest Split-First, No SMOTE ({len(kfold_splits)} k-folds, n_jobs={n_jobs})...", flush=True)
    res_b0 = run_experiment_setup_b_no_smote(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume, kfold_splits=kfold_splits,
    )

    print(f"[6/7] Running Setup C: Time-Ordered Split, SMOTE (seeds={seeds}, n_jobs={n_jobs})...", flush=True)
    res_c = run_experiment_setup_c(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume,
    )

    print(f"[7/7] Running Setup C0: Time-Ordered Split, No SMOTE (seeds={seeds}, n_jobs={n_jobs})...", flush=True)
    res_c0 = run_experiment_setup_c_no_smote(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume,
    )

    all_results = pd.concat(
        [pd.DataFrame(baseline_rows), res_a["results"], res_ap["results"], res_aps["results"],
         res_b0["results"], res_b["results"], res_c0["results"], res_c["results"]],
        ignore_index=True,
    )
    return {
        "summary_table": all_results,
        "baseline": baseline_rows,
        "setup_a": res_a,
        "setup_ap": res_ap,
        "setup_aps": res_aps,
        "setup_b0": res_b0,
        "setup_b": res_b,
        "setup_c0": res_c0,
        "setup_c": res_c,
    }


def evaluate_oof_cost_across_seeds(
    df: pd.DataFrame,
    seeds: List[int],
    models: Optional[List[str]] = None,
    n_splits: int = 5,
    cost_per_investigation: float = 15.0,
    cost_grid: Tuple[float, ...] = (5.0, 15.0, 50.0),
    partial_dir: Optional[Path] = None,
    resume: bool = False,
    fixed_lgbm_params: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Evaluate 5-fold OOF financial cost across models and cost sensitivities.

    Uses fixed LightGBM hyperparameters (the regularized tuned config from the
    main audit: n_estimators=500, learning_rate=0.03, num_leaves=15,
    min_child_samples=50, reg_lambda=5.0) instead of re-tuning inside every fold.
    Checkpoints OOF results per (setup, model, seed) with a config hash when
    `partial_dir` is provided.
    """
    from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

    models = list(models or SUPPORTED_MODELS)
    if fixed_lgbm_params is None:
        fixed_lgbm_params = {
            "n_estimators": 500,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_child_samples": 50,
            "reg_lambda": 5.0,
        }

    kfold_splits = _build_kfold_splits(df, n_splits=5, n_repeats=2, max_folds=len(seeds))
    # Always include the primary scenario, even when --cost-per-alert is not in cost_grid
    fp_costs = sorted(set(cost_grid) | {cost_per_investigation})
    scenarios: List[Tuple[float, str]] = [(c, "fp_only") for c in fp_costs] + [
        (cost_per_investigation, "all_alerts")
    ]
    oof_cfg = hashlib.sha1(
        json.dumps(
            {
                "n_splits": n_splits,
                "cost_per_investigation": cost_per_investigation,
                "cost_grid": list(cost_grid),
                "lgbm": fixed_lgbm_params,
                "data": _data_fingerprint(df),
                "n_seeds": len(seeds),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:8]

    if partial_dir is not None:
        partial_dir = Path(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)

    primary_records = []
    sens_records = []
    seed0_curves: Dict[str, pd.DataFrame] = {}

    for model_name in models:
        model_kw: Dict[str, Any] = dict(fixed_lgbm_params) if model_name.lower() == "lightgbm" else {}
        for kind, label, use_smote in [
            ("b", "B: Honest (SMOTE)", True),
            ("b0", "B0: Honest (No SMOTE)", False),
            ("c", "C: Time-Ordered (SMOTE)", True),
            ("c0", "C0: Time-Ordered (No SMOTE)", False),
        ]:
            is_temporal = kind.startswith("c")
            iter_items = (
                [(fid, tr, te) for fid, tr, te in kfold_splits]
                if not is_temporal
                else [(s, None, None) for s in seeds]
            )

            for idx_fold, (seed, idx_tr_k, idx_te_k) in enumerate(iter_items):
                ckpt_csv = (
                    partial_dir / f"oof_{kind}_{model_name}_{oof_cfg}_seed{seed}.csv"
                    if partial_dir is not None else None
                )
                curve_csv = (
                    partial_dir / f"oof_{kind}_{model_name}_{oof_cfg}_seed{seed}_curve.csv"
                    if (partial_dir is not None and model_name == "lightgbm" and idx_fold == 0)
                    else None
                )
                if resume and ckpt_csv is not None and ckpt_csv.exists():
                    if curve_csv is None or curve_csv.exists():
                        cached_recs = pd.read_csv(ckpt_csv)
                        if (
                            not cached_recs.empty
                            and "model" in cached_recs.columns
                            and (cached_recs["model"] == model_name).all()
                            and (cached_recs["kind"] == kind).all()
                            and (cached_recs["seed"] == seed).all()
                        ):
                            print(f"  [resume] OOF {kind.upper()} {model_name} seed={seed}: loaded checkpoint", flush=True)
                            for rec in cached_recs.to_dict("records"):
                                sens_records.append(rec)
                                if rec["cost_per_alert"] == cost_per_investigation and rec["cost_mode"] == "fp_only":
                                    primary_records.append(rec)
                            if curve_csv is not None:
                                seed0_curves[kind] = pd.read_csv(curve_csv)
                            continue

                if not is_temporal:
                    splits = split_from_indices_with_scaler(df, idx_tr_k, idx_te_k)
                else:
                    splits = split_temporal_with_scaler(df, train_frac=0.8)

                X_tr = splits["X_train"].to_numpy()
                y_tr = splits["y_train"].to_numpy()
                amt_tr = splits["amount_train"].to_numpy()
                X_te = splits["X_test"].to_numpy()
                y_te = splits["y_test"].to_numpy()
                amt_te = splits["amount_test"].to_numpy()

                if is_temporal:
                    fold_iter = TimeSeriesSplit(n_splits=n_splits).split(X_tr)
                    scored = np.zeros(len(y_tr), dtype=bool)
                else:
                    fold_iter = StratifiedKFold(
                        n_splits, shuffle=True, random_state=42 + seed
                    ).split(X_tr, y_tr)
                    scored = np.ones(len(y_tr), dtype=bool)

                oof_prob = np.zeros(len(y_tr), dtype=float)
                for tr_idx, val_idx in fold_iter:
                    X_f, y_f = X_tr[tr_idx], y_tr[tr_idx]
                    if use_smote:
                        X_f, y_f = _smote_resample(X_f, y_f, random_state=42 + seed)
                    m_cv = get_model(model_name, random_state=seed, **model_kw)
                    m_cv.fit(
                        np.ascontiguousarray(X_f, dtype=np.float32),
                        np.ascontiguousarray(y_f, dtype=np.float32),
                    )
                    oof_prob[val_idx] = m_cv.predict_proba(
                        np.ascontiguousarray(X_tr[val_idx], dtype=np.float32)
                    )[:, 1]
                    if is_temporal:
                        scored[val_idx] = True

                # Fit once on 100% of X_train and predict on X_test
                X_full, y_full = (
                    _smote_resample(X_tr, y_tr, random_state=42 + seed)
                    if use_smote else (X_tr, y_tr)
                )
                m_full = get_model(model_name, random_state=seed, **model_kw)
                m_full.fit(
                    np.ascontiguousarray(X_full, dtype=np.float32),
                    np.ascontiguousarray(y_full, dtype=np.float32),
                )
                y_prob_te = m_full.predict_proba(np.ascontiguousarray(X_te, dtype=np.float32))[:, 1]
                fn_loss = float(np.nansum(amt_te[y_te == 1]))

                fold_sens = []
                for cost_val, c_mode in scenarios:
                    oof_df = financial_threshold_analysis(
                        y_tr[scored], oof_prob[scored], amt_tr[scored],
                        cost_per_investigation=cost_val, cost_mode=c_mode,
                    )
                    oof_th = float(oof_df.loc[oof_df["total_cost"].idxmin(), "threshold"])

                    test_cost_df = financial_threshold_analysis(
                        y_te, y_prob_te, amt_te,
                        cost_per_investigation=cost_val, cost_mode=c_mode,
                    )
                    oof_idx = (test_cost_df["threshold"] - oof_th).abs().idxmin()
                    def_idx = (test_cost_df["threshold"] - 0.5).abs().idxmin()

                    rec = {
                        "model": model_name,
                        "setup": label,
                        "kind": kind,
                        "seed": seed,
                        "cost_per_alert": cost_val,
                        "cost_mode": c_mode,
                        "flag_nothing_loss": fn_loss,
                        "default_050_cost": float(test_cost_df.loc[def_idx, "total_cost"]),
                        "oof_threshold": float(test_cost_df.loc[oof_idx, "threshold"]),
                        "oof_test_cost": float(test_cost_df.loc[oof_idx, "total_cost"]),
                        "test_min_cost": float(test_cost_df["total_cost"].min()),
                    }
                    fold_sens.append(rec)
                    sens_records.append(rec)

                    if cost_val == cost_per_investigation and c_mode == "fp_only":
                        primary_records.append(rec)
                        if model_name == "lightgbm" and idx_fold == 0:
                            test_cost_df["oof_selected"] = False
                            test_cost_df.loc[oof_idx, "oof_selected"] = True
                            seed0_curves[kind] = test_cost_df
                            if curve_csv is not None:
                                test_cost_df.to_csv(curve_csv, index=False)

                if ckpt_csv is not None:
                    pd.DataFrame(fold_sens).to_csv(ckpt_csv, index=False)
                print(f"  -> OOF {kind.upper():<3} {model_name:<20} seed={seed} done", flush=True)

    return pd.DataFrame(primary_records), pd.DataFrame(sens_records), seed0_curves
