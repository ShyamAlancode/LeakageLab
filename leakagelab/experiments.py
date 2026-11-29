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

from .data import (
    create_leaked_dataset,
    create_row_identical_leaked_dataset,
    load_creditcard_data,
    split_random_with_scaler,
    split_temporal_with_scaler,
)
from .metrics import bootstrap_fast, calculate_metrics, financial_threshold_analysis
from .models import SUPPORTED_MODELS, get_model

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
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Train one model, compute metrics. Returns (result_row, predictions)."""
    t0 = time.perf_counter()
    model = get_model(model_name, random_state=seed)
    X_tr = np.ascontiguousarray(X_train, dtype=np.float32)
    y_tr = np.ascontiguousarray(y_train, dtype=np.float32)
    X_te = np.ascontiguousarray(X_test, dtype=np.float32)
    y_te = np.asarray(y_test, dtype=int)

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
_AP_LABEL = "A': Leakage Trap (Row-Identical Test)"
_B_LABEL = "B: Honest Split-First (SMOTE in Train Only)"
_B0_LABEL = "B0: Honest Split-First (No SMOTE)"
_C_LABEL = "C: Time-Ordered Split (SMOTE in Train)"
_C0_LABEL = "C0: Time-Ordered Split (No SMOTE)"


def _config_tag(
    models: List[str],
    n_bootstrap: int,
    alert_rate: float,
    train_frac: float = 0.8,
) -> str:
    """Short deterministic hash of experiment & model hyperparameters for cache filenames."""
    model_params = {m: get_model(m).get_params() for m in models}
    payload = json.dumps(
        {
            "models": list(models),
            "n_bootstrap": n_bootstrap,
            "alert_rate": alert_rate,
            "train_frac": train_frac,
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
    models: List[str],
    n_bootstrap: int,
    alert_rate: float,
    save_preds: bool,
    partial_dir: Optional[Path],
    resume: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[Dict], Optional[Dict]]:
    """Run Setup A (SMOTE-then-split) and Setup A' (row-identical to Setup B) for one seed."""
    cfg = _config_tag(models, n_bootstrap, alert_rate)
    a_csv = ap_csv = a_npz = ap_npz = None
    if partial_dir is not None:
        partial_dir = Path(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)
        a_csv = partial_dir / f"a_{cfg}_seed{seed}.csv"
        ap_csv = partial_dir / f"ap_v2_{cfg}_seed{seed}.csv"
        a_npz = partial_dir / f"a_{cfg}_seed{seed}_preds.npz"
        ap_npz = partial_dir / f"ap_v2_{cfg}_seed{seed}_preds.npz"

    if resume and a_csv is not None and a_csv.exists() and ap_csv.exists():
        if not save_preds or (a_npz.exists() and ap_npz.exists()):
            res_a = pd.read_csv(a_csv)
            res_ap = pd.read_csv(ap_csv)
            if _is_valid_checkpoint(res_a, _A_LABEL, seed) and _is_valid_checkpoint(res_ap, _AP_LABEL, seed):
                print(f"  [resume] A/A' seed={seed}: loaded checkpoint", flush=True)
                preds_a = preds_ap = None
                if save_preds:
                    za = np.load(a_npz)
                    zap = np.load(ap_npz)
                    preds_a = {
                        m: {"y_true": za[f"{m}__y_true"], "y_prob": za[f"{m}__y_prob"],
                            "amounts": za[f"{m}__amounts"]}
                        for m in models
                    }
                    preds_ap = {
                        m: {"y_true": zap[f"{m}__y_true"], "y_prob": zap[f"{m}__y_prob"],
                            "amounts": zap[f"{m}__amounts"]}
                        for m in models
                    }
                return res_a, res_ap, preds_a, preds_ap
            print(f"  [resume] A/A' seed={seed}: checkpoint invalid/stale, recomputing", flush=True)

    # Setup A: SMOTE + scaler on full data, then split (~50% fraud test set)
    splits_a = create_leaked_dataset(df, test_size=0.2, random_state=seed)
    X_tr_a = splits_a["X_train"].to_numpy()
    y_tr_a = splits_a["y_train"].to_numpy()
    X_te_a = splits_a["X_test"].to_numpy()
    y_te_a = splits_a["y_test"].to_numpy()
    amt_te_a = splits_a["amount_test"].to_numpy()

    rows_a, preds_a = [], {}
    for m in models:
        row_a, p_a = _run_one(
            m, X_tr_a, y_tr_a, X_te_a, y_te_a, amt_te_a,
            "A: Leakage Trap (SMOTE Before Split)",
            seed=seed, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
            do_bootstrap=True,
        )
        rows_a.append(row_a)
        preds_a[m] = p_a

    # Setup A': Row-identical test rows as Setup B (95 frauds), contaminated train
    splits_ap = create_row_identical_leaked_dataset(df, test_size=0.2, random_state=seed)
    X_tr_ap = splits_ap["X_train"].to_numpy()
    y_tr_ap = splits_ap["y_train"].to_numpy()
    X_te_ap = splits_ap["X_test"].to_numpy()
    y_te_ap = splits_ap["y_test"].to_numpy()
    amt_te_ap = splits_ap["amount_test"].to_numpy()

    rows_ap, preds_ap = [], {}
    for m in models:
        row_ap, p_ap = _run_one(
            m, X_tr_ap, y_tr_ap, X_te_ap, y_te_ap, amt_te_ap,
            "A': Leakage Trap (Row-Identical Test)",
            seed=seed, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
            do_bootstrap=True,
        )
        rows_ap.append(row_ap)
        preds_ap[m] = p_ap

    df_a = pd.DataFrame(rows_a)
    df_ap = pd.DataFrame(rows_ap)
    if a_csv is not None:
        df_a.to_csv(a_csv, index=False)
        df_ap.to_csv(ap_csv, index=False)
        if save_preds:
            np.savez_compressed(
                a_npz, **{f"{m}__{k}": v for m, p in preds_a.items() for k, v in p.items()}
            )
            np.savez_compressed(
                ap_npz, **{f"{m}__{k}": v for m, p in preds_ap.items() for k, v in p.items()}
            )
    return df_a, df_ap, (preds_a if save_preds else None), (preds_ap if save_preds else None)


def run_experiment_setup_a_and_a_prime(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    seeds: Optional[List[int]] = None,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Setup A and Setup A' over all seeds (with checkpoints and optional parallelism)."""
    seeds = seeds or [42]
    outs = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_run_seed_a)(
            df, s, models, n_bootstrap, alert_rate, i == 0, partial_dir, resume,
        )
        for i, s in enumerate(seeds)
    )
    res_a = pd.concat([o[0] for o in outs], ignore_index=True)
    res_ap = pd.concat([o[1] for o in outs], ignore_index=True)
    return (
        {"results": res_a, "predictions": outs[0][2], "splits": None},
        {"results": res_ap, "predictions": outs[0][3], "splits": None},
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
) -> Tuple[pd.DataFrame, Optional[Dict[str, Dict[str, np.ndarray]]]]:
    """Run all models for one seed of Setup B/B0/C/C0 (bootstraps every seed)."""
    cfg = _config_tag(models, n_bootstrap, alert_rate, train_frac=train_frac)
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
    if kind.startswith("b"):
        splits = split_random_with_scaler(df, test_size=0.2, random_state=seed)
        label = _B_LABEL if use_smote else _B0_LABEL
    else:
        splits = split_temporal_with_scaler(df, train_frac=train_frac)
        label = _C_LABEL if use_smote else _C0_LABEL

    if use_smote:
        X_res, y_res = SMOTE(random_state=seed).fit_resample(splits["X_train"], splits["y_train"])
        y_res = y_res.to_numpy() if hasattr(y_res, "to_numpy") else np.asarray(y_res)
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
            do_bootstrap=True,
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
) -> Dict[str, Any]:
    """Run Setup B/B0/C/C0 over all seeds, bootstrapping every seed."""
    outs = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_run_seed)(
            kind, df, s, models, n_bootstrap, alert_rate, train_frac,
            i == 0, partial_dir, resume,
        )
        for i, s in enumerate(seeds)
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
) -> Dict[str, Any]:
    """Setup B: honest pipeline — split first, scaler + SMOTE fit on train only."""
    return _run_seeds("b", df, models, seeds or [42], n_bootstrap, alert_rate,
                      0.8, n_jobs, partial_dir, resume)


def run_experiment_setup_b_no_smote(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    seeds: List[int] = None,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Setup B0: honest pipeline without SMOTE (plain training control)."""
    return _run_seeds("b_nosmote", df, models, seeds or [42], n_bootstrap, alert_rate,
                      0.8, n_jobs, partial_dir, resume)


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
    test_size: float = 0.2,
    random_state: int = 42,
) -> List[Dict]:
    """Compute the 'flag nothing' and 'flag everything' reference rows."""
    splits = split_random_with_scaler(df, test_size=test_size, random_state=random_state)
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
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    n_jobs: int = 1,
    partial_dir: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute the complete audit: Baseline + A + A' + B (multi-seed) + C (multi-seed).

    n_jobs     : parallel workers over seeds for B and C (each model stays single-threaded).
    partial_dir: if given, each finished (setup, seed) is checkpointed there.
    resume     : reuse checkpoints found in partial_dir instead of recomputing.
    """
    if df is None:
        df = load_creditcard_data()
    seeds = seeds or [42]
    primary_seed = seeds[0]

    print("[1/7] Computing all-genuine baseline...", flush=True)
    baseline_rows = _all_genuine_baseline(df, alert_rate=alert_rate, random_state=primary_seed)

    print(f"[2/7] Running Setup A & A' (row-identical to B, seeds={seeds}, n_jobs={n_jobs})...", flush=True)
    res_a, res_ap = run_experiment_setup_a_and_a_prime(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume,
    )
    print("[3/7] Setup A' complete.", flush=True)

    print(f"[4/7] Running Setup B: Honest Split-First, SMOTE (seeds={seeds}, n_jobs={n_jobs})...", flush=True)
    res_b = run_experiment_setup_b(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume,
    )

    print(f"[5/7] Running Setup B0: Honest Split-First, No SMOTE (seeds={seeds}, n_jobs={n_jobs})...", flush=True)
    res_b0 = run_experiment_setup_b_no_smote(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume,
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
        [pd.DataFrame(baseline_rows), res_a["results"], res_ap["results"],
         res_b0["results"], res_b["results"], res_c0["results"], res_c["results"]],
        ignore_index=True,
    )
    return {
        "summary_table": all_results,
        "baseline": baseline_rows,
        "setup_a": res_a,
        "setup_ap": res_ap,
        "setup_b0": res_b0,
        "setup_b": res_b,
        "setup_c0": res_c0,
        "setup_c": res_c,
    }


def evaluate_oof_cost_across_seeds(
    df: pd.DataFrame,
    seeds: List[int],
    model_name: str = "lightgbm",
    n_splits: int = 5,
    cost_per_investigation: float = 15.0,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Evaluate 10-seed financial cost using out-of-fold (OOF) threshold selection.

    For each seed and setup (B, B0, C, C0):
    1. Generate 5-fold OOF probabilities on X_train.
       - B/B0: StratifiedKFold (shuffled) — labels are exchangeable after random split.
       - C/C0: TimeSeriesSplit — labels are ordered by time; must not validate on past.
       SMOTE is fit inside each fold (train portion only) when use_smote=True.
    2. Pick the threshold minimising total_cost on the OOF-scored rows.
       (For TimeSeriesSplit the first block never receives a validation prediction,
       so only rows that actually got a score are used for threshold selection.)
    3. Train on 100% of X_train and evaluate Flag-Nothing, Default (0.50), and
       OOF-Selected threshold on X_test. Missed fraud cost = transaction Amount (USD).

    Cost assumption
    ---------------
    ``cost_per_investigation`` ($15 by default) is charged **per false positive**
    (a genuinely-innocent transaction flagged for manual review). True positives are
    correctly identified fraud that would be blocked/refunded, so they carry no
    extra review cost in this model.
    """
    from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

    records = []
    seed0_curves: Dict[str, pd.DataFrame] = {}

    for kind, label, use_smote in [
        ("b", "B: Honest (SMOTE)", True),
        ("b0", "B0: Honest (No SMOTE)", False),
        ("c", "C: Time-Ordered (SMOTE)", True),
        ("c0", "C0: Time-Ordered (No SMOTE)", False),
    ]:
        for idx_seed, seed in enumerate(seeds):
            if kind.startswith("b"):
                splits = split_random_with_scaler(df, test_size=0.2, random_state=seed)
            else:
                splits = split_temporal_with_scaler(df, train_frac=0.8)

            X_tr = splits["X_train"].to_numpy()
            y_tr = splits["y_train"].to_numpy()
            amt_tr = splits["amount_train"].to_numpy()
            X_te = splits["X_test"].to_numpy()
            y_te = splits["y_test"].to_numpy()
            amt_te = splits["amount_test"].to_numpy()

            # Choose fold strategy:
            #   temporal setups → TimeSeriesSplit (preserve time order)
            #   random setups   → StratifiedKFold (preserve class balance)
            is_temporal = kind.startswith("c")
            if is_temporal:
                fold_iter = TimeSeriesSplit(n_splits=n_splits).split(X_tr)
                scored = np.zeros(len(y_tr), dtype=bool)   # tracks rows with OOF predictions
            else:
                fold_iter = StratifiedKFold(
                    n_splits, shuffle=True, random_state=seed
                ).split(X_tr, y_tr)
                scored = np.ones(len(y_tr), dtype=bool)    # all rows scored

            oof_prob = np.zeros(len(y_tr), dtype=float)
            for tr_idx, val_idx in fold_iter:
                X_f, y_f = X_tr[tr_idx], y_tr[tr_idx]
                if use_smote:
                    X_f, y_f = SMOTE(random_state=seed).fit_resample(X_f, y_f)
                m_cv = get_model(model_name, random_state=seed)
                m_cv.fit(
                    np.ascontiguousarray(X_f, dtype=np.float32),
                    np.ascontiguousarray(y_f, dtype=np.float32),
                )
                oof_prob[val_idx] = m_cv.predict_proba(
                    np.ascontiguousarray(X_tr[val_idx], dtype=np.float32)
                )[:, 1]
                if is_temporal:
                    scored[val_idx] = True

            oof_df = financial_threshold_analysis(
                y_tr[scored], oof_prob[scored], amt_tr[scored],
                cost_per_investigation=cost_per_investigation,
            )
            oof_th = float(oof_df.loc[oof_df["total_cost"].idxmin(), "threshold"])

            # Fit on 100% of X_train and evaluate on X_test
            X_full, y_full = (
                SMOTE(random_state=seed).fit_resample(X_tr, y_tr) if use_smote else (X_tr, y_tr)
            )
            m_full = get_model(model_name, random_state=seed)
            m_full.fit(
                np.ascontiguousarray(X_full, dtype=np.float32),
                np.ascontiguousarray(y_full, dtype=np.float32),
            )
            y_prob_te = m_full.predict_proba(np.ascontiguousarray(X_te, dtype=np.float32))[:, 1]

            test_cost_df = financial_threshold_analysis(
                y_te, y_prob_te, amt_te, cost_per_investigation=cost_per_investigation
            )
            oof_idx = (test_cost_df["threshold"] - oof_th).abs().idxmin()
            def_idx = (test_cost_df["threshold"] - 0.5).abs().idxmin()

            test_cost_df["oof_selected"] = False
            test_cost_df.loc[oof_idx, "oof_selected"] = True
            if idx_seed == 0:
                seed0_curves[kind] = test_cost_df

            records.append({
                "setup": label,
                "kind": kind,
                "seed": seed,
                "flag_nothing_loss": float(np.nansum(amt_te[y_te == 1])),
                "default_050_cost": float(test_cost_df.loc[def_idx, "total_cost"]),
                "oof_threshold": float(test_cost_df.loc[oof_idx, "threshold"]),
                "oof_test_cost": float(test_cost_df.loc[oof_idx, "total_cost"]),
                "test_min_cost": float(test_cost_df["total_cost"].min()),
            })

    return pd.DataFrame(records), seed0_curves
