"""Experiment runner for LeakageLab audit.

Setups
------
A  — Leakage trap: SMOTE + scaler fit on full data before split.
A' — Same contaminated train, but evaluate ONLY on original (non-synthetic)
     test rows. Isolates the leakage effect from the prevalence change.
B  — Honest: split first, scaler fit on train only, SMOTE in train only.
C  — Time-ordered: chronological split, scaler fit on train only, SMOTE in train.
"""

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
    load_creditcard_data,
    split_random_with_scaler,
    split_temporal_with_scaler,
)
from .metrics import bootstrap_fast, calculate_metrics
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


def _run_seed_a(
    df: pd.DataFrame,
    seed: int,
    models: List[str],
    n_bootstrap: int,
    alert_rate: float,
    do_bootstrap: bool,
    partial_dir: Optional[Path],
    resume: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[Dict], Optional[Dict]]:
    """Run Setup A and Setup A' for one seed (sharing the leaked split and model fits)."""
    a_csv = ap_csv = a_npz = ap_npz = None
    if partial_dir is not None:
        partial_dir = Path(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)
        a_csv = partial_dir / f"a_seed{seed}.csv"
        ap_csv = partial_dir / f"ap_seed{seed}.csv"
        a_npz = partial_dir / f"a_seed{seed}_preds.npz"
        ap_npz = partial_dir / f"ap_seed{seed}_preds.npz"

    if resume and a_csv is not None and a_csv.exists() and ap_csv.exists():
        if not do_bootstrap or (a_npz.exists() and ap_npz.exists()):
            print(f"  [resume] A/A' seed={seed}: loaded checkpoint", flush=True)
            res_a = pd.read_csv(a_csv)
            res_ap = pd.read_csv(ap_csv)
            preds_a = preds_ap = None
            if do_bootstrap:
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

    splits = create_leaked_dataset(df, test_size=0.2, random_state=seed)
    X_tr = splits["X_train"].to_numpy()
    y_tr = splits["y_train"].to_numpy()
    X_te = splits["X_test"].to_numpy()
    y_te = splits["y_test"].to_numpy()
    amounts_te = splits["amount_test"].to_numpy()
    mask = splits["original_test_mask"]

    rows_a, rows_ap, preds_a, preds_ap = [], [], {}, {}
    for m in models:
        row_a, p_a = _run_one(
            m, X_tr, y_tr, X_te, y_te, amounts_te,
            "A: Leakage Trap (SMOTE Before Split)",
            seed=seed, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
            do_bootstrap=do_bootstrap,
        )
        rows_a.append(row_a)
        preds_a[m] = p_a

        y_o, p_o, a_o = p_a["y_true"][mask], p_a["y_prob"][mask], p_a["amounts"][mask]
        base_o = calculate_metrics(y_o, p_o, alert_rate=alert_rate)
        boot_o = None
        if do_bootstrap:
            boot_o = bootstrap_fast(
                y_o, p_o, n_bootstrap=n_bootstrap,
                random_state=seed, alert_rate=alert_rate,
            )
        rows_ap.append(_result_row(
            "A': Leakage Trap (Original Test Rows Only)",
            m, seed, base_o, boot_o, len(y_o),
        ))
        preds_ap[m] = {"y_true": y_o, "y_prob": p_o, "amounts": a_o}

    df_a = pd.DataFrame(rows_a)
    df_ap = pd.DataFrame(rows_ap)
    if a_csv is not None:
        df_a.to_csv(a_csv, index=False)
        df_ap.to_csv(ap_csv, index=False)
        if do_bootstrap:
            np.savez_compressed(
                a_npz, **{f"{m}__{k}": v for m, p in preds_a.items() for k, v in p.items()}
            )
            np.savez_compressed(
                ap_npz, **{f"{m}__{k}": v for m, p in preds_ap.items() for k, v in p.items()}
            )
    return df_a, df_ap, (preds_a if do_bootstrap else None), (preds_ap if do_bootstrap else None)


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


def run_experiment_setup_a(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    random_state: int = 42,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
) -> Dict[str, Any]:
    """Setup A (single-seed convenience wrapper): SMOTE + scaler fit on full data before split."""
    splits = create_leaked_dataset(df, test_size=0.2, random_state=random_state)
    X_tr = splits["X_train"].to_numpy()
    y_tr = splits["y_train"].to_numpy()
    X_te = splits["X_test"].to_numpy()
    y_te = splits["y_test"].to_numpy()
    amounts_te = splits["amount_test"].to_numpy()  # NaN for synthetic rows

    rows_preds = [
        _run_one(
            m, X_tr, y_tr, X_te, y_te, amounts_te,
            "A: Leakage Trap (SMOTE Before Split)",
            seed=random_state, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        )
        for m in models
    ]
    results, predictions = _collect(rows_preds, models)
    return {"results": results, "predictions": predictions, "splits": splits}


def run_experiment_setup_a_prime(
    df: pd.DataFrame,
    models: List[str] = SUPPORTED_MODELS,
    random_state: int = 42,
    n_bootstrap: int = 200,
    alert_rate: float = 0.005,
    setup_a_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Setup A': same contaminated training as A, evaluated ONLY on the original
    (non-synthetic) test rows, so test prevalence is the real ~0.17%.

    Pass `setup_a_result` to reuse A's trained-model predictions (no retraining).
    """
    label = "A': Leakage Trap (Original Test Rows Only)"

    if setup_a_result is not None:
        splits = setup_a_result["splits"]
        mask = splits["original_test_mask"]
        results, predictions = [], {}
        for m in models:
            pred = setup_a_result["predictions"][m]
            y_o, p_o, a_o = pred["y_true"][mask], pred["y_prob"][mask], pred["amounts"][mask]
            base = calculate_metrics(y_o, p_o, alert_rate=alert_rate)
            boot = bootstrap_fast(
                y_o, p_o, n_bootstrap=n_bootstrap,
                random_state=random_state, alert_rate=alert_rate,
            )
            results.append(_result_row(label, m, random_state, base, boot, len(y_o)))
            predictions[m] = {"y_true": y_o, "y_prob": p_o, "amounts": a_o}
        return {"results": pd.DataFrame(results), "predictions": predictions, "splits": splits}

    splits = create_leaked_dataset(df, test_size=0.2, random_state=random_state)
    mask = splits["original_test_mask"]
    X_te = splits["X_test"].to_numpy()[mask]
    y_te = splits["y_test"].to_numpy()[mask]
    a_te = splits["amount_test"].to_numpy()[mask]
    X_tr = splits["X_train"].to_numpy()
    y_tr = splits["y_train"].to_numpy()

    rows_preds = [
        _run_one(
            m, X_tr, y_tr, X_te, y_te, a_te, label,
            seed=random_state, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        )
        for m in models
    ]
    results, predictions = _collect(rows_preds, models)
    return {"results": results, "predictions": predictions, "splits": splits}


# --------------------------------------------------------------------------
# B and C: one task per seed, optionally parallel, with per-seed checkpoints
# --------------------------------------------------------------------------

_B_LABEL = "B: Honest Split-First (SMOTE in Train Only)"
_C_LABEL = "C: Time-Ordered Split (Out-of-Time Test)"


def _run_seed(
    kind: str,                     # "b" (random split) or "c" (time-ordered)
    df: pd.DataFrame,
    seed: int,
    models: List[str],
    n_bootstrap: int,
    alert_rate: float,
    train_frac: float,
    do_bootstrap: bool,
    partial_dir: Optional[Path],
    resume: bool,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Dict[str, np.ndarray]]]]:
    """Run all models for one seed of Setup B or C.

    Checkpoints: results go to <partial_dir>/<kind>_seed<seed>.csv, and (only when
    do_bootstrap is True, i.e. the primary seed) predictions to ..._preds.npz.
    With resume=True an existing checkpoint is loaded instead of recomputed.
    """
    csv_path = npz_path = None
    if partial_dir is not None:
        partial_dir = Path(partial_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)
        csv_path = partial_dir / f"{kind}_seed{seed}.csv"
        npz_path = partial_dir / f"{kind}_seed{seed}_preds.npz"

    if resume and csv_path is not None and csv_path.exists():
        if not do_bootstrap or npz_path.exists():
            print(f"  [resume] {kind.upper()} seed={seed}: loaded checkpoint", flush=True)
            rows = pd.read_csv(csv_path)
            preds = None
            if do_bootstrap:
                z = np.load(npz_path)
                preds = {
                    m: {"y_true": z[f"{m}__y_true"], "y_prob": z[f"{m}__y_prob"],
                        "amounts": z[f"{m}__amounts"]}
                    for m in models
                }
            return rows, preds

    if kind == "b":
        splits = split_random_with_scaler(df, test_size=0.2, random_state=seed)
        label = _B_LABEL
    else:
        splits = split_temporal_with_scaler(df, train_frac=train_frac)
        label = _C_LABEL

    # SMOTE only on the training part, seeded per run
    X_res, y_res = SMOTE(random_state=seed).fit_resample(splits["X_train"], splits["y_train"])
    y_res = y_res.to_numpy() if hasattr(y_res, "to_numpy") else np.asarray(y_res)
    X_te = splits["X_test"].to_numpy()
    y_te = splits["y_test"].to_numpy()
    a_te = splits["amount_test"].to_numpy()

    rows, preds = [], {}
    for m in models:
        row, p = _run_one(
            m, X_res, y_res, X_te, y_te, a_te, label,
            seed=seed, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
            do_bootstrap=do_bootstrap,
        )
        rows.append(row)
        preds[m] = p

    rows_df = pd.DataFrame(rows)
    if csv_path is not None:
        rows_df.to_csv(csv_path, index=False)
        if do_bootstrap:
            np.savez_compressed(
                npz_path,
                **{f"{m}__{k}": v for m, p in preds.items() for k, v in p.items()},
            )
    return rows_df, (preds if do_bootstrap else None)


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
    """Run Setup B or C over all seeds. Only seeds[0] is bootstrapped.

    The bootstrap CI measures test-set sampling noise (one test set, seeds[0]).
    Variation across seeds measures training/split noise; it is reported as
    mean +/- std of the point estimates, not as a CI.
    """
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
    """Setup C: chronological split. Seeds only change SMOTE and model randomness."""
    return _run_seeds("c", df, models, seeds or [42], n_bootstrap, alert_rate,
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

    print("[1/5] Computing all-genuine baseline...", flush=True)
    baseline_rows = _all_genuine_baseline(df, alert_rate=alert_rate, random_state=primary_seed)

    print(f"[2/5] Running Setup A & A': Leakage Trap (seeds={seeds}, n_jobs={n_jobs})...", flush=True)
    res_a, res_ap = run_experiment_setup_a_and_a_prime(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume,
    )
    print("[3/5] Setup A' complete (reused A's model fits on original test rows).", flush=True)

    print(f"[4/5] Running Setup B: Honest Split-First (seeds={seeds}, n_jobs={n_jobs})...", flush=True)
    res_b = run_experiment_setup_b(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume,
    )

    print(f"[5/5] Running Setup C: Time-Ordered Split (seeds={seeds}, n_jobs={n_jobs})...", flush=True)
    res_c = run_experiment_setup_c(
        df, models=models, seeds=seeds, n_bootstrap=n_bootstrap, alert_rate=alert_rate,
        n_jobs=n_jobs, partial_dir=partial_dir, resume=resume,
    )

    all_results = pd.concat(
        [pd.DataFrame(baseline_rows), res_a["results"], res_ap["results"],
         res_b["results"], res_c["results"]],
        ignore_index=True,
    )
    return {
        "summary_table": all_results,
        "baseline": baseline_rows,
        "setup_a": res_a,
        "setup_ap": res_ap,
        "setup_b": res_b,
        "setup_c": res_c,
    }


def select_cost_threshold_on_validation(
    df: pd.DataFrame,
    setup_kind: str,
    model_name: str = "lightgbm",
    seed: int = 42,
    val_frac: float = 0.25,
    cost_per_investigation: float = 15.0,
) -> float:
    """Pick the cost-minimizing probability threshold on a validation slice of TRAIN only.

    Prevents selection leakage (picking the threshold on the test set).
    """
    from sklearn.model_selection import train_test_split
    from .metrics import financial_threshold_analysis

    if setup_kind == "b":
        splits = split_random_with_scaler(df, test_size=0.2, random_state=seed)
        X_tr, y_tr, amt_tr = splits["X_train"], splits["y_train"], splits["amount_train"]
        idx_fit, idx_val = train_test_split(
            np.arange(len(y_tr)), test_size=val_frac, stratify=y_tr, random_state=seed
        )
    else:
        splits = split_temporal_with_scaler(df, train_frac=0.8)
        X_tr, y_tr, amt_tr = splits["X_train"], splits["y_train"], splits["amount_train"]
        n_fit = int(len(y_tr) * (1.0 - val_frac))
        idx_fit = np.arange(n_fit)
        idx_val = np.arange(n_fit, len(y_tr))

    X_fit, y_fit = X_tr.iloc[idx_fit].to_numpy(), y_tr.iloc[idx_fit].to_numpy()
    X_val, y_val = X_tr.iloc[idx_val].to_numpy(), y_tr.iloc[idx_val].to_numpy()
    amt_val = amt_tr.iloc[idx_val].to_numpy()

    X_fit_res, y_fit_res = SMOTE(random_state=seed).fit_resample(X_fit, y_fit)
    model = get_model(model_name, random_state=seed)
    model.fit(
        np.ascontiguousarray(X_fit_res, dtype=np.float32),
        np.ascontiguousarray(y_fit_res, dtype=np.float32),
    )
    y_prob_val = model.predict_proba(np.ascontiguousarray(X_val, dtype=np.float32))[:, 1]
    val_cost_df = financial_threshold_analysis(
        y_val, y_prob_val, amt_val, cost_per_investigation=cost_per_investigation
    )
    return float(val_cost_df.loc[val_cost_df["total_cost"].idxmin(), "threshold"])
