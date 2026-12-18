"""Pipeline-agnostic leakage auditor: `leakagelab.audit(pipeline, X, y)`.

Compares an honest pipeline (all preprocessing and resampling fit strictly
inside each training fold) against a pre-split leaked version evaluated on the
exact same original test rows (row-identical A' protocol).
"""

from dataclasses import dataclass, field
from math import sqrt
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from imblearn.base import SamplerMixin
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold


def _t_critical(df: int) -> float:
    """Exact two-sided 95% Student-t critical value."""
    return float(student_t.ppf(0.975, df=max(1, df)))


@dataclass
class AuditReport:
    """Structured result returned by `leakagelab.audit(pipeline, X, y)`."""

    metric: str
    cv: int
    n_repeats: int
    honest_mean: float
    honest_std: float
    leaky_mean: float
    leaky_std: float
    inflation_mean: float
    inflation_std: float
    ci_95: Tuple[float, float]
    duplicate_rows: int
    duplicate_warning: bool
    leakage_detected: bool
    fold_scores: pd.DataFrame = field(repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "cv": self.cv,
            "n_repeats": self.n_repeats,
            "honest_mean": self.honest_mean,
            "honest_std": self.honest_std,
            "leaky_mean": self.leaky_mean,
            "leaky_std": self.leaky_std,
            "inflation_mean": self.inflation_mean,
            "inflation_std": self.inflation_std,
            "ci_95": self.ci_95,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_warning": self.duplicate_warning,
            "leakage_detected": self.leakage_detected,
        }

    def summary(self) -> str:
        lo, hi = self.ci_95
        status = "LEAKAGE DETECTED" if self.leakage_detected else "NO SIGNIFICANT LEAKAGE"
        lines = [
            f"LeakageLab Audit ({self.metric.upper()}, {self.cv}x{self.n_repeats} CV) — {status}",
            f"  Honest CV score : {self.honest_mean:.4f} ± {self.honest_std:.4f}",
            f"  Leaked (A') score: {self.leaky_mean:.4f} ± {self.leaky_std:.4f}",
            f"  Inflation (A'-B): {self.inflation_mean:+.4f} ± {self.inflation_std:.4f} "
            f"(Nadeau-Bengio 95% CI [{lo:+.4f}, {hi:+.4f}])",
        ]
        if self.duplicate_rows > 0:
            lines.append(
                f"  Warning         : {self.duplicate_rows} exact duplicate rows in X "
                "(can leak across train/test folds)."
            )
        return "\n".join(lines)


def _score_predictions(y_true: np.ndarray, y_prob_matrix: np.ndarray, metric: str) -> float:
    n_classes = len(np.unique(y_true))
    if n_classes <= 2:
        y_prob = y_prob_matrix[:, 1] if y_prob_matrix.ndim == 2 else y_prob_matrix
        if metric == "pr_auc":
            return float(average_precision_score(y_true, y_prob))
        if metric == "roc_auc":
            return float(roc_auc_score(y_true, y_prob))
    else:
        if metric == "pr_auc":
            return float(average_precision_score(y_true, y_prob_matrix, average="macro"))
        if metric == "roc_auc":
            return float(roc_auc_score(y_true, y_prob_matrix, multi_class="ovr", average="macro"))
    raise ValueError(f"Unsupported metric {metric!r}. Choose 'pr_auc' or 'roc_auc'.")


def _update_row_origin_after_resample(
    step: Any,
    X_curr: np.ndarray,
    y_curr: np.ndarray,
    X_res_arr: np.ndarray,
    y_res_arr: np.ndarray,
    row_origin: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Track original row indices across append-style or dropping/reordering samplers.

    Returns (new_row_origin, is_append_only) where synthetic rows are tagged -1.
    """
    n_before = len(y_curr)
    is_append = (
        len(y_res_arr) >= n_before
        and np.array_equal(y_res_arr[:n_before], y_curr)
        and np.allclose(X_res_arr[:n_before], X_curr, rtol=1e-6, atol=1e-6)
    )
    if is_append:
        new_origin = np.full(len(y_res_arr), -1, dtype=int)
        new_origin[:n_before] = row_origin
        return new_origin, True

    if hasattr(step, "sample_indices_"):
        kept = np.asarray(step.sample_indices_, dtype=int)
        return row_origin[kept], False

    for sub_attr in ("enn_", "tomek_"):
        sub = getattr(step, sub_attr, None)
        if sub is not None and hasattr(sub, "sample_indices_"):
            kept = np.asarray(sub.sample_indices_, dtype=int)
            new_origin = np.full(len(kept), -1, dtype=int)
            orig_mask = kept < n_before
            new_origin[orig_mask] = row_origin[kept[orig_mask]]
            return new_origin, False

    # Generic fallback: match rounded feature+label tuples against original rows
    orig_positions = np.where(row_origin >= 0)[0]
    lookup: Dict[tuple, int] = {}
    for pos in orig_positions:
        key = (int(y_curr[pos]), *np.round(X_curr[pos], 6).tolist())
        lookup.setdefault(key, int(row_origin[pos]))

    new_origin = np.full(len(y_res_arr), -1, dtype=int)
    for i in range(len(y_res_arr)):
        key = (int(y_res_arr[i]), *np.round(X_res_arr[i], 6).tolist())
        if key in lookup:
            new_origin[i] = lookup[key]
    return new_origin, False


def _run_pre_split_leaky_fold(
    pipeline: Any,
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    idx_train: np.ndarray,
    idx_test: np.ndarray,
    match_train_size: bool,
    random_state: int,
) -> np.ndarray:
    """Fit all preprocessing/resampling steps on full (X, y), then train estimator
    on idx_train (+ matched synthetic rows) and predict on idx_test."""
    steps = list(pipeline.steps)
    pre_steps = steps[:-1]
    _, estimator_proto = steps[-1]

    n_orig = len(y_arr)
    X_curr = X_arr.copy()
    y_curr = y_arr.copy()
    X_test_curr = X_arr[idx_test].copy()
    row_origin = np.arange(n_orig, dtype=int)
    has_sampler = False

    for _, step_proto in pre_steps:
        step = clone(step_proto)
        if isinstance(step, SamplerMixin):
            has_sampler = True
            X_res, y_res = step.fit_resample(X_curr, y_curr)
            X_res_arr = np.asarray(X_res)
            y_res_arr = np.asarray(y_res)
            row_origin, _ = _update_row_origin_after_resample(
                step, X_curr, y_curr, X_res_arr, y_res_arr, row_origin
            )
            X_curr = X_res_arr
            y_curr = y_res_arr
        else:
            X_curr = np.asarray(step.fit_transform(X_curr, y_curr))
            X_test_curr = np.asarray(step.transform(X_test_curr))

    train_orig_pos = np.where(np.isin(row_origin, idx_train))[0]
    synth_pos = np.where(row_origin == -1)[0]

    if has_sampler and len(synth_pos) > 0:
        if match_train_size and len(np.unique(y_arr)) == 2:
            y_tr_orig = y_arr[idx_train]
            target_synth = max(0, int((y_tr_orig == 0).sum() - (y_tr_orig == 1).sum()))
            if target_synth < len(synth_pos):
                rng = np.random.default_rng(random_state)
                synth_pos = rng.choice(synth_pos, size=target_synth, replace=False)
        train_idx = np.concatenate([train_orig_pos, synth_pos])
    else:
        train_idx = train_orig_pos

    est = clone(estimator_proto)
    est.fit(X_curr[train_idx], y_curr[train_idx])
    return est.predict_proba(X_test_curr)


def audit(
    pipeline: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    cv: Union[int, Any] = 5,
    n_repeats: int = 2,
    metric: str = "pr_auc",
    match_train_size: bool = True,
    random_state: int = 42,
    groups: Optional[Union[pd.Series, np.ndarray]] = None,
) -> AuditReport:
    """Audit any scikit-learn or imbalanced-learn pipeline for pre-split leakage.

    Parameters
    ----------
    pipeline : sklearn/imblearn Pipeline
        Pipeline whose final step supports `predict_proba`.
    X : array-like or DataFrame of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Binary target labels (0/1).
    cv : int or cross-validation splitter, default=5
        Number of stratified folds per repeat, or any sklearn-compatible CV
        splitter object implementing ``split(X, y[, groups])``.
    n_repeats : int, default=2
        Number of repeats for ``RepeatedStratifiedKFold`` when ``cv`` is an int.
    metric : {'pr_auc', 'roc_auc'}, default='pr_auc'
        Evaluation metric.
    match_train_size : bool, default=True
        Match leaked synthetic sample count to honest training fold size.
    random_state : int, default=42
        Random state for CV splitter and synthetic subsampling.
    groups : array-like of shape (n_samples,), optional
        Group labels forwarded to ``cv.split(X, y, groups)`` for group splitters.
    """
    if not hasattr(pipeline, "steps") or len(pipeline.steps) < 1:
        raise ValueError("`pipeline` must be a sklearn or imblearn Pipeline with at least 1 step.")

    X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
    n_dups = int(X_df.duplicated().sum())
    X_arr = np.asarray(X_df, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    groups_arr = np.asarray(groups) if groups is not None else None

    if isinstance(cv, int) and not isinstance(cv, bool):
        splitter = RepeatedStratifiedKFold(n_splits=cv, n_repeats=n_repeats, random_state=random_state)
        splits_list = list(splitter.split(X_arr, y_arr))
        n_splits_cv = cv
        repeats_report = n_repeats
    elif callable(getattr(cv, "split", None)) and not isinstance(cv, (str, bytes)):
        splits_list = list(
            cv.split(X_arr, y_arr, groups_arr) if groups_arr is not None else cv.split(X_arr, y_arr)
        )
        if hasattr(cv, "n_splits"):
            n_splits_cv = int(cv.n_splits)
        elif hasattr(cv, "cvargs") and "n_splits" in cv.cvargs:
            n_splits_cv = int(cv.cvargs["n_splits"])
        else:
            n_splits_cv = max(2, len(splits_list))
        repeats_report = int(getattr(cv, "n_repeats", 1))
    else:
        raise ValueError("`cv` must be an int or an object implementing `.split(X, y)`.")

    records: List[Dict[str, float]] = []

    for fold_id, (idx_tr, idx_te) in enumerate(splits_list):
        # Honest: full pipeline fit strictly inside training fold
        honest_pipe = clone(pipeline)
        honest_pipe.fit(X_arr[idx_tr], y_arr[idx_tr])
        p_honest = honest_pipe.predict_proba(X_arr[idx_te])
        s_honest = _score_predictions(y_arr[idx_te], p_honest, metric)

        # Leaked (row-identical A'): pre-estimator steps fit on full (X, y)
        p_leaky = _run_pre_split_leaky_fold(
            pipeline, X_arr, y_arr, idx_tr, idx_te,
            match_train_size=match_train_size, random_state=random_state + fold_id,
        )
        s_leaky = _score_predictions(y_arr[idx_te], p_leaky, metric)

        records.append({
            "fold": fold_id,
            "honest_score": s_honest,
            "leaky_score": s_leaky,
            "inflation": s_leaky - s_honest,
        })

    fold_df = pd.DataFrame(records)
    diffs = fold_df["inflation"].to_numpy()
    n_folds = len(diffs)
    mean_inf = float(diffs.mean())
    std_inf = float(diffs.std(ddof=1)) if n_folds > 1 else 0.0
    # Nadeau-Bengio corrected SE for repeated k-fold CV
    se_nb = std_inf * sqrt(1.0 / n_folds + 1.0 / max(1, n_splits_cv - 1)) if n_folds > 1 else 0.0
    t_crit = _t_critical(max(1, n_folds - 1))
    ci_lo = mean_inf - t_crit * se_nb
    ci_hi = mean_inf + t_crit * se_nb

    return AuditReport(
        metric=metric,
        cv=n_splits_cv,
        n_repeats=repeats_report,
        honest_mean=float(fold_df["honest_score"].mean()),
        honest_std=float(fold_df["honest_score"].std(ddof=1)) if n_folds > 1 else 0.0,
        leaky_mean=float(fold_df["leaky_score"].mean()),
        leaky_std=float(fold_df["leaky_score"].std(ddof=1)) if n_folds > 1 else 0.0,
        inflation_mean=mean_inf,
        inflation_std=std_inf,
        ci_95=(ci_lo, ci_hi),
        duplicate_rows=n_dups,
        duplicate_warning=bool(n_dups > 0),
        leakage_detected=bool(ci_lo > 0),
        fold_scores=fold_df,
    )
