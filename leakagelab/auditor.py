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


def _score_predictions(y_true: np.ndarray, y_prob: np.ndarray, metric: str) -> float:
    if metric == "pr_auc":
        return float(average_precision_score(y_true, y_prob))
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, y_prob))
    raise ValueError(f"Unsupported metric {metric!r}. Choose 'pr_auc' or 'roc_auc'.")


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
    has_sampler = False

    for _, step_proto in pre_steps:
        step = clone(step_proto)
        if isinstance(step, SamplerMixin):
            has_sampler = True
            X_res, y_res = step.fit_resample(X_curr, y_curr)
            X_res_arr = np.asarray(X_res)
            y_res_arr = np.asarray(y_res)
            n_before = len(y_curr)
            if (
                len(y_res_arr) < n_before
                or not np.array_equal(y_res_arr[:n_before], y_curr)
                or not np.allclose(X_res_arr[:n_before], X_curr, rtol=1e-6, atol=1e-6)
            ):
                raise ValueError(
                    f"Sampler {type(step).__name__} dropped or reordered original rows; "
                    "leakagelab.audit() supports transformers and append-style oversamplers "
                    "(e.g. SMOTE, RandomOverSampler)."
                )
            X_curr = X_res_arr
            y_curr = y_res_arr
        else:
            X_curr = np.asarray(step.fit_transform(X_curr, y_curr))

    if has_sampler and len(y_curr) > n_orig:
        synth_idx = np.arange(n_orig, len(y_curr))
        if match_train_size:
            y_tr_orig = y_arr[idx_train]
            # Approximate balanced target count if SMOTE-like oversampling was used
            target_synth = max(0, int((y_tr_orig == 0).sum() - (y_tr_orig == 1).sum()))
            if target_synth < len(synth_idx):
                rng = np.random.default_rng(random_state)
                synth_idx = rng.choice(synth_idx, size=target_synth, replace=False)
        train_idx = np.concatenate([idx_train, synth_idx])
    else:
        train_idx = idx_train

    est = clone(estimator_proto)
    est.fit(X_curr[train_idx], y_curr[train_idx])
    return est.predict_proba(X_curr[idx_test])[:, 1]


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
        p_honest = honest_pipe.predict_proba(X_arr[idx_te])[:, 1]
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
