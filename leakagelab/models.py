"""Model instantiation and training interface for LeakageLab."""

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

from typing import Any, Dict, Optional
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split


SUPPORTED_MODELS = ["logistic_regression", "random_forest", "lightgbm"]

# Small inner-validation grid for LightGBM so imbalanced (0.17%) runs are not
# crippled by unregularized defaults (num_leaves=31, min_child_samples=20).
_LGBM_INNER_GRID = [
    {"n_estimators": 100, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "reg_lambda": 0.0},
    {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 50, "reg_lambda": 5.0},
    {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 50, "reg_lambda": 5.0},
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 100, "reg_lambda": 10.0},
]


def tune_lightgbm_on_inner_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    is_temporal: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Select LightGBM hyperparameters on a 20% inner validation slice of X_train by PR-AUC."""
    n = len(y_train)
    if n < 50 or len(np.unique(y_train)) < 2:
        return dict(_LGBM_INNER_GRID[0])

    if is_temporal:
        cut = int(n * 0.8)
        X_in_tr, y_in_tr = X_train[:cut], y_train[:cut]
        X_in_val, y_in_val = X_train[cut:], y_train[cut:]
    else:
        try:
            X_in_tr, X_in_val, y_in_tr, y_in_val = train_test_split(
                X_train, y_train, test_size=0.2, stratify=y_train, random_state=random_state
            )
        except ValueError:
            return dict(_LGBM_INNER_GRID[0])

    if len(np.unique(y_in_val)) < 2 or len(np.unique(y_in_tr)) < 2:
        return dict(_LGBM_INNER_GRID[0])

    X_in_tr = np.ascontiguousarray(X_in_tr, dtype=np.float32)
    y_in_tr = np.ascontiguousarray(y_in_tr, dtype=np.float32)
    X_in_val = np.ascontiguousarray(X_in_val, dtype=np.float32)
    y_in_val = np.asarray(y_in_val, dtype=int)

    best_score = -1.0
    best_cfg = dict(_LGBM_INNER_GRID[0])
    for cfg in _LGBM_INNER_GRID:
        m = get_model("lightgbm", random_state=random_state, **cfg)
        m.fit(X_in_tr, y_in_tr)
        prob = m.predict_proba(X_in_val)[:, 1]
        ap = float(average_precision_score(y_in_val, prob))
        if ap > best_score:
            best_score = ap
            best_cfg = dict(cfg)
    return best_cfg


def get_model(
    model_name: str,
    random_state: int = 42,
    class_weight: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Instantiate a classification model for the fraud audit."""
    name = model_name.lower()
    if name == "logistic_regression":
        params = {
            "max_iter": 1000,
            "random_state": random_state,
            "class_weight": class_weight,
            "solver": "lbfgs",
        }
        params.update(kwargs)
        return LogisticRegression(**params)

    elif name == "random_forest":
        params = {
            "n_estimators": 50,
            "max_depth": 10,
            "random_state": random_state,
            "n_jobs": 1,
            "class_weight": class_weight,
        }
        params.update(kwargs)
        return RandomForestClassifier(**params)

    elif name == "lightgbm":
        params = {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.05,
            # Default 200,000 subsamples on our ~227k-510k train sets and causes
            # artificial bin-sampling variance across seeds (e.g. C0 0.297-0.774).
            # 10,000,000 guarantees all rows are used across every setup (incl. A').
            "bin_construct_sample_cnt": 10_000_000,
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": 1,
            "class_weight": class_weight,
        }
        params.update(kwargs)
        return lgb.LGBMClassifier(**params)

    else:
        raise ValueError(
            f"Unsupported model: '{model_name}'. Choose from: {SUPPORTED_MODELS}"
        )

