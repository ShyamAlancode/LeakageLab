"""Model instantiation and training interface for LeakageLab."""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

from typing import Any, Dict, Optional
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


SUPPORTED_MODELS = ["logistic_regression", "random_forest", "lightgbm"]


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

