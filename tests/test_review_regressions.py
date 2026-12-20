"""Regression tests for bugs found in the v0.4.0 code review."""
import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ShuffleSplit, StratifiedKFold
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

import leakagelab
from leakagelab.auditor import _score_predictions
from leakagelab.metrics import bootstrap_fast, calculate_metrics


class _Rec(BaseEstimator, ClassifierMixin):
    """Logistic regression that records the size/class mix of every training set."""

    log: list = []

    def fit(self, X, y):
        _Rec.log.append((len(y), int((y == 0).sum()), int((y == 1).sum())))
        self.m_ = LogisticRegression(max_iter=300).fit(X, y)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X)


def _xy(n=500, rate=0.06, seed=7):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 10))
    y = (rng.rand(n) < rate).astype(int)
    X[y == 1, :2] += 1.2
    return X, y


def _smote_pipe(est, **kw):
    return ImbPipeline([("sc", StandardScaler()), ("s", SMOTE(k_neighbors=3, random_state=0, **kw)), ("clf", est)])


@pytest.mark.parametrize("flip", [False, True])
def test_matched_train_size_independent_of_minority_label(flip):
    X, y = _xy()
    y = 1 - y if flip else y
    _Rec.log.clear()
    leakagelab.audit(_smote_pipe(_Rec()), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), metric="roc_auc")
    honest, leaky = _Rec.log[0::2], _Rec.log[1::2]
    assert honest == leaky  # same size AND same class mix in every fold


def test_matched_train_size_with_non_default_sampling_strategy():
    X, y = _xy(n=1000, rate=0.08, seed=1)
    _Rec.log.clear()
    leakagelab.audit(_smote_pipe(_Rec(), sampling_strategy=0.5), X, y,
                     cv=StratifiedKFold(5, shuffle=True, random_state=0), metric="roc_auc")
    assert _Rec.log[0::2] == _Rec.log[1::2]


def test_score_raises_when_test_fold_misses_a_class():
    P = np.full((6, 3), 1 / 3)
    with pytest.raises(ValueError, match="undefined for this fold"):
        _score_predictions(np.array([1, 1, 1, 2, 2, 2]), P, "roc_auc", classes=np.array([0, 1, 2]))


def test_score_uses_larger_label_as_positive():
    y = np.array([1, 1, 2, 2])
    P = np.array([[.9, .1], [.8, .2], [.2, .8], [.1, .9]])
    assert _score_predictions(y, P, "roc_auc", classes=np.array([1, 2])) == pytest.approx(1.0)
    assert _score_predictions(y, P, "pr_auc", classes=np.array([1, 2])) == pytest.approx(1.0)


def test_nadeau_bengio_uses_actual_test_train_ratio():
    X, y = _xy(n=400, rate=0.3, seed=1)
    pipe = SkPipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=300))])
    r = leakagelab.audit(pipe, X, y, cv=ShuffleSplit(10, test_size=0.5, random_state=0), metric="roc_auc")
    from scipy.stats import t
    se = (r.ci_95[1] - r.ci_95[0]) / 2 / t.ppf(0.975, 9)
    assert se / r.inflation_std == pytest.approx(np.sqrt(1 / 10 + 1.0), rel=1e-3)


def test_groups_with_integer_cv_is_rejected():
    X, y = _xy(n=200, rate=0.3)
    pipe = SkPipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=300))])
    with pytest.raises(ValueError, match="group-aware"):
        leakagelab.audit(pipe, X, y, cv=3, groups=np.repeat(np.arange(40), 5))


@pytest.mark.parametrize("step", ["passthrough", None])
def test_passthrough_and_none_steps_are_supported(step):
    X, y = _xy(n=200, rate=0.3)
    pipe = SkPipeline([("p", step), ("clf", LogisticRegression(max_iter=300))])
    r = leakagelab.audit(pipe, X, y, cv=3, n_repeats=1)
    assert abs(r.inflation_mean) < 1e-9


def test_budget_metrics_tie_breaking_is_stable_and_consistent():
    y = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0] * 10)
    p = np.where(np.arange(100) < 40, 0.5, 0.0)  # 40 rows tied at the top, budget k=10 inside the tie
    a = calculate_metrics(y, p, alert_rate=0.10)
    b = bootstrap_fast(y, p, n_bootstrap=5, random_state=0, alert_rate=0.10)
    assert a["frauds_caught"] == round(b["recall_at_budget"]["point"] * y.sum())


def test_bootstrap_fast_rejects_bad_alert_rate():
    y = np.array([0, 1] * 20)
    with pytest.raises(ValueError):
        bootstrap_fast(y, np.random.rand(40), n_bootstrap=3, alert_rate=1.5)


def test_oof_cost_always_contains_primary_scenario_for_off_grid_cost():
    from leakagelab.experiments import evaluate_oof_cost_across_seeds
    rng = np.random.RandomState(0)
    n = 400
    df = pd.DataFrame({"Time": np.arange(n, dtype=float), **{f"V{i}": rng.normal(size=n) for i in range(1, 29)},
                       "Amount": rng.exponential(40, n), "Class": (np.arange(n) % 12 == 0).astype(int)})
    primary, _, _ = evaluate_oof_cost_across_seeds(
        df, seeds=[0], models=["logistic_regression"], n_splits=3, cost_per_investigation=20.0
    )
    assert not primary.empty, "primary (cost=20, fp_only) scenario missing -> CLI summary crashes"
    assert set(primary["cost_per_alert"]) == {20.0}


def test_resume_cache_key_depends_on_data():
    from leakagelab.experiments import _config_tag, _data_fingerprint
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    b = pd.DataFrame({"x": [1.0, 2.0, 4.0]})
    assert _config_tag(["logistic_regression"], 10, 0.01, data_tag=_data_fingerprint(a)) != _config_tag(["logistic_regression"], 10, 0.01, data_tag=_data_fingerprint(b))
