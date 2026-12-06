import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from finsent.evaluate import (auc_score, bootstrap_metric_ci, choose_threshold, classification_metrics,
                              paired_bootstrap, regression_metrics)


def _data(n=800, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.75).astype(int)
    s = y + rng.normal(scale=1.0, size=n)
    return y, s


def test_auc_matches_sklearn_including_ties():
    y, s = _data()
    assert abs(auc_score(y, s) - roc_auc_score(y, s)) < 1e-12
    s_t = np.round(s, 1)
    assert abs(auc_score(y, s_t) - roc_auc_score(y, s_t)) < 1e-12


def test_threshold_maximizes_macro_f1_over_grid():
    y, s = _data()
    thr = choose_threshold(y, s)
    best = max(f1_score(y, (s >= t).astype(int), average="macro")
               for t in np.unique(np.quantile(s, np.linspace(0.005, 0.995, 199))))
    m = classification_metrics(y, s, thr)
    assert abs(m["macro_f1"] - best) < 1e-12
    assert abs(m["macro_f1"] - f1_score(y, (s >= thr).astype(int), average="macro")) < 1e-12


def test_bootstrap_ci_brackets_estimate():
    y, s = _data()
    lo, hi = bootstrap_metric_ci(y, s, n_boot=400)
    assert lo < auc_score(y, s) < hi


def test_paired_bootstrap_detects_better_model_and_not_identical():
    y, s = _data()
    rng = np.random.default_rng(1)
    worse = s + rng.normal(scale=2.0, size=len(s))
    r = paired_bootstrap(y, s, worse, n_boot=500)
    assert r["diff_auc"] > 0 and r["ci_low"] > 0 and r["p_value"] < 0.05
    same = paired_bootstrap(y, s, s.copy(), n_boot=200)
    assert same["diff_auc"] == 0


def test_regression_metrics_ignore_nan():
    y = np.array([0.1, 0.5, np.nan, -0.3])
    p = np.array([0.2, 0.4, 0.0, -0.2])
    m = regression_metrics(y, p)
    assert m["n"] == 3 and m["mse"] > 0
