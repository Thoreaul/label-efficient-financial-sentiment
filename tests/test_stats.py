"""AUC, thresholds, clustered bootstrap, Holm correction and verdicts."""

import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from finsent.stats import (
    auc_score,
    choose_threshold,
    classification_metrics,
    clustered_comparison,
    holm,
    verdict,
    weighted_auc_rows,
)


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
    best = max(
        f1_score(y, (s >= t).astype(int), average="macro")
        for t in np.unique(np.quantile(s, np.linspace(0.005, 0.995, 199)))
    )
    m = classification_metrics(y, s, thr)
    assert abs(m["macro_f1"] - best) < 1e-12
    assert abs(m["macro_f1"] - f1_score(y, (s >= thr).astype(int), average="macro")) < 1e-12


def test_weighted_auc_matches_replication_with_ties():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.7).astype(float)
    s = np.round(y + rng.normal(size=300), 1)  # many ties
    w = rng.integers(0, 4, size=300).astype(float)
    rep = np.repeat(np.arange(300), w.astype(int))
    assert weighted_auc_rows(y, s, w[None])[0] == pytest.approx(auc_score(y[rep], s[rep]))
    assert weighted_auc_rows(y, s, np.ones((1, 300)))[0] == pytest.approx(auc_score(y, s))


def test_clustered_comparison_detects_and_bounds():
    rng = np.random.default_rng(2)
    n = 2000
    cl = rng.integers(0, 300, n)
    u = rng.normal(size=300)[cl]  # author-level signal
    y = (u + rng.normal(size=n) > 0.5).astype(float)
    good = {k: u + rng.normal(size=n) * 0.5 for k in range(5)}
    bad = {k: u + rng.normal(size=n) * 2.0 for k in range(5)}
    r = clustered_comparison(y, cl, good, bad, n_boot=400)
    assert r["diff_auc"] > 0 and r["ci95_low"] > 0 and r["paired_seeds"]
    same = clustered_comparison(y, cl, good, good, n_boot=200)
    assert same["diff_auc"] == 0 and same["ci95_low"] == 0 == same["ci95_high"]


def test_holm_and_verdicts():
    adj = holm([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.2])
    assert verdict(0.02, 0.01, (0.01, 0.03), 0.01) == "supported"
    assert verdict(-0.02, 0.01, (-0.03, -0.01), 0.01) == "contradicted"
    assert verdict(0.001, 0.5, (-0.004, 0.006), 0.01) == "not supported (equivalent)"
    assert verdict(0.001, 0.5, (-0.02, 0.02), 0.01) == "inconclusive"
