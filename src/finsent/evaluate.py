"""Metrics, thresholds and (paired) bootstrap inference, vectorized over resamples."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


# --------------------------------------------------------------------------- #
# Classification against self-reported stance
# --------------------------------------------------------------------------- #
def _auc_rows(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """ROC AUC for each row of ``y``/``s`` ([B, n]) via the Mann-Whitney rank statistic (ties averaged)."""
    r = rankdata(s, axis=1)
    n_pos = y.sum(axis=1)
    n_neg = y.shape[1] - n_pos
    u = (r * y).sum(axis=1) - n_pos * (n_pos + 1) / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n_pos > 0) & (n_neg > 0), u / (n_pos * n_neg), np.nan)


def auc_score(y_true: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y_true, np.float64)[None]
    return float(_auc_rows(y, np.asarray(score, np.float64)[None])[0])


def _macro_f1(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Macro-F1 over both classes; ``pred`` may be [T, n] for T thresholds at once."""
    tp = (pred * y).sum(-1)
    fp = (pred * (1 - y)).sum(-1)
    fn = ((1 - pred) * y).sum(-1)
    tn = ((1 - pred) * (1 - y)).sum(-1)
    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return 0.5 * (f1_pos + f1_neg)


def choose_threshold(y_val: np.ndarray, s_val: np.ndarray, n_grid: int = 199) -> float:
    """Threshold maximizing macro-F1 on validation posts (all candidates scored in one pass)."""
    grid = np.unique(np.quantile(s_val, np.linspace(0.005, 0.995, n_grid)))
    pred = (s_val[None, :] >= grid[:, None]).astype(np.float64)
    return float(grid[int(np.argmax(_macro_f1(y_val.astype(np.float64), pred)))])


def classification_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y, np.float64)
    pred = (np.asarray(s) >= threshold).astype(np.float64)
    tpr = (pred * y).sum() / max(y.sum(), 1)
    tnr = ((1 - pred) * (1 - y)).sum() / max((1 - y).sum(), 1)
    return {
        "auc": auc_score(y, s),
        "macro_f1": float(_macro_f1(y, pred)),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "threshold": float(threshold),
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
    }


def bootstrap_metric_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                        seed: int = 0, chunk: int = 200) -> tuple[float, float]:
    """Percentile CI for AUC; resamples are processed as [chunk, n] matrices."""
    y, s = np.asarray(y, np.float64), np.asarray(s, np.float64)
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, len(y), size=(min(chunk, n_boot - start), len(y)))
        vals.append(_auc_rows(y[idx], s[idx]))
    v = np.concatenate(vals)
    return float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2)))


def paired_bootstrap(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int = 2000,
                     alpha: float = 0.05, seed: int = 0, chunk: int = 200) -> dict[str, float]:
    """AUC(a) - AUC(b) on the same posts: point estimate, percentile CI, two-sided bootstrap p-value.

    Both models are evaluated on identical resamples, so the comparison
    accounts for their correlation.
    """
    y, a, b = (np.asarray(x, np.float64) for x in (y, s_a, s_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, len(y), size=(min(chunk, n_boot - start), len(y)))
        diffs.append(_auc_rows(y[idx], a[idx]) - _auc_rows(y[idx], b[idx]))
    d = np.concatenate(diffs)
    d = d[np.isfinite(d)]
    est = auc_score(y, a) - auc_score(y, b)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff_auc": est, "ci_low": float(np.percentile(d, 100 * alpha / 2)),
            "ci_high": float(np.percentile(d, 100 * (1 - alpha / 2))), "p_value": float(min(1.0, p))}


# --------------------------------------------------------------------------- #
# Agreement with the (continuous) teacher-ensemble target
# --------------------------------------------------------------------------- #
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(y_true, np.float64), np.asarray(y_pred, np.float64)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    mse = float(np.mean((p - y) ** 2))
    var = float(np.var(y))
    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(p - y))),
        "r2": 1.0 - mse / var if var > 0 else float("nan"),
        "pearson": float(np.corrcoef(y, p)[0, 1]),
        "spearman": float(np.corrcoef(rankdata(y), rankdata(p))[0, 1]),
        "n": int(len(y)),
    }


# --------------------------------------------------------------------------- #
# Clustered (author-level) bootstrap over posts and seeds
# --------------------------------------------------------------------------- #
def weighted_auc_rows(y: np.ndarray, s: np.ndarray, W: np.ndarray) -> np.ndarray:
    """AUC of one score vector under many weightings of the posts.

    ``y`` [n] in {0, 1}, ``s`` [n], ``W`` [B, n] non-negative weights (e.g. how often each post's
    cluster was drawn). Ties count one half. Equals the unweighted Mann-Whitney AUC when all
    weights are 1.
    """
    y = np.asarray(y, np.float64)
    s = np.asarray(s, np.float64)
    order = np.argsort(s, kind="stable")
    ss, ys = s[order], y[order]
    Ws = np.asarray(W, np.float64)[:, order]
    neg_w = Ws * (1.0 - ys)
    cum = np.concatenate([np.zeros((Ws.shape[0], 1)), np.cumsum(neg_w, axis=1)], axis=1)
    left = np.searchsorted(ss, ss, side="left")
    right = np.searchsorted(ss, ss, side="right")
    below = cum[:, left]
    equal = cum[:, right] - cum[:, left]
    pos_w = Ws * ys
    num = (pos_w * (below + 0.5 * equal)).sum(axis=1)
    wp, wn = pos_w.sum(axis=1), neg_w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((wp > 0) & (wn > 0), num / (wp * wn), np.nan)


def cluster_weights(clusters: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """[n_boot, n] post weights: each cluster's multiplicity in a resample of the clusters."""
    codes, inv = np.unique(np.asarray(clusters), return_inverse=True)
    counts = rng.multinomial(len(codes), np.full(len(codes), 1.0 / len(codes)), size=n_boot)
    return counts[:, inv].astype(np.float64)


def _seed_auc_matrix(y, S, W, chunk=250):
    """[n_boot, n_seeds] AUC of every seed's scores under every resample weighting."""
    out = np.empty((W.shape[0], S.shape[0]))
    for k in range(S.shape[0]):
        for a in range(0, W.shape[0], chunk):
            out[a:a + chunk, k] = weighted_auc_rows(y, S[k], W[a:a + chunk])
    return out


def clustered_comparison(y: np.ndarray, clusters: np.ndarray, A: dict, B: dict, n_boot: int = 2000,
                         seed: int = 0) -> dict[str, float]:
    """Mean-over-seeds AUC of A minus that of B, with a two-level bootstrap.

    ``A`` / ``B`` map seed -> score vector on the same posts. The estimand is the expected AUC of a
    *single* run (seed-averaged AUC, not the AUC of seed-averaged scores: at a label budget every
    seed draws different labels, so averaging scores would pool several budgets' worth of labels).
    Each resample draws authors (clusters) with replacement and, independently, seeds with
    replacement -- the same seed draws for A and B when both were run on the same seeds (paired
    label subsets), separate draws otherwise.

    Returns the point estimate, 95 % and 90 % percentile intervals and a two-sided bootstrap p-value.
    """
    y = np.asarray(y, np.float64)
    rng = np.random.default_rng(seed)
    ka, kb = sorted(A), sorted(B)
    SA = np.stack([np.asarray(A[k], np.float64) for k in ka])
    SB = np.stack([np.asarray(B[k], np.float64) for k in kb])
    W = cluster_weights(clusters, n_boot, rng)
    MA, MB = _seed_auc_matrix(y, SA, W), _seed_auc_matrix(y, SB, W)
    paired = ka == kb
    da = rng.integers(0, len(ka), size=(n_boot, len(ka)))
    db = da if paired else rng.integers(0, len(kb), size=(n_boot, len(kb)))
    rows = np.arange(n_boot)[:, None]
    d = np.nanmean(MA[rows, da], axis=1) - np.nanmean(MB[rows, db], axis=1)
    d = d[np.isfinite(d)]
    ones = np.ones((1, len(y)))
    est = float(np.mean([weighted_auc_rows(y, s, ones)[0] for s in SA])
                - np.mean([weighted_auc_rows(y, s, ones)[0] for s in SB]))
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff_auc": est, "ci95_low": float(np.percentile(d, 2.5)), "ci95_high": float(np.percentile(d, 97.5)),
            "ci90_low": float(np.percentile(d, 5)), "ci90_high": float(np.percentile(d, 95)),
            "p_value": float(min(1.0, p)), "paired_seeds": bool(paired), "n_seeds_a": len(ka),
            "n_seeds_b": len(kb), "n_clusters": int(len(np.unique(clusters)))}


def clustered_auc_ci(y: np.ndarray, clusters: np.ndarray, S: dict, n_boot: int = 2000,
                     seed: int = 0) -> tuple[float, float, float]:
    """Mean-over-seeds AUC and its two-level bootstrap 95 % interval."""
    rng = np.random.default_rng(seed)
    ks = sorted(S)
    M = _seed_auc_matrix(np.asarray(y, np.float64), np.stack([np.asarray(S[k], np.float64) for k in ks]),
                         cluster_weights(clusters, n_boot, rng))
    draw = rng.integers(0, len(ks), size=(n_boot, len(ks)))
    v = np.nanmean(M[np.arange(n_boot)[:, None], draw], axis=1)
    est = float(np.mean([auc_score(y, S[k]) for k in ks]))
    return est, float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(pvalues, np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def verdict(diff: float, p_holm: float, ci90: tuple[float, float], delta: float, alpha: float = 0.05) -> str:
    """supported / contradicted (significant, Holm-adjusted) / not supported (equivalence: the 90 %
    interval lies inside (-delta, +delta), i.e. TOST at 5 %) / inconclusive."""
    if p_holm < alpha:
        return "supported" if diff > 0 else "contradicted"
    if -delta < ci90[0] and ci90[1] < delta:
        return "not supported (equivalent)"
    return "inconclusive"
