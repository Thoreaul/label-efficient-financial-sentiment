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
