"""Regression metrics with vectorized bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _metrics_batched(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics for B resamples at once. ``y``, ``p``: [B, n]."""
    err = p - y
    mse = np.mean(err ** 2, axis=1)
    mae = np.mean(np.abs(err), axis=1)
    var_y = np.var(y, axis=1)
    r2 = 1.0 - mse / np.where(var_y > 0, var_y, np.nan)
    yc = y - y.mean(axis=1, keepdims=True)
    pc = p - p.mean(axis=1, keepdims=True)
    pearson = (yc * pc).sum(1) / np.sqrt((yc ** 2).sum(1) * (pc ** 2).sum(1))
    return {"mse": mse, "mae": mae, "r2": r2, "pearson": pearson}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(y_true, np.float64), np.asarray(y_pred, np.float64)
    out = {k: float(v[0]) for k, v in _metrics_batched(y[None], p[None]).items()}
    ry, rp = rankdata(y), rankdata(p)
    out["spearman"] = float(np.corrcoef(ry, rp)[0, 1])
    out["n"] = int(len(y))
    return out


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
    chunk: int = 250,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs over test posts.

    Resampling indices are drawn as a [B, n] matrix and every metric is
    evaluated for a whole chunk of resamples in one vectorized pass (no Python
    loop over resamples).
    """
    y, p = np.asarray(y_true, np.float64), np.asarray(y_pred, np.float64)
    rng = np.random.default_rng(seed)
    acc: dict[str, list[np.ndarray]] = {}
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        idx = rng.integers(0, len(y), size=(b, len(y)))
        for k, v in _metrics_batched(y[idx], p[idx]).items():
            acc.setdefault(k, []).append(v)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.nanpercentile(np.concatenate(v), lo)), float(np.nanpercentile(np.concatenate(v), hi)))
            for k, v in acc.items()}


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: str, title: str = "Held-out posts") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = regression_metrics(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.hexbin(y_true, y_pred, gridsize=40, extent=(-1, 1, -1, 1), mincnt=1, cmap="Blues", bins="log")
    ax.plot([-1, 1], [-1, 1], color="0.3", lw=1, ls="--")
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="Ensemble sentiment target", ylabel="Predicted sentiment",
           title=f"{title}\n$R^2$ = {m['r2']:.3f}, MAE = {m['mae']:.3f} (n = {m['n']:,})")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
