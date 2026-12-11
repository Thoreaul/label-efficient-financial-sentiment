"""Baselines on the same label budgets, in-budget validation sets and seeds as the neural models
(docs/experimental_setup.md §4).

Each label-using baseline chooses its own hyperparameters per run on the in-budget validation set;
its grid is at least as large as the neural one, so any imbalance favours the baselines.
Unsupervised preprocessing (TF-IDF vocabularies, metadata scaling, teacher-score scaling) is fit on
the training-split posts, i.e. the same unlabeled pool the semi-supervised models see.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..data.schema import cat_col
from ..stats import auc_score
from ..utils import git_commit, save_json
from .context import Context, budget_split, write_predictions
from .design import baseline_names, baseline_path, budget_name, budgets, exp_cfg, final_seeds

LOGGER = logging.getLogger(__name__)


def metadata_matrix(df: pd.DataFrame, info, train_mask: np.ndarray):
    """Sparse design matrix of the metadata: standardized dense columns (train-split statistics),
    multi-hot flags, and one-hot indicators for every categorical field (missing = all zero)."""
    blocks = []
    if info.dense:
        d = df[info.dense].to_numpy(np.float64)
        mu, sd = d[train_mask].mean(0), d[train_mask].std(0)
        blocks.append(sp.csr_matrix((d - mu) / np.where(sd > 0, sd, 1.0)))
    if info.multi_hot:
        blocks.append(sp.csr_matrix(df[info.multi_hot].to_numpy(np.float64)))
    n = len(df)
    for f, k in zip(info.categorical, info.cardinalities, strict=True):
        idx = df[cat_col(f)].to_numpy()
        obs = idx > 0
        blocks.append(sp.csr_matrix((np.ones(obs.sum()), (np.flatnonzero(obs), idx[obs])), shape=(n, k)))
    return sp.hstack(blocks).tocsr()


CS = (0.1, 0.3, 1.0, 3.0, 10.0)  # inverse L2 strength, logistic regression
SVM_CS = (0.01, 0.03, 0.1, 0.3, 1.0)  # linear SVM


class Features:
    """Feature matrices for all posts, built once."""

    def __init__(self, ctx: Context):
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

        texts = ctx.df["text"]
        fit_on = texts.iloc[ctx.pool]
        tp = r"(?u)[$#@]?\b\w[\w.'-]*\b"
        w1 = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True, token_pattern=tp).fit(fit_on)
        w12 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=tp).fit(fit_on)
        ch = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True).fit(fit_on)
        W1, W12, C = w1.transform(texts), w12.transform(texts), ch.transform(texts)
        self.text = {
            "w1": W1.tocsr(),
            "w12": W12.tocsr(),
            "w1c": sp.hstack([W1, C]).tocsr(),
            "w12c": sp.hstack([W12, C]).tocsr(),
        }
        self.binary = (
            CountVectorizer(ngram_range=(1, 2), min_df=2, binary=True, token_pattern=tp)
            .fit(fit_on)
            .transform(texts)
            .astype(np.float64)
            .tocsr()
        )
        self.meta = metadata_matrix(ctx.df, ctx.info, ctx.split == "train")
        T = ctx.df[ctx.cfg["labels"]["teachers"]].to_numpy(np.float64)
        mu, sd = T[ctx.pool].mean(0), T[ctx.pool].std(0)
        self.teachers = (T - mu) / np.where(sd > 0, sd, 1.0)
        self.teachers_sp = sp.csr_matrix(self.teachers)


def _fit_lr(X, y, C, seed):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=3000, solver="liblinear", random_state=seed).fit(X, y)


def _grid(fit_score, configs, X_of, y, tr, va):
    """Fit every config on ``tr``; return (val AUC, config, model) of the best on ``va``."""
    best = (-np.inf, None, None)
    for c in configs:
        X = X_of(c)
        model = fit_score(c, X[tr], y[tr])
        auc = auc_score(y[va], _score(model, X[va]))
        if auc > best[0]:
            best = (auc, c, model)
    return best


def _score(model, X):
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


def _nb_ratio(X, y, alpha=1.0):
    p = alpha + np.asarray(X[y == 1].sum(0)).ravel()
    q = alpha + np.asarray(X[y == 0].sum(0)).ravel()
    return np.log((p / p.sum()) / (q / q.sum()))


def fit_baseline(
    ctx: Context, F: Features, name: str, tr: np.ndarray, va: np.ndarray, seed: int
) -> tuple[np.ndarray, dict]:
    """Scores for all posts and the chosen configuration."""
    y = ctx.stance.astype(np.int64)
    if name == "teacher_roberta":
        return ctx.df["roberta"].to_numpy(np.float64), {}
    if name == "teacher_finbert":
        return ctx.df["finbert"].to_numpy(np.float64), {}
    if name == "teacher_vader":
        return ctx.df["vader"].to_numpy(np.float64), {}
    if name == "ensemble_pca":
        return ctx.targets["pca"].astype(np.float64), {}
    if name == "ensemble_mean":
        return ctx.targets["mean"].astype(np.float64), {}

    lr = lambda c, X, yy: _fit_lr(X, yy, c[-1], seed)  # noqa: E731
    feats = tuple(F.text)
    if name == "tfidf_lr":
        auc, c, m = _grid(lr, [(f, C) for f in feats for C in CS], lambda c: F.text[c[0]], y, tr, va)
        return _score(m, F.text[c[0]]), {"features": c[0], "C": c[1], "val_auc": auc}
    if name == "linear_svm":
        from sklearn.svm import LinearSVC

        fit = lambda c, X, yy: LinearSVC(C=c[1], random_state=seed, max_iter=5000).fit(X, yy)  # noqa: E731
        auc, c, m = _grid(fit, [(f, C) for f in feats for C in SVM_CS], lambda c: F.text[c[0]], y, tr, va)
        return _score(m, F.text[c[0]]), {"features": c[0], "C": c[1], "val_auc": auc}
    if name == "nbsvm":
        Xnb = F.binary.multiply(_nb_ratio(F.binary[tr], y[tr])).tocsr()  # ratios from training labels only
        auc, c, m = _grid(lr, [(C,) for C in CS], lambda c: Xnb, y, tr, va)
        return _score(m, Xnb), {"C": c[0], "val_auc": auc}
    if name == "meta_lr":
        auc, c, m = _grid(lr, [(C,) for C in CS], lambda c: F.meta, y, tr, va)
        return _score(m, F.meta), {"C": c[0], "val_auc": auc}
    if name == "meta_lgbm":
        from lightgbm import LGBMClassifier

        grid = [(nl, eta, ne) for nl in (15, 63) for eta in (0.05, 0.1) for ne in (200, 500)]
        fit = lambda c, X, yy: LGBMClassifier(
            num_leaves=c[0],
            learning_rate=c[1],
            n_estimators=c[2],  # noqa: E731
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=5,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        ).fit(X, yy)
        X = F.meta.astype(np.float32)
        auc, c, m = _grid(fit, grid, lambda c: X, y, tr, va)
        return _score(m, X), {"num_leaves": c[0], "learning_rate": c[1], "n_estimators": c[2], "val_auc": auc}
    if name == "tfidf_meta_lr":
        Xs = {f: sp.hstack([F.text[f], F.meta]).tocsr() for f in feats}
        auc, c, m = _grid(lr, [(f, C) for f in feats for C in CS], lambda c: Xs[c[0]], y, tr, va)
        return _score(m, Xs[c[0]]), {"features": c[0], "C": c[1], "val_auc": auc}
    if name == "teacher_lr":
        auc, c, m = _grid(lr, [(C,) for C in CS], lambda c: F.teachers, y, tr, va)
        return _score(m, F.teachers), {"C": c[0], "val_auc": auc}
    if name == "tfidf_teacher_lr":
        Xs = {f: sp.hstack([F.text[f], F.teachers_sp]).tocsr() for f in feats}
        auc, c, m = _grid(lr, [(f, C) for f in feats for C in CS], lambda c: Xs[c[0]], y, tr, va)
        return _score(m, Xs[c[0]]), {"features": c[0], "C": c[1], "val_auc": auc}
    if name == "self_training":
        st = exp_cfg(ctx.cfg)["self_training"]
        _, (f, C), base = _grid(lr, [(f, C) for f in feats for C in CS], lambda c: F.text[c[0]], y, tr, va)
        X = F.text[f]
        rng = np.random.default_rng([int(seed), 77])
        cand = np.setdiff1d(ctx.pool, np.concatenate([tr, va]))  # labels of these posts are never read
        pool = rng.choice(cand, size=min(int(st["pool"]), len(cand)), replace=False)
        p = base.predict_proba(X[pool])[:, 1]
        best = (-np.inf, None, None)
        for tau in st["taus"]:
            pos, neg = pool[p >= tau], pool[p <= 1 - tau]
            idx = np.concatenate([tr, pos, neg])
            yy = np.concatenate([y[tr], np.ones(len(pos), np.int64), np.zeros(len(neg), np.int64)])
            m = _fit_lr(X[idx], yy, C, seed)
            auc = auc_score(y[va], _score(m, X[va]))
            if auc > best[0]:
                best = (auc, (tau, len(pos), len(neg)), m)
        auc, (tau, npos, nneg), m = best
        return _score(m, X), {"features": f, "C": C, "tau": tau, "pseudo_pos": npos, "pseudo_neg": nneg, "val_auc": auc}
    if name == "user_prior":
        # stance rate of the author's training labels, shrunk to the global rate (prior weight 2)
        g = float(y[tr].mean())
        k = np.bincount(ctx.cluster[tr], weights=y[tr], minlength=ctx.cluster.max() + 1)
        n = np.bincount(ctx.cluster[tr], minlength=ctx.cluster.max() + 1)
        return (k[ctx.cluster] + 2 * g) / (n[ctx.cluster] + 2), {"prior_weight": 2}
    raise KeyError(name)


def run_baseline(ctx: Context, F: Features, name: str, b, seed: int, force: bool = False) -> Path:
    """Fit one baseline at budget ``b`` and write its metrics and predictions."""
    out = baseline_path(ctx.cfg, name, b, seed)
    if (out / "metrics.json").exists() and not force:
        return out
    tr, va = budget_split(ctx, b, seed)
    s, chosen = fit_baseline(ctx, F, name, tr, va, seed)
    parts = {"budget_val": (va, s[va]), "val": (ctx.val_lab, s[ctx.val_lab]), "test": (ctx.test_lab, s[ctx.test_lab])}
    write_predictions(ctx, out, parts)
    val_auc = auc_score(ctx.stance[va], s[va])
    save_json(
        {
            "kind": "baseline",
            "name": name,
            "budget": budget_name(b),
            "seed": seed,
            "n_train": int(len(tr)),
            "n_budget_val": int(len(va)),
            "val_auc": val_auc,
            "oracle_val_auc": auc_score(ctx.stance[ctx.val_lab], s[ctx.val_lab]),
            "chosen": chosen,
            "budget_val_by": exp_cfg(ctx.cfg).get("budget_val_by", "author"),
            "git_commit": git_commit(),
        },
        out / "metrics.json",
    )
    LOGGER.info("%-17s n=%-5s seed=%d | budget-val AUC %.4f", name, budget_name(b), seed, val_auc)
    return out


def planned_baselines(cfg: dict) -> list[tuple[str, object, int]]:
    """Every (baseline, budget, seed) of the design."""
    return [(name, b, s) for b in budgets(cfg) for s in final_seeds(cfg, b) for name in baseline_names(cfg)]


def run_all_baselines(ctx: Context, n_jobs: int = 1, force: bool = False) -> None:
    """Run every planned baseline that has no output yet (threads share the feature matrices)."""
    todo = [
        r for r in planned_baselines(ctx.cfg) if force or not (baseline_path(ctx.cfg, *r) / "metrics.json").exists()
    ]
    LOGGER.info("baselines: %d runs to do", len(todo))
    if not todo:
        return
    F = Features(ctx)
    if n_jobs == 1:
        for name, b, s in todo:
            run_baseline(ctx, F, name, b, s, force)
        return
    from joblib import Parallel, delayed

    # liblinear and LightGBM release the GIL, so threads share the feature matrices without copies
    Parallel(n_jobs=n_jobs, prefer="threads")(delayed(run_baseline)(ctx, F, name, b, s, force) for name, b, s in todo)
