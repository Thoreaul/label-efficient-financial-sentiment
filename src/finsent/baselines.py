"""Non-neural baselines evaluated on the same splits as the models."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .data import UNLABELED
from .evaluate import auc_score

LOGGER = logging.getLogger(__name__)


def stacked_teachers(scores: pd.DataFrame, stance: np.ndarray, split: np.ndarray,
                     Cs=(0.01, 0.1, 1.0, 10.0)) -> tuple[np.ndarray, dict]:
    """Logistic regression on the three teacher scores, fit on labeled training posts.

    This is the strongest way to combine the teachers *if* labels are available,
    and is the supervised counterpart of the label-free PCA weighting.
    """
    from sklearn.linear_model import LogisticRegression

    X = scores.to_numpy(np.float64)
    tr = (split == "train") & (stance != UNLABELED)
    va = (split == "val") & (stance != UNLABELED)
    best = (-np.inf, None, None)
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=1000).fit(X[tr], stance[tr])
        auc = auc_score(stance[va], clf.decision_function(X[va]))
        if auc > best[0]:
            best = (auc, C, clf)
    _, C, clf = best
    return clf.decision_function(X), {"C": C, "coef": dict(zip(scores.columns, clf.coef_[0].tolist()))}


def metadata_matrix(df: pd.DataFrame, info, train_mask: np.ndarray):
    """Sparse design matrix of the metadata: standardized dense columns (train-split statistics),
    multi-hot flags, and one-hot indicators for every categorical field (missing = all zero)."""
    import scipy.sparse as sp

    from .data import cat_col

    blocks = []
    if info.dense:
        d = df[info.dense].to_numpy(np.float64)
        mu, sd = d[train_mask].mean(0), d[train_mask].std(0)
        blocks.append(sp.csr_matrix((d - mu) / np.where(sd > 0, sd, 1.0)))
    if info.multi_hot:
        blocks.append(sp.csr_matrix(df[info.multi_hot].to_numpy(np.float64)))
    n = len(df)
    for f, k in zip(info.categorical, info.cardinalities):
        idx = df[cat_col(f)].to_numpy()
        obs = idx > 0
        blocks.append(sp.csr_matrix((np.ones(obs.sum()), (np.flatnonzero(obs), idx[obs])), shape=(n, k)))
    return sp.hstack(blocks).tocsr()


def linear_logreg(texts: pd.Series | None, stance: np.ndarray, split: np.ndarray,
                  train_idx: np.ndarray | None = None, meta=None,
                  Cs=(0.1, 0.3, 1.0, 3.0, 10.0), seed: int = 0) -> tuple[np.ndarray, dict]:
    """L2 logistic regression on TF-IDF text features and/or a metadata design matrix; C chosen
    on validation AUC.

    Text: word 1-2 grams + char 3-5 grams, vocabulary and IDF fit on the training posts only.
    ``train_idx`` restricts training to a (label-fraction) subset of labeled training posts.
    """
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    if texts is None and meta is None:
        raise ValueError("need text and/or metadata features")
    if train_idx is None:
        train_idx = np.flatnonzero((split == "train") & (stance != UNLABELED))
    va = np.flatnonzero((split == "val") & (stance != UNLABELED))
    blocks = []
    if texts is not None:
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                               token_pattern=r"(?u)[$#@]?\b\w[\w.'-]*\b")
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
        fit_texts = texts.iloc[train_idx]
        word.fit(fit_texts)
        char.fit(fit_texts)
        blocks += [word.transform(texts), char.transform(texts)]
    if meta is not None:
        blocks.append(meta)
    X_all = sp.hstack(blocks).tocsr()
    best = (-np.inf, None, None)
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=3000, solver="liblinear", random_state=seed)
        clf.fit(X_all[train_idx], stance[train_idx])
        auc = auc_score(stance[va], clf.decision_function(X_all[va]))
        LOGGER.info("LR C=%g val AUC=%.4f", C, auc)
        if auc > best[0]:
            best = (auc, C, clf)
    return best[2].decision_function(X_all), {"C": best[1], "val_auc": best[0], "n_train": int(len(train_idx))}


def tfidf_logreg(texts: pd.Series, stance: np.ndarray, split: np.ndarray, train_idx: np.ndarray | None = None,
                 Cs=(0.1, 0.3, 1.0, 3.0, 10.0), seed: int = 0) -> tuple[np.ndarray, dict]:
    """TF-IDF + logistic regression (text only)."""
    return linear_logreg(texts, stance, split, train_idx, None, Cs, seed)
