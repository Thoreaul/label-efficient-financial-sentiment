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


def tfidf_logreg(texts: pd.Series, stance: np.ndarray, split: np.ndarray, train_idx: np.ndarray | None = None,
                 Cs=(0.1, 0.3, 1.0, 3.0, 10.0), seed: int = 0) -> tuple[np.ndarray, dict]:
    """Word 1-2 gram + char 3-5 gram TF-IDF with L2 logistic regression, C chosen on validation AUC.

    ``train_idx`` restricts training to a (label-fraction) subset of labeled training posts.
    """
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    if train_idx is None:
        train_idx = np.flatnonzero((split == "train") & (stance != UNLABELED))
    va = np.flatnonzero((split == "val") & (stance != UNLABELED))
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                           token_pattern=r"(?u)[$#@]?\b\w[\w.'-]*\b")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    fit_texts = texts.iloc[train_idx]
    word.fit(fit_texts)
    char.fit(fit_texts)

    def feats(t):
        return hstack([word.transform(t), char.transform(t)]).tocsr()

    X_all = feats(texts)
    best = (-np.inf, None, None)
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear", random_state=seed)
        clf.fit(X_all[train_idx], stance[train_idx])
        auc = auc_score(stance[va], clf.decision_function(X_all[va]))
        LOGGER.info("TF-IDF LR C=%g val AUC=%.4f", C, auc)
        if auc > best[0]:
            best = (auc, C, clf)
    return best[2].decision_function(X_all), {"C": best[1], "n_train": int(len(train_idx))}
