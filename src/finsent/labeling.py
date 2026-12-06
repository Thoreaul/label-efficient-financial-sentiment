"""Ensemble sentiment targets from three off-the-shelf teachers.

Each teacher maps a post to a continuous score in [-1, 1]:

* Twitter-RoBERTa (``cardiffnlp/twitter-roberta-base-sentiment``) and FinBERT
  (``ProsusAI/finbert``): expected polarity ``sum_c p(c|x) * s(c)`` with
  ``s(negative) = -1, s(neutral) = 0, s(positive) = +1``;
* VADER: the rule-based ``compound`` score.

The three scores are combined with weights given by the first principal
component of their covariance (normalized to sum to one), estimated on the
training split only.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .utils import autocast_dtype

LOGGER = logging.getLogger(__name__)

# Polarity of each class name; cardiffnlp's checkpoint uses LABEL_0/1/2.
POLARITY = {
    "negative": -1.0, "neutral": 0.0, "positive": 1.0,
    "label_0": -1.0, "label_1": 0.0, "label_2": 1.0,
}

TEACHERS = {
    "roberta": "cardiffnlp/twitter-roberta-base-sentiment",
    "finbert": "ProsusAI/finbert",
}


def polarity_vector(id2label: dict[int, str]) -> torch.Tensor:
    """Polarity of each output logit, read from the model config (not hard-coded order)."""
    try:
        return torch.tensor([POLARITY[id2label[i].lower()] for i in range(len(id2label))])
    except KeyError as e:
        raise ValueError(f"Unknown label {e} in id2label={id2label}") from e


@torch.inference_mode()
def score_with_classifier(
    texts: list[str],
    model_name_or_path: str,
    batch_size: int = 128,
    max_length: int = 128,
    device: torch.device | None = None,
) -> np.ndarray:
    """Expected polarity for every text, batched on the GPU.

    Texts are tokenized once, sorted by length and batched so that each batch
    is padded only to its own longest sequence (length bucketing). This cuts
    padding -- and thus FLOPs -- substantially on short social-media posts.
    The expectation is a single mat-vec ``softmax(logits) @ s`` per batch.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path).to(device).eval()
    s = polarity_vector(model.config.id2label).to(device)

    enc = tok(texts, truncation=True, max_length=max_length, padding=False)
    ids = enc["input_ids"]
    order = np.argsort([len(x) for x in ids], kind="stable")[::-1]
    out = np.empty(len(texts), dtype=np.float32)
    amp = autocast_dtype(device)

    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            logits = model(**batch).logits
        out[idx] = (logits.float().softmax(-1) @ s).cpu().numpy()
    return out


# --- VADER (CPU-bound, pure Python) -> process pool ------------------------- #
_VADER = None


def _vader_init() -> None:
    global _VADER
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    _VADER = SentimentIntensityAnalyzer()


def _vader_chunk(chunk: list[str]) -> list[float]:
    return [_VADER.polarity_scores(t)["compound"] for t in chunk]


def score_with_vader(texts: list[str], n_jobs: int | None = None, chunk_size: int = 2000) -> np.ndarray:
    """VADER compound scores, parallelized across processes."""
    n_jobs = n_jobs or max(1, (os.cpu_count() or 1) - 1)
    chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
    if n_jobs == 1:
        _vader_init()
        res = [_vader_chunk(c) for c in chunks]
    else:
        with get_context("spawn").Pool(n_jobs, initializer=_vader_init) as pool:
            res = pool.map(_vader_chunk, chunks)
    return np.fromiter((x for r in res for x in r), dtype=np.float32, count=len(texts))


# --- PCA weighting ---------------------------------------------------------- #
@dataclass
class EnsembleWeights:
    names: list[str]
    weights: np.ndarray            # sums to 1
    explained_variance_ratio: float

    def combine(self, scores: np.ndarray) -> np.ndarray:
        return scores @ self.weights

    def to_dict(self) -> dict:
        return {
            "names": self.names,
            "weights": self.weights.tolist(),
            "explained_variance_ratio": self.explained_variance_ratio,
        }


def fit_pca_weights(scores: np.ndarray, names: list[str], neg_tol: float = 0.05) -> EnsembleWeights:
    """First principal component of the teacher scores, rescaled to sum to 1.

    ``scores`` is [n_posts, n_teachers]. The eigenvector sign is arbitrary;
    dividing by its sum fixes the orientation so that a higher ensemble score
    means more positive sentiment. If the loadings have mixed signs the
    teachers disagree in direction and a convex combination is not meaningful,
    so we fail loudly (a teacher with a weight below ``-neg_tol``) instead of
    silently producing a target outside [-1, 1]. Negligible negative weights
    (an uninformative teacher) only trigger a warning.
    """
    x = scores - scores.mean(axis=0, keepdims=True)
    cov = x.T @ x / (len(x) - 1)
    eigval, eigvec = np.linalg.eigh(cov)           # ascending
    v = eigvec[:, -1]
    w = v / v.sum()
    if np.any(w < -neg_tol):
        raise ValueError(f"PC1 loadings have mixed signs: {dict(zip(names, v))}")
    if np.any(w < 0):
        LOGGER.warning("Near-zero negative PCA weight(s): %s", dict(zip(names, w)))
    return EnsembleWeights(names, w.astype(np.float64), float(eigval[-1] / eigval.sum()))
