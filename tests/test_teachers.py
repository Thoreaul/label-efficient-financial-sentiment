"""Teacher scoring and the PCA-weighted weak target."""

import numpy as np
import pytest
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from conftest import WORDS
from finsent.teachers import fit_pca_weights, polarity_vector, score_with_classifier, score_with_vader


def test_polarity_vector_reads_label_order_from_config():
    v = polarity_vector({0: "positive", 1: "negative", 2: "neutral"})
    assert v.tolist() == [1.0, -1.0, 0.0]
    assert polarity_vector({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}).tolist() == [-1.0, 0.0, 1.0]


def test_length_bucketed_scoring_matches_naive_loop(tiny_dirs):
    rng = np.random.default_rng(1)
    texts = [" ".join(rng.choice(WORDS, size=rng.integers(1, 30))) for _ in range(37)]
    fast = score_with_classifier(texts, tiny_dirs["classifier"], batch_size=8, device=torch.device("cpu"))

    tok = AutoTokenizer.from_pretrained(tiny_dirs["classifier"])
    model = AutoModelForSequenceClassification.from_pretrained(tiny_dirs["classifier"]).eval()
    s = polarity_vector(model.config.id2label)
    with torch.no_grad():
        naive = [float(model(**tok(t, return_tensors="pt")).logits.softmax(-1)[0] @ s) for t in texts]
    np.testing.assert_allclose(fast, naive, atol=1e-5)


def test_vader_parallel_equals_serial():
    texts = ["Great earnings, very bullish!", "Terrible miss. Selling everything.", "Market opens at 9:30."] * 20
    np.testing.assert_allclose(score_with_vader(texts, n_jobs=2, chunk_size=7), score_with_vader(texts, n_jobs=1))


def test_pca_weights_recover_loadings_and_sum_to_one():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(20000, 1))
    loadings = np.array([0.9, 0.5, 0.7])
    scores = latent * loadings + 0.05 * rng.normal(size=(20000, 3))
    w = fit_pca_weights(scores, ["a", "b", "c"])
    np.testing.assert_allclose(w.weights.sum(), 1.0)
    np.testing.assert_allclose(w.weights, loadings / loadings.sum(), atol=0.01)
    assert w.explained_variance_ratio > 0.95


def test_pca_weights_reject_mixed_signs():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(5000, 1))
    scores = latent * np.array([1.0, -0.8, 0.6]) + 0.01 * rng.normal(size=(5000, 3))
    with pytest.raises(ValueError):
        fit_pca_weights(scores, ["a", "b", "c"])
