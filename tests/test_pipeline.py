"""End-to-end smoke test of the training pipeline on a tiny random BERT."""

import numpy as np
import pytest
import torch
from sklearn.metrics import mean_squared_error, r2_score
from transformers import AutoTokenizer

from finsent.data import assign_splits, build_metadata_matrix, clean_text, infer_schema
from finsent.evaluate import bootstrap_ci, regression_metrics
from finsent.models import MultimodalSentimentRegressor
from finsent.train import PostDataset, TrainConfig, make_loader, predict, train, trainable_state_dict

from conftest import make_posts


def _loaders(tok, df, y, schema, bs=16):
    meta = build_metadata_matrix(df, schema)
    ids = tok(df["full_body"].tolist(), truncation=True, max_length=32)["input_ids"]
    split = assign_splits(df["full_body"], 0.2, 0.2)
    out = {}
    for s in ("train", "val", "test"):
        idx = np.flatnonzero(split == s)
        out[s] = make_loader(PostDataset([ids[i] for i in idx], meta.subset(idx), y[idx]), tok, bs,
                             shuffle=s == "train", num_workers=0)
    return out


@pytest.mark.parametrize("use_text,use_metadata", [(True, True), (True, False), (False, True)])
def test_training_runs_and_learns(tiny_dirs, use_text, use_metadata):
    torch.manual_seed(0)
    df = make_posts(160)
    df["full_body"] = clean_text(df["full_body"])
    # target depends on both modalities so either branch can learn something
    y = np.tanh(0.5 * df["num_a"].to_numpy() + df["full_body"].str.contains("bull").to_numpy() - 0.3)
    y = y.astype(np.float32)
    schema = infer_schema(df)
    tok = AutoTokenizer.from_pretrained(tiny_dirs["encoder"])
    loaders = _loaders(tok, df, y, schema)

    model = MultimodalSentimentRegressor(schema, text_model=tiny_dirs["encoder"], latent_dim=8, ae_hidden_dim=16,
                                         head_hidden_dim=16, lora={"r": 4, "alpha": 8},
                                         use_text=use_text, use_metadata=use_metadata)
    cfg = TrainConfig(epochs=6, batch_size=16, num_workers=0, head_lr=5e-3, encoder_lr=5e-3, patience=10, log_every=0)
    model, history = train(model, loaders["train"], loaders["val"], cfg, torch.device("cpu"))

    assert len(history) == 6
    assert history[-1]["train_mse"] < history[0]["train_mse"]
    pred, true = predict(model, loaders["test"], torch.device("cpu"))
    assert np.all(np.abs(pred) <= 1)
    m = regression_metrics(true, pred)
    assert np.isfinite(list(v for v in m.values())).all()

    sd = trainable_state_dict(model)
    if use_text:
        assert any("lora_" in k for k in sd) and not any("word_embeddings" in k for k in sd)


def test_metrics_match_sklearn_and_ci_brackets_estimate():
    rng = np.random.default_rng(0)
    y = rng.uniform(-1, 1, 500)
    p = 0.8 * y + 0.1 * rng.normal(size=500)
    m = regression_metrics(y, p)
    assert abs(m["mse"] - mean_squared_error(y, p)) < 1e-12
    assert abs(m["r2"] - r2_score(y, p)) < 1e-12
    ci = bootstrap_ci(y, p, n_boot=500)
    for k in ("mse", "r2", "pearson"):
        assert ci[k][0] <= m[k] <= ci[k][1]
