"""Batching, the training loop and prediction order."""

import numpy as np
import torch
from transformers import AutoTokenizer

from finsent.data.prepare import feature_info, prepare_posts
from finsent.data.schema import DataSpec
from finsent.data.splits import assign_splits
from finsent.data.synthetic import SYNTHETIC_DATA_CONFIG, make_synthetic_posts
from finsent.models import SentimentModel
from finsent.training import LengthBucketSampler, PostArrays, TrainConfig, fit, predict


def _arrays(tmp_path, tiny_dirs, n=400):
    p = tmp_path / "posts.csv"
    make_synthetic_posts(n, seed=2).to_csv(p, index=False)
    spec = DataSpec.from_config({"data": SYNTHETIC_DATA_CONFIG})
    posts, vocab, _ = prepare_posts(p, spec)
    posts["split"] = assign_splits(posts["text"], 0.15, 0.25)
    info = feature_info(posts, spec, vocab, (posts["split"] == "train").to_numpy())
    tok = AutoTokenizer.from_pretrained(tiny_dirs["encoder"])
    ids = tok(posts["text"].tolist(), truncation=True, max_length=32)["input_ids"]
    weak = np.where(posts["text"].str.contains("bullish|long|calls"), 0.6, -0.2).astype(np.float32)
    return posts, info, PostArrays.build(posts, info, ids, weak)


def test_bucket_sampler_covers_every_index_once():
    lengths = np.random.default_rng(0).integers(1, 50, size=1000)
    idx = np.arange(0, 1000, 3)
    s = LengthBucketSampler(idx, lengths, 32, shuffle=True, seed=0, bucket_mult=4)
    for epoch in (1, 2):
        s.set_epoch(epoch)
        seen = np.concatenate([np.array(b) for b in s])
        assert sorted(seen.tolist()) == idx.tolist()
    ev = np.concatenate([np.array(b) for b in LengthBucketSampler(idx, lengths, 32, shuffle=False)])
    assert np.all(np.diff(lengths[ev]) >= 0)


def test_predict_preserves_input_order(tmp_path, tiny_dirs):
    posts, info, arrays = _arrays(tmp_path, tiny_dirs)
    model = SentimentModel(
        info,
        tiny_dirs["encoder"],
        use_text=True,
        use_metadata=True,
        objective="weak",
        latent_dim=8,
        ae_hidden_dim=16,
        head_hidden_dim=8,
        lora={"r": 2, "alpha": 4},
    )
    idx = np.random.default_rng(0).permutation(len(posts))[:50]
    fast = predict(model, arrays, idx, torch.device("cpu"), batch_size=8, num_workers=0)
    single = np.concatenate(
        [predict(model, arrays, idx[i : i + 1], torch.device("cpu"), num_workers=0) for i in range(len(idx))]
    )
    np.testing.assert_allclose(fast, single, atol=1e-5)


def test_weak_and_supervised_training_learn(tmp_path, tiny_dirs):
    torch.manual_seed(0)
    posts, info, arrays = _arrays(tmp_path, tiny_dirs)
    split = posts["split"].to_numpy()
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    cfg = TrainConfig(
        epochs=4, batch_size=32, head_lr=5e-3, encoder_lr=5e-3, patience=10, num_workers=0, log_every=0, min_steps=0
    )
    for objective in ("weak", "supervised"):
        model = SentimentModel(
            info,
            tiny_dirs["encoder"],
            use_text=True,
            use_metadata=True,
            objective=objective,
            latent_dim=8,
            ae_hidden_dim=16,
            head_hidden_dim=8,
            lora={"r": 2, "alpha": 4},
        )
        t_idx = tr if objective == "weak" else tr[arrays.stance[tr] >= 0]
        v_idx = va if objective == "weak" else va[arrays.stance[va] >= 0]
        model, hist = fit(model, arrays, t_idx, v_idx, cfg, torch.device("cpu"), seed=0)
        assert len(hist) == 4
        key = "val_mse" if objective == "weak" else "val_auc"
        assert np.isfinite([h[key] for h in hist]).all()
        if objective == "weak":
            assert hist[-1]["train_objective"] < hist[0]["train_objective"]
        else:
            assert max(h["val_auc"] for h in hist) > 0.6


def test_min_steps_extends_short_runs(tmp_path, tiny_dirs):
    posts, info, arrays = _arrays(tmp_path, tiny_dirs, n=200)
    tr = np.flatnonzero(posts["split"].to_numpy() == "train")[:40]
    va = np.flatnonzero(posts["split"].to_numpy() == "val")
    model = SentimentModel(
        info,
        None,
        use_text=False,
        use_metadata=True,
        objective="weak",
        latent_dim=8,
        ae_hidden_dim=16,
        head_hidden_dim=8,
    )
    cfg = TrainConfig(epochs=2, batch_size=16, min_steps=30, patience=10, num_workers=0, log_every=0)
    _, hist = fit(model, arrays, tr, va, cfg, torch.device("cpu"), seed=0)
    assert hist[-1]["step"] == 30 and len(hist) == 2
