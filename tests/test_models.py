"""Metadata autoencoder: corruption, reconstruction loss, embeddings."""

import numpy as np
import torch
import torch.nn.functional as F

from finsent.data.schema import FeatureInfo
from finsent.models import MetadataAutoencoder, reconstruction_loss


def _info():
    return FeatureInfo(
        dense=["a", "b"],
        multi_hot=["m1", "m2", "m3"],
        categorical=["f1", "f2"],
        cardinalities=[5, 3],
        dense_mean=[1.0, -2.0],
        dense_std=[2.0, 0.5],
    )


def _batch(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    dense = torch.randn(n, 2, generator=g)
    multi = (torch.rand(n, 3, generator=g) < 0.2).float()
    cat = torch.stack([torch.randint(0, 5, (n,), generator=g), torch.randint(0, 3, (n,), generator=g)], 1)
    return dense, multi, cat


def _perfect(dense_std, multi, cat, info, scale=20.0):
    logits = []
    for j, k in enumerate(info.cardinalities):
        lg = torch.full((len(cat), k), -scale)
        lg[torch.arange(len(cat)), cat[:, j]] = scale
        logits.append(lg)
    return {"dense": dense_std.clone(), "multi": (2 * multi - 1) * scale, "cat": logits}


def test_perfect_reconstruction_is_near_zero():
    info = _info()
    dense, multi, cat = _batch()
    loss, parts = reconstruction_loss(_perfect(dense, multi, cat, info), dense, multi, cat)
    assert loss.item() < 1e-4


def test_all_active_multi_hot_is_penalized():
    info = _info()
    dense, multi, cat = _batch()
    out = _perfect(dense, multi, cat, info)
    out["multi"] = torch.full_like(multi, 20.0)
    _, parts = reconstruction_loss(out, dense, multi, cat)
    assert parts["multi_hot"].item() > 5.0
    positive_only = F.binary_cross_entropy_with_logits(out["multi"], multi, reduction="none")[multi > 0].mean()
    assert positive_only.item() < 1e-4  # the degenerate optimum of positive-only masking


def test_categorical_loss_ignores_missing_and_matches_manual():
    info = _info()
    dense, multi, cat = _batch()
    torch.manual_seed(1)
    out = {"dense": None, "multi": None, "cat": [torch.randn(len(cat), k) for k in info.cardinalities]}
    _, parts = reconstruction_loss(out, dense, multi, cat)
    num, den = 0.0, 0
    for j, lg in enumerate(out["cat"]):
        obs = cat[:, j] > 0
        num += F.cross_entropy(lg[obs], cat[obs, j], reduction="sum").item()
        den += int(obs.sum())
    assert abs(parts["categorical"].item() - num / den) < 1e-5


def test_masking_only_in_training_mode_and_dense_is_standardized():
    info = _info()
    ae = MetadataAutoencoder(info, latent_dim=8, hidden_dim=16, mask_prob=0.5)
    dense, multi, cat = _batch()
    ae.eval()
    z1, _, _ = ae(dense, multi, cat)
    z2, _, _ = ae(dense, multi, cat)
    assert torch.allclose(z1, z2)
    std = ae.encoder.standardize(dense)
    np.testing.assert_allclose(
        std.numpy(), ((dense - torch.tensor([1.0, -2.0])) / torch.tensor([2.0, 0.5])).numpy(), rtol=1e-6
    )
    ae.train()
    torch.manual_seed(0)
    d, m, c = ae.corrupt(std, multi, cat)
    assert (c == 0).float().mean() > (cat == 0).float().mean()
    loss_train = ae(dense, multi, cat)[1]
    loss_train.backward()
    assert all(p.grad is not None for p in ae.parameters() if p.requires_grad)
