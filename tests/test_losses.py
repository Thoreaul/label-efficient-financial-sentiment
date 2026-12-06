import torch
import torch.nn.functional as F

from finsent.data import infer_schema
from finsent.models import MaskedReconstructionLoss

from conftest import make_posts


def _setup():
    df = make_posts(64)
    schema = infer_schema(df)
    x = torch.tensor(df[schema.dense_cols + schema.binary_cols].to_numpy(), dtype=torch.float32)
    return schema, x


def _perfect_logits(schema, x, scale=12.0):
    d = schema.n_dense
    out = x.clone()
    out[:, d:] = (2 * x[:, d:] - 1) * scale        # confident, correct logits
    return out


def test_perfect_reconstruction_has_near_zero_loss():
    schema, x = _setup()
    loss, parts = MaskedReconstructionLoss(schema)(x, _perfect_logits(schema, x))
    assert loss.item() < 1e-3
    assert all(v.item() < 1e-3 for v in parts.values())


def test_predicting_all_ones_is_penalized():
    """Positive-only masking would score the trivial 'everything active' output as ~0 loss."""
    schema, x = _setup()
    d, m = schema.n_dense, schema.n_multi_hot
    x_hat = x.clone()
    x_hat[:, d:] = 12.0
    _, parts = MaskedReconstructionLoss(schema)(x, x_hat)
    assert parts["multi_hot"].item() > 1.0

    t, lg = x[:, d:d + m], x_hat[:, d:d + m]
    pos = t > 0
    positive_only = F.binary_cross_entropy_with_logits(lg, t, reduction="none")[pos].mean()
    assert positive_only.item() < 1e-3                 # the degenerate solution the balanced loss rules out


def test_one_hot_term_equals_per_group_cross_entropy_with_missing_rows_masked():
    schema, x = _setup()
    torch.manual_seed(0)
    x_hat = torch.randn_like(x)
    _, parts = MaskedReconstructionLoss(schema)(x, x_hat)

    d, total, count = schema.n_dense, 0.0, 0
    for s, e in schema.group_slices():
        t, lg = x[:, d + s:d + e], x_hat[:, d + s:d + e]
        obs = t.sum(1) > 0
        total += F.cross_entropy(lg[obs], t[obs].argmax(1), reduction="sum").item()
        count += int(obs.sum())
    assert abs(parts["one_hot"].item() - total / count) < 1e-5


def test_loss_is_differentiable():
    schema, x = _setup()
    x_hat = torch.randn_like(x, requires_grad=True)
    loss, _ = MaskedReconstructionLoss(schema)(x, x_hat)
    loss.backward()
    assert torch.isfinite(x_hat.grad).all()
