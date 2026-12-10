"""Batching and the training loop.

* :class:`PostArrays` -- column-oriented posts that every batch is gathered from;
* :class:`LengthBucketSampler` / :class:`Collator` -- length-bucketed batches, dynamic padding;
* :func:`fit` -- AdamW with separate learning rates, linear warmup/decay, gradient clipping, mixed
  precision, early stopping or a fixed step budget, optional semi-supervised reconstruction;
* :func:`predict` -- scores in input order; :func:`pretrain_metadata` -- autoencoder pretraining.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

from .data.schema import UNLABELED, FeatureInfo, cat_col
from .stats import auc_score
from .utils import autocast_dtype

LOGGER = logging.getLogger(__name__)


# Arrays
@dataclass
class PostArrays:
    """Column-oriented view of the posts that every batch is gathered from."""

    post_id: np.ndarray
    input_ids: list[np.ndarray]
    lengths: np.ndarray
    dense: np.ndarray  # float32 [N, n_dense] (raw; standardized inside the model)
    multi: np.ndarray  # float32 [N, n_multi]
    cat: np.ndarray  # int64   [N, n_fields], 0 = missing
    weak: np.ndarray  # float32 [N], teacher-ensemble target (nan if absent)
    stance: np.ndarray  # int8    [N], 1 / 0 / -1 (unlabeled)

    def __len__(self) -> int:
        return len(self.post_id)

    @classmethod
    def build(
        cls, posts: pd.DataFrame, info: FeatureInfo, input_ids: list[list[int]], weak: np.ndarray | None = None
    ) -> PostArrays:
        n = len(posts)
        ids = [np.asarray(x, dtype=np.int32) for x in input_ids]
        return cls(
            post_id=posts["post_id"].to_numpy(),
            input_ids=ids,
            lengths=np.fromiter((len(x) for x in ids), dtype=np.int32, count=n),
            dense=posts[info.dense].to_numpy(np.float32) if info.dense else np.zeros((n, 0), np.float32),
            multi=posts[info.multi_hot].to_numpy(np.float32) if info.multi_hot else np.zeros((n, 0), np.float32),
            cat=posts[[cat_col(f) for f in info.categorical]].to_numpy(np.int64)
            if info.categorical
            else np.zeros((n, 0), np.int64),
            weak=np.full(n, np.nan, np.float32) if weak is None else weak.astype(np.float32),
            stance=posts["stance"].to_numpy(np.int8),
        )


class LengthBucketSampler(Sampler[list[int]]):
    """Yields batches of similar-length posts.

    Training: shuffle, cut into mega-batches of ``bucket_mult`` batches, sort
    each by length, split into batches and shuffle the batch order. Batches
    stay random across epochs but need far less padding than random batching.
    Evaluation (``shuffle=False``): globally sorted by length.
    """

    def __init__(
        self, idx: np.ndarray, lengths: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0, bucket_mult: int = 50
    ):
        self.idx, self.lengths = np.asarray(idx), lengths
        self.batch_size, self.shuffle, self.seed, self.mult = batch_size, shuffle, seed, bucket_mult
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(len(self.idx) / self.batch_size)

    def __iter__(self):
        bs = self.batch_size
        if not self.shuffle:
            order = self.idx[np.argsort(self.lengths[self.idx], kind="stable")]
            for s in range(0, len(order), bs):
                yield order[s : s + bs].tolist()
            return
        rng = np.random.default_rng(self.seed + self.epoch)
        perm = rng.permutation(self.idx)
        batches = []
        for s in range(0, len(perm), bs * self.mult):
            mega = perm[s : s + bs * self.mult]
            mega = mega[np.argsort(self.lengths[mega], kind="stable")]
            batches += [mega[i : i + bs] for i in range(0, len(mega), bs)]
        for j in rng.permutation(len(batches)):
            yield batches[j].tolist()


@dataclass
class Collator:
    """Gathers a batch of posts from :class:`PostArrays`, padding token ids to the batch maximum."""

    arrays: PostArrays
    pad_id: int = 0
    with_text: bool = True

    def __call__(self, idx: list[int]) -> dict[str, torch.Tensor]:
        a, i = self.arrays, np.asarray(idx)
        batch = {
            "idx": torch.from_numpy(i),
            "dense": torch.from_numpy(a.dense[i]),
            "multi": torch.from_numpy(a.multi[i]),
            "cat": torch.from_numpy(a.cat[i]),
            "weak": torch.from_numpy(a.weak[i]),
            "stance": torch.from_numpy(a.stance[i].astype(np.float32)),
        }
        if self.with_text:
            L = int(a.lengths[i].max())
            ids = np.full((len(i), L), self.pad_id, dtype=np.int64)
            mask = np.zeros((len(i), L), dtype=np.int64)
            for r, j in enumerate(i):
                n = a.lengths[j]
                ids[r, :n] = a.input_ids[j]
                mask[r, :n] = 1
            batch["input_ids"] = torch.from_numpy(ids)
            batch["attention_mask"] = torch.from_numpy(mask)
        return batch


def make_loader(
    arrays: PostArrays,
    idx: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    pad_id: int,
    with_text: bool,
    num_workers: int = 2,
) -> DataLoader:
    """DataLoader over ``idx`` with length-bucketed batches."""
    sampler = LengthBucketSampler(idx, arrays.lengths, batch_size, shuffle, seed)
    return DataLoader(
        _IndexDataset(arrays),
        batch_sampler=sampler,
        collate_fn=Collator(arrays, pad_id, with_text),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


class _IndexDataset(torch.utils.data.Dataset):
    """Index-only dataset: the collator gathers whole batches from the arrays."""

    def __init__(self, arrays: PostArrays):
        self.n = len(arrays)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> int:
        return i


# Training
@dataclass
class TrainConfig:
    """Optimization settings of one run (the ``train`` section of the config, overridden per run)."""

    epochs: int = 3
    batch_size: int = 64
    eval_batch_size: int = 256
    encoder_lr: float = 5e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    recon_alpha: float = 0.1
    min_steps: int = 0
    max_grad_norm: float = 1.0
    patience: int = 2
    num_workers: int = 2
    log_every: int = 200
    max_steps: int = 0  # > 0: exactly this many optimizer steps (overrides epochs/min_steps)
    early_stopping: bool = True  # False: train the full schedule and keep the last checkpoint
    unlabeled_batch_size: int = 256  # metadata-only batch per step for reconstruction on unlabeled posts
    extra: dict = field(default_factory=dict)


def _to(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _param_groups(model: torch.nn.Module, cfg: TrainConfig) -> list[dict]:
    enc, rest = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (enc if name.startswith("text.") else rest).append(p)
    groups = [{"params": rest, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay}]
    if enc:
        groups.append({"params": enc, "lr": cfg.encoder_lr, "weight_decay": cfg.weight_decay})
    return groups


def objective_loss(model, out: torch.Tensor, batch: dict) -> torch.Tensor:
    """MSE to the weak target (weak objective) or BCE on self-reported stance (supervised)."""
    if model.objective == "weak":
        return F.mse_loss(out.float(), batch["weak"])
    return F.binary_cross_entropy_with_logits(out.float(), batch["stance"])


@torch.inference_mode()
def predict(
    model,
    arrays: PostArrays,
    idx: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    pad_id: int = 0,
    num_workers: int = 2,
) -> np.ndarray:
    """Scores for ``idx`` in the same order as ``idx`` (batches are length-sorted internally)."""
    model.eval()
    amp = autocast_dtype(device)
    loader = make_loader(arrays, idx, batch_size, False, 0, pad_id, model.use_text, num_workers)
    pos = {int(j): k for k, j in enumerate(idx)}
    out = np.empty(len(idx), dtype=np.float32)
    for batch in loader:
        b = _to(batch, device)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            s, _ = model(b, with_recon=False)
        for j, v in zip(batch["idx"].tolist(), s.float().cpu().numpy(), strict=True):
            out[pos[j]] = v
    return out


def validation_score(
    model, arrays: PostArrays, val_idx: np.ndarray, device, cfg: TrainConfig, pad_id: int
) -> tuple[float, dict]:
    """Higher is better. Weak objective: -MSE to the ensemble target (no labels used).
    Supervised objective: AUC on labeled validation posts."""
    s = predict(model, arrays, val_idx, device, cfg.eval_batch_size, pad_id, cfg.num_workers)
    if model.objective == "weak":
        mse = float(np.nanmean((s - arrays.weak[val_idx]) ** 2))
        return -mse, {"val_mse": mse}
    y = arrays.stance[val_idx]
    m = y != UNLABELED
    auc = auc_score(y[m], s[m])
    return auc, {"val_auc": auc}


def trainable_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Trained parameters plus metadata buffers -- a few MB instead of the frozen backbone."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    keep |= {n for n, _ in model.named_buffers() if n.startswith("metadata.")}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep}


def _metadata_batch(arrays: PostArrays, idx: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.from_numpy(a[idx]).to(device, non_blocking=True) for a in (arrays.dense, arrays.multi, arrays.cat)
    )


def fit(
    model,
    arrays: PostArrays,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cfg: TrainConfig,
    device: torch.device,
    seed: int,
    pad_id: int = 0,
    unlabeled_idx: np.ndarray | None = None,
) -> tuple[torch.nn.Module, list[dict]]:
    """AdamW (separate LRs for adapters vs. new layers), linear warmup/decay, gradient clipping,
    mixed precision, early stopping on the validation criterion; restores the best checkpoint.

    Training length is ``max(epochs * len(loader), min_steps)`` optimizer steps with ``epochs``
    evenly spaced validations, or exactly ``max_steps`` steps if set. With ``early_stopping=False``
    the whole schedule is trained, validation is only recorded at the end and the last
    checkpoint is kept.

    ``unlabeled_idx`` (semi-supervised reconstruction): every step also draws a metadata-only
    batch of these posts; the reconstruction loss is averaged over labeled and unlabeled posts,
    while the objective (classification) uses the labeled batch only.
    """
    model.to(device)
    loader = make_loader(arrays, train_idx, cfg.batch_size, True, seed, pad_id, model.use_text, cfg.num_workers)
    if cfg.max_steps > 0:
        total = int(cfg.max_steps)
    else:
        total = max(cfg.epochs * len(loader), cfg.min_steps, 1)
    n_evals = max(cfg.epochs, 1) if cfg.early_stopping else 1
    eval_at = set(np.linspace(total / n_evals, total, n_evals).round().astype(int).tolist())
    use_unlabeled = unlabeled_idx is not None and len(unlabeled_idx) > 0 and model.use_metadata and cfg.recon_alpha > 0
    u_rng = np.random.default_rng(seed + 1_000_003)
    opt = torch.optim.AdamW(_param_groups(model, cfg))
    sched = linear_warmup(opt, math.ceil(cfg.warmup_ratio * total), total)
    amp = autocast_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp is torch.float16)

    def batches():
        epoch = 0
        while True:
            epoch += 1
            loader.batch_sampler.set_epoch(epoch)
            yield from loader

    best, best_state, bad, history = -math.inf, None, 0, []
    t0, n, run_obj, run_rec = time.time(), 0, 0.0, 0.0
    model.train()
    for step, batch in enumerate(batches(), 1):
        b = _to(batch, device)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            out, recon = model(b, with_recon=cfg.recon_alpha > 0)
            if use_unlabeled:
                u = u_rng.choice(unlabeled_idx, size=min(cfg.unlabeled_batch_size, len(unlabeled_idx)), replace=False)
                _, recon_u, _ = model.metadata(*_metadata_batch(arrays, u, device))
                n_l = b["idx"].numel()
                recon = (recon.float() * n_l + recon_u.float() * len(u)) / (n_l + len(u))
        obj = objective_loss(model, out, b)
        loss = obj + cfg.recon_alpha * recon.float()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        scaler.step(opt)
        scaler.update()
        sched.step()
        bs = b["idx"].numel()
        n += bs
        run_obj += obj.item() * bs
        run_rec += recon.item() * bs
        if cfg.log_every and step % cfg.log_every == 0:
            LOGGER.info(
                "step %d/%d | %s loss %.4f | recon %.4f | %.0f posts/s",
                step,
                total,
                model.objective,
                run_obj / n,
                run_rec / n,
                n / (time.time() - t0),
            )
        if step in eval_at:
            score, val = validation_score(model, arrays, val_idx, device, cfg, pad_id)
            rec = {
                "step": step,
                "epoch": step / len(loader),
                "train_objective": run_obj / n,
                "train_recon": run_rec / n,
                "posts_per_sec": n / (time.time() - t0),
                **val,
            }
            history.append(rec)
            LOGGER.info("eval | %s", {k: round(v, 4) for k, v in rec.items()})
            if not cfg.early_stopping:
                pass  # last checkpoint is kept
            elif score > best + 1e-6:
                best, bad, best_state = score, 0, trainable_state(model)
            else:
                bad += 1
            if cfg.early_stopping and bad >= cfg.patience:
                LOGGER.info("Early stopping at step %d", step)
                break
            t0, n, run_obj, run_rec = time.time(), 0, 0.0, 0.0
            model.train()
        if step >= total:
            break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return model, history


def linear_warmup(opt, warmup: int, total: int):
    """Linear warmup over ``warmup`` steps, then linear decay to zero at ``total``."""

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def pretrain_metadata(
    model,
    arrays: PostArrays,
    idx: np.ndarray,
    epochs: int,
    device: torch.device,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
) -> list[float]:
    """Self-supervised pretraining of the metadata autoencoder alone (no text, no labels)."""
    ae = model.metadata.to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    losses = []
    for epoch in range(epochs):
        ae.train()
        perm = rng.permutation(idx)
        tot, n = 0.0, 0
        for s in range(0, len(perm), batch_size):
            j = perm[s : s + batch_size]
            dense = torch.from_numpy(arrays.dense[j]).to(device)
            multi = torch.from_numpy(arrays.multi[j]).to(device)
            cat = torch.from_numpy(arrays.cat[j]).to(device)
            _, loss, _ = ae(dense, multi, cat)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
            n += len(j)
        losses.append(tot / n)
        LOGGER.info("metadata pretraining epoch %d | recon %.4f", epoch + 1, losses[-1])
    return losses
