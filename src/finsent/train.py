"""Training loop: dynamic padding, mixed precision, warmup schedule, early stopping."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from .data import MetadataMatrix
from .evaluate import regression_metrics
from .models import MultimodalSentimentRegressor
from .utils import autocast_dtype

LOGGER = logging.getLogger(__name__)


class PostDataset(Dataset):
    """Pre-tokenized posts (unpadded) + sparse metadata + targets."""

    def __init__(self, input_ids: list[list[int]], metadata: MetadataMatrix, targets: np.ndarray):
        assert len(input_ids) == len(metadata) == len(targets), "text / metadata / target misaligned"
        self.input_ids, self.metadata = input_ids, metadata
        self.targets = targets.astype(np.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int) -> int:
        return i  # the collator gathers whole batches at once


@dataclass
class Collator:
    """Gathers a batch by index: pads text to the batch max and densifies metadata in one call."""

    dataset: PostDataset
    tokenizer: PreTrainedTokenizerBase

    def __call__(self, idx: list[int]) -> dict[str, torch.Tensor]:
        idx_arr = np.asarray(idx)
        text = self.tokenizer.pad({"input_ids": [self.dataset.input_ids[i] for i in idx]}, return_tensors="pt")
        return {
            "input_ids": text["input_ids"],
            "attention_mask": text["attention_mask"],
            "metadata": torch.from_numpy(self.dataset.metadata.rows(idx_arr)),
            "target": torch.from_numpy(self.dataset.targets[idx_arr]),
        }


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 32
    eval_batch_size: int = 128
    encoder_lr: float = 5e-5      # LoRA adapters
    head_lr: float = 1e-3         # autoencoder + regression head
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    recon_alpha: float = 0.1      # total loss = MSE + alpha * reconstruction
    max_grad_norm: float = 1.0
    patience: int = 2
    num_workers: int = 2
    seed: int = 42
    log_every: int = 100
    extra: dict = field(default_factory=dict)


def make_loader(ds: PostDataset, tok, batch_size: int, shuffle: bool, num_workers: int, seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, generator=g, collate_fn=Collator(ds, tok),
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0,
    )


def _param_groups(model: MultimodalSentimentRegressor, cfg: TrainConfig) -> list[dict]:
    enc, rest = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (enc if name.startswith("text_encoder.") else rest).append(p)
    groups = [{"params": rest, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay}]
    if enc:
        groups.append({"params": enc, "lr": cfg.encoder_lr, "weight_decay": cfg.weight_decay})
    return groups


def _to(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.inference_mode()
def predict(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    amp = autocast_dtype(device)
    preds, targets = [], []
    for batch in loader:
        b = _to(batch, device)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            pred, _, _ = model(b["metadata"], b["input_ids"], b["attention_mask"])
        preds.append(pred.float().cpu())
        targets.append(b["target"].cpu())
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


def train(
    model: MultimodalSentimentRegressor,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[MultimodalSentimentRegressor, list[dict]]:
    """Train with AdamW + linear warmup/decay; keep the weights with the best val MSE."""
    model.to(device)
    opt = torch.optim.AdamW(_param_groups(model, cfg))
    total_steps = cfg.epochs * len(train_loader)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(cfg.warmup_ratio * total_steps), total_steps)
    amp = autocast_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp is torch.float16)

    best_mse, best_state, bad_epochs, history = math.inf, None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, run_mse, run_rec, n = time.time(), 0.0, 0.0, 0
        for step, batch in enumerate(train_loader, 1):
            b = _to(batch, device)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                pred, recon, _ = model(b["metadata"], b["input_ids"], b["attention_mask"])
            mse = torch.nn.functional.mse_loss(pred.float(), b["target"])
            loss = mse + cfg.recon_alpha * recon

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(opt)
            scaler.update()
            sched.step()

            bs = b["target"].size(0)
            run_mse += mse.item() * bs
            run_rec += recon.detach().item() * bs
            n += bs
            if cfg.log_every and step % cfg.log_every == 0:
                LOGGER.info("epoch %d step %d/%d | mse %.4f | recon %.4f",
                            epoch, step, len(train_loader), run_mse / n, run_rec / n)

        val_pred, val_true = predict(model, val_loader, device)
        val = regression_metrics(val_true, val_pred)
        rec = {"epoch": epoch, "train_mse": run_mse / n, "train_recon": run_rec / n,
               "seconds": time.time() - t0, **{f"val_{k}": v for k, v in val.items()}}
        history.append(rec)
        LOGGER.info("epoch %d | train mse %.4f | val mse %.4f | val R2 %.4f | %.0fs",
                    epoch, rec["train_mse"], val["mse"], val["r2"], rec["seconds"])

        if val["mse"] < best_mse - 1e-6:
            best_mse, bad_epochs = val["mse"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                LOGGER.info("Early stopping after epoch %d (best val mse %.4f)", epoch, best_mse)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def trainable_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Only parameters that were trained (LoRA adapters, autoencoder, head): a few MB, not the full backbone."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in keep}


__all__ = ["PostDataset", "Collator", "TrainConfig", "make_loader", "train", "predict", "trainable_state_dict"]
