"""Multimodal regressor: LoRA-tuned FinBERT text encoder + metadata autoencoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel

from .data import MetadataSchema


# --------------------------------------------------------------------------- #
# Masked reconstruction loss
# --------------------------------------------------------------------------- #
class MaskedReconstructionLoss(nn.Module):
    """Reconstruction loss matched to each metadata block's type.

    * continuous (standardized) features: MSE;
    * multi-hot fields: class-balanced binary
      cross-entropy -- the loss on active entries and on inactive entries is
      averaged separately under their masks and then combined, so the rare
      positives are not swamped by zeros, yet predicting "all ones" is still
      penalized;
    * one-hot groups: categorical cross-entropy over
      each group's logits. A group with no active column in a row is masked
      out of the loss for that row.

    Every group's cross-entropy is computed in one batched call by gathering
    the logits into a padded [batch, n_groups, max_group_size] tensor.
    """

    def __init__(self, schema: MetadataSchema, w_dense: float = 1.0, w_multi: float = 1.0, w_onehot: float = 1.0):
        super().__init__()
        self.n_dense = schema.n_dense
        self.n_multi = schema.n_multi_hot
        self.w = (w_dense, w_multi, w_onehot)

        slices = schema.group_slices()
        self.n_groups = len(slices)
        max_len = max((e - s for s, e in slices), default=1)
        index = torch.zeros(max(self.n_groups, 1), max_len, dtype=torch.long)
        valid = torch.zeros(max(self.n_groups, 1), max_len, dtype=torch.bool)
        for g, (s, e) in enumerate(slices):
            index[g, : e - s] = torch.arange(s, e)
            valid[g, : e - s] = True
        self.register_buffer("group_index", index, persistent=False)
        self.register_buffer("group_valid", valid, persistent=False)

    def forward(self, x: torch.Tensor, x_hat: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x, x_hat = x.float(), x_hat.float()
        d, m = self.n_dense, self.n_multi
        zero = x.new_zeros(())

        loss_dense = F.mse_loss(x_hat[:, :d], x[:, :d]) if d else zero

        if m:
            target, logits = x[:, d:d + m], x_hat[:, d:d + m]
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            pos, neg = target, 1.0 - target
            loss_pos = (bce * pos).sum() / pos.sum().clamp_min(1.0)
            loss_neg = (bce * neg).sum() / neg.sum().clamp_min(1.0)
            loss_multi = 0.5 * (loss_pos + loss_neg)
        else:
            loss_multi = zero

        if self.n_groups:
            bin_t, bin_l = x[:, d:], x_hat[:, d:]
            idx = self.group_index.unsqueeze(0).expand(x.size(0), -1, -1)          # [B, G, L]
            t = torch.gather(bin_t.unsqueeze(1).expand(-1, self.n_groups, -1), 2, idx)
            lg = torch.gather(bin_l.unsqueeze(1).expand(-1, self.n_groups, -1), 2, idx)
            lg = lg.masked_fill(~self.group_valid, float("-inf"))
            t = t * self.group_valid
            observed = t.sum(-1) > 0                                                # [B, G]
            logp = lg.log_softmax(-1).masked_fill(~self.group_valid, 0.0)
            nll = -(t * logp).sum(-1)                                               # [B, G]
            loss_onehot = (nll * observed).sum() / observed.sum().clamp_min(1)
        else:
            loss_onehot = zero

        total = self.w[0] * loss_dense + self.w[1] * loss_multi + self.w[2] * loss_onehot
        return total, {"dense": loss_dense.detach(), "multi_hot": loss_multi.detach(), "one_hot": loss_onehot.detach()}


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #
class MetadataAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 128, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return z, self.decoder(z)


class LoRATextEncoder(nn.Module):
    """FinBERT backbone with LoRA adapters on the attention projections.

    Only the adapters (~0.9M parameters, ~0.8% of the backbone at r=16) are trained.
    """

    def __init__(
        self,
        model_name_or_path: str = "ProsusAI/finbert",
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
        target_modules: tuple[str, ...] = ("query", "key", "value"),
        pooling: str = "cls",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        base = AutoModel.from_pretrained(model_name_or_path)
        if gradient_checkpointing:
            base.gradient_checkpointing_enable()
        cfg = LoraConfig(
            r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
            target_modules=list(target_modules), task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.backbone = get_peft_model(base, cfg)
        self.hidden_size = base.config.hidden_size
        if pooling not in {"cls", "mean"}:
            raise ValueError(pooling)
        self.pooling = pooling

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            return h[:, 0]
        mask = attention_mask.unsqueeze(-1).to(h.dtype)
        return (h * mask).sum(1) / mask.sum(1).clamp_min(1.0)


# --------------------------------------------------------------------------- #
# Fusion model
# --------------------------------------------------------------------------- #
class MultimodalSentimentRegressor(nn.Module):
    """Concatenate [metadata latent z ; text embedding] -> MLP -> tanh in [-1, 1].

    ``use_text`` / ``use_metadata`` switch off a branch for ablations.
    """

    def __init__(
        self,
        schema: MetadataSchema,
        text_model: str = "ProsusAI/finbert",
        latent_dim: int = 128,
        ae_hidden_dim: int = 512,
        head_hidden_dim: int = 128,
        dropout: float = 0.1,
        lora: dict | None = None,
        use_text: bool = True,
        use_metadata: bool = True,
        recon_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ):
        super().__init__()
        if not (use_text or use_metadata):
            raise ValueError("At least one modality must be enabled.")
        self.use_text, self.use_metadata = use_text, use_metadata

        fused_dim = 0
        if use_metadata:
            self.autoencoder = MetadataAutoencoder(schema.input_dim, latent_dim, ae_hidden_dim, dropout)
            self.recon_loss = MaskedReconstructionLoss(schema, *recon_weights)
            fused_dim += latent_dim
        if use_text:
            self.text_encoder = LoRATextEncoder(text_model, **(lora or {}))
            fused_dim += self.text_encoder.hidden_size

        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, head_hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 1),
        )

    def forward(
        self,
        metadata: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        feats, recon, parts = [], None, {}
        if self.use_metadata:
            z, x_hat = self.autoencoder(metadata)
            recon, parts = self.recon_loss(metadata, x_hat)
            feats.append(z)
        if self.use_text:
            feats.append(self.text_encoder(input_ids, attention_mask))
        fused = torch.cat([f.float() for f in feats], dim=-1)
        pred = torch.tanh(self.head(fused)).squeeze(-1)
        if recon is None:
            recon = pred.new_zeros(())
        return pred, recon, parts
