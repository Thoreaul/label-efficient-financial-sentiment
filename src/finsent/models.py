"""Sentiment model: FinBERT text encoder (LoRA or full fine-tuning) + metadata denoising autoencoder.

``SentimentModel`` concatenates the [CLS] embedding of the post with the latent code of its
metadata and maps the result to one score through a small MLP head. The same architecture is
trained with a weak objective (regress the teacher-ensemble score) or a supervised one (BCE on
self-reported stance), so stage-1 weights load directly into a stage-2 model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.schema import FeatureInfo


def embedding_dim(cardinality: int, max_dim: int = 32) -> int:
    """Rule-of-thumb embedding size ~ 1.6 * K^0.56, clipped to [4, max_dim]."""
    return int(min(max_dim, max(4, round(1.6 * cardinality**0.56))))


# Metadata autoencoder
class MetadataEncoder(nn.Module):
    """Standardized dense features + multi-hot flags + one embedding per categorical field -> z.

    An embedding lookup is the same linear map as multiplying a one-hot vector
    by a weight matrix, without materializing thousands of zero columns.
    """

    def __init__(
        self,
        info: FeatureInfo,
        latent_dim: int = 128,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        max_emb_dim: int = 32,
    ):
        super().__init__()
        self.register_buffer("mean", torch.tensor(info.dense_mean or [], dtype=torch.float32), persistent=True)
        self.register_buffer("std", torch.tensor(info.dense_std or [], dtype=torch.float32), persistent=True)
        self.embeddings = nn.ModuleList(nn.Embedding(k, embedding_dim(k, max_emb_dim)) for k in info.cardinalities)
        in_dim = len(info.dense) + len(info.multi_hot) + sum(e.embedding_dim for e in self.embeddings)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim)
        )

    def standardize(self, dense: torch.Tensor) -> torch.Tensor:
        return (dense - self.mean) / self.std if dense.shape[1] else dense

    def forward(self, dense_std: torch.Tensor, multi: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        """``dense_std`` is already standardized (see :meth:`standardize`)."""
        parts = [dense_std, multi]
        parts += [emb(cat[:, j]) for j, emb in enumerate(self.embeddings)]
        return self.mlp(torch.cat(parts, dim=-1))


class MetadataDecoder(nn.Module):
    """Latent code -> reconstructions of the dense, multi-hot and categorical features."""

    def __init__(self, info: FeatureInfo, latent_dim: int = 128, hidden_dim: int = 512):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU())
        self.dense_head = nn.Linear(hidden_dim, len(info.dense)) if info.dense else None
        self.multi_head = nn.Linear(hidden_dim, len(info.multi_hot)) if info.multi_hot else None
        self.cat_heads = nn.ModuleList(nn.Linear(hidden_dim, k) for k in info.cardinalities)

    def forward(self, z: torch.Tensor) -> dict[str, object]:
        h = self.trunk(z)
        return {
            "dense": self.dense_head(h) if self.dense_head is not None else None,
            "multi": self.multi_head(h) if self.multi_head is not None else None,
            "cat": [head(h) for head in self.cat_heads],
        }


def reconstruction_loss(
    out: dict,
    dense_std: torch.Tensor,
    multi: torch.Tensor,
    cat: torch.Tensor,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[torch.Tensor, dict]:
    """Masked reconstruction loss matched to each feature type.

    * dense (standardized): MSE;
    * multi-hot: class-balanced BCE -- mean loss over active entries and over
      inactive entries, averaged, so rare positives count but predicting
      "everything active" is still penalized;
    * categorical: cross-entropy per field, with missing values (index 0)
      masked out via ``ignore_index``; averaged over observed fields.
    """
    zero = multi.new_zeros(())
    parts = {"dense": zero, "multi_hot": zero, "categorical": zero}
    if out["dense"] is not None:
        parts["dense"] = F.mse_loss(out["dense"].float(), dense_std)
    if out["multi"] is not None:
        bce = F.binary_cross_entropy_with_logits(out["multi"].float(), multi, reduction="none")
        pos, neg = multi, 1.0 - multi
        parts["multi_hot"] = 0.5 * (
            (bce * pos).sum() / pos.sum().clamp_min(1.0) + (bce * neg).sum() / neg.sum().clamp_min(1.0)
        )
    if out["cat"]:
        num, den = zero, zero
        for j, logits in enumerate(out["cat"]):
            t = cat[:, j]
            observed = (t > 0).sum()
            if observed > 0:
                num = num + F.cross_entropy(logits.float(), t, ignore_index=0, reduction="sum")
                den = den + observed
        parts["categorical"] = num / den.clamp_min(1)
    total = weights[0] * parts["dense"] + weights[1] * parts["multi_hot"] + weights[2] * parts["categorical"]
    return total, {k: v.detach() for k, v in parts.items()}


class MetadataAutoencoder(nn.Module):
    """Denoising autoencoder over user/asset metadata.

    In training mode each categorical field is replaced by "missing" and each
    dense / multi-hot entry is zeroed with probability ``mask_prob``; the
    decoder reconstructs the *uncorrupted* features, so the latent code must
    capture how fields co-vary rather than copy its input.
    """

    def __init__(
        self,
        info: FeatureInfo,
        latent_dim: int = 128,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        mask_prob: float = 0.15,
        recon_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ):
        super().__init__()
        self.encoder = MetadataEncoder(info, latent_dim, hidden_dim, dropout)
        self.decoder = MetadataDecoder(info, latent_dim, hidden_dim)
        self.mask_prob = mask_prob
        self.recon_weights = tuple(recon_weights)
        self.latent_dim = latent_dim

    def corrupt(self, dense_std, multi, cat):
        """Masked dense values are set to 0 in standardized space, i.e. to the training mean."""
        if not self.training or self.mask_prob <= 0:
            return dense_std, multi, cat
        p = self.mask_prob
        dense_std = dense_std * (torch.rand_like(dense_std) >= p)
        multi = multi * (torch.rand_like(multi) >= p)
        cat = cat.masked_fill(torch.rand(cat.shape, device=cat.device) < p, 0)
        return dense_std, multi, cat

    def forward(self, dense, multi, cat, with_loss: bool = True):
        dense_std = self.encoder.standardize(dense)
        z = self.encoder(*self.corrupt(dense_std, multi, cat))
        if not with_loss:
            return z, None, {}
        loss, parts = reconstruction_loss(self.decoder(z), dense_std, multi, cat, self.recon_weights)
        return z, loss, parts


# Text encoder
class LoRATextEncoder(nn.Module):
    """FinBERT with LoRA adapters on the attention projections (only adapters train)."""

    def __init__(
        self,
        model_name_or_path: str = "ProsusAI/finbert",
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
        target_modules=("query", "key", "value"),
        pooling: str = "cls",
        gradient_checkpointing: bool = False,
        full_finetune: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel

        base = AutoModel.from_pretrained(model_name_or_path)
        if gradient_checkpointing:
            base.gradient_checkpointing_enable()
        if full_finetune:
            self.backbone = base
        else:
            from peft import LoraConfig, TaskType, get_peft_model

            cfg = LoraConfig(
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                bias="none",
                target_modules=list(target_modules),
                task_type=TaskType.FEATURE_EXTRACTION,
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
# Full model
# --------------------------------------------------------------------------- #
class SentimentModel(nn.Module):
    """[text embedding ; metadata latent] -> MLP -> one score per post.

    ``objective="weak"``: tanh output regressed on the teacher-ensemble score.
    ``objective="supervised"``: raw logit for P(bullish), trained with BCE on
    self-reported stance. The head is shared, so a weak model can be
    fine-tuned as a supervised one (two-stage training) without new layers.
    """

    def __init__(
        self,
        info: FeatureInfo | None,
        text_model: str = "ProsusAI/finbert",
        use_text: bool = True,
        use_metadata: bool = True,
        objective: str = "weak",
        latent_dim: int = 128,
        ae_hidden_dim: int = 512,
        head_hidden_dim: int = 128,
        dropout: float = 0.1,
        mask_prob: float = 0.15,
        recon_weights=(1.0, 1.0, 1.0),
        lora: dict | None = None,
    ):
        super().__init__()
        if not (use_text or use_metadata):
            raise ValueError("At least one modality must be enabled.")
        if objective not in {"weak", "supervised"}:
            raise ValueError(objective)
        self.use_text, self.use_metadata, self.objective = use_text, use_metadata, objective
        fused = 0
        if use_metadata:
            self.metadata = MetadataAutoencoder(info, latent_dim, ae_hidden_dim, dropout, mask_prob, recon_weights)
            fused += latent_dim
        if use_text:
            self.text = LoRATextEncoder(text_model, **(lora or {}))
            fused += self.text.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(fused),
            nn.Linear(fused, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 1),
        )

    def forward(self, batch: dict, with_recon: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        feats, recon = [], None
        if self.use_metadata:
            z, recon, _ = self.metadata(batch["dense"], batch["multi"], batch["cat"], with_loss=with_recon)
            feats.append(z)
        if self.use_text:
            feats.append(self.text(batch["input_ids"], batch["attention_mask"]))
        out = self.head(torch.cat([f.float() for f in feats], dim=-1)).squeeze(-1)
        if self.objective == "weak":
            out = torch.tanh(out)
        if recon is None:
            recon = out.new_zeros(())
        return out, recon
