"""The protocol's data context: author-disjoint split, author clusters, weak targets and the
budget draws, computed once per process.

The split is a fresh partition of the authors (salted, so the test posts of an earlier protocol
version stay unseen). Everything unsupervised -- PCA weights of the teacher ensemble, dense-feature
standardization -- is refit on this split's training posts.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import paths
from ..data.loading import load_prepared, tokenize_cached
from ..data.schema import UNLABELED, FeatureInfo
from ..data.splits import assign_group_splits, budget_indices, hybrid_key
from ..teachers import fit_pca_weights
from ..utils import get_device, load_json
from .design import exp_cfg


@dataclass
class Context:
    """Everything the stages share: posts, split, labels, author clusters, targets, arrays."""

    cfg: dict
    df: pd.DataFrame
    split: np.ndarray
    stance: np.ndarray
    cluster: np.ndarray  # int codes of the author key
    info: FeatureInfo
    pool: np.ndarray  # training-split posts (unlabeled pool)
    val_lab: np.ndarray  # labeled posts of the validation split (oracle sensitivity only)
    test_lab: np.ndarray  # labeled posts of the test split (scored only by the final report)
    targets: dict  # weak targets on all posts
    pca: dict
    split_stats: dict
    arrays: object = None
    pad_id: int = 0
    device: object = None

    def weak_target(self, name: str, seed: int) -> np.ndarray:
        """Stage-1 target ``name`` (see :data:`~finsent.protocol.design.WEAK_TARGETS`)."""
        if name == "shuffled":
            # permute within each split: same marginal distribution, no relation to the text
            t = self.targets["pca"].copy()
            rng = np.random.default_rng([int(seed), 4242])
            for s in ("train", "val", "test"):
                idx = np.flatnonzero(self.split == s)
                t[idx] = t[rng.permutation(idx)]
            return t
        return self.targets[name]


def load_context(cfg: dict, with_text: bool = True, device=None) -> Context:
    """Build the context; ``with_text`` also tokenizes the posts and builds the training arrays."""
    t = exp_cfg(cfg)
    df = load_prepared(cfg)
    text_split = df["split"].to_numpy()  # text-hash split of the preparation step
    sp = dict(t["split"])
    if not sp.get("key"):  # reuse the private author-key fields of data.split
        sp["key"] = ((cfg.get("data") or {}).get("split") or {}).get("key") or []
    if not sp["key"]:
        raise ValueError("no author-key fields: set experiment.split.key (or data.split.key) in the private config")
    info0 = FeatureInfo.from_dict(load_json(paths(cfg)["processed_dir"] / "feature_info.json"))
    key, kstats = hybrid_key(df, sp["key"], info0.dense, float(t["max_cluster_frac"]))
    if sp.get("by", "pseudo_user") == "pseudo_user":
        s = cfg["data"].get("splits", {"val": 0.1, "test": 0.2})
        split = assign_group_splits(key, s["val"], s["test"], salt=sp["salt"])
    elif sp["by"] == "text":
        split = text_split
    else:
        raise ValueError(sp["by"])
    df = df.copy()
    df["split"] = split
    stance = df["stance"].to_numpy()
    train = split == "train"

    # unsupervised statistics are refit on this split's training posts
    names = cfg["labels"]["teachers"]
    S = df[names].to_numpy(np.float64)
    w = fit_pca_weights(S[train], names)
    single = names[int(np.argmax(w.weights))]
    targets = {
        "pca": w.combine(S).astype(np.float32),
        "mean": S.mean(1).astype(np.float32),
        "single": df[single].to_numpy(np.float32),
    }
    if info0.dense:
        d = df.loc[train, info0.dense].to_numpy(np.float64)
        info = dataclasses.replace(info0, dense_mean=d.mean(0).tolist(), dense_std=np.maximum(d.std(0), 1e-6).tolist())
    else:
        info = info0

    lab = stance != UNLABELED
    split_stats = {
        "by": sp.get("by", "pseudo_user"),
        "salt": sp.get("salt"),
        "author_key": kstats,
        "posts": {s: int((split == s).sum()) for s in ("train", "val", "test")},
        "labeled": {s: int(((split == s) & lab).sum()) for s in ("train", "val", "test")},
    }
    ctx = Context(
        cfg=cfg,
        df=df,
        split=split,
        stance=stance,
        cluster=pd.factorize(key)[0].astype(np.int64),
        info=info,
        pool=np.flatnonzero(train),
        val_lab=np.flatnonzero((split == "val") & lab),
        test_lab=np.flatnonzero((split == "test") & lab),
        targets=targets,
        pca={**w.to_dict(), "single_teacher": single},
        split_stats=split_stats,
    )
    if with_text:
        from transformers import AutoTokenizer

        from ..training import PostArrays

        ids = tokenize_cached(cfg, df["text"], df["post_id"].to_numpy())
        ctx.arrays = PostArrays.build(df, info, ids, targets["pca"])
        ctx.pad_id = AutoTokenizer.from_pretrained(cfg["model"]["text_model"]).pad_token_id or 0
        ctx.device = device or get_device()
    return ctx


def budget_split(ctx: Context, b, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The budget's training and validation posts under the configured grouping
    (``experiment.budget_val_by``: ``author`` by default; ``post`` only for the analysis of
    post-level validation)."""
    t = exp_cfg(ctx.cfg)
    by = t.get("budget_val_by", "author")
    if by not in ("author", "post"):
        raise ValueError(f"budget_val_by must be 'author' or 'post', not {by!r}")
    return budget_indices(
        ctx.stance, ctx.pool, b, seed, float(t["budget_val_frac"]), cluster=ctx.cluster if by == "author" else None
    )


def write_predictions(ctx: Context, out: Path, parts: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """``predictions.parquet`` with columns ``post_id``, ``part`` (budget_val / val / test), ``score``."""
    frames = [
        pd.DataFrame({"post_id": ctx.df["post_id"].to_numpy()[idx], "part": p, "score": s.astype(np.float32)})
        for p, (idx, s) in parts.items()
    ]
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
