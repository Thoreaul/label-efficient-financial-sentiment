"""One experiment run = (method, label fraction, seed) -> metrics + predictions on disk.

Every method -- neural or baseline -- is evaluated by :func:`evaluate_scores`
on exactly the same posts, so all numbers in the results table are comparable.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import UNLABELED, FeatureInfo, assign_group_splits, label_subsample, pseudo_user_key
from .evaluate import (bootstrap_metric_ci, choose_threshold, classification_metrics, regression_metrics)
from .utils import get_device, git_commit, load_json, save_json, set_seed

LOGGER = logging.getLogger(__name__)


# Paths and loading
def paths(cfg: dict) -> dict[str, Path]:
    p = cfg["paths"]
    return {k: Path(v) for k, v in p.items()}


def run_dir(cfg: dict, method: str, frac: float, seed: int) -> Path:
    return paths(cfg)["output_dir"] / "runs" / method / f"frac{frac:g}" / f"seed{seed}"


def load_prepared(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Prepared posts joined with teacher scores / targets and the split column."""
    pdir = paths(cfg)["processed_dir"]
    posts = pd.read_parquet(pdir / "posts.parquet")
    targets = pd.read_parquet(pdir / "targets.parquet")
    df = posts.merge(targets, on="post_id", how="inner", validate="one_to_one")
    if len(df) != len(posts):
        raise RuntimeError("targets.parquet does not cover every prepared post; rerun build_targets.py")
    sp = (cfg.get("data") or {}).get("split") or {}
    if sp.get("by", "text") == "pseudo_user":
        # user-disjoint evaluation: re-split so that no (pseudo-)user appears in two splits
        s = cfg["data"].get("splits", {"val": 0.1, "test": 0.2})
        key = pseudo_user_key(df, sp["key"])
        df["split_text"] = df["split"]
        df["split"] = assign_group_splits(key, s["val"], s["test"])
        crossing = df[df.duplicated("text", keep=False)].groupby("text")["split"].nunique().gt(1).sum()
        LOGGER.info("pseudo-user split: %d users; split sizes %s; duplicate texts crossing splits: %d",
                    key.nunique(), df["split"].value_counts().to_dict(), int(crossing))
    elif sp.get("by", "text") != "text":
        raise ValueError(f"Unknown split.by={sp.get('by')!r}")
    return df, load_json(pdir / "vocab.json")


def method_cfg(cfg: dict, method: str) -> dict:
    try:
        return dict(cfg["methods"][method])
    except KeyError as e:
        raise KeyError(f"Unknown method {method!r}; defined: {sorted(cfg['methods'])}") from e


# Shared evaluation
def evaluate_scores(df: pd.DataFrame, score: np.ndarray, n_boot: int = 2000, seed: int = 0,
                    weak_scale: bool = False) -> tuple[dict, pd.DataFrame]:
    """Evaluate one score per post.

     threshold for macro-F1 / balanced accuracy chosen on labeled validation posts;
     AUC (+ bootstrap CI), macro-F1, balanced accuracy on labeled test posts;
     agreement with the teacher-ensemble target on all test posts
      (MSE/R^2 only when the score lives on the target's [-1, 1] scale).
    """
    split, stance = df["split"].to_numpy(), df["stance"].to_numpy()
    va = (split == "val") & (stance != UNLABELED)
    te = (split == "test") & (stance != UNLABELED)
    thr = choose_threshold(stance[va], score[va])
    test = classification_metrics(stance[te], score[te], thr)
    test["auc_ci95"] = bootstrap_metric_ci(stance[te], score[te], n_boot=n_boot, seed=seed)
    val = classification_metrics(stance[va], score[va], thr)

    all_te = split == "test"
    agree = regression_metrics(df.loc[all_te, "target_pca"].to_numpy(), score[all_te])
    if not weak_scale:
        agree = {k: agree[k] for k in ("spearman", "pearson", "n")}
    metrics = {"test": test, "val": {"auc": val["auc"], "macro_f1": val["macro_f1"]},
               "agreement_with_ensemble_test": agree}
    keep = split != "train"
    preds = pd.DataFrame({"post_id": df.loc[keep, "post_id"].to_numpy(), "split": split[keep],
                          "score": score[keep].astype(np.float32)})
    return metrics, preds


def write_run(out: Path, metrics: dict, preds: pd.DataFrame, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out / "predictions.parquet", index=False)
    save_json({**meta, "git_commit": git_commit(), **metrics}, out / "metrics.json")


# Neural methods
def tokenize_cached(cfg: dict, texts: pd.Series, post_ids: np.ndarray) -> list[np.ndarray]:
    from transformers import AutoTokenizer

    mcfg = cfg["model"]
    name = mcfg["text_model"]
    cache = paths(cfg)["processed_dir"] / f"tokens_{Path(name).name}_{mcfg['max_length']}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if np.array_equal(z["post_id"], post_ids):
            return list(z["ids"])
    tok = AutoTokenizer.from_pretrained(name)
    ids = tok(texts.tolist(), truncation=True, max_length=mcfg["max_length"], padding=False)["input_ids"]
    arr = np.empty(len(ids), dtype=object)
    arr[:] = [np.asarray(x, dtype=np.int32) for x in ids]
    np.savez(cache, post_id=post_ids, ids=arr)
    return list(arr)


def build_model(cfg: dict, m: dict, info: FeatureInfo):
    from .models import SentimentModel

    mc = cfg["model"]
    lora = {**mc["lora"], **(m.get("lora") or {})}          # method-level overrides, e.g. full fine-tuning
    lora["target_modules"] = tuple(lora["target_modules"])
    return SentimentModel(
        info, text_model=mc["text_model"], use_text=m.get("text", True), use_metadata=m.get("metadata", False),
        objective=m["objective"], latent_dim=mc["latent_dim"], ae_hidden_dim=mc["ae_hidden_dim"],
        head_hidden_dim=mc["head_hidden_dim"], dropout=mc["dropout"], mask_prob=m.get("mask_prob", mc["mask_prob"]),
        recon_weights=tuple(mc["recon_weights"]), lora=lora,
    )


def run_neural(cfg: dict, method: str, seed: int, frac: float = 1.0, device=None, force: bool = False) -> Path:
    import torch

    from .train import PostArrays, TrainConfig, fit, predict, trainable_state

    m = method_cfg(cfg, method)
    if m["objective"] == "weak":
        frac = 1.0                                     # weak supervision uses no labels
    out = run_dir(cfg, method, frac, seed)
    if (out / "metrics.json").exists() and not force:
        LOGGER.info("Skip %s (done)", out)
        return out
    set_seed(seed)
    device = device or get_device()
    df, vocab = load_prepared(cfg)
    info = FeatureInfo.from_dict(load_json(paths(cfg)["processed_dir"] / "feature_info.json"))
    drop = set(m.get("drop_fields") or [])
    if drop:
        info = FeatureInfo(info.dense, info.multi_hot, [f for f in info.categorical if f not in drop],
                           [k for f, k in zip(info.categorical, info.cardinalities) if f not in drop],
                           info.dense_mean, info.dense_std)

    ids = tokenize_cached(cfg, df["text"], df["post_id"].to_numpy())
    weak = df[f"target_{cfg['labels']['ensemble']}"].to_numpy(np.float32)
    arrays = PostArrays.build(df, info, ids, weak)
    split, stance = df["split"].to_numpy(), df["stance"].to_numpy()

    train_all = np.flatnonzero(split == "train")
    if m["objective"] == "weak":
        train_idx = train_all
        val_idx = np.flatnonzero(split == "val")
    else:
        train_idx = label_subsample(stance, train_all, frac, seed)
        val_idx = np.flatnonzero((split == "val") & (stance != UNLABELED))

    model = build_model(cfg, m, info)
    if m.get("init_from"):
        src = run_dir(cfg, m["init_from"], 1.0, seed) / "weights.pt"
        if not src.exists():
            raise FileNotFoundError(f"{method} needs {src}; run {m['init_from']} (seed {seed}) first")
        missing, unexpected = model.load_state_dict(torch.load(src, map_location="cpu"), strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys when initializing from {src}: {unexpected[:5]}")
        LOGGER.info("Initialized from %s", src)

    pretrain_losses = []
    if m.get("metadata", False) and m.get("pretrain_metadata_epochs", 0):
        from .train import pretrain_metadata
        # self-supervised on the metadata of training*posts only
        pretrain_losses = pretrain_metadata(model, arrays, train_all, m["pretrain_metadata_epochs"], device, seed=seed)

    tcfg = TrainConfig(**{**cfg["train"], **(m.get("train") or {})})
    if not m.get("metadata", False):
        tcfg.recon_alpha = 0.0
    from transformers import AutoTokenizer
    pad_id = AutoTokenizer.from_pretrained(cfg["model"]["text_model"]).pad_token_id or 0

    t0 = time.time()
    model, history = fit(model, arrays, train_idx, val_idx, tcfg, device, seed, pad_id)
    train_seconds = time.time() - t0
    eval_idx = np.arange(len(df))
    eval_idx = eval_idx[split != "train"]
    s = np.full(len(df), np.nan, np.float32)
    s[eval_idx] = predict(model, arrays, eval_idx, device, tcfg.eval_batch_size, pad_id, tcfg.num_workers)

    metrics, preds = evaluate_scores(df, s, cfg["eval"]["n_boot"], seed, weak_scale=m["objective"] == "weak")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta = {"method": method, "method_cfg": m, "seed": seed, "label_frac": frac, "n_train_posts": int(len(train_idx)),
            "trainable_params": int(n_train), "total_params": int(sum(p.numel() for p in model.parameters())),
            "train_seconds": train_seconds, "history": history, "metadata_pretrain_losses": pretrain_losses,
            "device": str(device)}
    write_run(out, metrics, preds, meta)
    if m["objective"] == "weak":
        torch.save(trainable_state(model), out / "weights.pt")
    LOGGER.info("%s frac=%g seed=%d | test AUC %.4f | macro-F1 %.4f", method, frac, seed,
                metrics["test"]["auc"], metrics["test"]["macro_f1"])
    return out
