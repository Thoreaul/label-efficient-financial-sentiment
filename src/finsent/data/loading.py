"""Prepared posts joined with teacher scores, and cached tokenization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import paths


def load_prepared(cfg: dict) -> pd.DataFrame:
    """``posts.parquet`` joined one-to-one with ``targets.parquet`` (teacher scores) on ``post_id``."""
    pdir = paths(cfg)["processed_dir"]
    posts = pd.read_parquet(pdir / "posts.parquet")
    targets = pd.read_parquet(pdir / "targets.parquet")
    df = posts.merge(targets, on="post_id", how="inner", validate="one_to_one")
    if len(df) != len(posts):
        raise RuntimeError("targets.parquet does not cover every prepared post; rerun the teacher scoring")
    return df


def tokenize_cached(cfg: dict, texts: pd.Series, post_ids: np.ndarray) -> list[np.ndarray]:
    """Token ids of every post for ``model.text_model``, cached in ``processed_dir`` (keyed by model
    name and maximum length, invalidated when the post ids change)."""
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
