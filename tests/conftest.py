"""Tiny offline stand-ins for FinBERT / RoBERTa so tests run on CPU without downloads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

WORDS = ("stock up down buy sell bullish bearish earnings beat miss great terrible long short "
         "apple tesla market price today calls puts moon crash good bad").split()


@pytest.fixture(scope="session")
def tiny_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "$", ".", ",", "!"] + WORDS
    (root / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(vocab_file=str(root / "vocab.txt"), do_lower_case=True)
    cfg = dict(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
               intermediate_size=64, max_position_embeddings=64)
    torch.manual_seed(0)
    enc_dir, clf_dir = root / "encoder", root / "classifier"
    BertModel(BertConfig(**cfg)).save_pretrained(enc_dir)
    tok.save_pretrained(enc_dir)
    clf_cfg = BertConfig(**cfg, num_labels=3, id2label={0: "positive", 1: "negative", 2: "neutral"},
                         label2id={"positive": 0, "negative": 1, "neutral": 2})
    BertForSequenceClassification(clf_cfg).save_pretrained(clf_dir)
    tok.save_pretrained(clf_dir)
    return {"encoder": str(enc_dir), "classifier": str(clf_dir)}


def make_posts(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Synthetic table: text, continuous, multi-hot and one-hot columns."""
    rng = np.random.default_rng(seed)
    texts = [" ".join(rng.choice(WORDS, size=rng.integers(3, 15))) + (" nan" if i % 3 == 0 else "")
             for i in range(n)]
    df = pd.DataFrame({
        "num_a": rng.normal(size=n), "num_b": rng.normal(size=n),
        "num_c": rng.normal(size=n), "num_d": rng.normal(size=n),
    })
    for c in ["flagA", "flagB", "flagC", "flagD", "flagE"]:
        df[c] = rng.integers(0, 2, size=n)
    colors = ["red", "green", "blue", "nan"]
    pick = rng.integers(0, len(colors), size=n)
    for j, s in enumerate(colors):
        df[f"color_{s}"] = (pick == j).astype(float)
    sz = rng.integers(0, 3, size=n)              # 2 -> neither column active (missing)
    df["size_small"] = (sz == 0).astype(float)
    df["size_large"] = (sz == 1).astype(float)
    df["full_body"] = texts
    return df
