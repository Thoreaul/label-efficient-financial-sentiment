"""Tiny offline stand-ins for FinBERT / RoBERTa so tests run on CPU without downloads."""

from __future__ import annotations

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

from finsent.synthetic import NEG_WORDS, NEUTRAL_WORDS, POS_WORDS

WORDS = POS_WORDS + NEG_WORDS + NEUTRAL_WORDS


@pytest.fixture(scope="session")
def tiny_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "$", ".", ",", "!"] + WORDS + [f"t{i:02d}" for i in range(40)]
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
