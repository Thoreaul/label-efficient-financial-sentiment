"""Tiny offline stand-ins for FinBERT / RoBERTa so tests run on CPU without downloads."""

from __future__ import annotations

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

from finsent.data.synthetic import NEG_WORDS, NEUTRAL_WORDS, POS_WORDS

WORDS = POS_WORDS + NEG_WORDS + NEUTRAL_WORDS


def _wordpiece_tokenizer(vocab: list[str]) -> BertTokenizerFast:
    """BERT-style tokenizer over a tiny vocabulary, built explicitly: recent transformers versions
    no longer read a bare ``vocab_file`` into the fast tokenizer (every word became [UNK])."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

    ids = {w: i for i, w in enumerate(vocab)}
    tk = Tokenizer(models.WordPiece(vocab=ids, unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", ids["[CLS]"]), ("[SEP]", ids["[SEP]"])],
    )
    return BertTokenizerFast(
        tokenizer_object=tk,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


@pytest.fixture(scope="session")
def tiny_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    vocab = (
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "$", ".", ",", "!"] + WORDS + [f"t{i:02d}" for i in range(40)]
    )
    (root / "vocab.txt").write_text("\n".join(vocab))
    tok = _wordpiece_tokenizer(vocab)
    cfg = dict(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    enc_dir, clf_dir = root / "encoder", root / "classifier"
    BertModel(BertConfig(**cfg)).save_pretrained(enc_dir)
    tok.save_pretrained(enc_dir)
    clf_cfg = BertConfig(
        **cfg,
        num_labels=3,
        id2label={0: "positive", 1: "negative", 2: "neutral"},
        label2id={"positive": 0, "negative": 1, "neutral": 2},
    )
    BertForSequenceClassification(clf_cfg).save_pretrained(clf_dir)
    tok.save_pretrained(clf_dir)
    return {"encoder": str(enc_dir), "classifier": str(clf_dir)}
