"""Entities in posts: BERT-based NER, a FIBO financial-term lexicon, and fuzzy keyword filters."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Transformer NER
# --------------------------------------------------------------------------- #
def extract_entities(texts: list[str], model: str = "dslim/bert-base-NER", batch_size: int = 64,
                     device: int | str | None = None, min_score: float = 0.5) -> pd.DataFrame:
    """Batched token-classification NER with sub-word aggregation.

    Returns one row per entity mention: post index, type, surface form, score.
    WordPiece fragments (``##SG``) are merged by ``aggregation_strategy="first"``
    rather than "simple", which split words in the original exploration.
    """
    from transformers import pipeline

    if device is None:
        import torch
        device = 0 if torch.cuda.is_available() else -1
    ner = pipeline("token-classification", model=model, aggregation_strategy="first", device=device)
    rows = []
    for i, ents in enumerate(ner(texts, batch_size=batch_size)):
        for e in ents:
            if e["score"] >= min_score:
                rows.append({"post": i, "type": e["entity_group"], "text": e["word"].strip(),
                             "score": float(e["score"]), "start": e["start"], "end": e["end"]})
    return pd.DataFrame(rows, columns=["post", "type", "text", "score", "start", "end"])


# --------------------------------------------------------------------------- #
# Financial-term lexicon (FIBO ontology + term lists)
# --------------------------------------------------------------------------- #
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def normalize_term(term: str) -> str:
    """``AcceptorConfiguration`` -> ``acceptor configuration``; ``MiFIDSecurity`` -> ``mi fid security``."""
    return re.sub(r"\s+", " ", _CAMEL.sub(" ", str(term))).strip().lower()


def build_lexicon(fibo_json: list[str | Path] = (), dictionary_csv: list[str | Path] = (),
                  min_len: int = 3) -> list[str]:
    """Deduplicated, normalized term list from FIBO JSON exports and term CSVs."""
    terms: list[str] = []
    for p in fibo_json:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for rec in data:
            rec = rec.get("definition", rec) if isinstance(rec, dict) else rec
            if isinstance(rec, dict):
                terms.append(rec.get("term", ""))
                terms.extend(rec.get("alt_labels") or [])
    for p in dictionary_csv:
        terms.extend(pd.read_csv(p, usecols=["term"])["term"].dropna().tolist())
    norm = pd.Series(terms, dtype=str).map(normalize_term)
    norm = norm[norm.str.len() >= min_len].drop_duplicates().sort_values()
    LOGGER.info("Lexicon: %d unique terms", len(norm))
    return norm.tolist()


def match_lexicon(texts: list[str], terms: list[str]) -> list[list[str]]:
    """Exact multi-term matching with a trie (FlashText).

    Runs in O(len(text)) per post independent of the lexicon size, versus
    O(len(text) x n_terms) for a loop of ``str.find`` / regex alternations.
    """
    from flashtext import KeywordProcessor

    kp = KeywordProcessor(case_sensitive=False)
    kp.add_keywords_from_list(list(terms))
    return [kp.extract_keywords(t) for t in texts]


def top_terms(matches: list[list[str]], k: int = 30) -> pd.DataFrame:
    c = Counter(t for m in matches for t in set(m))
    return pd.DataFrame(c.most_common(k), columns=["term", "n_posts"])


# --------------------------------------------------------------------------- #
# Fuzzy keyword filter (e.g. all posts about Apple / GoPro)
# --------------------------------------------------------------------------- #
def fuzzy_filter(texts: list[str], keywords: list[str], threshold: float = 80.0,
                 workers: int = -1) -> np.ndarray:
    """Boolean mask of posts containing any keyword up to small misspellings.

    ``rapidfuzz.process.cdist`` scores every (post, keyword) pair with
    ``partial_ratio`` (best-aligned substring similarity) in C++ across all
    cores, returning an [n_posts, n_keywords] score matrix. This replaces a
    Python sliding-window search over every post.
    """
    from rapidfuzz import fuzz, process

    lowered = [t.lower() for t in texts]
    scores = process.cdist(lowered, [k.lower() for k in keywords], scorer=fuzz.partial_ratio,
                           dtype=np.uint8, workers=workers)
    return (scores >= threshold).any(axis=1)
