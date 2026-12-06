"""Discussion topics: LDA (bag of words) and BERTopic (sentence embeddings).

Heavy optional dependencies (gensim, bertopic, sentence-transformers) are
imported lazily so the core training pipeline does not require them.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

LOGGER = logging.getLogger(__name__)

# Platform boilerplate that otherwise dominates every topic.
DOMAIN_STOPWORDS = {"http", "https", "www", "com", "amp", "quot", "stks", "eod", "nan", "rt"}
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS


def tokenize_for_lda(texts: pd.Series, min_len: int = 3) -> list[list[str]]:
    """Lower-case word tokens without URLs, tickers, numbers or stopwords (vectorized via pandas .str)."""
    s = (texts.str.lower()
         .str.replace(r"https?://\S+|www\.\S+", " ", regex=True)
         .str.replace(r"[$#@]\w+", " ", regex=True)        # tickers, hashtags, mentions
         .str.findall(rf"[a-z]{{{min_len},}}"))
    return [[w for w in toks if w not in STOPWORDS] for toks in s]


def fit_lda(tokens: list[list[str]], num_topics: int = 10, passes: int = 5, seed: int = 42,
            no_below: int = 5, no_above: float = 0.5, workers: int | None = None):
    """Multicore LDA plus c_v coherence. Returns (model, dictionary, coherence)."""
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel, LdaMulticore

    dic = Dictionary(tokens)
    dic.filter_extremes(no_below=no_below, no_above=no_above)
    corpus = [dic.doc2bow(t) for t in tokens]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    lda = LdaMulticore(corpus=corpus, id2word=dic, num_topics=num_topics, passes=passes,
                       random_state=seed, workers=workers, chunksize=2000)
    coherence = CoherenceModel(model=lda, texts=tokens, dictionary=dic, coherence="c_v",
                               processes=workers).get_coherence()
    LOGGER.info("LDA k=%d coherence c_v=%.4f", num_topics, coherence)
    return lda, dic, float(coherence)


def lda_topic_table(lda, num_words: int = 10) -> pd.DataFrame:
    rows = []
    for k in range(lda.num_topics):
        for rank, (w, p) in enumerate(lda.show_topic(k, topn=num_words)):
            rows.append({"topic": k, "rank": rank, "word": w, "weight": float(p)})
    return pd.DataFrame(rows)


def fit_bertopic(texts: list[str], embedding_model: str = "all-MiniLM-L6-v2", batch_size: int = 256,
                 min_topic_size: int = 30, seed: int = 42, device: str | None = None):
    """BERTopic on pre-computed, batched, L2-normalized sentence embeddings.

    Embeddings are computed once (GPU, large batches) and passed in, so they
    can be reused for visualization without re-encoding the corpus.
    """
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from umap import UMAP

    encoder = SentenceTransformer(embedding_model, device=device)
    emb = encoder.encode(texts, batch_size=batch_size, show_progress_bar=True,
                         convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed)
    model = BERTopic(embedding_model=encoder, umap_model=umap_model, min_topic_size=min_topic_size,
                     calculate_probabilities=False, verbose=True)
    topics, _ = model.fit_transform(texts, emb)
    return model, np.asarray(topics), emb
