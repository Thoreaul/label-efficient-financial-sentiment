"""Data loading, text cleaning, metadata schema inference and leakage-safe splits.

The input table has one row per post: a ``full_body`` text column plus
numeric metadata columns that are either continuous (already standardized),
multi-hot, or one-hot encoded as ``<field>_<value>``.
"""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

LOGGER = logging.getLogger(__name__)

TEXT_COL = "full_body"


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #
def clean_text(texts: pd.Series) -> pd.Series:
    """Vectorized cleaning of StockTwits post bodies.

    * decodes HTML entities (``I&#39;m`` -> ``I'm``, ``&amp;`` -> ``&``);
    * removes a trailing literal ``nan`` left when an empty field is
      concatenated to the text (``"... OK with that. nan"``);
    * collapses whitespace.

    Tickers (``$AAPL``), mentions and hashtags are kept: they carry signal for
    the sentiment models.
    """
    s = texts.fillna("").astype(str)
    s = s.map(html.unescape)
    s = s.str.replace(r"(?:\s+|^)nan\s*$", "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


# --------------------------------------------------------------------------- #
# Metadata schema
# --------------------------------------------------------------------------- #
@dataclass
class MetadataSchema:
    """Column layout of the metadata block.

    The binary block is stored as ``multi_hot`` columns followed by the
    concatenation of all one-hot groups, in the order of ``one_hot_groups``.
    """

    dense_cols: list[str]
    multi_hot_cols: list[str]
    one_hot_groups: dict[str, list[str]] = field(default_factory=dict)

    @property
    def binary_cols(self) -> list[str]:
        cols = list(self.multi_hot_cols)
        for group in self.one_hot_groups.values():
            cols.extend(group)
        return cols

    @property
    def n_dense(self) -> int:
        return len(self.dense_cols)

    @property
    def n_multi_hot(self) -> int:
        return len(self.multi_hot_cols)

    @property
    def n_binary(self) -> int:
        return len(self.binary_cols)

    @property
    def input_dim(self) -> int:
        return self.n_dense + self.n_binary

    def group_slices(self) -> list[tuple[int, int]]:
        """[start, end) of every one-hot group inside the *binary* block."""
        slices, start = [], self.n_multi_hot
        for group in self.one_hot_groups.values():
            slices.append((start, start + len(group)))
            start += len(group)
        return slices

    def to_dict(self) -> dict:
        return {
            "dense_cols": self.dense_cols,
            "multi_hot_cols": self.multi_hot_cols,
            "one_hot_groups": self.one_hot_groups,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MetadataSchema":
        return cls(d["dense_cols"], d["multi_hot_cols"], d["one_hot_groups"])


def infer_schema(df: pd.DataFrame, text_col: str = TEXT_COL) -> MetadataSchema:
    """Infer dense / multi-hot / one-hot columns from values and names.

    * dense: numeric columns whose values are not all in {0, 1};
    * one-hot group: >= 2 binary columns sharing a ``prefix_`` whose row sums
      never exceed 1 (e.g. ``color_red``, ``color_blue``, ...);
    * multi-hot: every other binary column.
    """
    meta = df.drop(columns=[text_col])
    values = meta.to_numpy(dtype=np.float32, na_value=0.0)
    is_binary = np.all((values == 0) | (values == 1), axis=0)

    dense_cols = [c for c, b in zip(meta.columns, is_binary) if not b]
    binary_cols = [c for c, b in zip(meta.columns, is_binary) if b]

    by_prefix: dict[str, list[str]] = {}
    for c in binary_cols:
        if "_" in c:
            by_prefix.setdefault(c.split("_", 1)[0], []).append(c)

    one_hot_groups: dict[str, list[str]] = {}
    grouped: set[str] = set()
    for prefix, cols in by_prefix.items():
        if len(cols) < 2:
            continue
        row_sums = meta[cols].fillna(0).to_numpy().sum(axis=1)
        if row_sums.max() <= 1:
            one_hot_groups[prefix] = cols
            grouped.update(cols)
        else:
            LOGGER.warning("Prefix %r has rows with >1 active column; treating as multi-hot.", prefix)

    multi_hot_cols = [c for c in binary_cols if c not in grouped]
    schema = MetadataSchema(dense_cols, multi_hot_cols, one_hot_groups)
    LOGGER.info(
        "Schema: %d dense, %d multi-hot, %d one-hot groups (%d columns) -> input dim %d",
        schema.n_dense, schema.n_multi_hot, len(one_hot_groups), len(grouped), schema.input_dim,
    )
    return schema


@dataclass
class MetadataMatrix:
    """Dense block (float32) + binary block kept sparse (CSR) until batching.

    A wide, sparse binary block is orders of magnitude smaller as CSR than as
    dense float32, so it is densified one mini-batch at a time.
    """

    dense: np.ndarray        # [N, n_dense] float32
    binary: sp.csr_matrix    # [N, n_binary] float32, 0/1

    def __len__(self) -> int:
        return self.dense.shape[0]

    def rows(self, idx: np.ndarray) -> np.ndarray:
        """Densify the given rows into one [len(idx), input_dim] float32 array."""
        return np.hstack([self.dense[idx], self.binary[idx].toarray()]).astype(np.float32, copy=False)

    def subset(self, idx: np.ndarray) -> "MetadataMatrix":
        return MetadataMatrix(self.dense[idx], self.binary[idx])


def build_metadata_matrix(df: pd.DataFrame, schema: MetadataSchema) -> MetadataMatrix:
    dense = df[schema.dense_cols].to_numpy(dtype=np.float32, na_value=0.0) if schema.dense_cols \
        else np.zeros((len(df), 0), dtype=np.float32)
    binary = sp.csr_matrix(df[schema.binary_cols].to_numpy(dtype=np.float32, na_value=0.0))
    return MetadataMatrix(dense=dense, binary=binary)


# --------------------------------------------------------------------------- #
# Loading and splitting
# --------------------------------------------------------------------------- #
def load_posts(path: str | Path, nrows: int | None = None, text_col: str = TEXT_COL) -> pd.DataFrame:
    """Read the post table, clean the text and drop empty posts.

    Text and metadata always come from the *same* rows, so they stay aligned.
    A ``post_id`` column records the original row number for traceability.
    """
    df = pd.read_csv(path, nrows=nrows, low_memory=False)
    if text_col not in df.columns:
        raise KeyError(f"Column {text_col!r} not found in {path}")
    df.insert(0, "post_id", np.arange(len(df)))
    df[text_col] = clean_text(df[text_col])
    n0 = len(df)
    df = df[df[text_col].str.len() > 0].reset_index(drop=True)
    LOGGER.info("Loaded %d posts (%d empty after cleaning dropped)", len(df), n0 - len(df))
    return df


def assign_splits(
    texts: pd.Series, val_frac: float = 0.1, test_frac: float = 0.1, salt: str = "finsent"
) -> np.ndarray:
    """Deterministic train/val/test assignment by hashing the normalized text.

    Hashing (rather than a random permutation) puts exact duplicates -- common
    on StockTwits because of bots and cross-posts -- into the same split, so
    the held-out set never contains a post the model was trained on.
    """
    norm = texts.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    h = pd.util.hash_pandas_object(salt + norm, index=False).to_numpy(dtype=np.uint64)
    u = (h % np.uint64(1_000_000)).astype(np.float64) / 1_000_000.0
    split = np.full(len(texts), "train", dtype=object)
    split[u < test_frac] = "test"
    split[(u >= test_frac) & (u < test_frac + val_frac)] = "val"
    return split
