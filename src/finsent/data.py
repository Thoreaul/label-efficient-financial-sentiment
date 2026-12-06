"""Data preparation: raw wide CSV -> compact, leakage-safe post table.

The raw export has one row per post: a text column plus thousands of metadata
columns, most of them one-hot encodings ``<field>_<value>`` of a handful of
categorical fields. One of those one-hot groups is the poster's own
self-reported stance (bullish / bearish / none). That group is the *label*:
it is split off here and can never reach the model inputs.

The compact table stores each categorical field as one integer index
(0 = missing), which shrinks the data by ~2-3 orders of magnitude and lets the
model use embeddings instead of multiplying thousands of one-hot columns.
"""

from __future__ import annotations

import html
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

MISSING_SUFFIXES = ("nan", "None", "")     # one-hot columns that encode "value missing"
UNLABELED = -1


# Text
def clean_text(texts: pd.Series) -> pd.Series:
    """Vectorized cleaning: HTML entities, a trailing literal ``nan`` left by
    concatenating an empty field, and whitespace. Tickers, mentions and
    hashtags are kept."""
    s = texts.fillna("").astype(str)
    s = s.map(html.unescape)
    s = s.str.replace(r"(?:\s+|^)nan\s*$", "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


# Schema
@dataclass
class DataSpec:
    """Which raw columns are text, label and features (from the config)."""

    text_col: str
    label_prefix: str
    label_positive: str
    label_negative: str
    dense: list[str]
    multi_hot: list[str]
    categorical: list[str]                  # one-hot groups ``<field>_<value>``
    exclude_prefixes: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict) -> "DataSpec":
        d = cfg["data"]
        spec = cls(
            text_col=d.get("text_col", "full_body"),
            label_prefix=d["label"]["prefix"],
            label_positive=d["label"]["positive"],
            label_negative=d["label"]["negative"],
            dense=list(d["features"].get("dense") or []),
            multi_hot=list(d["features"].get("multi_hot") or []),
            categorical=list(d["features"].get("categorical") or []),
            exclude_prefixes=list(d.get("exclude_prefixes") or []),
        )
        spec.check_no_leakage()
        return spec

    def check_no_leakage(self) -> None:
        """The label group must not appear among the features under any name."""
        lp = self.label_prefix + "_"
        bad = [c for c in self.dense + self.multi_hot if c.startswith(lp) or c == self.label_prefix]
        bad += [f for f in self.categorical if f == self.label_prefix]
        if bad:
            raise ValueError(f"Label columns listed as features: {bad}")


@dataclass
class FeatureInfo:
    """What the model needs to know about the prepared metadata."""

    dense: list[str]
    multi_hot: list[str]
    categorical: list[str]
    cardinalities: list[int]                # per categorical field, incl. index 0 = missing
    dense_mean: list[float] = field(default_factory=list)
    dense_std: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureInfo":
        return cls(**d)


def cat_col(f: str) -> str:
    return f"cat__{f}"


def resolve_groups(header: list[str], spec: DataSpec) -> tuple[dict[str, list[str]], list[str]]:
    """Map every categorical field to its one-hot columns; report unaccounted columns."""
    groups = {f: [c for c in header if c.startswith(f + "_")] for f in spec.categorical}
    empty = [f for f, cols in groups.items() if not cols]
    if empty:
        raise KeyError(f"No one-hot columns found for categorical fields {empty}")
    missing = [c for c in spec.dense + spec.multi_hot + [spec.text_col] if c not in header]
    if missing:
        raise KeyError(f"Columns missing from the CSV: {missing}")
    label_cols = [c for c in header if c.startswith(spec.label_prefix + "_")]
    for c in (f"{spec.label_prefix}_{spec.label_positive}", f"{spec.label_prefix}_{spec.label_negative}"):
        if c not in header:
            raise KeyError(f"Label column {c!r} not found")
    used = set(spec.dense) | set(spec.multi_hot) | {spec.text_col} | set(label_cols)
    used |= {c for cols in groups.values() for c in cols}
    excluded = {c for c in header if any(c.startswith(p) for p in spec.exclude_prefixes)}
    unaccounted = [c for c in header if c not in used and c not in excluded]
    overlap = [c for c in label_cols if c in {x for cols in groups.values() for x in cols}]
    if overlap:
        raise ValueError(f"Label columns also matched a feature group: {overlap[:5]}")
    return groups, unaccounted


def _encode_group(block: np.ndarray, missing_pos: np.ndarray) -> np.ndarray:
    """One-hot block [n, k] -> index in 1..k' (0 = missing / no active column).

    ``missing_pos`` marks columns that encode a missing value; they map to 0 and
    are excluded from the vocabulary, so indices are 1..(k - n_missing).
    """
    s = block.sum(axis=1)
    if s.max(initial=0) > 1:
        raise ValueError("A one-hot group has rows with more than one active column")
    remap = np.zeros(block.shape[1] + 1, dtype=np.int32)          # position+1 -> vocab index
    remap[1:][~missing_pos] = np.arange(1, (~missing_pos).sum() + 1)
    pos = block.argmax(axis=1) + 1
    pos[s == 0] = 0
    return remap[pos]


def prepare_posts(csv_path: str | Path, spec: DataSpec, chunksize: int = 4000,
                  nrows: int | None = None) -> tuple[pd.DataFrame, dict[str, list[str]], dict]:
    """Stream the wide CSV in chunks and build the compact table.

    Returns (posts, vocab, summary). ``posts`` has ``post_id`` (0-based row in
    the CSV), ``text``, ``stance`` (1 bullish, 0 bearish, -1 unlabeled), the
    dense and multi-hot features, and one ``cat__<field>`` index per
    categorical field. Peak memory is one chunk, not the whole file.
    """
    header = list(pd.read_csv(csv_path, nrows=0).columns)
    groups, unaccounted = resolve_groups(header, spec)
    if unaccounted:
        LOGGER.warning("%d columns are neither features, label nor excluded and will be ignored: %s",
                       len(unaccounted), unaccounted[:10])
    pos_col = f"{spec.label_prefix}_{spec.label_positive}"
    neg_col = f"{spec.label_prefix}_{spec.label_negative}"
    vocab = {f: [c[len(f) + 1:] for c in cols if c[len(f) + 1:] not in MISSING_SUFFIXES]
             for f, cols in groups.items()}
    missing_pos = {f: np.array([c[len(f) + 1:] in MISSING_SUFFIXES for c in cols]) for f, cols in groups.items()}

    usecols = [spec.text_col, pos_col, neg_col, *spec.dense, *spec.multi_hot,
               *[c for cols in groups.values() for c in cols]]
    dtypes = {c: np.float32 for c in usecols if c != spec.text_col}
    dtypes[spec.text_col] = str

    parts, offset = [], 0
    reader = pd.read_csv(csv_path, usecols=usecols, dtype=dtypes, chunksize=chunksize, nrows=nrows)
    for chunk in reader:
        n = len(chunk)
        pos = chunk[pos_col].fillna(0).to_numpy()
        neg = chunk[neg_col].fillna(0).to_numpy()
        if np.any((pos > 0) & (neg > 0)):
            raise ValueError("A post is labeled both bullish and bearish")
        out = {
            "post_id": np.arange(offset, offset + n, dtype=np.int64),
            "text": clean_text(chunk[spec.text_col]).to_numpy(),
            "stance": np.where(pos > 0, 1, np.where(neg > 0, 0, UNLABELED)).astype(np.int8),
        }
        for c in spec.dense:
            out[c] = chunk[c].fillna(0).to_numpy(np.float32)
        for c in spec.multi_hot:
            out[c] = (chunk[c].fillna(0).to_numpy() > 0).astype(np.uint8)
        for f, cols in groups.items():
            out[cat_col(f)] = _encode_group(chunk[cols].fillna(0).to_numpy(np.float32), missing_pos[f])
        parts.append(pd.DataFrame(out))
        offset += n
    posts = pd.concat(parts, ignore_index=True)

    n0 = len(posts)
    posts = posts[posts["text"].str.len() > 0].reset_index(drop=True)
    summary = {
        "rows_in_csv": int(offset),
        "rows_kept": int(len(posts)),
        "rows_dropped_empty_text": int(n0 - len(posts)),
        "labeled": {"bullish": int((posts["stance"] == 1).sum()), "bearish": int((posts["stance"] == 0).sum()),
                    "unlabeled": int((posts["stance"] == UNLABELED).sum())},
        "n_dense": len(spec.dense),
        "n_multi_hot": len(spec.multi_hot),
        "categorical_cardinality": {f: len(v) for f, v in vocab.items()},
        "missing_rate": {f: float((posts[cat_col(f)] == 0).mean()) for f in groups},
        "raw_columns_ignored": len(unaccounted),
    }
    return posts, vocab, summary


# Splits
def assign_splits(texts: pd.Series, val_frac: float = 0.1, test_frac: float = 0.2,
                  salt: str = "finsent") -> np.ndarray:
    """Deterministic train/val/test assignment by hashing the normalized text.

    Exact duplicates (bots, cross-posts) always land in the same split, so the
    held-out set never contains a post that was trained on.
    """
    norm = texts.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    h = pd.util.hash_pandas_object(salt + norm, index=False).to_numpy(dtype=np.uint64)
    u = (h % np.uint64(1_000_000)).astype(np.float64) / 1_000_000.0
    split = np.full(len(texts), "train", dtype=object)
    split[u < test_frac] = "test"
    split[(u >= test_frac) & (u < test_frac + val_frac)] = "val"
    return split


def feature_info(posts: pd.DataFrame, spec: DataSpec, vocab: dict[str, list[str]],
                 train_mask: np.ndarray | None = None) -> FeatureInfo:
    """Dense-feature standardization statistics are estimated on the training split only."""
    m = train_mask if train_mask is not None else np.ones(len(posts), bool)
    dense = posts.loc[m, spec.dense].to_numpy(np.float64) if spec.dense else np.zeros((m.sum(), 0))
    return FeatureInfo(
        dense=list(spec.dense), multi_hot=list(spec.multi_hot), categorical=list(spec.categorical),
        cardinalities=[len(vocab[f]) + 1 for f in spec.categorical],
        dense_mean=dense.mean(0).tolist() if dense.size else [],
        dense_std=np.maximum(dense.std(0), 1e-6).tolist() if dense.size else [],
    )


def label_subsample(stance: np.ndarray, idx: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Deterministic class-stratified subsample of the labeled posts in ``idx``."""
    if frac >= 1.0:
        return idx[stance[idx] != UNLABELED]
    rng = np.random.default_rng(seed)
    keep = []
    for cls in (0, 1):
        c = idx[stance[idx] == cls]
        k = max(1, int(round(frac * len(c))))
        keep.append(rng.choice(c, size=k, replace=False))
    return np.sort(np.concatenate(keep))


def pseudo_user_key(df: pd.DataFrame, fields: list[str]) -> pd.Series:
    """Approximate author identity from profile fields that are constant per user.

    The export has no user id, but profile counts (followers, statuses, ...)
    are a per-user snapshot and, together with the categorical profile
    fields, nearly identify the author. Posts with the same key are treated
    as one (pseudo-)user.
    """
    missing = [f for f in fields if f not in df.columns]
    if missing:
        raise KeyError(f"pseudo-user key fields not in the prepared posts: {missing}")
    return pd.Series(pd.util.hash_pandas_object(df[fields], index=False).to_numpy(), index=df.index)


def assign_group_splits(groups: pd.Series, val_frac: float = 0.1, test_frac: float = 0.2,
                        salt: str = "finsent-user") -> np.ndarray:
    """Deterministic split in which every group (pseudo-user) falls entirely into one split."""
    g = pd.Series(salt + groups.astype(str), index=groups.index)
    h = pd.util.hash_pandas_object(g, index=False).to_numpy(dtype=np.uint64)
    u = (h % np.uint64(1_000_000)).astype(np.float64) / 1_000_000.0
    split = np.full(len(groups), "train", dtype=object)
    split[u < test_frac] = "test"
    split[(u >= test_frac) & (u < test_frac + val_frac)] = "val"
    return split
