"""Raw wide CSV -> compact, leakage-safe post table.

The compact table stores each categorical field as one integer index (0 = missing), which shrinks
the data by two to three orders of magnitude and lets the model use embeddings instead of
multiplying thousands of one-hot columns. The CSV is streamed in chunks, so peak memory is one
chunk.

Outputs in ``paths.processed_dir`` (see :func:`prepare`): ``posts.parquet``, ``vocab.json``,
``feature_info.json``, ``prepare_summary.json``.
"""

from __future__ import annotations

import html
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import paths
from ..utils import save_json
from .schema import UNLABELED, DataSpec, FeatureInfo, cat_col
from .splits import assign_splits

LOGGER = logging.getLogger(__name__)

MISSING_SUFFIXES = ("nan", "None", "")  # one-hot columns that encode "value missing"


def clean_text(texts: pd.Series) -> pd.Series:
    """HTML entities, a trailing literal ``nan`` left by concatenating an empty field, whitespace.
    Tickers, mentions and hashtags are kept."""
    s = texts.fillna("").astype(str)
    s = s.map(html.unescape)
    s = s.str.replace(r"(?:\s+|^)nan\s*$", "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def resolve_groups(header: list[str], spec: DataSpec) -> tuple[dict[str, list[str]], list[str]]:
    """Map every categorical field to its one-hot columns; return the unaccounted columns too."""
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

    ``missing_pos`` marks columns that encode a missing value; they map to 0 and are excluded from
    the vocabulary, so indices are 1..(k - n_missing).
    """
    s = block.sum(axis=1)
    if s.max(initial=0) > 1:
        raise ValueError("A one-hot group has rows with more than one active column")
    remap = np.zeros(block.shape[1] + 1, dtype=np.int32)  # position+1 -> vocab index
    remap[1:][~missing_pos] = np.arange(1, (~missing_pos).sum() + 1)
    pos = block.argmax(axis=1) + 1
    pos[s == 0] = 0
    return remap[pos]


def prepare_posts(
    csv_path: str | Path, spec: DataSpec, chunksize: int = 4000, nrows: int | None = None
) -> tuple[pd.DataFrame, dict[str, list[str]], dict]:
    """Stream the wide CSV and build the compact table.

    Returns ``(posts, vocab, summary)``. ``posts`` has ``post_id`` (0-based row in the CSV),
    ``text``, ``stance`` (1 bullish, 0 bearish, -1 unlabeled), the dense and multi-hot features,
    and one ``cat__<field>`` index per categorical field. Posts with empty text are dropped.
    """
    header = list(pd.read_csv(csv_path, nrows=0).columns)
    groups, unaccounted = resolve_groups(header, spec)
    if unaccounted:
        LOGGER.warning(
            "%d columns are neither features, label nor excluded and will be ignored: %s",
            len(unaccounted),
            unaccounted[:10],
        )
    pos_col = f"{spec.label_prefix}_{spec.label_positive}"
    neg_col = f"{spec.label_prefix}_{spec.label_negative}"
    vocab = {
        f: [c[len(f) + 1 :] for c in cols if c[len(f) + 1 :] not in MISSING_SUFFIXES] for f, cols in groups.items()
    }
    missing_pos = {f: np.array([c[len(f) + 1 :] in MISSING_SUFFIXES for c in cols]) for f, cols in groups.items()}

    usecols = [
        spec.text_col,
        pos_col,
        neg_col,
        *spec.dense,
        *spec.multi_hot,
        *[c for cols in groups.values() for c in cols],
    ]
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
        "labeled": {
            "bullish": int((posts["stance"] == 1).sum()),
            "bearish": int((posts["stance"] == 0).sum()),
            "unlabeled": int((posts["stance"] == UNLABELED).sum()),
        },
        "n_dense": len(spec.dense),
        "n_multi_hot": len(spec.multi_hot),
        "categorical_cardinality": {f: len(v) for f, v in vocab.items()},
        "missing_rate": {f: float((posts[cat_col(f)] == 0).mean()) for f in groups},
        "raw_columns_ignored": len(unaccounted),
    }
    return posts, vocab, summary


def feature_info(
    posts: pd.DataFrame, spec: DataSpec, vocab: dict[str, list[str]], train_mask: np.ndarray | None = None
) -> FeatureInfo:
    """Feature description; dense standardization statistics come from the training split only."""
    m = train_mask if train_mask is not None else np.ones(len(posts), bool)
    dense = posts.loc[m, spec.dense].to_numpy(np.float64) if spec.dense else np.zeros((m.sum(), 0))
    return FeatureInfo(
        dense=list(spec.dense),
        multi_hot=list(spec.multi_hot),
        categorical=list(spec.categorical),
        cardinalities=[len(vocab[f]) + 1 for f in spec.categorical],
        dense_mean=dense.mean(0).tolist() if dense.size else [],
        dense_std=np.maximum(dense.std(0), 1e-6).tolist() if dense.size else [],
    )


def prepare(cfg: dict, nrows: int | None = None) -> dict:
    """Prepare the posts named by ``data.posts_csv`` and write them to ``paths.processed_dir``.

    The ``split`` column is the text-hash split (duplicates never straddle splits); the evaluation
    protocol replaces it with its own author-disjoint split (:mod:`finsent.protocol.context`).
    """
    spec = DataSpec.from_config(cfg)
    out = paths(cfg)["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)

    posts, vocab, summary = prepare_posts(cfg["data"]["posts_csv"], spec, nrows=nrows)
    s = cfg["data"]["splits"]
    posts["split"] = assign_splits(posts["text"], s["val"], s["test"])
    info = feature_info(posts, spec, vocab, train_mask=(posts["split"] == "train").to_numpy())

    summary["splits"] = {
        sp: {
            "posts": int((posts["split"] == sp).sum()),
            "bullish": int(((posts["split"] == sp) & (posts["stance"] == 1)).sum()),
            "bearish": int(((posts["split"] == sp) & (posts["stance"] == 0)).sum()),
        }
        for sp in ("train", "val", "test")
    }
    dup = posts.duplicated("text", keep=False)
    summary["duplicate_texts"] = int(dup.sum())
    summary["duplicates_crossing_splits"] = int(posts[dup].groupby("text")["split"].nunique().gt(1).sum())
    if summary["duplicates_crossing_splits"]:
        raise RuntimeError("duplicate posts straddle splits")
    if any(c.startswith(spec.label_prefix + "_") for c in posts.columns):
        raise RuntimeError("label columns leaked into the prepared table")

    posts.to_parquet(out / "posts.parquet", index=False)
    save_json(vocab, out / "vocab.json")
    save_json(info.to_dict(), out / "feature_info.json")
    save_json(summary, out / "prepare_summary.json")
    LOGGER.info(
        "Wrote %s (%d posts, %d labeled)", out / "posts.parquet", len(posts), int((posts["stance"] != UNLABELED).sum())
    )
    LOGGER.info("Splits: %s", summary["splits"])
    return summary
