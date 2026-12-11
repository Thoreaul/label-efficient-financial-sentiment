"""Splits, author keys and label budgets.

* :func:`assign_splits` -- train/val/test by hashing the normalized text (duplicates stay together);
* :func:`pseudo_user_key` / :func:`hybrid_key` -- approximate author identity (the export has no
  user id), used for the author-disjoint split and for clustered inference;
* :func:`assign_group_splits` -- every author entirely in one split;
* :func:`budget_indices` -- N labeled training posts with an in-budget validation share,
  class-stratified and nested across budgets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import UNLABELED

ALL = "all"  # label budget: every labeled training post


def _hash_unit(values: pd.Series) -> np.ndarray:
    h = pd.util.hash_pandas_object(values, index=False).to_numpy(dtype=np.uint64)
    return (h % np.uint64(1_000_000)).astype(np.float64) / 1_000_000.0


def _split_from_unit(u: np.ndarray, val_frac: float, test_frac: float) -> np.ndarray:
    split = np.full(len(u), "train", dtype=object)
    split[u < test_frac] = "test"
    split[(u >= test_frac) & (u < test_frac + val_frac)] = "val"
    return split


def assign_splits(texts: pd.Series, val_frac: float = 0.1, test_frac: float = 0.2, salt: str = "finsent") -> np.ndarray:
    """Deterministic train/val/test assignment by hashing the normalized text.

    Exact duplicates (bots, cross-posts) always land in the same split, so a held-out set never
    contains a post that was trained on.
    """
    norm = texts.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    return _split_from_unit(_hash_unit(salt + norm), val_frac, test_frac)


def pseudo_user_key(df: pd.DataFrame, fields: list[str]) -> pd.Series:
    """Approximate author identity from profile fields that are constant per user.

    Profile counts (followers, statuses, ...) are a per-user snapshot and, together with the
    categorical profile fields, nearly identify the author. Posts with the same key are treated as
    one (pseudo-)user.
    """
    missing = [f for f in fields if f not in df.columns]
    if missing:
        raise KeyError(f"pseudo-user key fields not in the prepared posts: {missing}")
    return pd.Series(pd.util.hash_pandas_object(df[fields], index=False).to_numpy(), index=df.index)


def assign_group_splits(
    groups: pd.Series, val_frac: float = 0.1, test_frac: float = 0.2, salt: str = "finsent-user"
) -> np.ndarray:
    """Deterministic split in which every group (pseudo-user) falls entirely into one split."""
    return _split_from_unit(_hash_unit(pd.Series(salt + groups.astype(str), index=groups.index)), val_frac, test_frac)


def cluster_stats(key: pd.Series) -> dict:
    """Size distribution of the clusters defined by ``key``."""
    sizes = key.value_counts()
    n = int(sizes.sum())
    return {
        "n_clusters": int(len(sizes)),
        "largest_cluster_frac": float(sizes.iloc[0] / n),
        "posts_in_singletons_frac": float(sizes[sizes == 1].sum() / n),
        "posts_per_cluster_quantiles": {q: float(sizes.quantile(q)) for q in (0.5, 0.9, 0.99)},
        "clusters_over_1pct": int((sizes > 0.01 * n).sum()),
    }


def hybrid_key(df: pd.DataFrame, fields: list[str], dense: list[str], max_frac: float) -> tuple[pd.Series, dict]:
    """Author key (docs/experimental_setup.md §1).

    ``K_cons``: the profile fields without activity counts (stable over time, but coarse);
    ``K_full``: all fields (fine, but a user's counts drift). Clusters of ``K_cons`` holding more
    than ``max_frac`` of all posts (e.g. "every profile field missing") are split further by
    ``K_full``; all other posts keep ``K_cons``.
    """
    full = pseudo_user_key(df, fields)
    cons_fields = [f for f in fields if f not in set(dense)]
    cons = pseudo_user_key(df, cons_fields) if cons_fields else full
    sizes = cons.value_counts()
    big = sizes.index[sizes > max_frac * len(df)]
    key = cons.astype(str)
    m = cons.isin(big)
    key[m] = key[m] + "|" + full[m].astype(str)
    stats = {
        "K_full": cluster_stats(full),
        "K_cons": cluster_stats(cons),
        "hybrid": cluster_stats(key),
        "n_cons_clusters_split": int(len(big)),
        "posts_in_split_clusters_frac": float(m.mean()),
    }
    return key, stats


def _stratified_prefix(
    idx: np.ndarray, stance: np.ndarray, k: int, rng: np.random.Generator, min_each: int = 0
) -> np.ndarray:
    """First ``k`` posts of one fixed permutation of each class, class-proportional (so prefixes
    are nested across ``k``); at least ``min_each`` per class when ``k`` allows."""
    pos = rng.permutation(idx[stance[idx] == 1])
    neg = rng.permutation(idx[stance[idx] == 0])
    if k >= len(idx):
        return np.concatenate([pos, neg])
    kp = int(round(k * len(pos) / len(idx)))
    if k >= 2 * min_each:
        kp = min(max(kp, min_each), k - min_each)
    kp, kn = min(kp, len(pos)), min(k - kp, len(neg))
    return np.concatenate([pos[:kp], neg[:kn]])


def budget_indices(
    stance: np.ndarray, pool: np.ndarray, b, seed: int, val_frac: float = 0.2, cluster: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Training and validation posts of label budget ``b`` (an int, or :data:`ALL`).

    ``b`` labeled posts are drawn from ``pool`` (the training split), class-stratified, with a
    validation share of ``val_frac`` inside the budget. The draw depends on ``seed`` and is nested
    across budgets for a fixed seed.

    ``cluster`` given (author codes; the default): validation authors are disjoint from training
    authors, as in the author-disjoint test split. Per seed, the training split's authors are
    shuffled and a prefix holding ``val_frac`` of the labeled posts becomes the validation-author
    pool; the budget takes ``(1 - val_frac) * b`` posts from the other authors and
    ``val_frac * b`` from those, each a stratified prefix of a per-seed permutation.

    ``cluster`` None (analysis only): post-level split -- every ``1/val_frac``-th post of each class.
    Authors then appear on both sides, which rewards memorizing authors (README, "Why validation
    must be author-disjoint").
    """
    lab = pool[stance[pool] != UNLABELED]
    if b != ALL and int(b) > len(lab):
        raise ValueError(f"budget {int(b)} exceeds the {len(lab)} labeled training posts")
    if cluster is not None:
        arng = np.random.default_rng([int(seed), 5521])
        authors, counts = np.unique(cluster[lab], return_counts=True)
        order = arng.permutation(len(authors))
        cum = np.cumsum(counts[order])
        n_val_auth = int(np.searchsorted(cum, val_frac * len(lab)) + 1)
        val_auth = authors[order[:n_val_auth]]
        in_val = np.isin(cluster[lab], val_auth)
        vpool, tpool = lab[in_val], lab[~in_val]
        rng = np.random.default_rng([int(seed), 9173])
        if b == ALL:
            tr, va = tpool, vpool
        else:
            n = int(b)
            n_val = max(2, int(round(val_frac * n)))
            tr = _stratified_prefix(tpool, stance, n - n_val, rng)
            va = _stratified_prefix(vpool, stance, n_val, rng, min_each=1)
        return np.sort(tr), np.sort(va)

    pos, neg = lab[stance[lab] == 1], lab[stance[lab] == 0]
    rng = np.random.default_rng([int(seed), 9173])
    pos, neg = rng.permutation(pos), rng.permutation(neg)
    if b == ALL:
        kp, kn = len(pos), len(neg)
    else:
        n = int(b)
        kp = int(round(n * len(pos) / len(lab)))
        kn = n - kp
    step = int(round(1 / val_frac))
    tr, va = [], []
    for arr, k in ((pos, kp), (neg, kn)):
        take = arr[:k]
        is_val = (np.arange(k) % step) == step - 1
        tr.append(take[~is_val])
        va.append(take[is_val])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))
