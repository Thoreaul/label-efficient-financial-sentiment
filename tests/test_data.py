"""Preparation of the raw export, splits, author keys and label budgets."""

import numpy as np
import pandas as pd
import pytest

from finsent.data.prepare import clean_text, feature_info, prepare_posts
from finsent.data.schema import UNLABELED, DataSpec, cat_col
from finsent.data.splits import ALL, assign_group_splits, assign_splits, budget_indices, hybrid_key, pseudo_user_key
from finsent.data.synthetic import SYNTHETIC_DATA_CONFIG, make_synthetic_posts


@pytest.fixture()
def raw_csv(tmp_path):
    df = make_synthetic_posts(300, seed=1)
    p = tmp_path / "posts.csv"
    df.to_csv(p, index=False)
    return p, df


def spec():
    return DataSpec.from_config({"data": SYNTHETIC_DATA_CONFIG})


def test_clean_text():
    s = pd.Series(["Per 8K, I&#39;m OK with that. nan", "Fast food &amp; tacos", "nan", None, "banana split"])
    assert clean_text(s).tolist() == ["Per 8K, I'm OK with that.", "Fast food & tacos", "", "", "banana split"]


def test_label_is_separated_and_never_a_feature(raw_csv):
    p, raw = raw_csv
    posts, vocab, summary = prepare_posts(p, spec())
    assert not any(c.startswith("stance_") for c in posts.columns)
    expected = np.where(raw["stance_Bullish"] > 0, 1, np.where(raw["stance_Bearish"] > 0, 0, UNLABELED))
    np.testing.assert_array_equal(posts["stance"].to_numpy(), expected)
    assert summary["raw_columns_ignored"] == 1  # 'unused_col'


def test_listing_the_label_as_a_feature_is_rejected():
    bad = {
        **SYNTHETIC_DATA_CONFIG,
        "features": {**SYNTHETIC_DATA_CONFIG["features"], "categorical": ["ticker", "stance"]},
    }
    with pytest.raises(ValueError):
        DataSpec.from_config({"data": bad})
    bad2 = {
        **SYNTHETIC_DATA_CONFIG,
        "features": {**SYNTHETIC_DATA_CONFIG["features"], "multi_hot": ["flag_one", "stance_Bullish"]},
    }
    with pytest.raises(ValueError):
        DataSpec.from_config({"data": bad2})


def test_categorical_indices_roundtrip_and_missing(raw_csv):
    p, raw = raw_csv
    posts, vocab, _ = prepare_posts(p, spec())
    assert vocab["level"] == ["Novice", "Pro"]  # 'nan' column is not a category
    lvl = posts[cat_col("level")].to_numpy()
    names = np.array(["(missing)"] + vocab["level"])[lvl]
    raw_names = np.where(raw["level_Novice"] > 0, "Novice", np.where(raw["level_Pro"] > 0, "Pro", "(missing)"))
    np.testing.assert_array_equal(names, raw_names)
    sty = posts[cat_col("style")].to_numpy()  # no active column -> missing
    np.testing.assert_array_equal(sty == 0, raw[["style_Value", "style_Growth", "style_Technical"]].sum(1) == 0)
    tick = posts[cat_col("ticker")].to_numpy()
    raw_tick = raw[[c for c in raw.columns if c.startswith("ticker_")]].to_numpy().argmax(1) + 1
    np.testing.assert_array_equal(tick, raw_tick)


def test_chunked_reading_matches_single_chunk(raw_csv):
    p, _ = raw_csv
    a, _, _ = prepare_posts(p, spec(), chunksize=37)
    b, _, _ = prepare_posts(p, spec(), chunksize=10_000)
    pd.testing.assert_frame_equal(a, b)


def test_feature_info_uses_train_statistics(raw_csv):
    p, _ = raw_csv
    posts, vocab, _ = prepare_posts(p, spec())
    mask = np.zeros(len(posts), bool)
    mask[:50] = True
    info = feature_info(posts, spec(), vocab, mask)
    np.testing.assert_allclose(info.dense_mean, posts.loc[mask, info.dense].mean().to_numpy(), rtol=1e-5)
    assert info.cardinalities == [len(vocab[f]) + 1 for f in info.categorical]


def test_splits_deterministic_and_duplicates_together():
    texts = pd.Series(
        [f"post number {i}" for i in range(5000)] + ["$AAPL to the moon"] * 50 + ["$aapl   TO the MOON"] * 5
    )
    a, b = assign_splits(texts, 0.1, 0.2), assign_splits(texts, 0.1, 0.2)
    assert (a == b).all() and len(set(a[-55:])) == 1
    frac = pd.Series(a[:5000]).value_counts(normalize=True)
    assert abs(frac["test"] - 0.2) < 0.02 and abs(frac["val"] - 0.1) < 0.02


def test_pseudo_user_split_keeps_each_user_in_one_split():
    rng = np.random.default_rng(0)
    users = rng.integers(0, 3000, size=20000)
    df = pd.DataFrame({"followers": users * 1.5, "level": users % 3})
    key = pseudo_user_key(df, ["followers", "level"])
    split = assign_group_splits(key, 0.1, 0.2)
    per_user = pd.DataFrame({"u": users, "s": split}).groupby("u")["s"].nunique()
    assert (per_user == 1).all()
    np.testing.assert_array_equal(split, assign_group_splits(key, 0.1, 0.2))
    frac = pd.Series(split).value_counts(normalize=True)
    assert abs(frac["test"] - 0.2) < 0.05
    with pytest.raises(KeyError):
        pseudo_user_key(df, ["nope"])


# --------------------------------------------------------------------------- #
# Label budgets
# --------------------------------------------------------------------------- #
def _stance(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    st = np.where(rng.random(n) < 0.3, UNLABELED, (rng.random(n) < 0.78).astype(int))
    return st, np.arange(n)


def test_budget_is_stratified_nested_and_disjoint():
    st, pool = _stance()
    rate = (st[pool][st[pool] != UNLABELED] == 1).mean()
    prev = set()
    for n in (100, 250, 500, ALL):
        tr, va = budget_indices(st, pool, n, seed=3)
        both = np.concatenate([tr, va])
        assert len(np.intersect1d(tr, va)) == 0
        assert (st[both] != UNLABELED).all()
        if n != ALL:
            assert len(both) == n
        assert abs((st[both] == 1).mean() - rate) < 0.02  # stratified
        assert abs(len(va) / len(both) - 0.2) < 0.02  # 20 % validation inside the budget
        assert {0, 1} <= set(st[va])
        assert prev <= set(both)  # nested across budgets
        prev = set(both)
    tr2, _ = budget_indices(st, pool, 100, seed=4)
    assert set(tr2) != set(budget_indices(st, pool, 100, seed=3)[0])  # seeds draw different labels


def test_author_grouped_budget_keeps_authors_apart():
    rng = np.random.default_rng(1)
    st, pool = _stance(4000)
    cluster = rng.integers(0, 600, size=len(st))  # ~6 posts per author
    lab = pool[st[pool] != UNLABELED]
    rate = (st[lab] == 1).mean()
    prev_tr, prev_va = set(), set()
    for n in (100, 250, 1000, ALL):
        tr, va = budget_indices(st, pool, n, seed=7, cluster=cluster)
        assert not set(cluster[tr]) & set(cluster[va])  # no author on both sides
        assert (st[np.concatenate([tr, va])] != UNLABELED).all()
        if n != ALL:
            assert len(tr) + len(va) == n and len(va) == round(0.2 * n)
            assert abs((st[tr] == 1).mean() - rate) < 0.03  # stratified
        assert {0, 1} <= set(st[va])
        assert prev_tr <= set(tr) and prev_va <= set(va)  # nested within a seed
        prev_tr, prev_va = set(tr), set(va)
    all_tr, all_va = budget_indices(st, pool, ALL, seed=7, cluster=cluster)
    assert abs(len(all_va) / (len(all_tr) + len(all_va)) - 0.2) < 0.02
    other = budget_indices(st, pool, ALL, seed=8, cluster=cluster)[1]
    assert set(other) != set(all_va)  # seeds draw different val authors


def test_budget_larger_than_pool_fails():
    st, pool = _stance(200)
    with pytest.raises(ValueError):
        budget_indices(st, pool, 10_000, seed=0)


# --------------------------------------------------------------------------- #
# Author key
# --------------------------------------------------------------------------- #
def test_hybrid_key_splits_only_large_clusters():
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({"prof": np.where(np.arange(n) < 600, 0, rng.integers(1, 200, n)), "cnt": rng.integers(0, 50, n)})
    key, stats = hybrid_key(df, ["prof", "cnt"], dense=["cnt"], max_frac=0.02)
    big = df["prof"] == 0  # the "all missing" profile pattern
    assert key[big].nunique() > 1  # split further by the counts
    small = ~big
    assert key[small].nunique() == df.loc[small, "prof"].nunique()  # small clusters keep the coarse key
    assert stats["n_cons_clusters_split"] >= 1
