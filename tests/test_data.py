import numpy as np
import pandas as pd
import pytest

from finsent.data import (UNLABELED, DataSpec, assign_splits, cat_col, clean_text, feature_info, label_subsample,
                          prepare_posts)
from finsent.synthetic import SYNTHETIC_DATA_CONFIG, make_synthetic_posts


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
    assert summary["raw_columns_ignored"] == 1           # 'unused_col'


def test_listing_the_label_as_a_feature_is_rejected():
    bad = {**SYNTHETIC_DATA_CONFIG, "features": {**SYNTHETIC_DATA_CONFIG["features"],
                                                  "categorical": ["ticker", "stance"]}}
    with pytest.raises(ValueError):
        DataSpec.from_config({"data": bad})
    bad2 = {**SYNTHETIC_DATA_CONFIG, "features": {**SYNTHETIC_DATA_CONFIG["features"],
                                                   "multi_hot": ["flag_one", "stance_Bullish"]}}
    with pytest.raises(ValueError):
        DataSpec.from_config({"data": bad2})


def test_categorical_indices_roundtrip_and_missing(raw_csv):
    p, raw = raw_csv
    posts, vocab, _ = prepare_posts(p, spec())
    assert vocab["level"] == ["Novice", "Pro"]               # 'nan' column is not a category
    lvl = posts[cat_col("level")].to_numpy()
    names = np.array(["(missing)"] + vocab["level"])[lvl]
    raw_names = np.where(raw["level_Novice"] > 0, "Novice", np.where(raw["level_Pro"] > 0, "Pro", "(missing)"))
    np.testing.assert_array_equal(names, raw_names)
    sty = posts[cat_col("style")].to_numpy()                 # no active column -> missing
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
    texts = pd.Series([f"post number {i}" for i in range(5000)] + ["$AAPL to the moon"] * 50 + ["$aapl   TO the MOON"] * 5)
    a, b = assign_splits(texts, 0.1, 0.2), assign_splits(texts, 0.1, 0.2)
    assert (a == b).all() and len(set(a[-55:])) == 1
    frac = pd.Series(a[:5000]).value_counts(normalize=True)
    assert abs(frac["test"] - 0.2) < 0.02 and abs(frac["val"] - 0.1) < 0.02


def test_label_subsample_is_stratified_and_deterministic():
    rng = np.random.default_rng(0)
    stance = rng.choice([1, 0, -1], size=2000, p=[0.3, 0.1, 0.6]).astype(np.int8)
    idx = np.arange(2000)
    a, b = label_subsample(stance, idx, 0.1, seed=3), label_subsample(stance, idx, 0.1, seed=3)
    np.testing.assert_array_equal(a, b)
    assert np.all(stance[a] != UNLABELED)
    assert abs((stance[a] == 1).sum() - round(0.1 * (stance == 1).sum())) <= 1
    assert abs((stance[a] == 0).sum() - round(0.1 * (stance == 0).sum())) <= 1
    full = label_subsample(stance, idx, 1.0, seed=0)
    assert len(full) == (stance != UNLABELED).sum()


def test_pseudo_user_split_keeps_each_user_in_one_split():
    from finsent.data import assign_group_splits, pseudo_user_key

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
