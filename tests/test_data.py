import numpy as np
import pandas as pd

from finsent.data import assign_splits, build_metadata_matrix, clean_text, infer_schema

from conftest import make_posts


def test_clean_text_removes_trailing_nan_and_entities():
    s = pd.Series(["Per 8K, I&#39;m OK with that. nan", "Fast food &amp; tacos", "nan", None, "banana split"])
    out = clean_text(s).tolist()
    assert out == ["Per 8K, I'm OK with that.", "Fast food & tacos", "", "", "banana split"]


def test_schema_inference_matches_layout():
    df = make_posts()
    schema = infer_schema(df)
    assert schema.dense_cols == ["num_a", "num_b", "num_c", "num_d"]
    assert schema.multi_hot_cols == ["flagA", "flagB", "flagC", "flagD", "flagE"]
    assert set(schema.one_hot_groups) == {"color", "size"}
    assert schema.input_dim == df.shape[1] - 1


def test_metadata_matrix_roundtrip():
    df = make_posts()
    schema = infer_schema(df)
    m = build_metadata_matrix(df, schema)
    rows = m.rows(np.array([3, 0, 7]))
    expected = df[schema.dense_cols + schema.binary_cols].to_numpy(np.float32)[[3, 0, 7]]
    np.testing.assert_allclose(rows, expected)


def test_splits_are_deterministic_and_keep_duplicates_together():
    texts = pd.Series([f"post number {i}" for i in range(5000)] + ["$AAPL to the moon"] * 50
                      + ["$aapl   TO the MOON"] * 5)
    a, b = assign_splits(texts), assign_splits(texts)
    assert (a == b).all()
    assert len(set(a[-55:])) == 1                      # all duplicates share one split
    frac = pd.Series(a[:5000]).value_counts(normalize=True)
    assert abs(frac["test"] - 0.1) < 0.02 and abs(frac["val"] - 0.1) < 0.02
