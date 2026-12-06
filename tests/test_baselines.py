import numpy as np
import pandas as pd

from finsent.baselines import linear_logreg, metadata_matrix
from finsent.data import DataSpec, assign_splits, cat_col, feature_info, prepare_posts
from finsent.report import add_family_rows, select_families
from finsent.synthetic import SYNTHETIC_DATA_CONFIG, make_synthetic_posts


def _posts(tmp_path, n=600):
    p = tmp_path / "posts.csv"
    make_synthetic_posts(n, seed=5).to_csv(p, index=False)
    spec = DataSpec.from_config({"data": SYNTHETIC_DATA_CONFIG})
    posts, vocab, _ = prepare_posts(p, spec)
    posts["split"] = assign_splits(posts["text"], 0.15, 0.25)
    info = feature_info(posts, spec, vocab, (posts["split"] == "train").to_numpy())
    return posts, info


def test_metadata_matrix_layout(tmp_path):
    posts, info = _posts(tmp_path)
    X = metadata_matrix(posts, info, (posts["split"] == "train").to_numpy())
    assert X.shape == (len(posts), len(info.dense) + len(info.multi_hot) + sum(info.cardinalities))
    off = len(info.dense) + len(info.multi_hot)
    lvl_start = off + info.cardinalities[0]                       # 'level' is the 2nd categorical field
    block = X[:, lvl_start:lvl_start + info.cardinalities[1]].toarray()
    idx = posts[cat_col("level")].to_numpy()
    assert np.all(block.sum(1) == (idx > 0))
    assert np.all(block[idx > 0].argmax(1) == idx[idx > 0])
    tr = (posts["split"] == "train").to_numpy()
    np.testing.assert_allclose(X[tr, :len(info.dense)].toarray().mean(0), 0, atol=1e-8)


def test_linear_baselines_run_and_metadata_helps(tmp_path):
    posts, info = _posts(tmp_path, 1500)
    split, stance = posts["split"].to_numpy(), posts["stance"].to_numpy()
    meta = metadata_matrix(posts, info, split == "train")
    s_text, a = linear_logreg(posts["text"], stance, split)
    s_both, b = linear_logreg(posts["text"], stance, split, meta=meta)
    s_meta, c = linear_logreg(None, stance, split, meta=meta)
    assert len(s_text) == len(s_both) == len(s_meta) == len(posts)
    assert b["val_auc"] >= a["val_auc"] - 0.02          # synthetic stance depends on 'level'
    assert c["val_auc"] > 0.55


def test_family_selection_uses_validation_not_test():
    summary = pd.DataFrame({
        "method": ["a", "b", "c"], "label_frac": [1.0, 1.0, 1.0], "n_seeds": [3, 3, 3],
        "val_auc_mean": [0.80, 0.85, 0.82], "auc_mean": [0.90, 0.70, 0.95], "auc_sd": [0.0] * 3,
    })
    selected, tab = select_families(summary, {"fam": ["a", "b", "c", "missing"]})
    assert selected == {"fam": "b"}
    assert tab.selected.sum() == 1 and set(tab.variant) == {"a", "b", "c"}
    out = add_family_rows(summary, selected)
    assert out[out.method == "fam"].auc_mean.iloc[0] == 0.70
