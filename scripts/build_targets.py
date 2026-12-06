"""Step 1: clean posts, assign splits, score with the three teachers, fit PCA weights on train.

    python scripts/build_targets.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from finsent.data import TEXT_COL, assign_splits, load_posts
from finsent.labeling import TEACHERS, fit_pca_weights, score_with_classifier, score_with_vader
from finsent.utils import get_device, load_config, save_json, set_seed, setup_logging

LOGGER = logging.getLogger("build_targets")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    set_seed(cfg["seed"])
    out_dir = Path(cfg["labels"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_posts(cfg["data"]["posts_csv"], nrows=cfg["data"]["nrows"])
    excl = cfg["data"].get("exclude_post_ids")
    if excl:
        # post_ids removed by hand during manual screening (weak / ambiguous sentiment)
        drop = set(pd.read_csv(excl)["post_id"])
        df = df[~df["post_id"].isin(drop)].reset_index(drop=True)
        LOGGER.info("Excluded %d manually screened posts", len(drop))
    df["split"] = assign_splits(df[TEXT_COL], cfg["data"]["val_frac"], cfg["data"]["test_frac"])
    LOGGER.info("Split sizes: %s", df["split"].value_counts().to_dict())
    texts = df[TEXT_COL].tolist()

    device = get_device()
    lab = cfg["labels"]
    model_ids = {**TEACHERS, **(lab.get("teacher_models") or {})}
    for name in lab["teachers"]:
        LOGGER.info("Scoring with %s", name)
        if name == "vader":
            df[name] = score_with_vader(texts)
        else:
            df[name] = score_with_classifier(texts, model_ids[name], lab["batch_size"], lab["max_length"], device)

    names = lab["teachers"]
    train = df["split"] == "train"
    weights = fit_pca_weights(df.loc[train, names].to_numpy(np.float64), names)
    df["target"] = weights.combine(df[names].to_numpy(np.float64)).astype(np.float32)
    LOGGER.info("PCA weights %s (PC1 explains %.1f%%)",
                dict(zip(names, np.round(weights.weights, 3))), 100 * weights.explained_variance_ratio)

    corr = df.loc[train, names].corr(method="pearson").round(4)
    save_json({"pca": weights.to_dict(),
               "teacher_correlation_train": corr.to_dict(),
               "split_sizes": df["split"].value_counts().to_dict()},
              out_dir / "targets_summary.json")
    df[["post_id", "split", TEXT_COL, *names, "target"]].to_parquet(out_dir / "targets.parquet", index=False)
    LOGGER.info("Wrote %s", out_dir / "targets.parquet")


if __name__ == "__main__":
    main()
