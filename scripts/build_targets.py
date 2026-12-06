"""Step 1 (GPU): teacher scores for every post and the label-free ensemble targets.

    python scripts/build_targets.py --config configs/local.yaml

Writes targets.parquet (post_id, roberta, finbert, vader, target_pca,
target_mean) and targets_summary.json. PCA weights are fit on the training
split only; no self-reported labels are used here.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from finsent.data import UNLABELED
from finsent.evaluate import auc_score
from finsent.labeling import TEACHERS, fit_pca_weights, score_with_classifier, score_with_vader
from finsent.utils import get_device, load_config, save_json, set_seed, setup_logging

LOGGER = logging.getLogger("build_targets")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    set_seed(cfg["seed"])
    pdir = Path(cfg["paths"]["processed_dir"])
    posts = pd.read_parquet(pdir / "posts.parquet", columns=["post_id", "text", "split", "stance"])
    texts = posts["text"].tolist()

    lab = cfg["labels"]
    model_ids = {**TEACHERS, **(lab.get("teacher_models") or {})}
    device = get_device()
    scores = pd.DataFrame({"post_id": posts["post_id"]})
    for name in lab["teachers"]:
        LOGGER.info("Scoring %d posts with %s", len(texts), name)
        if name == "vader":
            scores[name] = score_with_vader(texts)
        else:
            scores[name] = score_with_classifier(texts, model_ids[name], lab["batch_size"], lab["max_length"], device)

    names = lab["teachers"]
    train = (posts["split"] == "train").to_numpy()
    S = scores[names].to_numpy(np.float64)
    w = fit_pca_weights(S[train], names)
    scores["target_pca"] = w.combine(S).astype(np.float32)
    scores["target_mean"] = S.mean(axis=1).astype(np.float32)

    # diagnostics only (labels are not used to build the targets)
    st = posts["stance"].to_numpy()
    va = (posts["split"] == "val").to_numpy() & (st != UNLABELED)
    diag = {c: auc_score(st[va], scores[c].to_numpy()[va]) for c in [*names, "target_pca", "target_mean"]}
    save_json({"pca": w.to_dict(), "teacher_correlation_train": scores.loc[train, names].corr().round(4).to_dict(),
               "val_auc_vs_self_reported": diag}, pdir / "targets_summary.json")
    scores.to_parquet(pdir / "targets.parquet", index=False)
    LOGGER.info("PCA weights %s (PC1 %.1f%%); val AUC %s", dict(zip(names, np.round(w.weights, 3))),
                100 * w.explained_variance_ratio, {k: round(v, 3) for k, v in diag.items()})


if __name__ == "__main__":
    main()
