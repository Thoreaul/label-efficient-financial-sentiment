"""Step 2: non-neural baselines on the same splits and evaluation as the models.

    python scripts/run_baselines.py --config configs/local.yaml

* teacher_<name>   each teacher's zero-shot score
* ensemble_pca / ensemble_mean   label-free combinations (the weak targets themselves)
* stacked_teachers   logistic regression on the three teacher scores (uses labels)
* tfidf_lr           TF-IDF + logistic regression on self-reported labels, at every label fraction/seed
* meta_lr            logistic regression on the metadata alone (same fractions/seeds)
* tfidf_meta_lr      TF-IDF + metadata in one logistic regression (same fractions/seeds)
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from finsent.baselines import linear_logreg, metadata_matrix, stacked_teachers
from finsent.data import FeatureInfo, label_subsample
from finsent.experiment import evaluate_scores, load_prepared, paths, run_dir, write_run
from finsent.utils import load_config, load_json, setup_logging

LOGGER = logging.getLogger("run_baselines")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    df, _ = load_prepared(cfg)
    split, stance = df["split"].to_numpy(), df["stance"].to_numpy()
    n_boot = cfg["eval"]["n_boot"]

    def save(method, score, frac=1.0, seed=0, extra=None, weak_scale=False):
        out = run_dir(cfg, method, frac, seed)
        if (out / "metrics.json").exists() and not args.force:
            return
        metrics, preds = evaluate_scores(df, np.asarray(score, np.float32), n_boot, seed, weak_scale)
        write_run(out, metrics, preds, {"method": method, "seed": seed, "label_frac": frac, **(extra or {})})
        LOGGER.info("%-18s frac=%-5g seed=%d  test AUC %.4f  macro-F1 %.4f", method, frac, seed,
                    metrics["test"]["auc"], metrics["test"]["macro_f1"])

    for t in cfg["labels"]["teachers"]:
        save(f"teacher_{t}", df[t].to_numpy(), weak_scale=True)
    save("ensemble_pca", df["target_pca"].to_numpy(), weak_scale=True)
    save("ensemble_mean", df["target_mean"].to_numpy(), weak_scale=True)

    s, info = stacked_teachers(df[cfg["labels"]["teachers"]], stance, split)
    save("stacked_teachers", s, extra=info)

    train_all = np.flatnonzero(split == "train")
    info = FeatureInfo.from_dict(load_json(paths(cfg)["processed_dir"] / "feature_info.json"))
    meta = metadata_matrix(df, info, split == "train")
    variants = {"tfidf_lr": (df["text"], None), "meta_lr": (None, meta), "tfidf_meta_lr": (df["text"], meta)}
    plan = cfg["plan"]
    for method, (texts, m) in variants.items():
        for frac in plan["label_fracs"]:
            for seed in (plan["seeds"] if frac < 1.0 else plan["seeds"][:1]):   # deterministic at frac=1
                if (run_dir(cfg, method, frac, seed) / "metrics.json").exists() and not args.force:
                    continue
                idx = label_subsample(stance, train_all, frac, seed)
                s, extra = linear_logreg(texts, stance, split, idx, m, seed=seed)
                save(method, s, frac, seed, extra)


if __name__ == "__main__":
    main()
