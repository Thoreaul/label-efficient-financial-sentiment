"""Step 5 (optional): where do the teachers disagree and where do models fail? Per-topic diagnostics.

    python scripts/analyze_topics.py --config configs/local.yaml --methods weak_text weak_multimodal

Fits BERTopic on held-out (test) posts, then reports per topic: size, teacher
disagreement (mean across posts of the s.d. of the three teacher scores),
mean ensemble score, and AUC against self-reported stance for each teacher and
each listed method. Topic keywords come from post text, so the output goes to
``paths.output_dir/analysis`` (not the publishable results directory).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from finsent.data import UNLABELED
from finsent.evaluate import auc_score
from finsent.experiment import load_prepared, paths
from finsent.report import collect_runs, seed_averaged_scores
from finsent.topics import fit_bertopic
from finsent.utils import load_config, save_json, setup_logging

LOGGER = logging.getLogger("analyze_topics")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--methods", nargs="*", default=[])
    ap.add_argument("--min-topic-size", type=int, default=40)
    ap.add_argument("--min-labeled", type=int, default=40)
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    out = Path(paths(cfg)["output_dir"]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    df, _ = load_prepared(cfg)
    test = df[df["split"] == "test"].reset_index(drop=True)
    teachers = cfg["labels"]["teachers"]
    model, topics, _ = fit_bertopic(test["text"].tolist(), min_topic_size=args.min_topic_size, seed=cfg["seed"])
    test["topic"] = topics
    test["teacher_sd"] = test[teachers].std(axis=1)

    runs = collect_runs(cfg)
    for m in args.methods:
        test[m] = seed_averaged_scores(runs, m, 1.0).reindex(test["post_id"]).to_numpy()

    names = model.get_topic_info().set_index("Topic")["Name"]
    rows = []
    for t, g in test.groupby("topic"):
        lab = g[g["stance"] != UNLABELED]
        row = {"topic": int(t), "name": names.get(t, str(t)), "n": len(g), "n_labeled": len(lab),
               "teacher_disagreement": float(g["teacher_sd"].mean()), "mean_ensemble": float(g["target_pca"].mean())}
        if len(lab) >= args.min_labeled and lab["stance"].nunique() == 2:
            for c in [*teachers, "target_pca", *args.methods]:
                row[f"auc_{c}"] = auc_score(lab["stance"].to_numpy(), lab[c].to_numpy())
        rows.append(row)
    res = pd.DataFrame(rows).sort_values("n", ascending=False)
    res.to_csv(out / "topics.csv", index=False)
    r = res.dropna(subset=["auc_target_pca"]) if "auc_target_pca" in res else res.iloc[:0]
    summary = {"n_topics": int((res["topic"] >= 0).sum()), "outlier_share": float((test["topic"] == -1).mean())}
    if len(r) >= 5:
        # do the teachers' labels get worse where the teachers disagree more?
        summary["spearman_disagreement_vs_ensemble_auc"] = float(
            pd.Series(r["teacher_disagreement"]).corr(r["auc_target_pca"], method="spearman"))
    save_json(summary, out / "topics_summary.json")
    LOGGER.info("Topic analysis written to %s: %s", out, summary)


if __name__ == "__main__":
    main()
