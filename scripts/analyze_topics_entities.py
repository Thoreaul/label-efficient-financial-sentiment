"""Step 3: topics (LDA, BERTopic) and entities (BERT NER, FIBO lexicon) of the posts.

    python scripts/analyze_topics_entities.py --config configs/default.yaml \
        --fibo-json data/raw/fibo_terms.json --term-csv data/raw/terms.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from finsent.data import TEXT_COL
from finsent.ner import build_lexicon, extract_entities, match_lexicon, top_terms
from finsent.topics import fit_bertopic, fit_lda, lda_topic_table, tokenize_for_lda
from finsent.utils import load_config, save_json, setup_logging

LOGGER = logging.getLogger("analyze")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/analysis")
    ap.add_argument("--lda-topics", type=int, default=10)
    ap.add_argument("--skip-bertopic", action="store_true")
    ap.add_argument("--fibo-json", nargs="*", default=[])
    ap.add_argument("--term-csv", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(Path(cfg["labels"]["out_dir"]) / "targets.parquet")
    texts = df[TEXT_COL]

    # --- topics -------------------------------------------------------------
    lda, _, coherence = fit_lda(tokenize_for_lda(texts), num_topics=args.lda_topics, seed=cfg["seed"])
    lda_topic_table(lda).to_csv(out / "lda_topics.csv", index=False)
    summary = {"lda": {"num_topics": args.lda_topics, "coherence_c_v": coherence}}

    if not args.skip_bertopic:
        bt, topics, _ = fit_bertopic(texts.tolist(), seed=cfg["seed"])
        info = bt.get_topic_info()
        info.to_csv(out / "bertopic_topics.csv", index=False)
        df.assign(topic=topics)[["post_id", "topic", "target"]].to_csv(out / "bertopic_assignments.csv", index=False)
        # mean ensemble sentiment per discovered topic
        (df.assign(topic=topics).groupby("topic")["target"].agg(["count", "mean"])
           .join(info.set_index("Topic")["Name"]).sort_values("count", ascending=False)
           .to_csv(out / "bertopic_sentiment.csv"))
        bt.visualize_barchart(top_n_topics=12).write_html(out / "bertopic_barchart.html")
        summary["bertopic"] = {"num_topics": int((info["Topic"] >= 0).sum()),
                               "outlier_share": float((topics == -1).mean())}

    # --- entities -----------------------------------------------------------
    ents = extract_entities(texts.tolist())
    ents.to_csv(out / "ner_mentions.csv", index=False)
    (ents.groupby(["type", "text"]).size().rename("n").reset_index()
         .sort_values("n", ascending=False).head(200).to_csv(out / "ner_top_entities.csv", index=False))
    summary["ner"] = {"mentions": len(ents), "by_type": ents["type"].value_counts().to_dict()}

    if args.fibo_json or args.term_csv:
        lexicon = build_lexicon(args.fibo_json, args.term_csv)
        matches = match_lexicon(texts.tolist(), lexicon)
        top_terms(matches, k=50).to_csv(out / "financial_terms_top.csv", index=False)
        summary["lexicon"] = {"terms": len(lexicon),
                              "posts_with_match": int(sum(bool(m) for m in matches))}

    save_json(summary, out / "summary.json")
    LOGGER.info("Analysis written to %s", out)


if __name__ == "__main__":
    main()
