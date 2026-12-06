"""Step 0 (CPU, run once): wide CSV -> compact, leakage-safe tables in ``paths.processed_dir``.

    python scripts/prepare_data.py --config configs/local.yaml

Outputs: posts.parquet (text, stance, features, split), vocab.json,
feature_info.json, prepare_summary.json. Needs only numpy/pandas/pyarrow, so it
can run on a laptop next to the raw file; upload the (small) outputs to Colab.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from finsent.data import UNLABELED, DataSpec, assign_splits, feature_info, prepare_posts
from finsent.utils import load_config, save_json, setup_logging

LOGGER = logging.getLogger("prepare_data")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--nrows", type=int, default=None, help="debug: only read the first n rows")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging()

    spec = DataSpec.from_config(cfg)
    out = Path(cfg["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    posts, vocab, summary = prepare_posts(cfg["data"]["posts_csv"], spec, nrows=args.nrows)
    s = cfg["data"]["splits"]
    posts["split"] = assign_splits(posts["text"], s["val"], s["test"])
    info = feature_info(posts, spec, vocab, train_mask=(posts["split"] == "train").to_numpy())

    summary["splits"] = {
        sp: {"posts": int((posts["split"] == sp).sum()),
             "bullish": int(((posts["split"] == sp) & (posts["stance"] == 1)).sum()),
             "bearish": int(((posts["split"] == sp) & (posts["stance"] == 0)).sum())}
        for sp in ("train", "val", "test")
    }
    dup = posts.duplicated("text", keep=False)
    summary["duplicate_texts"] = int(dup.sum())
    summary["duplicates_crossing_splits"] = int(posts[dup].groupby("text")["split"].nunique().gt(1).sum())
    assert summary["duplicates_crossing_splits"] == 0
    assert not any(c.startswith(spec.label_prefix + "_") for c in posts.columns), "label columns leaked"

    posts.to_parquet(out / "posts.parquet", index=False)
    save_json(vocab, out / "vocab.json")
    save_json(info.to_dict(), out / "feature_info.json")
    save_json(summary, out / "prepare_summary.json")
    LOGGER.info("Wrote %s (%d posts, %d labeled)", out / "posts.parquet", len(posts),
                int((posts["stance"] != UNLABELED).sum()))
    LOGGER.info("Splits: %s", summary["splits"])


if __name__ == "__main__":
    main()
