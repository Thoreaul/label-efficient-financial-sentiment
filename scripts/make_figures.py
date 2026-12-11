"""Redraw figures from the published aggregate tables (no data needed).

python scripts/make_figures.py                       # figures of results/main
python scripts/make_figures.py --validation-gap      # also results/analysis/validation_gap.png

The validation-gap figure compares the main results (author-disjoint in-budget validation) with
results/post_level_validation (post-level in-budget validation, on its own author partition).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from finsent.config import load_config
from finsent.protocol import figures

ROOT = Path(__file__).resolve().parents[1]
GAP_SYSTEMS = ["meta_lgbm", "tfidf_lr", "twostage_multimodal", "sup_text"]


def redraw(res: Path, cfg: dict) -> None:
    """Label-efficiency and comparison figures of one results directory."""
    t = cfg["experiment"]
    summary = pd.read_csv(res / "summary.csv")
    n_all = json.loads((res / "manifest.json").read_text())["split"]["labeled"]["train"]
    (res / "figures").mkdir(exist_ok=True)
    figures.label_efficiency(
        summary,
        res / "figures" / "label_efficiency.png",
        systems=t["curve_systems"],
        references=t["curve_references"],
        n_all=n_all,
    )
    cdf = pd.read_csv(res / "comparisons.csv")
    if len(cdf):
        figures.comparisons(cdf, res / "figures" / "comparisons.png", float(t["delta"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=str(ROOT / "results" / "main"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--validation-gap", action="store_true")
    args = ap.parse_args()
    redraw(Path(args.results), load_config(args.config))
    if args.validation_gap:
        out = ROOT / "results" / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        figures.validation_gap(
            {
                "Post-level validation": pd.read_csv(ROOT / "results" / "post_level_validation" / "summary.csv"),
                "Author-disjoint validation (main results)": pd.read_csv(Path(args.results) / "summary.csv"),
            },
            out / "validation_gap.png",
            GAP_SYSTEMS,
        )


if __name__ == "__main__":
    main()
