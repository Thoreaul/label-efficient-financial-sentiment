"""Step 4: collect all finished runs into results/RESULTS.md, CSV tables and figures.

    python scripts/aggregate.py --config configs/local.yaml

Only aggregate statistics are written to ``paths.results_dir``.
"""

from __future__ import annotations

import argparse

from finsent.report import build_report
from finsent.utils import load_config, setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    setup_logging()
    print(build_report(load_config(args.config)))


if __name__ == "__main__":
    main()
