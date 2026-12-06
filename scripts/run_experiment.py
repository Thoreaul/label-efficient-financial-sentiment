"""Run one neural method for one seed (and label fraction).

    python scripts/run_experiment.py --config configs/local.yaml --method weak_multimodal --seed 0
    python scripts/run_experiment.py --config configs/local.yaml --method sup_text --seed 0 --label-frac 0.05
"""

from __future__ import annotations

import argparse

from finsent.experiment import run_neural
from finsent.utils import load_config, setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label-frac", type=float, default=1.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    setup_logging()
    run_neural(load_config(args.config), args.method, args.seed, args.label_frac, force=args.force)


if __name__ == "__main__":
    main()
