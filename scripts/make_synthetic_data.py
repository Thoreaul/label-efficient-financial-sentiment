"""Write a synthetic CSV with the same layout as the real data, for a smoke test of the pipeline.

    python scripts/make_synthetic_data.py --out data/synthetic/posts.csv --n 3000
    python scripts/prepare_data.py --config configs/synthetic.yaml   # ...and so on
"""

from __future__ import annotations

import argparse
from pathlib import Path

from finsent.synthetic import make_synthetic_posts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic/posts.csv")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_posts(args.n, seed=args.seed).to_csv(args.out, index=False)
    print(args.out)


if __name__ == "__main__":
    main()
