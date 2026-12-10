"""Command-line interface.

    finsent synthetic --out data/synthetic/posts.csv        # synthetic export (smoke tests)
    finsent prepare   --config CFG                          # raw CSV -> prepared posts (CPU)
    finsent targets   --config CFG                          # teacher scores + weak target (GPU)
    finsent protocol  --config CFG STAGE                    # one stage of the protocol (see below)

Stages, in order: diagnose, baselines, weak, tune_a, tune_b, tune_budgets, final, controls,
ablations, oracle, report; plus status. Each is resumable (see :mod:`finsent.protocol.stages`).
The scripts in ``scripts/`` are thin wrappers around these commands.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    from .protocol.stages import STAGES

    ap = argparse.ArgumentParser(prog="finsent", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synthetic", help="write a synthetic CSV with the real export's layout")
    s.add_argument("--out", default="data/synthetic/posts.csv")
    s.add_argument("--n", type=int, default=3000)
    s.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("prepare", help="raw CSV -> prepared posts")
    p.add_argument("--config", required=True)
    p.add_argument("--nrows", type=int, default=None, help="debug: only read the first n rows")

    t = sub.add_parser("targets", help="teacher scores and the label-free weak target")
    t.add_argument("--config", required=True)

    r = sub.add_parser("protocol", aliases=["tier1"], help="one stage of the evaluation protocol")
    r.add_argument("--config", required=True)
    r.add_argument("stage", choices=STAGES)
    r.add_argument("--jobs", type=int, default=1, help="threads for the baselines")
    r.add_argument("--allow-incomplete", action="store_true", help="report only: for smoke tests")
    return ap


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``finsent`` command."""
    args = _parser().parse_args(argv)
    if args.command == "synthetic":
        from .data.synthetic import make_synthetic_posts

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        make_synthetic_posts(args.n, seed=args.seed).to_csv(args.out, index=False)
        print(args.out)
        return

    from .config import load_config
    from .utils import setup_logging

    cfg = load_config(args.config)
    setup_logging()
    if args.command == "prepare":
        from .data.prepare import prepare

        prepare(cfg, nrows=args.nrows)
    elif args.command == "targets":
        from .teachers import build_targets

        build_targets(cfg)
    else:
        from .protocol.stages import run_stage

        run_stage(cfg, args.stage, jobs=args.jobs, allow_incomplete=args.allow_incomplete)


if __name__ == "__main__":
    main()
