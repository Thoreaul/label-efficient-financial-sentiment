"""Run the whole experiment plan from the config; finished runs are skipped, so it can be re-launched
after a Colab disconnect and will continue where it stopped.

    python scripts/run_all.py --config configs/local.yaml                 # main + label efficiency + ablations
    python scripts/run_all.py --config configs/local.yaml --stage main    # one stage
    python scripts/run_all.py --config configs/local.yaml --dry-run       # list the runs
"""

from __future__ import annotations

import argparse
import logging

from finsent.experiment import method_cfg, run_dir, run_neural
from finsent.utils import get_device, load_config, setup_logging

LOGGER = logging.getLogger("run_all")


def planned_runs(cfg: dict, stages: list[str]) -> list[tuple[str, float, int]]:
    """(method, label_frac, seed) in dependency order: weak runs precede the two-stage runs that load them."""
    plan, runs = cfg["plan"], []
    for st in stages:
        spec = plan["stages"][st]
        seeds = plan["seeds"][: spec.get("n_seeds", len(plan["seeds"]))]
        fracs = spec.get("label_fracs", [1.0])
        for method in spec["methods"]:
            weak = method_cfg(cfg, method)["objective"] == "weak"
            for frac in ([1.0] if weak else fracs):
                for seed in seeds:
                    runs.append((method, float(frac), seed))
    deps = []
    for method, frac, seed in runs:
        src = method_cfg(cfg, method).get("init_from")
        if src and (src, 1.0, seed) not in runs and (src, 1.0, seed) not in deps:
            deps.append((src, 1.0, seed))
    ordered = deps + runs
    ordered.sort(key=lambda r: 0 if method_cfg(cfg, r[0])["objective"] == "weak" else 1)
    seen, out = set(), []
    for r in ordered:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", action="append", help="stage name(s) from plan.stages (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    stages = args.stage or list(cfg["plan"]["stages"])
    runs = planned_runs(cfg, stages)
    todo = [r for r in runs if not (run_dir(cfg, *r) / "metrics.json").exists()]
    LOGGER.info("%d planned runs, %d remaining", len(runs), len(todo))
    if args.dry_run:
        for r in todo:
            print(*r)
        return
    device = get_device()
    for i, (method, frac, seed) in enumerate(todo, 1):
        LOGGER.info("[%d/%d] %s frac=%g seed=%d", i, len(todo), method, frac, seed)
        run_neural(cfg, method, seed, frac, device)


if __name__ == "__main__":
    main()
