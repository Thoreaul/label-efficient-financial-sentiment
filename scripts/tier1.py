"""Tier-1 experiments (PLAN.md), one stage at a time; finished runs are skipped.

    python scripts/tier1.py --config CFG diagnose        # author-key / split statistics (no models, no labels)
    python scripts/tier1.py --config CFG baselines       # CPU
    python scripts/tier1.py --config CFG weak            # stage-1 models (PCA target)
    python scripts/tier1.py --config CFG tune_a          # full labels, stage A (selection seeds)
    python scripts/tier1.py --config CFG tune_b          # full labels, stage B at the stage-A winner
    python scripts/tier1.py --config CFG tune_budgets    # smaller budgets
    python scripts/tier1.py --config CFG final           # selected configs, final seeds
    python scripts/tier1.py --config CFG controls        # H2/H3 stage-1 variants + their stage-2 runs
    python scripts/tier1.py --config CFG ablations       # H5
    python scripts/tier1.py --config CFG oracle          # sensitivity: selection on the large validation split
    python scripts/tier1.py --config CFG report          # the only step that scores the test split
    python scripts/tier1.py --config CFG status

Validation AUC is the only number printed before ``report``.
"""

from __future__ import annotations

import argparse
import logging
import time

from finsent.experiment import paths
from finsent.tier1 import (ALL, FAMILIES, ablation_specs, budget_name, budget_specs, budgets, control_budgets,
                           control_specs,
                           final_seeds, load_context, load_selection, oracle_items, run_path, run_supervised,
                           run_weak, save_selection, select, selected, sel_path, stage_a_specs, stage_b_specs,
                           t1cfg, weak_path, weak_seed)
from finsent.utils import load_config, save_json, setup_logging

LOGGER = logging.getLogger("tier1")
STAGES = ["diagnose", "baselines", "weak", "tune_a", "tune_b", "tune_budgets", "final", "controls", "ablations",
          "oracle", "report", "status"]


def _run_list(ctx, runs, label):
    todo = [(s, b, seed) for s, b, seed in runs if not (run_path(ctx.cfg, s, b, seed) / "metrics.json").exists()]
    LOGGER.info("%s: %d runs planned, %d to do", label, len(runs), len(todo))
    t0 = time.time()
    for i, (spec, b, seed) in enumerate(todo, 1):
        run_supervised(ctx, spec, b, seed)
        el = (time.time() - t0) / 60
        LOGGER.info("[%s %d/%d] %.1f min elapsed, ~%.1f min left", label, i, len(todo), el, el / i * (len(todo) - i))


def _weak_list(ctx, items, label):
    todo = [w for w in items if not (weak_path(ctx.cfg, *w) / "weights.pt").exists()]
    LOGGER.info("%s: %d stage-1 models planned, %d to do", label, len(items), len(todo))
    for i, w in enumerate(todo, 1):
        run_weak(ctx, *w)
        LOGGER.info("[%s %d/%d]", label, i, len(todo))


def modes(cfg):
    return list(dict.fromkeys(m for m, _ in t1cfg(cfg)["stage_a"]))


def weak_needed(cfg) -> list[tuple]:
    t = t1cfg(cfg)
    if t.get("replicate"):
        # replication: only the modes selected for the two-stage families, final seeds
        items = []
        for fam in ("twostage_text", "twostage_multimodal"):
            for b in budgets(cfg):
                spec = selected(cfg, fam, b)
                items += [(spec["modality"], "pca", spec["mode"], weak_seed(cfg, s)) for s in final_seeds(cfg, b)]
        return list(dict.fromkeys(items))
    seeds = list(t["selection_seeds"]) + list(t["final_seeds"])
    return [(mod, "pca", m, s) for mod in ("text", "multimodal") for m in modes(cfg) for s in seeds]


def tuning_families(cfg):
    return [f for f in FAMILIES if f in t1cfg(cfg).get("families", list(FAMILIES))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--jobs", type=int, default=1, help="threads for the baselines")
    ap.add_argument("--allow-incomplete", action="store_true", help="report only: smoke tests")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_logging()
    t = t1cfg(cfg)
    sel_seeds = list(t["selection_seeds"])
    fams = tuning_families(cfg)

    if args.stage == "status":
        _status(cfg)
        return
    if args.stage == "diagnose":
        ctx = load_context(cfg, with_text=False)
        out = paths(cfg)["results_dir"] / "tier1" / "split_diagnostics.json"
        save_json({**ctx.split_stats, "pca": ctx.pca}, out)
        LOGGER.info("split diagnostics -> %s\n%s", out, ctx.split_stats)
        return

    ctx = load_context(cfg, with_text=args.stage not in {"baselines", "report"})
    if args.stage == "baselines":
        from finsent.tier1_baselines import run_all_baselines

        run_all_baselines(ctx, n_jobs=args.jobs)
    elif args.stage == "weak":
        _weak_list(ctx, weak_needed(cfg), "weak")
    elif args.stage == "tune_a":
        runs = [(s, ALL, seed) for f in fams for s in stage_a_specs(cfg, f) for seed in sel_seeds]
        _run_list(ctx, runs, "tune_a")
    elif args.stage == "tune_b":
        runs = []
        for f in fams:
            win, rows = select(cfg, stage_a_specs(cfg, f), ALL, sel_seeds)
            save_selection(cfg, f"fullA_{f}", win, rows, {"budget": ALL, "seeds": sel_seeds})
            runs += [(s, ALL, seed) for s in stage_b_specs(cfg, win) for seed in sel_seeds]
        _run_list(ctx, runs, "tune_b")
        for f in fams:
            win = load_selection(cfg, f"fullA_{f}")
            cands = stage_a_specs(cfg, f) + stage_b_specs(cfg, win)
            best, rows = select(cfg, cands, ALL, sel_seeds)
            for name in (f"full_{f}", f"n{ALL}_{f}"):
                save_selection(cfg, name, best, rows, {"budget": ALL, "seeds": sel_seeds})
            LOGGER.info("full-label selection %s -> %s", f, rows[[r["selected"] for r in rows].index(True)]["spec_id"])
    elif args.stage == "tune_budgets":
        small = [b for b in budgets(cfg) if b != ALL]
        runs = [(s, b, seed) for f in fams for b in small for s in budget_specs(cfg, f) for seed in sel_seeds]
        _run_list(ctx, runs, "tune_budgets")
        for f in fams:
            for b in small:
                best, rows = select(cfg, budget_specs(cfg, f), b, sel_seeds)
                save_selection(cfg, f"n{budget_name(b)}_{f}", best, rows, {"budget": budget_name(b), "seeds": sel_seeds})
    elif args.stage == "final":
        if t.get("replicate"):
            _weak_list(ctx, weak_needed(cfg), "weak (replication)")
        runs = [(selected(cfg, f, b), b, seed) for f in fams for b in budgets(cfg) for seed in final_seeds(cfg, b)]
        _run_list(ctx, runs, "final")
    elif args.stage == "controls":
        # confirmatory budget first, then exploratory ones (PLAN.md §11)
        for b in control_budgets(cfg):
            specs = control_specs(cfg, b)
            items = [("text", v, s["mode"], weak_seed(cfg, seed)) for v, s in specs.items()
                     for seed in final_seeds(cfg, b)]
            _weak_list(ctx, list(dict.fromkeys(items)), f"controls stage 1 (n={budget_name(b)})")
            _run_list(ctx, [(s, b, seed) for s in specs.values() for seed in final_seeds(cfg, b)],
                      f"controls stage 2 (n={budget_name(b)})")
    elif args.stage == "ablations":
        b = t["ablation_budget"]
        b = ALL if b == ALL else int(b)
        _run_list(ctx, [(s, b, seed) for s in ablation_specs(cfg).values() for seed in final_seeds(cfg, b)],
                  "ablations")
    elif args.stage == "oracle":
        runs = []
        for f, b in oracle_items(cfg):
            if b == ALL:
                win = load_selection(cfg, f"fullA_{f}")
                cands = stage_a_specs(cfg, f) + stage_b_specs(cfg, win)
            else:
                cands = budget_specs(cfg, f)
            best, rows = select(cfg, cands, b, sel_seeds, key="oracle_val_auc")
            save_selection(cfg, f"oracle_n{budget_name(b)}_{f}", best, rows,
                           {"budget": budget_name(b), "seeds": sel_seeds, "key": "oracle_val_auc"})
            if best != selected(cfg, f, b):
                runs += [(best, b, seed) for seed in final_seeds(cfg, b)]
        _run_list(ctx, runs, "oracle")
    elif args.stage == "report":
        from finsent.tier1_report import build_tier1_report

        print(build_tier1_report(ctx, allow_incomplete=args.allow_incomplete))


def _status(cfg) -> None:
    from finsent.tier1_report import missing_runs

    have = sorted(p.stem for p in (sel_path(cfg, "x").parent).glob("*.json")) if sel_path(cfg, "x").parent.exists() else []
    print(f"selections made: {len(have)}")
    try:
        miss = missing_runs(cfg)
        print(f"final-report runs missing: {len(miss)}")
        for m in miss[:20]:
            print("  ", m)
    except FileNotFoundError as e:
        print("final plan not fixed yet:", e)


if __name__ == "__main__":
    main()
