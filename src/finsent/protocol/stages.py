"""The experiments as a sequence of resumable stages (docs/experimental_setup.md §5-§10).

=============  ==============================================================================
stage          what it does
=============  ==============================================================================
diagnose       author-key and split statistics (no models, no labels)
baselines      every baseline at every budget and final seed (CPU)
weak           stage-1 models on the PCA weak target, for both modalities and fine-tuning modes
tune_a         full labels, tuning stage A (mode x learning rate) on the selection seeds
tune_b         full labels, tuning stage B at the stage-A winner; selects the full-label configs
tune_budgets   smaller budgets: stage-A grid with the full-label stage-B values; selects per budget
final          selected configuration of every family, budget and final seed
controls       stage-1 controls (mean, single, shuffled, DAPT) and their stage-2 runs
ablations      metadata-branch ablations
oracle         sensitivity: re-selection on the large validation split
report         the only step that scores the test split (:mod:`finsent.protocol.report`)
status         selections made and planned runs still missing
=============  ==============================================================================

Every stage skips work whose outputs already exist, so after an interruption the same stage is
simply run again. Before ``report``, only validation AUC is ever computed or printed.
"""

from __future__ import annotations

import logging
import time

from ..config import paths
from ..data.splits import ALL
from ..utils import save_json
from .context import load_context
from .design import (
    FAMILIES,
    ablation_specs,
    budget_name,
    budget_specs,
    budgets,
    control_budgets,
    control_specs,
    exp_cfg,
    final_seeds,
    load_selection,
    oracle_items,
    run_path,
    save_selection,
    sel_path,
    select,
    selected,
    stage_a_specs,
    stage_b_specs,
    weak_path,
    weak_seed,
)
from .neural import run_supervised, run_weak

LOGGER = logging.getLogger("finsent.protocol")
STAGES = [
    "diagnose",
    "baselines",
    "weak",
    "tune_a",
    "tune_b",
    "tune_budgets",
    "final",
    "controls",
    "ablations",
    "oracle",
    "report",
    "status",
]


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


def modes(cfg: dict) -> list[str]:
    """Fine-tuning modes appearing in the stage-A grid."""
    return list(dict.fromkeys(m for m, _ in exp_cfg(cfg)["stage_a"]))


def weak_needed(cfg: dict) -> list[tuple]:
    """Stage-1 models needed: (modality, target, mode, seed)."""
    t = exp_cfg(cfg)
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


def tuning_families(cfg: dict) -> list[str]:
    """Families the tuning stages cover (``experiment.families``)."""
    return [f for f in FAMILIES if f in exp_cfg(cfg).get("families", list(FAMILIES))]


def run_stage(cfg: dict, stage: str, jobs: int = 1, allow_incomplete: bool = False) -> None:
    """Run one stage of the protocol (see the module docstring)."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; choose from {STAGES}")
    t = exp_cfg(cfg)
    sel_seeds = list(t["selection_seeds"])
    fams = tuning_families(cfg)

    if stage == "status":
        status(cfg)
        return
    if stage == "diagnose":
        ctx = load_context(cfg, with_text=False)
        out = paths(cfg)["results_dir"] / "split_diagnostics.json"
        save_json({**ctx.split_stats, "pca": ctx.pca}, out)
        LOGGER.info("split diagnostics -> %s\n%s", out, ctx.split_stats)
        return

    ctx = load_context(cfg, with_text=stage not in {"baselines", "report"})
    if stage == "baselines":
        from .baselines import run_all_baselines

        run_all_baselines(ctx, n_jobs=jobs)
    elif stage == "weak":
        _weak_list(ctx, weak_needed(cfg), "weak")
    elif stage == "tune_a":
        runs = [(s, ALL, seed) for f in fams for s in stage_a_specs(cfg, f) for seed in sel_seeds]
        _run_list(ctx, runs, "tune_a")
    elif stage == "tune_b":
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
    elif stage == "tune_budgets":
        small = [b for b in budgets(cfg) if b != ALL]
        runs = [(s, b, seed) for f in fams for b in small for s in budget_specs(cfg, f) for seed in sel_seeds]
        _run_list(ctx, runs, "tune_budgets")
        for f in fams:
            for b in small:
                best, rows = select(cfg, budget_specs(cfg, f), b, sel_seeds)
                save_selection(
                    cfg, f"n{budget_name(b)}_{f}", best, rows, {"budget": budget_name(b), "seeds": sel_seeds}
                )
    elif stage == "final":
        if t.get("replicate"):
            _weak_list(ctx, weak_needed(cfg), "weak (replication)")
        runs = [(selected(cfg, f, b), b, seed) for f in fams for b in budgets(cfg) for seed in final_seeds(cfg, b)]
        _run_list(ctx, runs, "final")
    elif stage == "controls":
        # budget of the main comparisons first, then the extra ones
        for b in control_budgets(cfg):
            specs = control_specs(cfg, b)
            items = [
                ("text", v, s["mode"], weak_seed(cfg, seed)) for v, s in specs.items() for seed in final_seeds(cfg, b)
            ]
            _weak_list(ctx, list(dict.fromkeys(items)), f"controls stage 1 (n={budget_name(b)})")
            _run_list(
                ctx,
                [(s, b, seed) for s in specs.values() for seed in final_seeds(cfg, b)],
                f"controls stage 2 (n={budget_name(b)})",
            )
    elif stage == "ablations":
        b = t["ablation_budget"]
        b = ALL if b == ALL else int(b)
        _run_list(
            ctx, [(s, b, seed) for s in ablation_specs(cfg).values() for seed in final_seeds(cfg, b)], "ablations"
        )
    elif stage == "oracle":
        runs = []
        for f, b in oracle_items(cfg):
            if b == ALL:
                win = load_selection(cfg, f"fullA_{f}")
                cands = stage_a_specs(cfg, f) + stage_b_specs(cfg, win)
            else:
                cands = budget_specs(cfg, f)
            best, rows = select(cfg, cands, b, sel_seeds, key="oracle_val_auc")
            save_selection(
                cfg,
                f"oracle_n{budget_name(b)}_{f}",
                best,
                rows,
                {"budget": budget_name(b), "seeds": sel_seeds, "key": "oracle_val_auc"},
            )
            if best != selected(cfg, f, b):
                runs += [(best, b, seed) for seed in final_seeds(cfg, b)]
        _run_list(ctx, runs, "oracle")
    elif stage == "report":
        from .report import build_report

        print(build_report(ctx, allow_incomplete=allow_incomplete))


def status(cfg: dict) -> None:
    """Print the number of selections made and the planned report runs that are still missing."""
    from .report import missing_runs

    d = sel_path(cfg, "x").parent
    have = sorted(p.stem for p in d.glob("*.json")) if d.exists() else []
    print(f"selections made: {len(have)}")
    try:
        miss = missing_runs(cfg)
        print(f"final-report runs missing: {len(miss)}")
        for m in miss[:20]:
            print("  ", m)
    except FileNotFoundError as e:
        print("final plan not fixed yet:", e)
