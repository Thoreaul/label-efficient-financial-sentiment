"""The report: the only code that scores the test split (docs/experimental_setup.md §10).

It refuses to run until every planned run exists (``allow_incomplete`` is for smoke tests and
stamps the report as incomplete). Only aggregates are written to ``<paths.results_dir>``:
``RESULTS.md``, ``runs.csv`` (per run), ``summary.csv`` (per system and budget),
``comparisons.csv`` (the main comparisons, Holm-corrected), ``sensitivity.csv`` (additional
comparisons), ``figures/label_efficiency.png``, ``figures/comparisons.png`` and ``manifest.json``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import paths
from ..data.splits import ALL
from ..stats import choose_threshold, classification_metrics, clustered_auc_ci, clustered_comparison, holm, verdict
from ..utils import load_json, save_json
from . import figures
from .context import Context
from .design import (
    FAMILIES,
    ablation_specs,
    baseline_names,
    baseline_path,
    budget_name,
    budgets,
    control_budgets,
    control_specs,
    exp_cfg,
    final_seeds,
    oracle_items,
    run_path,
    sel_path,
    selected,
    spec_id,
)

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# What should exist
# --------------------------------------------------------------------------- #
def oracle_spec(cfg: dict, family: str, b) -> dict | None:
    """Spec re-selected on the large validation split, if the oracle stage chose one."""
    p = sel_path(cfg, f"oracle_n{budget_name(b)}_{family}")
    return load_json(p)["chosen"] if p.exists() else None


def systems(cfg: dict) -> dict[tuple[str, str], tuple[str, object]]:
    """(system name, budget name) -> ("neural", spec) or ("baseline", name)."""
    t = exp_cfg(cfg)
    out = {}
    for b in budgets(cfg):
        for fam in FAMILIES:
            out[(fam, budget_name(b))] = ("neural", selected(cfg, fam, b))
        for name in baseline_names(cfg):
            out[(name, budget_name(b))] = ("baseline", name)
    if t.get("controls"):
        for cb in control_budgets(cfg):
            for v, spec in control_specs(cfg, cb).items():
                out[(f"twostage_text@{v}", budget_name(cb))] = ("neural", spec)
    if t.get("ablations"):
        for v, spec in ablation_specs(cfg).items():
            out[(f"sup_multimodal@{v}", budget_name(t["ablation_budget"]))] = ("neural", spec)
    for fam, b in oracle_items(cfg):
        spec = oracle_spec(cfg, fam, b)
        if spec is not None:
            out[(f"{fam}@oracle", budget_name(b))] = ("neural", spec)
    return out


def _b(bn: str):
    return ALL if bn == ALL else int(bn)


def run_dirs(cfg: dict, kind: str, what, bn: str) -> dict[int, Path]:
    """Run directory of every final seed of a system at a budget."""
    b = _b(bn)
    if kind == "neural":
        return {s: run_path(cfg, what, b, s) for s in final_seeds(cfg, b)}
    return {s: baseline_path(cfg, what, b, s) for s in final_seeds(cfg, b)}


def missing_runs(cfg: dict) -> list[str]:
    """Planned report runs without ``metrics.json`` (the report refuses to run while any is missing)."""
    miss = []
    for (name, bn), (kind, what) in systems(cfg).items():
        for s, d in run_dirs(cfg, kind, what, bn).items():
            if not (d / "metrics.json").exists():
                miss.append(f"{name} n={bn} seed={s}")
    return miss


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
class Scores:
    """Loads and caches the stored predictions of runs, aligned to the labeled test posts."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.pos = pd.Series(np.arange(len(ctx.df)), index=ctx.df["post_id"].to_numpy())
        self.y_test = ctx.stance[ctx.test_lab].astype(np.float64)
        self.cl_test = ctx.cluster[ctx.test_lab]
        self.cache = {}

    def load(self, d: Path) -> dict:
        if d not in self.cache:
            p = pd.read_parquet(d / "predictions.parquet")
            m = load_json(d / "metrics.json")
            out = {}
            for part in ("test", "budget_val"):
                q = p[p["part"] == part]
                out[part] = (self.pos.loc[q["post_id"].to_numpy()].to_numpy(), q["score"].to_numpy(np.float64))
            ti, ts = out["test"]
            order = pd.Series(ts, index=ti).reindex(self.ctx.test_lab).to_numpy()
            if np.isnan(order).any():
                raise RuntimeError(f"{d} lacks test predictions for some posts")
            self.cache[d] = {
                "test": order,
                "budget_val": out["budget_val"],
                "val_auc": m["val_auc"],
                "oracle_val_auc": m.get("oracle_val_auc"),
            }
        return self.cache[d]

    def per_seed(self, dirs: dict[int, Path]) -> dict[int, np.ndarray]:
        return {s: self.load(d)["test"] for s, d in dirs.items() if (d / "metrics.json").exists()}

    def run_rows(self, name, bn, dirs):
        rows = []
        for s, d in dirs.items():
            if not (d / "metrics.json").exists():
                continue
            r = self.load(d)
            vi, vs = r["budget_val"]
            thr = choose_threshold(self.ctx.stance[vi].astype(np.float64), vs)
            m = classification_metrics(self.y_test, r["test"], thr)
            rows.append(
                {
                    "system": name,
                    "budget": bn,
                    "seed": s,
                    "val_auc": r["val_auc"],
                    "oracle_val_auc": r["oracle_val_auc"],
                    "test_auc": m["auc"],
                    "test_macro_f1": m["macro_f1"],
                    "test_balanced_acc": m["balanced_accuracy"],
                }
            )
        return rows


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def build_report(ctx: Context, allow_incomplete: bool = False) -> Path:
    """Score the test split and write every aggregate to ``<paths.results_dir>``."""
    cfg = ctx.cfg
    t = exp_cfg(cfg)
    miss = missing_runs(cfg)
    if miss and not allow_incomplete:
        raise RuntimeError(
            f"{len(miss)} planned runs are missing (first: {miss[:5]}); the test split is only "
            "scored once everything has finished"
        )
    res = paths(cfg)["results_dir"]
    (res / "figures").mkdir(parents=True, exist_ok=True)
    sc = Scores(ctx)
    sysmap = systems(cfg)
    rows = []
    for (name, bn), (kind, what) in sysmap.items():
        rows += sc.run_rows(name, bn, run_dirs(cfg, kind, what, bn))
    runs = pd.DataFrame(rows)
    runs.to_csv(res / "runs.csv", index=False)

    n_boot = int(t.get("n_boot", 2000))
    summ = []
    for (name, bn), g in runs.groupby(["system", "budget"], sort=False):
        kind, what = sysmap[(name, bn)]
        S = sc.per_seed(run_dirs(cfg, kind, what, bn))
        est, lo, hi = clustered_auc_ci(sc.y_test, sc.cl_test, S, n_boot=min(n_boot, 1000))
        summ.append(
            {
                "system": name,
                "budget": bn,
                "n_seeds": len(g),
                "val_auc_mean": g.val_auc.mean(),
                "test_auc_mean": est,
                "test_auc_sd": g.test_auc.std(),
                "ci95_low": lo,
                "ci95_high": hi,
                "macro_f1_mean": g.test_macro_f1.mean(),
                "balanced_acc_mean": g.test_balanced_acc.mean(),
                "config": spec_id(what) if kind == "neural" else what,
            }
        )
    summary = pd.DataFrame(summ)

    # best system / best baseline per budget, chosen on in-budget validation AUC
    best = {}
    for b in budgets(cfg):
        bn = budget_name(b)
        sub = summary[summary.budget == bn]
        neural = sub[sub.system.isin(FAMILIES)]
        base = sub[sub.system.isin([n for n in baseline_names(cfg) if n != "user_prior"])]
        if len(neural):
            best[("best_system", bn)] = neural.sort_values("val_auc_mean", ascending=False).system.iloc[0]
        if len(base):
            best[("best_baseline", bn)] = base.sort_values("val_auc_mean", ascending=False).system.iloc[0]
    summary.to_csv(res / "summary.csv", index=False)

    def resolve(name, bn):
        name = best.get((name, bn), name)
        kind, what = sysmap[(name, bn)]
        return name, sc.per_seed(run_dirs(cfg, kind, what, bn))

    comps = []
    for i, c in enumerate(t["comparisons"]):
        for b in c["budgets"]:
            bn = budget_name(b if b == ALL else int(b))
            try:
                an, A = resolve(c["a"], bn)
                bnm, B = resolve(c["b"], bn)
            except KeyError as e:
                LOGGER.warning("comparison %s vs %s at %s unavailable: %s", c["a"], c["b"], bn, e)
                continue
            if not A or not B:
                continue
            r = clustered_comparison(sc.y_test, sc.cl_test, A, B, n_boot=n_boot, seed=1000 + i)
            comps.append(
                {
                    "group": c["group"],
                    "label": c["label"],
                    "a": c["a"],
                    "b": c["b"],
                    "a_resolved": an,
                    "b_resolved": bnm,
                    "budget": bn,
                    **r,
                }
            )
    cdf = pd.DataFrame(comps)
    delta = float(t["delta"])
    if len(cdf):
        cdf["p_holm"] = holm(cdf["p_value"].to_numpy())
        cdf["verdict"] = [verdict(r.diff_auc, r.p_holm, (r.ci90_low, r.ci90_high), delta) for r in cdf.itertuples()]
        cdf.insert(0, "id", np.arange(1, len(cdf) + 1))
    cdf.to_csv(res / "comparisons.csv", index=False)

    sens = []
    for c in t.get("sensitivity", []):
        for b in c["budgets"]:
            bn = budget_name(b if b == ALL else int(b))
            try:
                _, A = resolve(c["a"], bn)
                _, B = resolve(c["b"], bn)
            except KeyError:
                continue
            if A and B:
                sens.append(
                    {
                        "a": c["a"],
                        "b": c["b"],
                        "budget": bn,
                        **clustered_comparison(sc.y_test, sc.cl_test, A, B, n_boot=n_boot, seed=7),
                    }
                )
    sdf = pd.DataFrame(sens)
    sdf.to_csv(res / "sensitivity.csv", index=False)

    n_all = int(ctx.split_stats["labeled"]["train"])
    figures.label_efficiency(
        summary,
        res / "figures" / "label_efficiency.png",
        systems=list(t.get("curve_systems", FAMILIES)),
        references=list(t.get("curve_references", [])),
        n_all=n_all,
    )
    if len(cdf):
        figures.comparisons(cdf, res / "figures" / "comparisons.png", delta)
    md = _markdown(ctx, summary, cdf, sdf, best, miss, delta, n_all)
    (res / "RESULTS.md").write_text(md, encoding="utf-8")
    save_json(
        {
            "complete": not miss,
            "n_missing": len(miss),
            "n_runs": int(len(runs)),
            "split": ctx.split_stats,
            "pca": ctx.pca,
        },
        res / "manifest.json",
    )
    LOGGER.info("report written to %s", res / "RESULTS.md")
    return res / "RESULTS.md"


def _fmt_auc(mean: float, sd: float, bold: bool) -> str:
    cell = f"{mean:.3f}" if not np.isfinite(sd) or sd == 0 else f"{mean:.3f} ± {sd:.3f}"
    return f"**{cell}**" if bold else cell


def _markdown(ctx, summary, cdf, sdf, best, miss, delta, n_all) -> str:
    st = ctx.split_stats
    bl = list(dict.fromkeys(summary.budget))
    lab = figures.budget_label
    md = ["# Results", ""]
    if miss:
        md += [f"> **INCOMPLETE** — {len(miss)} planned runs missing; numbers below are not final.", ""]

    def counts(d: dict) -> str:
        return " / ".join(f"{k} {v:,}" for k, v in d.items())

    md += [
        f"Split: {st['by']} (salt `{st['salt']}`). Posts: {counts(st['posts'])}. Labeled: {counts(st['labeled'])}. "
        f"Author clusters: {st['author_key']['hybrid']['n_clusters']:,}. Test AUC is the mean over training seeds "
        "of single-run AUC on the labeled test posts; intervals come from a two-level bootstrap over authors "
        f"and seeds. The budget `all` is every labeled training post ({n_all}).",
        "",
    ]
    if len(cdf):
        md += [
            f"## Main comparisons (Holm correction over {len(cdf)} comparisons, δ = {delta:g})",
            "",
            "A > B / A < B: Holm-adjusted p < 0.05; equivalent: the 90 % interval lies inside ±δ; "
            "otherwise not significant.",
            "",
            "| # | Group | Comparison (A vs B) | N | ΔAUC | 95 % CI | p (Holm) | Result |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in cdf.itertuples():
            md.append(
                f"| {r.id} | {r.group} | {r.label} | {lab(r.budget)} | {r.diff_auc:+.3f} | "
                f"[{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] | {r.p_holm:.3f} | {r.verdict} |"
            )
        md += ["", "![Main comparisons](figures/comparisons.png)", ""]
        res = cdf[cdf.a_resolved != cdf.a]
        if len(res):
            pairs = sorted({(figures.display(r.a_resolved), figures.display(r.b_resolved)) for r in res.itertuples()})
            md += [
                "Best model and best baseline are chosen per budget on in-budget validation AUC: "
                + "; ".join(f"{a} vs {b}" for a, b in pairs)
                + ".",
                "",
            ]
    main = summary[~summary.system.str.contains("@")]
    md += [
        "## Test AUC by label budget",
        "",
        "Mean ± standard deviation over training seeds; bold: highest in the column.",
        "",
        "| Model | " + " | ".join(lab(b) for b in bl) + " |",
        "|---|" + "---|" * len(bl),
    ]
    top = {b: main[main.budget == b].test_auc_mean.max() for b in bl}
    for grp, names in figures.GROUPS.items():
        names = [n for n in names if n in set(main.system)]
        if not names:
            continue
        md.append(f"| *{grp}* |" + " |" * len(bl))
        for name in names:
            g = main[main.system == name].set_index("budget")
            cells = [
                _fmt_auc(g.loc[b, "test_auc_mean"], g.loc[b, "test_auc_sd"], g.loc[b, "test_auc_mean"] == top[b])
                if b in g.index
                else ""
                for b in bl
            ]
            md.append(f"| {figures.display(name)} | " + " | ".join(cells) + " |")
    md += ["", "![Test AUC by label budget](figures/label_efficiency.png)", ""]
    variants = summary[summary.system.str.contains("@")]
    if len(variants):
        md += ["## Controls, ablations and re-selection", "", "| Model | N | Test AUC |", "|---|---|---|"]
        for r in variants.itertuples():
            md.append(
                f"| {figures.display(r.system)} | {lab(r.budget)} | {_fmt_auc(r.test_auc_mean, r.test_auc_sd, False)} |"
            )
        md.append("")
    if best:
        md += [
            "## Best model and baseline per budget (chosen on in-budget validation AUC)",
            "",
            "| Budget | Best model | Best baseline |",
            "|---|---|---|",
        ]
        for b in bl:
            md.append(
                f"| {lab(b)} | {figures.display(best.get(('best_system', b), ''))} | "
                f"{figures.display(best.get(('best_baseline', b), ''))} |"
            )
        md.append("")
    if len(sdf):
        md += [
            "## Additional comparisons (outside the Holm correction)",
            "",
            "| A | B | N | ΔAUC | 95 % CI |",
            "|---|---|---|---|---|",
        ]
        for r in sdf.itertuples():
            md.append(
                f"| {figures.display(r.a)} | {figures.display(r.b)} | {lab(r.budget)} | {r.diff_auc:+.3f} | "
                f"[{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] |"
            )
        md.append("")
    return "\n".join(md)
