"""Collect finished runs into result tables, significance tests and figures.

Only aggregate statistics are written to ``results/`` -- never post texts or
per-post predictions -- so that directory can be published.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data import UNLABELED, cat_col
from .evaluate import auc_score, bootstrap_metric_ci, paired_bootstrap
from .experiment import load_prepared, paths
from .utils import load_json, save_json

LOGGER = logging.getLogger(__name__)


def collect_runs(cfg: dict) -> pd.DataFrame:
    rows = []
    for f in sorted((paths(cfg)["output_dir"] / "runs").glob("*/frac*/seed*/metrics.json")):
        m = load_json(f)
        t = m["test"]
        rows.append({
            "method": m["method"], "label_frac": m["label_frac"], "seed": m["seed"],
            "auc": t["auc"], "macro_f1": t["macro_f1"], "balanced_accuracy": t["balanced_accuracy"],
            "val_auc": (m.get("val") or {}).get("auc"),
            "spearman_vs_ensemble": m["agreement_with_ensemble_test"].get("spearman"),
            "train_seconds": m.get("train_seconds"), "trainable_params": m.get("trainable_params"),
            "n_test_labeled": t["n"], "dir": str(f.parent),
        })
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["method", "label_frac"])
    out = g.agg(n_seeds=("seed", "nunique"),
                auc_mean=("auc", "mean"), auc_sd=("auc", "std"), val_auc_mean=("val_auc", "mean"),
                f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
                bacc_mean=("balanced_accuracy", "mean"),
                spearman_mean=("spearman_vs_ensemble", "mean"),
                train_min=("train_seconds", lambda x: np.nanmean(x) / 60 if x.notna().any() else np.nan))
    return out.reset_index()


def select_families(summary: pd.DataFrame, families: dict[str, list[str]],
                    frac: float = 1.0) -> tuple[dict[str, str], pd.DataFrame]:
    """For each family of hyperparameter variants, pick the variant with the best mean
    *validation* AUC. The test split plays no role in the choice."""
    selected, rows = {}, []
    s = summary[summary["label_frac"] == frac].set_index("method")
    for fam, variants in families.items():
        avail = [v for v in variants if v in s.index]
        if not avail:
            continue
        best = max(avail, key=lambda v: s.loc[v, "val_auc_mean"])
        selected[fam] = best
        for v in avail:
            r = s.loc[v]
            rows.append({"family": fam, "variant": v, "n_seeds": int(r.n_seeds), "val_auc_mean": r.val_auc_mean,
                         "test_auc_mean": r.auc_mean, "selected": v == best})
    return selected, pd.DataFrame(rows)


def add_family_rows(summary: pd.DataFrame, selected: dict[str, str]) -> pd.DataFrame:
    extra = []
    for fam, v in selected.items():
        r = summary[summary["method"] == v].copy()
        r["method"] = fam
        extra.append(r)
    return pd.concat([summary, *extra], ignore_index=True) if extra else summary


def seed_averaged_scores(runs: pd.DataFrame, method: str, frac: float,
                         aliases: dict[str, str] | None = None) -> pd.Series:
    """Average each post's score over seeds (one ensemble prediction per method)."""
    method = (aliases or {}).get(method, method)
    sel = runs[(runs["method"] == method) & (runs["label_frac"] == frac)]
    if sel.empty:
        raise KeyError(f"No runs for {method} at label_frac={frac}")
    frames = [pd.read_parquet(Path(d) / "predictions.parquet").set_index("post_id")["score"] for d in sel["dir"]]
    return pd.concat(frames, axis=1).mean(axis=1)


def _fmt(mean: float, sd: float) -> str:
    if pd.isna(mean):
        return "–"
    return f"{mean:.3f}" if pd.isna(sd) else f"{mean:.3f} ± {sd:.3f}"


def markdown_table(summary: pd.DataFrame, methods: list[str], labels: dict[str, str], frac: float = 1.0) -> str:
    lines = ["| Method | Seeds | AUC | Macro-F1 | Balanced acc. | Spearman vs. ensemble | Train (min) |",
             "|---|---|---|---|---|---|---|"]
    s = summary[summary["label_frac"] == frac].set_index("method")
    for m in methods:
        if m not in s.index:
            continue
        r = s.loc[m]
        lines.append(f"| {labels.get(m, m)} | {int(r.n_seeds)} | {_fmt(r.auc_mean, r.auc_sd)} | "
                     f"{_fmt(r.f1_mean, r.f1_sd)} | {r.bacc_mean:.3f} | {r.spearman_mean:.3f} | "
                     f"{'–' if pd.isna(r.train_min) else f'{r.train_min:.1f}'} |")
    return "\n".join(lines)


def build_report(cfg: dict) -> Path:
    rcfg = cfg["report"]
    res_dir = paths(cfg)["results_dir"]
    (res_dir / "figures").mkdir(parents=True, exist_ok=True)
    runs = collect_runs(cfg)
    if runs.empty:
        raise RuntimeError("No finished runs found")
    summary = summarize(runs)
    selected, tuning = select_families(summary, rcfg.get("families") or {})
    summary = add_family_rows(summary, selected)
    summary.to_csv(res_dir / "summary.csv", index=False)
    labels = dict(rcfg.get("labels", {}))
    for fam, v in selected.items():
        labels[fam] = f"{labels.get(fam, fam)} [{v}]"
    md = ["# Results", "", "Test set: posts with a self-reported stance in the held-out split. "
          "AUC: bullish vs. bearish. Macro-F1 / balanced accuracy at the threshold that maximizes macro-F1 "
          "on validation posts. Mean ± s.d. over seeds.", ""]
    md += ["## Main comparison (all training labels)", "", markdown_table(summary, rcfg["main_table"], labels), ""]
    if not tuning.empty:
        tuning.to_csv(res_dir / "tuning.csv", index=False)
        md += ["## Hyperparameter selection (by mean validation AUC)", "",
               "| Family | Variant | Seeds | Val AUC | Test AUC | Selected |", "|---|---|---|---|---|---|"]
        for _, r in tuning.iterrows():
            md.append(f"| {r.family} | {r.variant} | {r.n_seeds} | {r.val_auc_mean:.4f} | {r.test_auc_mean:.4f} | "
                      f"{'✓' if r.selected else ''} |")
        md.append("")

    df, _ = load_prepared(cfg)
    test = df[(df["split"] == "test") & (df["stance"] != UNLABELED)].set_index("post_id")
    y = test["stance"].to_numpy()

    # ---- paired comparisons on seed-averaged scores ----------------------
    comps = []
    for a, b in rcfg.get("comparisons", []):
        try:
            sa = seed_averaged_scores(runs, a, 1.0, selected).reindex(test.index).to_numpy()
            sb = seed_averaged_scores(runs, b, 1.0, selected).reindex(test.index).to_numpy()
        except KeyError as e:
            LOGGER.warning("Skipping comparison %s vs %s: %s", a, b, e)
            continue
        r = paired_bootstrap(y, sa, sb, n_boot=cfg["eval"]["n_boot"])
        comps.append({"a": a, "b": b, **r})
    if comps:
        cdf = pd.DataFrame(comps)
        cdf.to_csv(res_dir / "paired_comparisons.csv", index=False)
        md += ["## Paired comparisons (seed-averaged scores, paired bootstrap)", "",
               "| A | B | ΔAUC (A − B) | 95% CI | p |", "|---|---|---|---|---|"]
        for r in comps:
            md.append(f"| {labels.get(r['a'], r['a'])} | {labels.get(r['b'], r['b'])} | {r['diff_auc']:+.4f} | "
                      f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['p_value']:.3f} |")
        md.append("")

    # ---- label efficiency ----------------------------------------------------
    le = rcfg.get("label_efficiency", [])
    if le:
        sub = summary[summary["method"].isin(le)]
        if sub["label_frac"].nunique() > 1:
            _plot_label_efficiency(sub, labels, res_dir / "figures" / "label_efficiency.png")
            sub.to_csv(res_dir / "label_efficiency.csv", index=False)
            md += ["## Label efficiency", "", "![label efficiency](figures/label_efficiency.png)", ""]

    # ---- subgroups -----------------------------------------------------------
    sg_methods = rcfg.get("subgroup_methods", [])
    sg_fields = rcfg.get("subgroups", [])
    vocab = load_json(paths(cfg)["processed_dir"] / "vocab.json")
    if sg_methods and sg_fields:
        rows = []
        scores = {m: seed_averaged_scores(runs, m, 1.0, selected).reindex(test.index).to_numpy()
                  for m in sg_methods
                  if not runs[(runs.method == selected.get(m, m)) & (runs.label_frac == 1.0)].empty}
        for f in sg_fields:
            col = test[cat_col(f)].to_numpy()
            names = ["(missing)"] + vocab[f]
            for v in np.unique(col):
                mask = col == v
                if mask.sum() < rcfg.get("min_subgroup_n", 100) or len(np.unique(y[mask])) < 2:
                    continue
                row = {"field": f, "value": names[v], "n": int(mask.sum()), "bullish_rate": float(y[mask].mean())}
                for m, s in scores.items():
                    row[f"auc_{m}"] = auc_score(y[mask], s[mask])
                    row[f"ci_{m}"] = bootstrap_metric_ci(y[mask], s[mask], n_boot=1000)
                rows.append(row)
        if rows:
            sg = pd.DataFrame(rows)
            sg.to_csv(res_dir / "subgroups.csv", index=False)
            md += ["## Subgroups (seed-averaged scores)", "", _subgroup_md(sg, list(scores), labels), ""]

    save_json({"n_runs": len(runs), "methods": sorted(runs["method"].unique())}, res_dir / "manifest.json")
    (res_dir / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    LOGGER.info("Report written to %s", res_dir / "RESULTS.md")
    return res_dir / "RESULTS.md"


def _subgroup_md(sg: pd.DataFrame, methods: list[str], labels: dict) -> str:
    head = "| Field | Value | n | Bullish rate | " + " | ".join(f"AUC {labels.get(m, m)}" for m in methods) + " |"
    lines = [head, "|" + "---|" * (4 + len(methods))]
    for _, r in sg.iterrows():
        cells = [f"{r[f'auc_{m}']:.3f} [{r[f'ci_{m}'][0]:.3f}, {r[f'ci_{m}'][1]:.3f}]" for m in methods]
        lines.append(f"| {r.field} | {r.value} | {r.n} | {r.bullish_rate:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _plot_label_efficiency(sub: pd.DataFrame, labels: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, g in sub.groupby("method"):
        g = g.sort_values("label_frac")
        ax.errorbar(g["label_frac"], g["auc_mean"], yerr=g["auc_sd"].fillna(0), marker="o", capsize=3,
                    label=labels.get(m, m))
    ax.set_xscale("log")
    ax.set_xlabel("Fraction of labeled training posts used")
    ax.set_ylabel("Test AUC (bullish vs. bearish)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
