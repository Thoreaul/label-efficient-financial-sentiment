"""Display names and the report's figures.

Every function here works on the aggregate tables the report writes (``summary.csv``,
``comparisons.csv``), so the figures can be redrawn from published results without the data
(``scripts/make_figures.py``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.splits import ALL

# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #
DISPLAY = {
    "sup_text": "Supervised, text",
    "sup_multimodal": "Supervised, text + metadata",
    "sup_multimodal_ss": "Semi-supervised, text + metadata",
    "twostage_text": "Two-stage, text",
    "twostage_multimodal": "Two-stage, text + metadata",
    "teacher_roberta": "Twitter-RoBERTa",
    "teacher_finbert": "FinBERT",
    "teacher_vader": "VADER",
    "ensemble_pca": "Teacher ensemble, PCA weights",
    "ensemble_mean": "Teacher ensemble, mean",
    "tfidf_lr": "TF-IDF + LR",
    "nbsvm": "NB-SVM",
    "linear_svm": "Linear SVM",
    "meta_lr": "Metadata + LR",
    "meta_lgbm": "Metadata + LightGBM",
    "tfidf_meta_lr": "TF-IDF + metadata + LR",
    "teacher_lr": "Teacher scores + LR",
    "tfidf_teacher_lr": "TF-IDF + teacher scores + LR",
    "self_training": "Self-training (TF-IDF + LR)",
    "user_prior": "Author's stance rate",
    "best_system": "best model",
    "best_baseline": "best baseline",
}
VARIANTS = {
    "shuffled": "shuffled target",
    "dapt": "DAPT",
    "mean": "teacher-mean target",
    "single": "single-teacher target",
    "alpha0": "no reconstruction loss",
    "mask0": "no input masking",
    "mask0.3": "masking 0.3",
    "pretrain5": "metadata pre-training",
    "oracle": "selected on large validation",
}
GROUPS = {  # row groups of the results table
    "Neural models (FinBERT)": (
        "sup_text",
        "sup_multimodal",
        "sup_multimodal_ss",
        "twostage_text",
        "twostage_multimodal",
    ),
    "Baselines trained on the budget": (
        "tfidf_lr",
        "nbsvm",
        "linear_svm",
        "meta_lr",
        "meta_lgbm",
        "tfidf_meta_lr",
        "teacher_lr",
        "tfidf_teacher_lr",
        "self_training",
        "user_prior",
    ),
    "Zero-shot (no labels)": ("teacher_roberta", "teacher_finbert", "teacher_vader", "ensemble_pca", "ensemble_mean"),
}


def display(name: str) -> str:
    """Readable name of a system, e.g. ``twostage_text@dapt`` -> ``Two-stage, text (DAPT)``."""
    base, _, var = name.partition("@")
    out = DISPLAY.get(base, base)
    return f"{out} ({VARIANTS.get(var, var)})" if var else out


def budget_label(bn) -> str:
    """``1000`` -> ``1k``, ``2500`` -> ``2.5k``, ``all`` unchanged."""
    if str(bn) == ALL:
        return ALL
    n = int(bn)
    return f"{n / 1000:g}k" if n >= 1000 else str(n)


# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
SIZES = (9, 8, 7)  # axis labels / legend and annotations / ticks, in points at the saved width
STYLE = {
    "font.size": SIZES[0],
    "axes.labelsize": SIZES[0],
    "legend.fontsize": SIZES[1],
    "xtick.labelsize": SIZES[2],
    "ytick.labelsize": SIZES[2],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
}
# hue = training scheme (blue: two-stage, orange: supervised); shade = input (dark: + metadata)
COLORS = {
    "twostage_multimodal": "#08519c",
    "twostage_text": "#6baed6",
    "sup_multimodal": "#d94801",
    "sup_text": "#fd8d3c",
    "sup_multimodal_ss": "#a63603",
}
BASELINE_COLOR = "#525252"
REFERENCE_COLOR = "#969696"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def label_efficiency(
    summary: pd.DataFrame,
    path: Path,
    systems: list[str],
    references: list[str] | None = None,
    n_all: int | None = None,
) -> None:
    """Test AUC against the label budget: mean over seeds with 95 % intervals.

    Budgets are evenly spaced categories (they are roughly log-spaced); ``all`` is set apart and,
    when ``n_all`` is given, labeled with its size. Zero-shot ``references`` are dotted horizontal
    lines, listed last in the legend.
    """
    plt = _plt()
    budgets = [b for b in dict.fromkeys(summary.budget.astype(str)) if b != ALL]
    budgets = sorted(budgets, key=int) + ([ALL] if (summary.budget.astype(str) == ALL).any() else [])
    xpos = {b: i + (0.4 if b == ALL else 0.0) for i, b in enumerate(budgets)}
    shown = [s for s in systems if s in set(summary.system)]
    offsets = np.linspace(-0.16, 0.16, len(shown)) if len(shown) > 1 else [0.0]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for ref in references or []:
            r = summary[summary.system == ref]
            if r.empty:
                continue
            y = float(r.test_auc_mean.iloc[0])
            ax.axhline(y, color=REFERENCE_COLOR, lw=1.0, ls=":", zorder=1, label=display(ref) + ", zero-shot")
        for off, name in zip(offsets, shown, strict=True):
            g = summary[summary.system == name].assign(budget=lambda d: d.budget.astype(str)).set_index("budget")
            bs = [b for b in budgets if b in g.index]
            x = np.array([xpos[b] for b in bs]) + off
            y = g.loc[bs, "test_auc_mean"].to_numpy()
            err = np.vstack([y - g.loc[bs, "ci95_low"].to_numpy(), g.loc[bs, "ci95_high"].to_numpy() - y])
            baseline = name not in COLORS
            color = BASELINE_COLOR if baseline else COLORS[name]
            meta = "multimodal" in name
            ax.errorbar(
                x,
                y,
                yerr=err,
                color=color,
                lw=1.8 if name == "twostage_multimodal" else 1.0,
                ls="--" if baseline else "-",
                marker="s" if baseline else "o",
                ms=3.5,
                mfc=color if (meta or baseline) else "white",
                mew=0.9,
                elinewidth=0.6,
                capsize=1.5,
                label=display(name),
                zorder=3 if name == "twostage_multimodal" else 2,
            )
        ax.set_xticks([xpos[b] for b in budgets])
        labels = [budget_label(b) for b in budgets]
        if n_all and labels and labels[-1] == ALL:
            labels[-1] = f"all\n({budget_label(n_all) if n_all < 1000 else f'{n_all / 1000:.1f}k'})"
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, max(xpos.values()) + 0.5)
        ax.set_xlabel("Labeled posts in the budget")
        ax.set_ylabel("Test AUC")
        ax.margins(y=0.04)
        handles, labels_ = ax.get_legend_handles_labels()
        n_ref = sum(1 for r in references or [] if r in set(summary.system))
        order = list(range(n_ref, len(handles))) + list(range(n_ref))
        ax.legend(
            [handles[i] for i in order],
            [labels_[i] for i in order],
            loc="upper center",
            bbox_to_anchor=(0.45, -0.3),
            ncol=2,
            handlelength=2.0,
            columnspacing=1.0,
            fontsize=SIZES[2],
        )
        fig.savefig(path)
        plt.close(fig)


def comparisons(cdf: pd.DataFrame, path: Path, delta: float) -> None:
    """Forest plot of the main comparisons: difference in test AUC (A - B) with 95 % intervals.

    Filled markers: Holm-adjusted p < 0.05. The shaded band is (-delta, +delta).
    """
    plt = _plt()
    rows, ylab, y, ys, heads = [], [], 0.0, [], []
    for grp, g in cdf.groupby("group", sort=False):
        heads.append((y, grp))
        y -= 1
        prev = None
        for r in g.itertuples():
            rows.append(r)
            ys.append(y)
            n = f"N = {budget_label(r.budget)}"
            ylab.append(n if r.label == prev else f"{r.label}, {n}")
            prev = r.label
            y -= 1
        y -= 0.4
    ys = np.array(ys)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 0.17 * (len(rows) + len(heads)) + 0.6))
        ax.axvspan(-delta, delta, color="#f0f0f0", lw=0, zorder=0)
        ax.axvline(0, color=BASELINE_COLOR, lw=0.6, zorder=1)
        for yy, r in zip(ys, rows, strict=True):
            sig = r.verdict in ("A > B", "A < B")
            c = COLORS["twostage_multimodal"] if sig else BASELINE_COLOR
            ax.plot([r.ci95_low, r.ci95_high], [yy, yy], color=c, lw=1.0, zorder=2)
            ax.plot(r.diff_auc, yy, "o", ms=4, color=c, mfc=c if sig else "white", mew=1.0, zorder=3)
        ax.set_yticks(list(ys) + [h for h, _ in heads])
        ax.set_yticklabels(ylab + [grp for _, grp in heads])
        ax.tick_params(axis="y", length=0)
        for t in ax.get_yticklabels()[len(ys) :]:  # group headers: base size, darker
            t.set_fontsize(SIZES[0])
        lo = min(float(cdf.ci95_low.min()), -delta)
        hi = max(float(cdf.ci95_high.max()), delta)
        pad = 0.06 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(min(ys) - 0.8, heads[0][0] + 0.8)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Difference in test AUC, A − B (95 % interval)")
        from matplotlib.lines import Line2D

        c = COLORS["twostage_multimodal"]
        ax.legend(
            handles=[
                Line2D([], [], color=c, marker="o", mfc=c, lw=1.0, label="Holm-adjusted p < 0.05"),
                Line2D([], [], color=BASELINE_COLOR, marker="o", mfc="white", lw=1.0, label="not significant"),
                Line2D([], [], color="#f0f0f0", lw=6, label=f"±{delta:g} (smallest effect of interest)"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=3,
        )
        fig.savefig(path)
        plt.close(fig)


def validation_gap(summaries: dict[str, pd.DataFrame], path: Path, systems: list[str]) -> None:
    """In-budget validation AUC minus test AUC by budget, one panel per validation scheme."""
    plt = _plt()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(summaries), figsize=(7.2, 2.6), sharey=True)
        axes = np.atleast_1d(axes)
        for k, (ax, (title, s)) in enumerate(zip(axes, summaries.items(), strict=True)):
            s = s.assign(budget=s.budget.astype(str))
            budgets = sorted((b for b in dict.fromkeys(s.budget) if b != ALL), key=int) + [ALL]
            xpos = {b: i + (0.4 if b == ALL else 0.0) for i, b in enumerate(budgets)}
            for name in systems:
                g = s[s.system == name].set_index("budget")
                if g.empty:
                    continue
                bs = [b for b in budgets if b in g.index]
                gap = (g.loc[bs, "val_auc_mean"] - g.loc[bs, "test_auc_mean"]).to_numpy()
                baseline = name not in COLORS
                color = COLORS.get(name, BASELINE_COLOR)
                ax.plot(
                    [xpos[b] for b in bs],
                    gap,
                    ls="--" if baseline else "-",
                    marker="s" if baseline else "o",
                    ms=3.5,
                    color=color,
                    mfc="white" if name in ("tfidf_lr", "sup_text") else color,
                    lw=1.0,
                    label=display(name),
                )
            ax.axhline(0, color=BASELINE_COLOR, lw=0.6)
            ax.set_xticks([xpos[b] for b in budgets])
            ax.set_xticklabels([budget_label(b) for b in budgets])
            ax.set_title(title, loc="left", fontsize=SIZES[0])
            ax.set_xlabel("Labeled posts in the budget")
            if k == 0:
                ax.set_ylabel("Validation AUC − test AUC")
            ax.text(-0.16, 1.04, "ab"[k], transform=ax.transAxes, fontweight="bold", fontsize=SIZES[0] + 1)
        axes[-1].legend(loc="upper left", borderaxespad=0.2)
        fig.subplots_adjust(wspace=0.08)
        fig.savefig(path)
        plt.close(fig)
