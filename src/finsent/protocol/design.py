"""Experimental design: families, label budgets, seeds, run specifications, output paths and
validation-based selection (docs/experimental_setup.md §1-§7).

A *spec* is a plain dict describing one neural configuration (family, fine-tuning mode, learning
rate, regularization, metadata-branch settings, stage-1 initialization). :func:`spec_id` turns it
into the directory name under which its runs are stored, so the identifier is part of the on-disk
format and must not change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import paths
from ..data.splits import ALL
from ..utils import load_json, save_json

FAMILIES = {
    "sup_text": {"modality": "text", "ss": False, "twostage": False},
    "sup_multimodal": {"modality": "multimodal", "ss": False, "twostage": False},
    "sup_multimodal_ss": {"modality": "multimodal", "ss": True, "twostage": False},
    "twostage_text": {"modality": "text", "ss": False, "twostage": True},
    "twostage_multimodal": {"modality": "multimodal", "ss": False, "twostage": True},
}
"""Neural families. ``ss``: reconstruction also on unlabeled posts (semi-supervised);
``twostage``: stage 2 starts from a stage-1 model trained on the weak target."""

WEAK_TARGETS = ("pca", "mean", "single", "shuffled", "dapt")
"""Stage-1 variants: PCA ensemble (default), mean ensemble, best single teacher, PCA target
permuted within splits, and masked-language-model training (DAPT) instead of a weak target."""

ZERO_SHOT_BASELINES = ("teacher_roberta", "teacher_finbert", "teacher_vader", "ensemble_pca", "ensemble_mean")
SUPERVISED_BASELINES = (
    "tfidf_lr",
    "nbsvm",
    "linear_svm",
    "meta_lr",
    "meta_lgbm",
    "tfidf_meta_lr",
    "teacher_lr",
    "tfidf_teacher_lr",
    "self_training",
)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def exp_cfg(cfg: dict) -> dict:
    """The ``experiment`` section of the config."""
    if "experiment" not in cfg:
        raise KeyError("config has no 'experiment' section")
    return cfg["experiment"]


def root(cfg: dict) -> Path:
    """Output root of the protocol: ``<paths.output_dir>``.

    Outputs written before the layout was flattened sit in ``<paths.output_dir>/tier1``; that
    folder is used when it exists, so stored runs are found without being moved.
    """
    out = paths(cfg)["output_dir"]
    return out / "tier1" if (out / "tier1").is_dir() else out


def budget_name(b) -> str:
    """``"all"`` or the budget as a string (used in paths and tables)."""
    return ALL if b == ALL else str(int(b))


def budgets(cfg: dict) -> list:
    """Label budgets of the design, ``"all"`` last."""
    return [b if b == ALL else int(b) for b in exp_cfg(cfg)["budgets"]]


def is_small(cfg: dict, b) -> bool:
    """Small budgets train on a fixed schedule without early stopping (docs/experimental_setup.md §5)."""
    return b != ALL and int(b) <= int(exp_cfg(cfg)["small_budget"])


def final_seeds(cfg: dict, b) -> list[int]:
    """Final seeds at budget ``b``: more seeds for small budgets, where draws vary more."""
    t = exp_cfg(cfg)
    return list(t["final_seeds_small"] if (b != ALL and int(b) <= int(t["many_seeds_budget"])) else t["final_seeds"])


def weak_seed(cfg: dict, seed: int) -> int:
    """Stage-1 model used by a stage-2 run: selection seeds and the first final seeds have their
    own; the extra seeds of small budgets reuse them cyclically (docs/experimental_setup.md §2)."""
    t = exp_cfg(cfg)
    own = list(t["selection_seeds"]) + list(t["final_seeds"])
    if seed in own:
        return seed
    extra = [s for s in t["final_seeds_small"] if s not in own]
    return list(t["final_seeds"])[extra.index(seed) % len(t["final_seeds"])]


# --------------------------------------------------------------------------- #
# Run specifications
# --------------------------------------------------------------------------- #
def make_spec(cfg: dict, family: str, **over) -> dict:
    """A spec of ``family`` with the protocol defaults, overridden by ``over``. Text-only specs
    ignore the metadata-branch settings, so they never multiply runs."""
    if family not in FAMILIES:
        raise KeyError(family)
    d = exp_cfg(cfg)["defaults"]
    spec = {
        "family": family,
        **FAMILIES[family],
        "mode": "lora",
        "lr": 5e-4,
        "wd": float(d["weight_decay"]),
        "dropout": float(d["dropout"]),
        "alpha": float(d["recon_alpha"]),
        "mask": float(d["mask_prob"]),
        "pretrain": 0,
        "init": "pca" if FAMILIES[family]["twostage"] else None,
    }
    spec.update(over)
    if spec["modality"] == "text":
        spec["alpha"], spec["mask"], spec["pretrain"] = 0.0, 0.0, 0
    return spec


def spec_id(spec: dict) -> str:
    """Directory name of a spec (part of the on-disk format)."""
    s = f"{spec['family']}__{spec['mode']}-lr{spec['lr']:g}__wd{spec['wd']:g}-do{spec['dropout']:g}"
    if spec["modality"] == "multimodal":
        s += f"__a{spec['alpha']:g}-m{spec['mask']:g}"
        if spec["pretrain"]:
            s += f"__pre{spec['pretrain']}"
    if spec["twostage"] and spec["init"] != "pca":
        s += f"__init-{spec['init']}"
    return s


def stage_a_specs(cfg: dict, family: str, **over) -> list[dict]:
    """Tuning stage A: fine-tuning mode x learning rate."""
    return [make_spec(cfg, family, mode=m, lr=float(lr), **over) for m, lr in exp_cfg(cfg)["stage_a"]]


def stage_b_specs(cfg: dict, winner: dict) -> list[dict]:
    """Tuning stage B at the stage-A winner: (weight decay, dropout) for text families,
    reconstruction weight alpha for multimodal ones."""
    t = exp_cfg(cfg)
    base = {k: winner[k] for k in ("mode", "lr")}
    if winner["modality"] == "text":
        return [
            make_spec(cfg, winner["family"], wd=float(wd), dropout=float(do), **base) for wd, do in t["stage_b_text"]
        ]
    return [make_spec(cfg, winner["family"], alpha=float(a), **base) for a in t["stage_b_multimodal"]]


# --------------------------------------------------------------------------- #
# Output layout
# --------------------------------------------------------------------------- #
def run_path(cfg: dict, spec: dict, b, seed: int) -> Path:
    """Directory of one neural run."""
    return root(cfg) / "runs" / spec_id(spec) / f"n{budget_name(b)}" / f"seed{seed}"


def weak_name(modality: str, target: str, mode: str) -> str:
    return f"weak_{modality}_{target}_{mode}"


def weak_path(cfg: dict, modality: str, target: str, mode: str, seed: int) -> Path:
    """Directory of one stage-1 model."""
    return root(cfg) / "weak" / weak_name(modality, target, mode) / f"seed{seed}"


def baseline_path(cfg: dict, name: str, b, seed: int) -> Path:
    """Directory of one baseline run."""
    return root(cfg) / "baselines" / name / f"n{budget_name(b)}" / f"seed{seed}"


def baseline_names(cfg: dict) -> list[str]:
    """Baselines of the design (``user_prior`` only on the text-hash split, where authors recur)."""
    names = list(ZERO_SHOT_BASELINES) + list(SUPERVISED_BASELINES)
    if exp_cfg(cfg)["split"].get("by", "pseudo_user") == "text":
        names.append("user_prior")  # only meaningful when authors recur across splits
    return names


# --------------------------------------------------------------------------- #
# Validation-based selection
# --------------------------------------------------------------------------- #
def val_mean(cfg: dict, spec: dict, b, seeds, key: str = "val_auc") -> float:
    """Mean of ``key`` (validation AUC) over the runs of ``spec`` at budget ``b``."""
    vals = []
    for s in seeds:
        f = run_path(cfg, spec, b, s) / "metrics.json"
        if not f.exists():
            raise FileNotFoundError(f"selection needs {f}")
        vals.append(load_json(f)[key])
    return float(np.mean(vals))


def select(cfg: dict, specs: list[dict], b, seeds, key: str = "val_auc") -> tuple[dict, list[dict]]:
    """Best spec by mean validation AUC over ``seeds``; ties go to the earlier spec."""
    rows = [{"spec_id": spec_id(s), "spec": s, "mean": val_mean(cfg, s, b, seeds, key)} for s in specs]
    best = max(range(len(rows)), key=lambda i: (rows[i]["mean"], -i))
    for i, r in enumerate(rows):
        r["selected"] = i == best
    return specs[best], rows


def sel_path(cfg: dict, name: str) -> Path:
    """Selections live with the primary experiment; a replication config points ``selection_dir``
    at the primary's selection directory so that it reuses those choices unchanged."""
    d = exp_cfg(cfg).get("selection_dir")
    return (Path(d) if d else root(cfg) / "selection") / f"{name}.json"


def save_selection(cfg: dict, name: str, chosen: dict, rows: list[dict], meta: dict) -> None:
    """Record a validation-based choice with all candidates and their scores."""
    if exp_cfg(cfg).get("selection_dir"):
        raise RuntimeError("replication configs reuse the primary selections and never make new ones")
    save_json({"chosen": chosen, "chosen_id": spec_id(chosen), "candidates": rows, **meta}, sel_path(cfg, name))


def load_selection(cfg: dict, name: str) -> dict:
    """The spec chosen by an earlier stage."""
    p = sel_path(cfg, name)
    if not p.exists():
        raise FileNotFoundError(f"selection {name} not made yet ({p}); run the earlier stage first")
    return load_json(p)["chosen"]


def selected(cfg: dict, family: str, b) -> dict:
    """The spec selected for ``family`` at budget ``b``."""
    return load_selection(cfg, f"n{budget_name(b)}_{family}")


def budget_specs(cfg: dict, family: str) -> list[dict]:
    """Grid at budgets below 'all': the stage-A learning rates/modes with the stage-B values of
    the full-label winner (docs/experimental_setup.md §5)."""
    w = load_selection(cfg, f"full_{family}")
    keep = {k: w[k] for k in ("wd", "dropout", "alpha", "mask")}
    return stage_a_specs(cfg, family, **keep)


def ablation_specs(cfg: dict) -> dict[str, dict]:
    """Metadata-branch ablations of the ``sup_multimodal`` spec selected at the ablation budget."""
    t = exp_cfg(cfg)
    base = selected(cfg, "sup_multimodal", t["ablation_budget"])
    out = {}
    for a in t["ablations"]:
        over = {k: v for k, v in a.items() if k != "name"}
        out[a["name"]] = {**base, **{k: (int(v) if k == "pretrain" else float(v)) for k, v in over.items()}}
    return out


def oracle_items(cfg: dict) -> list[tuple[str, object]]:
    """(family, budget) pairs re-selected on the large validation split (sensitivity only)."""
    return [
        (o["family"], ALL if b == ALL else int(b)) for o in (exp_cfg(cfg).get("oracle") or []) for b in o["budgets"]
    ]


def control_budgets(cfg: dict) -> list:
    """The controls budget of the main comparisons, then any extra ones (outside the Holm family)."""
    t = exp_cfg(cfg)
    out = [t["controls_budget"]] + list(t.get("extra_control_budgets") or [])
    return list(dict.fromkeys(ALL if b == ALL else int(b) for b in out))


def control_specs(cfg: dict, b=None) -> dict[str, dict]:
    """Stage-1 variants plugged into the ``twostage_text`` configuration selected at budget ``b``."""
    t = exp_cfg(cfg)
    base = selected(cfg, "twostage_text", t["controls_budget"] if b is None else b)
    return {v: {**base, "init": v} for v in t["controls"]}
