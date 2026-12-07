"""Tier-1 protocol (see PLAN.md): label budgets, user-disjoint split, matched tuning, controls.

Everything here reads validation data only. Test-split predictions are written to disk by every
run but are scored exclusively by :mod:`finsent.tier1_report`, once all planned runs exist.

Layout under ``<output_dir>/tier1``::

    weak/<weak name>/seed<s>/{weights.pt, meta.json}          stage-1 models (shared across budgets)
    runs/<spec id>/n<budget>/seed<s>/{metrics.json, predictions.parquet}
    baselines/<name>/n<budget>/seed<s>/{metrics.json, predictions.parquet}
    selection/*.json                                           validation-based choices
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import UNLABELED, FeatureInfo, assign_group_splits, pseudo_user_key
from .evaluate import auc_score
from .experiment import load_prepared, paths, tokenize_cached
from .labeling import fit_pca_weights
from .utils import get_device, git_commit, load_json, save_json, set_seed

LOGGER = logging.getLogger(__name__)
ALL = "all"

FAMILIES = {
    "sup_text":            {"modality": "text",       "ss": False, "twostage": False},
    "sup_multimodal":      {"modality": "multimodal", "ss": False, "twostage": False},
    "sup_multimodal_ss":   {"modality": "multimodal", "ss": True,  "twostage": False},
    "twostage_text":       {"modality": "text",       "ss": False, "twostage": True},
    "twostage_multimodal": {"modality": "multimodal", "ss": False, "twostage": True},
}
WEAK_TARGETS = ("pca", "mean", "single", "shuffled", "dapt")


# --------------------------------------------------------------------------- #
# Configuration helpers
# --------------------------------------------------------------------------- #
def t1cfg(cfg: dict) -> dict:
    if "tier1" not in cfg:
        raise KeyError("config has no 'tier1' section")
    return cfg["tier1"]


def root(cfg: dict) -> Path:
    return paths(cfg)["output_dir"] / "tier1"


def budget_name(b) -> str:
    return ALL if b == ALL else str(int(b))


def budgets(cfg: dict) -> list:
    return [b if b == ALL else int(b) for b in t1cfg(cfg)["budgets"]]


def is_small(cfg: dict, b) -> bool:
    return b != ALL and int(b) <= int(t1cfg(cfg)["small_budget"])


def final_seeds(cfg: dict, b) -> list[int]:
    t = t1cfg(cfg)
    return list(t["final_seeds_small"] if (b != ALL and int(b) <= int(t["many_seeds_budget"])) else t["final_seeds"])


def weak_seed(cfg: dict, seed: int) -> int:
    """Stage-1 model used by a stage-2 run: selection seeds and the first final seeds have their
    own; the extra seeds of small budgets reuse them cyclically (PLAN §3)."""
    t = t1cfg(cfg)
    own = list(t["selection_seeds"]) + list(t["final_seeds"])
    if seed in own:
        return seed
    extra = [s for s in t["final_seeds_small"] if s not in own]
    return list(t["final_seeds"])[extra.index(seed) % len(t["final_seeds"])]


# --------------------------------------------------------------------------- #
# Run specifications
# --------------------------------------------------------------------------- #
def make_spec(cfg: dict, family: str, **over) -> dict:
    if family not in FAMILIES:
        raise KeyError(family)
    d = t1cfg(cfg)["defaults"]
    spec = {"family": family, **FAMILIES[family], "mode": "lora", "lr": 5e-4,
            "wd": float(d["weight_decay"]), "dropout": float(d["dropout"]),
            "alpha": float(d["recon_alpha"]), "mask": float(d["mask_prob"]), "pretrain": 0,
            "init": "pca" if FAMILIES[family]["twostage"] else None}
    spec.update(over)
    if spec["modality"] == "text":
        spec["alpha"], spec["mask"], spec["pretrain"] = 0.0, 0.0, 0
    return spec


def spec_id(spec: dict) -> str:
    s = f"{spec['family']}__{spec['mode']}-lr{spec['lr']:g}__wd{spec['wd']:g}-do{spec['dropout']:g}"
    if spec["modality"] == "multimodal":
        s += f"__a{spec['alpha']:g}-m{spec['mask']:g}"
        if spec["pretrain"]:
            s += f"__pre{spec['pretrain']}"
    if spec["twostage"] and spec["init"] != "pca":
        s += f"__init-{spec['init']}"
    return s


def stage_a_specs(cfg: dict, family: str, **over) -> list[dict]:
    return [make_spec(cfg, family, mode=m, lr=float(lr), **over) for m, lr in t1cfg(cfg)["stage_a"]]


def stage_b_specs(cfg: dict, winner: dict) -> list[dict]:
    t = t1cfg(cfg)
    base = {k: winner[k] for k in ("mode", "lr")}
    if winner["modality"] == "text":
        return [make_spec(cfg, winner["family"], wd=float(wd), dropout=float(do), **base)
                for wd, do in t["stage_b_text"]]
    return [make_spec(cfg, winner["family"], alpha=float(a), **base) for a in t["stage_b_multimodal"]]


def run_path(cfg: dict, spec: dict, b, seed: int) -> Path:
    return root(cfg) / "runs" / spec_id(spec) / f"n{budget_name(b)}" / f"seed{seed}"


def weak_name(modality: str, target: str, mode: str) -> str:
    return f"weak_{modality}_{target}_{mode}"


def weak_path(cfg: dict, modality: str, target: str, mode: str, seed: int) -> Path:
    return root(cfg) / "weak" / weak_name(modality, target, mode) / f"seed{seed}"


def done(path: Path) -> bool:
    return (path / "metrics.json").exists() or (path / "weights.pt").exists()


# --------------------------------------------------------------------------- #
# Split and author clusters
# --------------------------------------------------------------------------- #
def cluster_stats(key: pd.Series) -> dict:
    sizes = key.value_counts()
    n = int(sizes.sum())
    return {"n_clusters": int(len(sizes)), "largest_cluster_frac": float(sizes.iloc[0] / n),
            "posts_in_singletons_frac": float(sizes[sizes == 1].sum() / n),
            "posts_per_cluster_quantiles": {q: float(sizes.quantile(q)) for q in (0.5, 0.9, 0.99)},
            "clusters_over_1pct": int((sizes > 0.01 * n).sum())}


def hybrid_key(df: pd.DataFrame, fields: list[str], dense: list[str],
               max_frac: float) -> tuple[pd.Series, dict]:
    """PLAN §2: profile fields without activity counts (K_cons); clusters larger than ``max_frac``
    of all posts are split further by the full key (K_full, with counts)."""
    full = pseudo_user_key(df, fields)
    cons_fields = [f for f in fields if f not in set(dense)]
    cons = pseudo_user_key(df, cons_fields) if cons_fields else full
    sizes = cons.value_counts()
    big = sizes.index[sizes > max_frac * len(df)]
    key = cons.astype(str)
    m = cons.isin(big)
    key[m] = key[m] + "|" + full[m].astype(str)
    stats = {"K_full": cluster_stats(full), "K_cons": cluster_stats(cons), "hybrid": cluster_stats(key),
             "n_cons_clusters_split": int(len(big)), "posts_in_split_clusters_frac": float(m.mean())}
    return key, stats


# --------------------------------------------------------------------------- #
# Label budgets
# --------------------------------------------------------------------------- #
def _stratified_prefix(idx: np.ndarray, stance: np.ndarray, k: int, rng: np.random.Generator,
                       min_each: int = 0) -> np.ndarray:
    """First k posts of one fixed per-seed permutation of each class, class-proportional
    (prefixes are nested across k); at least ``min_each`` per class when k allows."""
    pos = rng.permutation(idx[stance[idx] == 1])
    neg = rng.permutation(idx[stance[idx] == 0])
    if k >= len(idx):
        return np.concatenate([pos, neg])
    kp = int(round(k * len(pos) / len(idx)))
    if k >= 2 * min_each:
        kp = min(max(kp, min_each), k - min_each)
    kp, kn = min(kp, len(pos)), min(k - kp, len(neg))
    return np.concatenate([pos[:kp], neg[:kn]])


def budget_indices(stance: np.ndarray, pool: np.ndarray, b, seed: int, val_frac: float = 0.2,
                   cluster: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """N labeled posts from the training split, class-stratified, with a validation share of
    ``val_frac`` inside the budget. Re-drawn per seed and nested across budgets for a seed.

    ``cluster`` given (author codes; Tier-1 v2): validation authors are disjoint from training
    authors, as in the author-disjoint test split. Per seed, the training split's authors are
    shuffled and a prefix holding ``val_frac`` of the labeled posts becomes the validation-author
    pool; the budget then takes (1 - val_frac) N posts from the other authors and val_frac N from
    those, each a stratified prefix of a per-seed permutation.

    ``cluster`` None (Tier-1 v1): post-level split -- every 1/val_frac-th post of each class.
    Authors then appear on both sides, which rewards memorizing authors (see PLAN.md §11).
    """
    lab = pool[stance[pool] != UNLABELED]
    if b != ALL and int(b) > len(lab):
        raise ValueError(f"budget {int(b)} exceeds the {len(lab)} labeled training posts")
    if cluster is not None:
        arng = np.random.default_rng([int(seed), 5521])
        authors, counts = np.unique(cluster[lab], return_counts=True)
        order = arng.permutation(len(authors))
        cum = np.cumsum(counts[order])
        n_val_auth = int(np.searchsorted(cum, val_frac * len(lab)) + 1)
        val_auth = authors[order[:n_val_auth]]
        in_val = np.isin(cluster[lab], val_auth)
        vpool, tpool = lab[in_val], lab[~in_val]
        rng = np.random.default_rng([int(seed), 9173])
        if b == ALL:
            tr, va = tpool, vpool
        else:
            n = int(b)
            n_val = max(2, int(round(val_frac * n)))
            tr = _stratified_prefix(tpool, stance, n - n_val, rng)
            va = _stratified_prefix(vpool, stance, n_val, rng, min_each=1)
        return np.sort(tr), np.sort(va)

    pos, neg = lab[stance[lab] == 1], lab[stance[lab] == 0]
    rng = np.random.default_rng([int(seed), 9173])
    pos, neg = rng.permutation(pos), rng.permutation(neg)
    if b == ALL:
        kp, kn = len(pos), len(neg)
    else:
        n = int(b)
        kp = int(round(n * len(pos) / len(lab)))
        kn = n - kp
    step = int(round(1 / val_frac))
    tr, va = [], []
    for arr, k in ((pos, kp), (neg, kn)):
        take = arr[:k]
        is_val = (np.arange(k) % step) == step - 1
        tr.append(take[~is_val])
        va.append(take[is_val])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))


def budget_split(ctx: "Context", b, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The budget's training and validation posts under the configured grouping."""
    t = t1cfg(ctx.cfg)
    by = t.get("budget_val_by", "author")
    if by not in ("author", "post"):
        raise ValueError(f"budget_val_by must be 'author' or 'post', not {by!r}")
    return budget_indices(ctx.stance, ctx.pool, b, seed, float(t["budget_val_frac"]),
                          cluster=ctx.cluster if by == "author" else None)


# --------------------------------------------------------------------------- #
# Data context (loaded once per process)
# --------------------------------------------------------------------------- #
@dataclass
class Context:
    cfg: dict
    df: pd.DataFrame
    split: np.ndarray
    stance: np.ndarray
    cluster: np.ndarray          # int codes of the author key
    info: FeatureInfo
    pool: np.ndarray             # training-split posts (unlabeled pool)
    val_lab: np.ndarray          # labeled posts of the validation split (oracle sensitivity only)
    test_lab: np.ndarray         # labeled posts of the test split (scored only by the final report)
    targets: dict                # weak targets on all posts
    pca: dict
    split_stats: dict
    arrays: object = None
    pad_id: int = 0
    device: object = None

    def weak_target(self, name: str, seed: int) -> np.ndarray:
        if name == "shuffled":
            # permute within each split: same marginal distribution, no relation to the text
            t = self.targets["pca"].copy()
            rng = np.random.default_rng([int(seed), 4242])
            for s in ("train", "val", "test"):
                idx = np.flatnonzero(self.split == s)
                t[idx] = t[rng.permutation(idx)]
            return t
        return self.targets[name]


def load_context(cfg: dict, with_text: bool = True, device=None) -> Context:
    t = t1cfg(cfg)
    df, _ = load_prepared(cfg)
    # the text-hash split of prepare_data.py (load_prepared keeps it as split_text when the config
    # also defines the earlier user-disjoint check); Tier 1 always makes its own split below
    text_split = (df["split_text"] if "split_text" in df else df["split"]).to_numpy()
    sp = dict(t["split"])
    if not sp.get("key"):                             # reuse the private author-key fields of data.split
        sp["key"] = ((cfg.get("data") or {}).get("split") or {}).get("key") or []
    if not sp["key"]:
        raise ValueError("no author-key fields: set tier1.split.key (or data.split.key) in the private config")
    info0 = FeatureInfo.from_dict(load_json(paths(cfg)["processed_dir"] / "feature_info.json"))
    key, kstats = hybrid_key(df, sp["key"], info0.dense, float(t["max_cluster_frac"]))
    if sp.get("by", "pseudo_user") == "pseudo_user":
        s = cfg["data"].get("splits", {"val": 0.1, "test": 0.2})
        split = assign_group_splits(key, s["val"], s["test"], salt=sp["salt"])
    elif sp["by"] == "text":
        split = text_split
    else:
        raise ValueError(sp["by"])
    df = df.copy()
    df["split"] = split
    stance = df["stance"].to_numpy()
    train = split == "train"

    # unsupervised statistics are refit on this split's training posts
    names = cfg["labels"]["teachers"]
    S = df[names].to_numpy(np.float64)
    w = fit_pca_weights(S[train], names)
    single = names[int(np.argmax(w.weights))]
    targets = {"pca": w.combine(S).astype(np.float32), "mean": S.mean(1).astype(np.float32),
               "single": df[single].to_numpy(np.float32)}
    if info0.dense:
        d = df.loc[train, info0.dense].to_numpy(np.float64)
        info = dataclasses.replace(info0, dense_mean=d.mean(0).tolist(),
                                   dense_std=np.maximum(d.std(0), 1e-6).tolist())
    else:
        info = info0

    lab = stance != UNLABELED
    split_stats = {"by": sp.get("by", "pseudo_user"), "salt": sp.get("salt"), "author_key": kstats,
                   "posts": {s: int((split == s).sum()) for s in ("train", "val", "test")},
                   "labeled": {s: int(((split == s) & lab).sum()) for s in ("train", "val", "test")}}
    ctx = Context(cfg=cfg, df=df, split=split, stance=stance, cluster=pd.factorize(key)[0].astype(np.int64),
                  info=info, pool=np.flatnonzero(train), val_lab=np.flatnonzero((split == "val") & lab),
                  test_lab=np.flatnonzero((split == "test") & lab), targets=targets,
                  pca={**w.to_dict(), "single_teacher": single}, split_stats=split_stats)
    if with_text:
        from transformers import AutoTokenizer

        from .train import PostArrays

        ids = tokenize_cached(cfg, df["text"], df["post_id"].to_numpy())
        ctx.arrays = PostArrays.build(df, info, ids, targets["pca"])
        ctx.pad_id = AutoTokenizer.from_pretrained(cfg["model"]["text_model"]).pad_token_id or 0
        ctx.device = device or get_device()
    return ctx


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def build_model(ctx: Context, spec: dict, objective: str):
    from .models import SentimentModel

    mc = ctx.cfg["model"]
    lora = {**mc["lora"], "full_finetune": spec["mode"] == "full"}
    lora["target_modules"] = tuple(lora["target_modules"])
    return SentimentModel(ctx.info, text_model=mc["text_model"], use_text=True,
                          use_metadata=spec["modality"] == "multimodal", objective=objective,
                          latent_dim=mc["latent_dim"], ae_hidden_dim=mc["ae_hidden_dim"],
                          head_hidden_dim=mc["head_hidden_dim"], dropout=spec["dropout"],
                          mask_prob=spec["mask"], recon_weights=tuple(mc["recon_weights"]), lora=lora)


def _save_state(state: dict, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    half = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    tmp = path.with_suffix(".tmp")
    torch.save(half, tmp)
    tmp.rename(path)


def load_stage1(model, path: Path) -> int:
    """Load a stage-1 state into a stage-2 model; the classification head is re-initialized."""
    import torch

    state = torch.load(path, map_location="cpu")
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys from {path}: {unexpected[:5]}")
    if not state:
        raise RuntimeError(f"{path} holds no encoder weights")
    return len(state)


def _train_config(ctx: Context, b, n_train: int, **over):
    from .train import TrainConfig

    t = t1cfg(ctx.cfg)
    base = {k: v for k, v in ctx.cfg["train"].items() if k in {f.name for f in dataclasses.fields(TrainConfig)}}
    if b is not None and is_small(ctx.cfg, b):
        sc = t["small_schedule"]
        bs = int(sc["batch_size"])
        steps = min(int(sc["max_steps"]), int(sc["max_epochs"]) * math.ceil(n_train / bs))
        base.update(batch_size=bs, max_steps=steps, early_stopping=False, epochs=1, min_steps=0)
    elif b is not None:
        sc = t["large_schedule"]
        base.update(batch_size=int(sc["batch_size"]), epochs=int(sc["epochs"]), patience=int(sc["patience"]),
                    early_stopping=True, max_steps=0, min_steps=0)
    base.update(over)
    return TrainConfig(**base)


# --------------------------------------------------------------------------- #
# Stage 1: weak supervision and DAPT
# --------------------------------------------------------------------------- #
def run_weak(ctx: Context, modality: str, target: str, mode: str, seed: int, force: bool = False) -> Path:
    from .train import fit, trainable_state

    out = weak_path(ctx.cfg, modality, target, mode, seed)
    if (out / "weights.pt").exists() and not force:
        return out
    if target == "dapt":
        if modality != "text":
            raise ValueError("DAPT control is defined for the text encoder only")
        return run_dapt(ctx, mode, seed, out)
    w = t1cfg(ctx.cfg)["weak"]
    set_seed(seed)
    spec = make_spec(ctx.cfg, "sup_text" if modality == "text" else "sup_multimodal", mode=mode)
    model = build_model(ctx, spec, "weak")
    arrays = dataclasses.replace(ctx.arrays, weak=ctx.weak_target(target, seed))
    tcfg = _train_config(ctx, None, len(ctx.pool), batch_size=int(w["batch_size"]), epochs=int(w["epochs"]),
                         early_stopping=False, max_steps=0, min_steps=0, encoder_lr=float(w["lr"][mode]),
                         recon_alpha=spec["alpha"] if modality == "multimodal" else 0.0)
    t0 = time.time()
    model, history = fit(model, arrays, ctx.pool, np.flatnonzero(ctx.split == "val"), tcfg, ctx.device, seed,
                         ctx.pad_id)
    _save_state(trainable_state(model), out / "weights.pt")
    save_json({"name": weak_name(modality, target, mode), "seed": seed, "steps": history[-1]["step"],
               "history": history, "train_seconds": time.time() - t0, "git_commit": git_commit(),
               "pca": ctx.pca}, out / "meta.json")
    LOGGER.info("stage 1 %s seed=%d done (%.1f min)", weak_name(modality, target, mode), seed,
                (time.time() - t0) / 60)
    return out


def _mask_tokens(ids, attn, tok_special: set, mask_id: int, vocab: int, p: float, gen):
    import torch

    labels = ids.clone()
    cand = attn.bool().clone()
    for s in tok_special:
        cand &= ids != s
    m = (torch.rand(ids.shape, generator=gen, device=ids.device) < p) & cand
    labels[~m] = -100
    r = torch.rand(ids.shape, generator=gen, device=ids.device)
    ids = ids.clone()
    ids[m & (r < 0.8)] = mask_id
    rnd = m & (r >= 0.8) & (r < 0.9)
    ids[rnd] = torch.randint(vocab, (int(rnd.sum()),), generator=gen, device=ids.device)
    return ids, labels


def run_dapt(ctx: Context, mode: str, seed: int, out: Path) -> Path:
    """Control for H2: masked-language-model training on the same posts for the same number of
    steps as a stage-1 weak run; the encoder is then used exactly like a stage-1 model."""
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    from .train import _linear_warmup, make_loader
    from .utils import autocast_dtype

    t = t1cfg(ctx.cfg)
    w, dcfg = t["weak"], t.get("dapt", {})
    set_seed(seed)
    name = ctx.cfg["model"]["text_model"]
    tok = AutoTokenizer.from_pretrained(name)
    mlm, info = AutoModelForMaskedLM.from_pretrained(name, output_loading_info=True)
    head_init = "checkpoint"
    if any(k.startswith("cls.") for k in info["missing_keys"]):
        head_init = "random"
        src = dcfg.get("mlm_head_from")
        if src:
            try:
                ref = AutoModelForMaskedLM.from_pretrained(src)
                if ref.config.vocab_size == mlm.config.vocab_size:
                    sd = {k: v for k, v in ref.state_dict().items()
                          if k.startswith("cls.predictions.") and "decoder.weight" not in k}
                    mlm.load_state_dict(sd, strict=False)
                    head_init = src
            except Exception as e:                      # offline / unavailable: keep the random head
                LOGGER.warning("could not copy the MLM head from %s: %s", src, e)
    LOGGER.info("DAPT %s: MLM head initialized from %s", mode, head_init)
    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        lc = ctx.cfg["model"]["lora"]
        model = get_peft_model(mlm, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                               target_modules=list(lc["target_modules"]), bias="none"))
        for n, p in model.named_parameters():          # the MLM head must be able to adapt
            if ".cls.predictions." in n and "decoder.weight" not in n:
                p.requires_grad = True
    else:
        model = mlm
    model.to(ctx.device)
    bs, epochs = int(w["batch_size"]), int(w["epochs"])
    loader = make_loader(ctx.arrays, ctx.pool, bs, True, seed, ctx.pad_id, True, ctx.cfg["train"].get("num_workers", 2))
    total = epochs * len(loader)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(w["lr"][mode]), weight_decay=0.01)
    sched = _linear_warmup(opt, math.ceil(0.06 * total), total)
    amp = autocast_dtype(ctx.device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp is torch.float16)
    gen = torch.Generator(device=ctx.device).manual_seed(seed)
    special = {i for i in (tok.cls_token_id, tok.sep_token_id, tok.pad_token_id) if i is not None}
    t0, step, losses = time.time(), 0, []
    model.train()
    for ep in range(epochs):
        loader.batch_sampler.set_epoch(ep + 1)
        for batch in loader:
            ids = batch["input_ids"].to(ctx.device)
            attn = batch["attention_mask"].to(ctx.device)
            inp, labels = _mask_tokens(ids, attn, special, tok.mask_token_id, mlm.config.vocab_size,
                                       float(dcfg.get("mlm_prob", 0.15)), gen)
            with torch.autocast(ctx.device.type, dtype=amp, enabled=amp is not None):
                loss = model(input_ids=inp, attention_mask=attn, labels=labels).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            losses.append(float(loss))
    sd = model.state_dict()
    if mode == "lora":
        state = {k.replace("base_model.model.bert.", "text.backbone.base_model.model."): v.detach().cpu()
                 for k, v in sd.items() if "lora_" in k}
    else:
        state = {"text.backbone." + k[len("bert."):]: v.detach().cpu() for k, v in sd.items() if k.startswith("bert.")}
    # the mapped keys must load into the stage-2 model without leftovers
    probe = build_model(ctx, make_spec(ctx.cfg, "sup_text", mode=mode), "supervised")
    _, unexpected = probe.load_state_dict(state, strict=False)
    if unexpected or not state:
        raise RuntimeError(f"DAPT weights do not map onto the classifier: {unexpected[:5]}")
    _save_state(state, out / "weights.pt")
    save_json({"name": f"dapt_{mode}", "seed": seed, "steps": step, "mlm_loss_first_last": [losses[0], losses[-1]],
               "mlm_head_init": head_init, "train_seconds": time.time() - t0, "git_commit": git_commit()},
              out / "meta.json")
    LOGGER.info("DAPT %s seed=%d done: %d steps, loss %.3f -> %.3f", mode, seed, step, losses[0], losses[-1])
    return out


# --------------------------------------------------------------------------- #
# Stage 2 / supervised runs
# --------------------------------------------------------------------------- #
def write_predictions(ctx: Context, out: Path, parts: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    frames = [pd.DataFrame({"post_id": ctx.df["post_id"].to_numpy()[idx], "part": p, "score": s.astype(np.float32)})
              for p, (idx, s) in parts.items()]
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)


def run_supervised(ctx: Context, spec: dict, b, seed: int, force: bool = False) -> Path:
    from .train import fit, predict, pretrain_metadata

    out = run_path(ctx.cfg, spec, b, seed)
    if (out / "metrics.json").exists() and not force:
        return out
    set_seed(seed)
    tr, bv = budget_split(ctx, b, seed)
    model = build_model(ctx, spec, "supervised")
    init = None
    if spec["twostage"]:
        ws = weak_seed(ctx.cfg, seed)
        src = weak_path(ctx.cfg, spec["modality"], spec["init"], spec["mode"], ws) / "weights.pt"
        if not src.exists():
            raise FileNotFoundError(f"{spec_id(spec)} needs stage-1 weights {src}")
        n_loaded = load_stage1(model, src)
        init = {"path": str(src), "weak_seed": ws, "tensors": n_loaded}
    pre_losses = []
    if spec["pretrain"]:
        pre_losses = pretrain_metadata(model, ctx.arrays, ctx.pool, int(spec["pretrain"]), ctx.device, seed=seed)
    tcfg = _train_config(ctx, b, len(tr), encoder_lr=float(spec["lr"]), weight_decay=float(spec["wd"]),
                         recon_alpha=float(spec["alpha"]) if spec["modality"] == "multimodal" else 0.0,
                         unlabeled_batch_size=int(t1cfg(ctx.cfg)["ss_unlabeled_batch"]))
    unl = ctx.pool if spec["ss"] else None
    t0 = time.time()
    model, history = fit(model, ctx.arrays, tr, bv, tcfg, ctx.device, seed, ctx.pad_id, unlabeled_idx=unl)
    secs = time.time() - t0
    parts = {}
    for name, idx in (("budget_val", bv), ("val", ctx.val_lab), ("test", ctx.test_lab)):
        parts[name] = (idx, predict(model, ctx.arrays, idx, ctx.device, tcfg.eval_batch_size, ctx.pad_id,
                                    tcfg.num_workers))
    write_predictions(ctx, out, parts)
    val_auc = auc_score(ctx.stance[bv], parts["budget_val"][1])
    oracle = auc_score(ctx.stance[ctx.val_lab], parts["val"][1])
    save_json({"kind": "neural", "spec": spec, "spec_id": spec_id(spec), "budget": budget_name(b), "seed": seed,
               "n_train": int(len(tr)), "n_budget_val": int(len(bv)), "val_auc": val_auc, "oracle_val_auc": oracle,
               "train_seconds": secs, "steps": history[-1]["step"] if history else 0, "history": history,
               "stage1": init, "metadata_pretrain_losses": pre_losses,
               "budget_val_by": t1cfg(ctx.cfg).get("budget_val_by", "author"), "train_config": dataclasses.asdict(tcfg),
               "git_commit": git_commit()}, out / "metrics.json")
    LOGGER.info("%s n=%s seed=%d | budget-val AUC %.4f (%.1fs)", spec_id(spec), budget_name(b), seed, val_auc, secs)
    return out


# --------------------------------------------------------------------------- #
# Validation-based selection
# --------------------------------------------------------------------------- #
def val_mean(cfg: dict, spec: dict, b, seeds, key: str = "val_auc") -> float:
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
    d = t1cfg(cfg).get("selection_dir")
    return (Path(d) if d else root(cfg) / "selection") / f"{name}.json"


def save_selection(cfg: dict, name: str, chosen: dict, rows: list[dict], meta: dict) -> None:
    if t1cfg(cfg).get("selection_dir"):
        raise RuntimeError("replication configs reuse the primary selections and never make new ones")
    save_json({"chosen": chosen, "chosen_id": spec_id(chosen), "candidates": rows, **meta}, sel_path(cfg, name))


def load_selection(cfg: dict, name: str) -> dict:
    p = sel_path(cfg, name)
    if not p.exists():
        raise FileNotFoundError(f"selection {name} not made yet ({p}); run the earlier stage first")
    return load_json(p)["chosen"]


def selected(cfg: dict, family: str, b) -> dict:
    return load_selection(cfg, f"n{budget_name(b)}_{family}")


def budget_specs(cfg: dict, family: str) -> list[dict]:
    """Grid at budgets below 'all': the stage-A learning rates/modes with the stage-B values of
    the full-label winner (PLAN §6)."""
    w = load_selection(cfg, f"full_{family}")
    keep = {k: w[k] for k in ("wd", "dropout", "alpha", "mask")}
    return stage_a_specs(cfg, family, **keep)


def ablation_specs(cfg: dict) -> dict[str, dict]:
    t = t1cfg(cfg)
    base = selected(cfg, "sup_multimodal", t["ablation_budget"])
    out = {}
    for a in t["ablations"]:
        over = {k: v for k, v in a.items() if k != "name"}
        out[a["name"]] = {**base, **{k: (int(v) if k == "pretrain" else float(v)) for k, v in over.items()}}
    return out


def oracle_items(cfg: dict) -> list[tuple[str, object]]:
    return [(o["family"], ALL if b == ALL else int(b)) for o in (t1cfg(cfg).get("oracle") or []) for b in o["budgets"]]


def control_budgets(cfg: dict) -> list:
    """The confirmatory controls budget, then any exploratory ones (not in the Holm family)."""
    t = t1cfg(cfg)
    out = [t["controls_budget"]] + list(t.get("extra_control_budgets") or [])
    return list(dict.fromkeys(ALL if b == ALL else int(b) for b in out))


def control_specs(cfg: dict, b=None) -> dict[str, dict]:
    """Stage-1 variants plugged into the ``twostage_text`` configuration selected at budget b."""
    t = t1cfg(cfg)
    base = selected(cfg, "twostage_text", t["controls_budget"] if b is None else b)
    return {v: {**base, "init": v} for v in t["controls"]}
