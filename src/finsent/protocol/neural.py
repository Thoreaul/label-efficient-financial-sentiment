"""Neural runs: stage 1 (weak target or DAPT) and stage 2 / supervised runs at a label budget.

Every run writes ``metrics.json`` (validation AUC on the in-budget validation posts, the large
validation split's AUC for the oracle sensitivity analysis, training history and configuration)
and ``predictions.parquet`` (scores for the budget-validation, validation and test posts). Test
scores are stored, never read here.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from pathlib import Path

import numpy as np

from ..stats import auc_score
from ..utils import autocast_dtype, git_commit, save_json, set_seed
from .context import Context, budget_split, write_predictions
from .design import budget_name, exp_cfg, is_small, make_spec, run_path, spec_id, weak_name, weak_path, weak_seed

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def build_model(ctx: Context, spec: dict, objective: str):
    """SentimentModel for ``spec`` (text, optionally metadata) with the given objective."""
    from ..models import SentimentModel

    mc = ctx.cfg["model"]
    lora = {**mc["lora"], "full_finetune": spec["mode"] == "full"}
    lora["target_modules"] = tuple(lora["target_modules"])
    return SentimentModel(
        ctx.info,
        text_model=mc["text_model"],
        use_text=True,
        use_metadata=spec["modality"] == "multimodal",
        objective=objective,
        latent_dim=mc["latent_dim"],
        ae_hidden_dim=mc["ae_hidden_dim"],
        head_hidden_dim=mc["head_hidden_dim"],
        dropout=spec["dropout"],
        mask_prob=spec["mask"],
        recon_weights=tuple(mc["recon_weights"]),
        lora=lora,
    )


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
    from ..training import TrainConfig

    t = exp_cfg(ctx.cfg)
    base = {k: v for k, v in ctx.cfg["train"].items() if k in {f.name for f in dataclasses.fields(TrainConfig)}}
    if b is not None and is_small(ctx.cfg, b):
        sc = t["small_schedule"]
        bs = int(sc["batch_size"])
        steps = min(int(sc["max_steps"]), int(sc["max_epochs"]) * math.ceil(n_train / bs))
        base.update(batch_size=bs, max_steps=steps, early_stopping=False, epochs=1, min_steps=0)
    elif b is not None:
        sc = t["large_schedule"]
        base.update(
            batch_size=int(sc["batch_size"]),
            epochs=int(sc["epochs"]),
            patience=int(sc["patience"]),
            early_stopping=True,
            max_steps=0,
            min_steps=0,
        )
    base.update(over)
    return TrainConfig(**base)


# --------------------------------------------------------------------------- #
# Stage 1: weak supervision and DAPT
# --------------------------------------------------------------------------- #
def run_weak(ctx: Context, modality: str, target: str, mode: str, seed: int, force: bool = False) -> Path:
    """Train one stage-1 model (weak target ``target``, or DAPT) and save its trainable weights."""
    from ..training import fit, trainable_state

    out = weak_path(ctx.cfg, modality, target, mode, seed)
    if (out / "weights.pt").exists() and not force:
        return out
    if target == "dapt":
        if modality != "text":
            raise ValueError("DAPT control is defined for the text encoder only")
        return run_dapt(ctx, mode, seed, out)
    w = exp_cfg(ctx.cfg)["weak"]
    set_seed(seed)
    spec = make_spec(ctx.cfg, "sup_text" if modality == "text" else "sup_multimodal", mode=mode)
    model = build_model(ctx, spec, "weak")
    arrays = dataclasses.replace(ctx.arrays, weak=ctx.weak_target(target, seed))
    tcfg = _train_config(
        ctx,
        None,
        len(ctx.pool),
        batch_size=int(w["batch_size"]),
        epochs=int(w["epochs"]),
        early_stopping=False,
        max_steps=0,
        min_steps=0,
        encoder_lr=float(w["lr"][mode]),
        recon_alpha=spec["alpha"] if modality == "multimodal" else 0.0,
    )
    t0 = time.time()
    model, history = fit(
        model, arrays, ctx.pool, np.flatnonzero(ctx.split == "val"), tcfg, ctx.device, seed, ctx.pad_id
    )
    _save_state(trainable_state(model), out / "weights.pt")
    save_json(
        {
            "name": weak_name(modality, target, mode),
            "seed": seed,
            "steps": history[-1]["step"],
            "history": history,
            "train_seconds": time.time() - t0,
            "git_commit": git_commit(),
            "pca": ctx.pca,
        },
        out / "meta.json",
    )
    LOGGER.info("stage 1 %s seed=%d done (%.1f min)", weak_name(modality, target, mode), seed, (time.time() - t0) / 60)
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
    """Control for the source of the weak-supervision gain: masked-language-model training on the
    same posts for the same number of steps as a stage-1 weak run; the encoder is then used exactly
    like a stage-1 model."""
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    from ..training import linear_warmup, make_loader

    t = exp_cfg(ctx.cfg)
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
                    sd = {
                        k: v
                        for k, v in ref.state_dict().items()
                        if k.startswith("cls.predictions.") and "decoder.weight" not in k
                    }
                    mlm.load_state_dict(sd, strict=False)
                    head_init = src
            except Exception as e:  # offline / unavailable: keep the random head
                LOGGER.warning("could not copy the MLM head from %s: %s", src, e)
    LOGGER.info("DAPT %s: MLM head initialized from %s", mode, head_init)
    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        lc = ctx.cfg["model"]["lora"]
        model = get_peft_model(
            mlm,
            LoraConfig(
                r=lc["r"],
                lora_alpha=lc["alpha"],
                lora_dropout=lc["dropout"],
                target_modules=list(lc["target_modules"]),
                bias="none",
            ),
        )
        for n, p in model.named_parameters():  # the MLM head must be able to adapt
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
    sched = linear_warmup(opt, math.ceil(0.06 * total), total)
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
            inp, labels = _mask_tokens(
                ids, attn, special, tok.mask_token_id, mlm.config.vocab_size, float(dcfg.get("mlm_prob", 0.15)), gen
            )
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
        state = {
            k.replace("base_model.model.bert.", "text.backbone.base_model.model."): v.detach().cpu()
            for k, v in sd.items()
            if "lora_" in k
        }
    else:
        state = {"text.backbone." + k[len("bert.") :]: v.detach().cpu() for k, v in sd.items() if k.startswith("bert.")}
    # the mapped keys must load into the stage-2 model without leftovers
    probe = build_model(ctx, make_spec(ctx.cfg, "sup_text", mode=mode), "supervised")
    _, unexpected = probe.load_state_dict(state, strict=False)
    if unexpected or not state:
        raise RuntimeError(f"DAPT weights do not map onto the classifier: {unexpected[:5]}")
    _save_state(state, out / "weights.pt")
    save_json(
        {
            "name": f"dapt_{mode}",
            "seed": seed,
            "steps": step,
            "mlm_loss_first_last": [losses[0], losses[-1]],
            "mlm_head_init": head_init,
            "train_seconds": time.time() - t0,
            "git_commit": git_commit(),
        },
        out / "meta.json",
    )
    LOGGER.info("DAPT %s seed=%d done: %d steps, loss %.3f -> %.3f", mode, seed, step, losses[0], losses[-1])
    return out


# --------------------------------------------------------------------------- #
# Stage 2 / supervised runs
# --------------------------------------------------------------------------- #
def run_supervised(ctx: Context, spec: dict, b, seed: int, force: bool = False) -> Path:
    """Train one supervised / stage-2 run of ``spec`` at budget ``b`` and write its metrics and predictions."""
    from ..training import fit, predict, pretrain_metadata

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
    tcfg = _train_config(
        ctx,
        b,
        len(tr),
        encoder_lr=float(spec["lr"]),
        weight_decay=float(spec["wd"]),
        recon_alpha=float(spec["alpha"]) if spec["modality"] == "multimodal" else 0.0,
        unlabeled_batch_size=int(exp_cfg(ctx.cfg)["ss_unlabeled_batch"]),
    )
    unl = ctx.pool if spec["ss"] else None
    t0 = time.time()
    model, history = fit(model, ctx.arrays, tr, bv, tcfg, ctx.device, seed, ctx.pad_id, unlabeled_idx=unl)
    secs = time.time() - t0
    parts = {}
    for name, idx in (("budget_val", bv), ("val", ctx.val_lab), ("test", ctx.test_lab)):
        parts[name] = (
            idx,
            predict(model, ctx.arrays, idx, ctx.device, tcfg.eval_batch_size, ctx.pad_id, tcfg.num_workers),
        )
    write_predictions(ctx, out, parts)
    val_auc = auc_score(ctx.stance[bv], parts["budget_val"][1])
    oracle = auc_score(ctx.stance[ctx.val_lab], parts["val"][1])
    save_json(
        {
            "kind": "neural",
            "spec": spec,
            "spec_id": spec_id(spec),
            "budget": budget_name(b),
            "seed": seed,
            "n_train": int(len(tr)),
            "n_budget_val": int(len(bv)),
            "val_auc": val_auc,
            "oracle_val_auc": oracle,
            "train_seconds": secs,
            "steps": history[-1]["step"] if history else 0,
            "history": history,
            "stage1": init,
            "metadata_pretrain_losses": pre_losses,
            "budget_val_by": exp_cfg(ctx.cfg).get("budget_val_by", "author"),
            "train_config": dataclasses.asdict(tcfg),
            "git_commit": git_commit(),
        },
        out / "metrics.json",
    )
    LOGGER.info("%s n=%s seed=%d | budget-val AUC %.4f (%.1fs)", spec_id(spec), budget_name(b), seed, val_auc, secs)
    return out
