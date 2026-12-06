"""Step 2: train the multimodal regressor and evaluate on the held-out split.

    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --no-metadata --output-dir outputs/text_only
    python scripts/train.py --config configs/default.yaml --no-text     --output-dir outputs/metadata_only
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from finsent.data import TEXT_COL, MetadataSchema, build_metadata_matrix, infer_schema, load_posts
from finsent.evaluate import bootstrap_ci, plot_predictions, regression_metrics
from finsent.models import MultimodalSentimentRegressor
from finsent.train import PostDataset, TrainConfig, make_loader, predict, train, trainable_state_dict
from finsent.utils import get_device, load_config, save_json, set_seed, setup_logging

LOGGER = logging.getLogger("train")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output-dir")
    ap.add_argument("--no-text", action="store_true", help="ablation: metadata branch only")
    ap.add_argument("--no-metadata", action="store_true", help="ablation: text branch only")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seed"]
    out = Path(args.output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    setup_logging()
    set_seed(seed)
    device = get_device()

    # ---- data: text, metadata and target from the same rows ---------------
    posts = load_posts(cfg["data"]["posts_csv"], nrows=cfg["data"]["nrows"])
    targets = pd.read_parquet(Path(cfg["labels"]["out_dir"]) / "targets.parquet")
    df = targets[["post_id", "split", "target", TEXT_COL]].merge(
        posts, on="post_id", how="inner", suffixes=("_t", ""), validate="one_to_one")
    if not (df[f"{TEXT_COL}_t"] == df[TEXT_COL]).all():
        raise RuntimeError("Text in targets.parquet does not match the post table: rows are misaligned.")
    df = df.drop(columns=[f"{TEXT_COL}_t"])

    feature_df = df.drop(columns=["post_id", "split", "target"])
    schema = infer_schema(feature_df)   # column types only: uses no labels
    save_json(schema.to_dict(), out / "schema.json")
    meta = build_metadata_matrix(feature_df, schema)

    mcfg = cfg["model"]
    tok = AutoTokenizer.from_pretrained(mcfg["text_model"])
    ids = tok(df[TEXT_COL].tolist(), truncation=True, max_length=mcfg["max_length"], padding=False)["input_ids"]
    y = df["target"].to_numpy(np.float32)

    tcfg = TrainConfig(seed=seed, **cfg["train"])
    loaders = {}
    for split in ("train", "val", "test"):
        idx = np.flatnonzero(df["split"].to_numpy() == split)
        ds = PostDataset([ids[i] for i in idx], meta.subset(idx), y[idx])
        bs = tcfg.batch_size if split == "train" else tcfg.eval_batch_size
        loaders[split] = make_loader(ds, tok, bs, shuffle=split == "train", num_workers=tcfg.num_workers, seed=seed)
        LOGGER.info("%s: %d posts", split, len(ds))

    # ---- model --------------------------------------------------------------
    lora = dict(mcfg["lora"])
    lora["target_modules"] = tuple(lora["target_modules"])
    model = MultimodalSentimentRegressor(
        schema, text_model=mcfg["text_model"], latent_dim=mcfg["latent_dim"],
        ae_hidden_dim=mcfg["ae_hidden_dim"], head_hidden_dim=mcfg["head_hidden_dim"],
        dropout=mcfg["dropout"], lora=lora, use_text=not args.no_text,
        use_metadata=not args.no_metadata, recon_weights=tuple(mcfg["recon_weights"]),
    )
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    LOGGER.info("Trainable parameters: %s / %s (%.2f%%)", f"{n_train:,}", f"{n_total:,}", 100 * n_train / n_total)

    model, history = train(model, loaders["train"], loaders["val"], tcfg, device)

    # ---- evaluation on held-out posts --------------------------------------
    pred, true = predict(model, loaders["test"], device)
    train_mean = float(y[df["split"].to_numpy() == "train"].mean())
    metrics = {
        "test": regression_metrics(true, pred),
        "test_ci95": bootstrap_ci(true, pred, n_boot=cfg["eval"]["n_boot"], seed=seed),
        "baseline_train_mean": regression_metrics(true, np.full_like(true, train_mean)),
        "trainable_params": n_train,
        "total_params": n_total,
        "modalities": {"text": not args.no_text, "metadata": not args.no_metadata},
        "seed": seed,
    }
    LOGGER.info("TEST %s", {k: round(v, 4) for k, v in metrics["test"].items() if isinstance(v, float)})

    save_json(metrics, out / "metrics.json")
    save_json(history, out / "history.json")
    test_ids = df.loc[df["split"] == "test", "post_id"].to_numpy()
    pd.DataFrame({"post_id": test_ids, "target": true, "pred": pred}).to_csv(out / "test_predictions.csv", index=False)
    plot_predictions(true, pred, str(out / "test_scatter.png"))
    torch.save(trainable_state_dict(model), out / "trainable_weights.pt")
    LOGGER.info("Artifacts written to %s", out)


if __name__ == "__main__":
    main()
