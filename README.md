# Multimodal Sentiment Modeling of Financial Social Media

Measuring investor sentiment on StockTwits by fusing **what a post says** (a
LoRA-tuned FinBERT encoder) with **who posts it and about what** (user and
asset metadata compressed by an autoencoder), trained against an ensemble
sentiment target built from three off-the-shelf models. The pipeline also
covers the topics and entities discussed in the posts (LDA, BERTopic, BERT NER).

> **Status:** research in progress. Developed in summer 2025 on Kaggle as a
> research assistant project at the School of Finance, Shanghai University of
> Finance and Economics (advisor: Prof. Han Ma). The exploratory notebooks
> were refactored into this package and released in December 2026.

---

## Pipeline

```
 StockTwits posts                 text ─┬─► Twitter-RoBERTa ─┐
 text + user/asset metadata             ├─► FinBERT ─────────┼─► PCA weights (train split) ─► ensemble target ŷ ∈ [-1, 1]
                                        └─► VADER ───────────┘
            │
            ├── text ─────► FinBERT + LoRA (q, k, v) ──► [CLS] (768) ─┐
            │                                                         ├─► LayerNorm ─► MLP ─► tanh ─► ŝ
            └── metadata ─► autoencoder (d → 512 → 128) ────► z (128) ┘
                                  │
                                  └─► decoder ─► masked reconstruction loss

 loss = MSE(ŝ, ŷ) + α · L_recon          (α = 0.1)
```

## Method

**Data.** One row per post: the post text plus numeric user and asset
metadata of three kinds — standardized continuous features, multi-hot fields
and one-hot categorical fields. Column types are inferred automatically.
Posts with weak or ambiguous sentiment were screened out by hand; their ids can
be passed through `data.exclude_post_ids`. Text is cleaned in vectorized pandas
operations (HTML entities, empty-field artifacts, whitespace); tickers,
mentions and hashtags are kept. The dataset itself is not public.

**Leakage-safe splits.** Train / validation / test (80/10/10) are assigned by
hashing the normalized post text. StockTwits contains many exact duplicates
(bots, cross-posting); hashing sends every copy to the same split, so no
held-out post is ever seen during training. Text, metadata and target always
come from the same row (joined on `post_id` and checked).

**Ensemble sentiment target.** Each teacher yields a continuous score in
[-1, 1]: the expected polarity `Σ_c p(c|x)·s(c)` for
[Twitter-RoBERTa](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment)
and [FinBERT](https://huggingface.co/ProsusAI/finbert) (label order read from
each model's config), and the `compound` score for VADER. The three are
combined with the first principal component of their covariance, rescaled to
sum to one — the direction along which the teachers agree most. The PCA is
fit on the training split only; mixed-sign loadings (teachers disagreeing in
direction) raise an error instead of silently producing an invalid target.

**Model.** `MultimodalSentimentRegressor` (`src/finsent/models.py`):

* *Text:* FinBERT with LoRA adapters (r = 16, α = 32, dropout 0.05) on the
  query/key/value projections; only the adapters are trained.
* *Metadata:* an autoencoder whose 128-d latent code enters the fusion head;
  the decoder is trained jointly under a **masked reconstruction loss** matched
  to each block — MSE for continuous features; class-balanced BCE for multi-hot
  fields (positives and negatives averaged under separate masks, so sparse
  positives are not drowned out and a trivial "all ones" output is still
  penalized); and categorical cross-entropy for each one-hot group, with rows
  where the group is missing masked out. All groups are evaluated in one
  batched gather instead of a loop.
* *Fusion:* `LayerNorm → Linear → GELU → Dropout → Linear → tanh`, matching
  the target's range.

**Training.** AdamW with separate learning rates for the LoRA adapters and the
randomly initialized autoencoder/head, linear warmup and decay, gradient
clipping, mixed precision (bf16 where supported, fp16 with loss scaling
otherwise), early stopping on validation MSE, and fixed seeds. Only trainable
weights (adapters, autoencoder, head) are checkpointed.

**Evaluation.** MSE, MAE, R², Pearson and Spearman correlation against the
ensemble target on held-out posts, with 95% percentile-bootstrap intervals,
plus a train-mean baseline. `--no-text` / `--no-metadata` run the single-modality
ablations with the same splits and target.

**Topics and entities.** LDA (multicore, with c_v coherence) and BERTopic
(UMAP + HDBSCAN on pre-computed sentence embeddings), mean ensemble sentiment
per topic, BERT NER (`dslim/bert-base-NER`), and a financial-term lexicon built
from the FIBO ontology matched with a trie.

## Efficiency

| Step | Implementation |
|---|---|
| Teacher scoring | Tokenize once, sort by length, pad each batch only to its own maximum; fp16/bf16 inference under `torch.inference_mode`; expected polarity as one `softmax(logits) @ s` per batch |
| VADER | Pure-Python scorer parallelized over a process pool |
| Metadata | High-dimensional binary block stored as a sparse CSR matrix and densified per mini-batch instead of a dense float tensor for the whole corpus |
| Training batches | Dynamic padding in the collator; pinned memory and background workers |
| Reconstruction loss | All one-hot groups in one padded `gather` + `log_softmax` |
| Bootstrap CIs | Resampled indices as a `[B, n]` matrix; metrics computed for a block of resamples at once |
| Fuzzy keyword filter | `rapidfuzz.process.cdist` (C++, all cores) over the post × keyword matrix instead of a Python sliding window |
| Lexicon matching | Trie-based FlashText, linear in post length regardless of lexicon size |

## Results

Produced by `scripts/train.py` with `configs/default.yaml` and written to
`outputs/<run>/metrics.json`.

| Model | Test MSE | Test MAE | Test R² | Pearson r |
|---|---|---|---|---|
| Train-mean baseline | | | | |
| Metadata only | | | | |
| Text only (FinBERT + LoRA) | | | | |
| Text + metadata | | | | |

## Usage

```bash
pip install -e ".[analysis,dev]"

# data/raw/posts.csv: see data/README.md for the expected format
python scripts/build_targets.py --config configs/default.yaml        # targets.parquet + PCA weights
python scripts/train.py         --config configs/default.yaml        # full model
python scripts/train.py         --config configs/default.yaml --no-metadata --output-dir outputs/text_only
python scripts/train.py         --config configs/default.yaml --no-text     --output-dir outputs/metadata_only
python scripts/analyze_topics_entities.py --config configs/default.yaml \
    --fibo-json data/raw/fibo_terms.json --term-csv data/raw/terms.csv
```

On Kaggle, attach the dataset, enable a GPU, `pip install -e .` from a clone of
this repository, and point `data.posts_csv` at `/kaggle/input/...`.

Tests run offline on CPU with tiny randomly initialized BERT models:

```bash
pytest
```

## Repository layout

```
configs/default.yaml           all hyperparameters and paths
src/finsent/
  data.py                      cleaning, metadata schema, sparse metadata, hashed splits
  labeling.py                  teacher scoring (batched GPU / process pool), PCA ensemble weights
  models.py                    LoRA FinBERT encoder, metadata autoencoder, masked reconstruction loss, fusion head
  train.py                     dataset/collator, training loop, prediction
  evaluate.py                  metrics, vectorized bootstrap, prediction plot
  topics.py                    LDA, BERTopic
  ner.py                       NER, FIBO lexicon, fuzzy keyword filter
scripts/                       build_targets.py, train.py, analyze_topics_entities.py
tests/                         unit and end-to-end tests
```

## Data

The dataset used in this project is not public and is not included here;
`data/README.md` describes the input format the code expects.

## License

MIT
