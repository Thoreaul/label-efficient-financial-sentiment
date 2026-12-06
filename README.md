# Multimodal Sentiment Modeling of Financial Social Media

How well can investor sentiment on StockTwits be *measured* from what a post
says, and does knowing who posted it and about what help? This repository
trains FinBERT-based models with and without user/asset metadata, under weak
supervision from off-the-shelf sentiment models and under direct supervision
from investors' own bullish/bearish tags, and evaluates every method against
those self-reported tags on the same held-out posts.

> **Status:** research in progress. Developed in summer 2025 as a research
> assistant project at the School of Finance, Shanghai University of Finance
> and Economics (advisor: Prof. Han Ma). The exploratory notebooks were
> refactored into this package and released in December 2026; the experimental
> protocol was redesigned at that point (see [Changes from the exploratory version](#changes-from-the-exploratory-version)).

## Research questions

1. **Weak supervision.** A student trained only on a label-free teacher ensemble
   (Twitter-RoBERTa, FinBERT, VADER) over unlabeled posts — does it recover
   investors' self-reported stance as well as, or better than, its teachers?
2. **Metadata.** Does user and asset metadata improve sentiment measurement
   beyond the text, under weak and under direct supervision, and for which
   kinds of users?
3. **Label efficiency.** How much does weak pretraining help when only a small
   fraction of posts carries a self-reported label?

## Data

A private collection of StockTwits posts (not included). Each post has its
text, user and asset metadata (continuous activity counts, multi-hot fields,
categorical fields), and — for a minority of posts — the poster's own
bullish/bearish tag. The tag is used **only** as an evaluation label and as the
target of the supervised methods; it is split off during preparation and can
never enter the model inputs (enforced in code and by tests). The data has no
user identifiers or timestamps, which constrains the splits (see Limitations).

## Pipeline

```
 raw CSV ──prepare_data──► posts.parquet: text · stance (+1 / 0 / unlabeled) · features · split
                                  │
 teachers (zero-shot) ─┬─ Twitter-RoBERTa ─┐
                       ├─ FinBERT ─────────┼─ PCA weights (train split) ─► weak target ∈ [-1, 1]
                       └─ VADER ───────────┘
 model
   text ──────► FinBERT + LoRA (q, k, v) ─► [CLS] ───────────────┐
                                                                 ├─► LayerNorm ─► MLP ─► score
   metadata ──► embeddings + MLP ─► z ──► decoder ─► masked      │
               (denoising autoencoder)   reconstruction loss     │
                                    └────────────────────────────┘
 objectives
   weak        MSE(tanh(score), weak target)  on all training posts      + α · L_recon
   supervised  BCE(score, self-reported stance) on labeled training posts + α · L_recon
   two-stage   weak, then supervised from the weak checkpoint (same seed)
```

## Methods compared

| Family | Methods |
|---|---|
| Zero-shot teachers | Twitter-RoBERTa, FinBERT, VADER |
| Label-free ensembles | mean, PCA-weighted (the weak target) |
| Label-using baselines | logistic regression stacked on the teacher scores; logistic regression on metadata; TF-IDF (word + char n-grams) + logistic regression, with and without metadata |
| Weak supervision | metadata only · text · text + metadata |
| Supervised | metadata only · text · text + metadata |
| Two-stage | text · text + metadata |
| Ablations | no reconstruction loss · no input masking · autoencoder pretrained on training metadata |
| Tuning variants | LoRA learning rates 5e-5 / 2e-4 / 5e-4 (supervised and two-stage); full fine-tuning at 2e-5 / 5e-5 (supervised) |

Every method is scored by the same function on the same posts.

## Evaluation protocol

* **Splits.** Train / validation / test = 70 / 10 / 20, assigned by hashing the
  normalized text so that duplicate posts never straddle splits.
* **Test metric.** AUC for bullish vs. bearish on test posts with a
  self-reported tag; macro-F1 and balanced accuracy at the threshold that
  maximizes macro-F1 on validation posts (tags are imbalanced). Agreement with
  the teacher ensemble (Spearman) on all test posts.
* **Model selection.** Early stopping on validation MSE to the weak target for
  weak methods (no labels used) and on validation AUC for supervised methods.
  The test split is used once, for reporting.
* **Comparable tuning budgets.** The linear baselines choose their
  regularization strength on validation AUC; the neural models get the same
  treatment: each supervised / two-stage model has a small family of
  hyperparameter variants, and the variant with the best mean validation AUC is
  the one reported.
* **User-disjoint check.** The data has no user identifier, but profile fields
  that are constant per author (profile categories and count snapshots)
  approximately identify them. A second run re-splits by this pseudo-user key
  so that no author appears in two splits, which tests whether gains from
  metadata come from recognizing authors seen during training.
* **Uncertainty.** Five seeds for the main comparison (three for label
  efficiency and ablations), reported as mean ± s.d.; 95% bootstrap intervals;
  paired bootstrap tests for the key differences, computed on seed-averaged
  scores over the same test posts.
* **No leakage by construction.** Label columns are rejected if listed as
  features; teacher-ensemble weights and feature standardization are fit on the
  training split; label fractions are class-stratified subsamples of the
  training split only.

## Results

`scripts/aggregate.py` writes all tables and figures to
[`results/RESULTS.md`](results/RESULTS.md) (aggregate statistics only); the
user-disjoint check writes to `results_user/`.

## Efficiency

| Step | Implementation |
|---|---|
| Data preparation | The wide CSV is streamed in chunks; every one-hot group becomes one integer index, shrinking thousands of columns to a handful |
| Metadata encoder | Embedding lookups instead of one-hot matrix products |
| Teacher scoring | Tokenize once, sort by length, pad each batch to its own maximum; fp16/bf16 inference; expected polarity as one `softmax(logits) @ s` per batch |
| VADER | Process pool |
| Training | Length-bucketed batches (shuffled mega-batches sorted by length), dynamic padding, mixed precision, LoRA (~0.8% of the backbone trainable), cached tokenization |
| Inference | Globally length-sorted batches, results scattered back to input order |
| Bootstrap | Resamples as `[B, n]` matrices; AUC via vectorized rank statistics |
| Experiment runner | Resumable: finished runs are skipped, so the plan survives notebook disconnects |

## Usage

```bash
pip install -e ".[analysis,dev]"
pytest                                   # offline, CPU, tiny random models (~30 s)
```

Smoke test of the whole pipeline on synthetic data with the same layout:

```bash
python scripts/make_synthetic_data.py --out data/synthetic/posts.csv
for s in prepare_data build_targets run_baselines run_all aggregate; do
  python scripts/$s.py --config configs/synthetic.yaml; done
```

On the real data (column names live in a private, git-ignored
`configs/local.yaml`; see `configs/local.example.yaml`):

```bash
python scripts/prepare_data.py   --config configs/local.yaml   # CPU, once
python scripts/build_targets.py  --config configs/local.yaml   # GPU
python scripts/run_baselines.py  --config configs/local.yaml
python scripts/run_all.py        --config configs/local.yaml   # all stages; resumable
python scripts/aggregate.py      --config configs/local.yaml
python scripts/analyze_topics.py --config configs/local.yaml --methods weak_text weak_multimodal
```

`notebooks/colab.ipynb` runs steps 1–4 on a Colab GPU, reading the prepared
data from and writing outputs to Google Drive.

## Repository layout

```
configs/      default.yaml (methods, plan, hyperparameters) · synthetic.yaml · local.example.yaml
src/finsent/
  data.py         chunked preparation, label separation, categorical indices, hashed splits
  labeling.py     teacher scoring (length-bucketed GPU batches, process pool), PCA weights
  models.py       metadata denoising autoencoder, LoRA FinBERT encoder, sentiment model
  train.py        bucketed batching, training loop, metadata pretraining, prediction
  baselines.py    stacked teachers, TF-IDF + logistic regression
  evaluate.py     AUC / macro-F1 / thresholds, bootstrap and paired bootstrap
  experiment.py   one run = (method, label fraction, seed) -> metrics + predictions
  report.py       results tables, paired tests, label-efficiency and subgroup analyses
  topics.py, ner.py   topic models and entity tools used in the analysis
  synthetic.py    synthetic data with the real layout
scripts/      prepare_data · build_targets · run_baselines · run_experiment · run_all · aggregate · analyze_topics
tests/        unit tests and an end-to-end test of every script
notebooks/    colab.ipynb
```

## Changes from the exploratory version

The 2025 notebooks regressed a FinBERT + metadata model on the teacher
ensemble and evaluated it only against that ensemble. Reviewing them for
release surfaced problems that the current protocol fixes:

* the self-reported stance was part of the metadata inputs (label leakage);
* the metadata reconstruction loss only scored active entries, so predicting
  every entry as active minimized it;
* there was no evaluation against an independent label, no baselines, a
  single seed, and the ensemble weights were fit on all posts.

Numbers from the exploratory version are therefore not reported.

## Limitations

* Without user identifiers or timestamps, the user-disjoint split relies on a
  pseudo-user key; an author whose profile counts changed between posts can map
  to more than one key, so some author overlap may remain. No time-based split
  is possible.
* Self-reported tags exist only for posts whose authors chose to tag them,
  which may be more clearly opinionated than untagged posts.
* Results are for one platform and period.

## License

MIT
