# Label-efficient sentiment measurement on financial social media

How well can investor sentiment on StockTwits be measured from what a post says when few posts carry a label? This
repository studies two ways to need fewer labels:

* **Weak supervision.** A FinBERT student is first trained, without labels, on a PCA-weighted ensemble of three
  off-the-shelf sentiment models (Twitter-RoBERTa, FinBERT, VADER), then fine-tuned on the labeled posts.
* **Author and asset metadata.** Profile and asset fields enter through a denoising autoencoder next to the text
  encoder.

The target is the poster's own Bullish / Bearish tag. Models are compared at eight label budgets, from 100 posts to
all 12,533 labeled training posts, on a test set of authors never seen in training. Every method gets the same
tuning budget, controls isolate where a gain comes from, and the 16 main comparisons are Holm-corrected.

**Findings.**
* The full system (two-stage training + metadata) has the highest test AUC of the trained models at every budget,
  and with all labels it beats the strongest baseline (TF-IDF + teacher scores) by **+0.051 AUC** [0.016, 0.083],
  Holm-adjusted p = 0.045.
* Metadata helps at a moderate budget: **+0.051 AUC** [0.022, 0.083] with 1,000 labels (p = 0.016); the gain vanishes
  with all labels.
* Weak pre-training of a text-only model is not significantly better than supervised training, and the controls
  cannot show that its gain comes from the teacher signal.
* Validation must be author-disjoint too: with post-level validation, a metadata-only model scored 0.909 validation
  AUC but 0.628 test AUC, and was selected as the best baseline.

> **Provenance.** Research assistant project at the School of Finance, Shanghai University of Finance and Economics
> (advisor: Prof. Han Ma), started in summer 2025. The exploratory notebooks were turned into this package in December
> 2026. The data are private; the code and all aggregate results are public.

## Results

Test set: 4,024 labeled posts from authors not seen in training (6,547 author clusters across all splits). Test AUC is
the mean over training seeds of single-run AUC: 10 seeds for budgets up to 500 labels, 5 above. Intervals are 95 %
intervals from a two-level bootstrap over authors and seeds. Full tables with standard deviations, F1 and balanced
accuracy: [`results/main/RESULTS.md`](results/main/RESULTS.md).

### Test AUC by label budget

![Test AUC against the number of labeled posts for five models](results/main/figures/label_efficiency.png)

*Figure 1. Test AUC against the label budget. Points: mean over seeds; bars: 95 % intervals. Blue: two-stage
training; orange: supervised; filled markers: text + metadata; open markers: text only. Dashed: the strongest
baseline. Dotted: the best zero-shot teacher, which needs no labels.*

| Model | 100 | 250 | 500 | 1k | 2.5k | 5k | 10k | all |
|---|---|---|---|---|---|---|---|---|
| *Neural models (FinBERT)* | | | | | | | | |
| Two-stage, text + metadata | **0.670** | **0.710** | **0.722** | **0.751** | **0.779** | **0.788** | **0.812** | **0.826** |
| Two-stage, text | 0.638 | 0.661 | 0.675 | 0.698 | 0.739 | 0.770 | 0.790 | 0.802 |
| Supervised, text + metadata | 0.637 | 0.663 | 0.702 | 0.723 | 0.745 | 0.766 | 0.783 | 0.794 |
| Semi-supervised, text + metadata | 0.642 | 0.675 | 0.684 | 0.725 | 0.737 | 0.763 | 0.782 | 0.799 |
| Supervised, text | 0.601 | 0.644 | 0.653 | 0.672 | 0.696 | 0.734 | 0.762 | 0.791 |
| *Baselines trained on the budget* | | | | | | | | |
| TF-IDF + teacher scores + LR | 0.660 | 0.681 | 0.688 | 0.718 | 0.740 | 0.756 | 0.768 | 0.776 |
| Teacher scores + LR | 0.658 | 0.673 | 0.675 | 0.682 | 0.682 | 0.683 | 0.684 | 0.685 |
| TF-IDF + metadata + LR | 0.572 | 0.599 | 0.632 | 0.666 | 0.697 | 0.718 | 0.732 | 0.742 |
| TF-IDF + LR | 0.543 | 0.573 | 0.606 | 0.640 | 0.684 | 0.713 | 0.731 | 0.743 |
| Self-training (TF-IDF + LR) | 0.542 | 0.571 | 0.603 | 0.640 | 0.683 | 0.713 | 0.731 | 0.743 |
| Metadata + LightGBM | 0.534 | 0.544 | 0.569 | 0.580 | 0.614 | 0.630 | 0.646 | 0.663 |
| *Zero-shot (no labels)* | | | | | | | | |
| Twitter-RoBERTa / FinBERT / VADER | 0.680 / 0.638 / 0.545 | | | | | | | |
| Teacher ensemble, PCA weights / mean | 0.654 / 0.652 | | | | | | | |

Bold: highest trained model per budget. With 100 labels, the zero-shot Twitter-RoBERTa (0.680) is still slightly
ahead; from 250 labels on, the full system is above every zero-shot model. NB-SVM, linear SVM and metadata + LR are in
the full tables.

### Main comparisons

![Differences in test AUC with 95 % intervals for the 16 main comparisons](results/main/figures/comparisons.png)

*Figure 2. Difference in test AUC (A − B) for the 16 main comparisons, with 95 % intervals. Filled: Holm-adjusted
p < 0.05. Grey band: ±0.01 AUC, the smallest effect of interest.*

| # | Group | Comparison (A vs B) | N | ΔAUC | 95 % CI | p (Holm) |
|---|---|---|---|---|---|---|
| 1 | Weak pre-training | two-stage vs supervised (text) | 250 | +0.017 | [−0.016, +0.044] | 1.00 |
| 2 | | | 1k | +0.026 | [−0.001, +0.052] | 0.77 |
| 3 | | | all | +0.011 | [−0.006, +0.029] | 1.00 |
| 4 | Source of the gain | teacher target vs shuffled target | 1k | +0.007 | [−0.016, +0.032] | 1.00 |
| 5 | | teacher target vs DAPT | 1k | +0.005 | [−0.016, +0.028] | 1.00 |
| 6 | | PCA weights vs teacher mean | 1k | −0.004 | [−0.019, +0.011] | 1.00 |
| 7 | | PCA weights vs best single teacher | 1k | −0.008 | [−0.022, +0.005] | 1.00 |
| 8 | Metadata | text + metadata vs text (supervised) | 250 | +0.018 | [−0.013, +0.052] | 1.00 |
| 9 | | | 1k | **+0.051** | [+0.022, +0.083] | **0.016** |
| 10 | | | all | +0.003 | [−0.016, +0.023] | 1.00 |
| 11 | Autoencoder | reconstruction loss vs none | 1k | +0.003 | [−0.009, +0.016] | 1.00 |
| 12 | | + unlabeled reconstruction vs labeled only | 250 | +0.013 | [−0.005, +0.031] | 1.00 |
| 13 | | | 1k | +0.002 | [−0.014, +0.018] | 1.00 |
| 14 | Full system | full system vs best baseline | 250 | +0.028 | [−0.006, +0.059] | 1.00 |
| 15 | | | 1k | +0.033 | [+0.005, +0.058] | 0.28 |
| 16 | | | all | **+0.051** | [+0.016, +0.083] | **0.045** |

The best model and the best baseline are chosen per budget on in-budget validation AUC; the same pair (two-stage,
text + metadata vs TF-IDF + teacher scores + LR) was chosen at every budget. No comparison is significantly negative,
and none is shown equivalent (90 % interval inside ±0.01).

**Reading the results.**
* **Metadata carries the gains.** Adding metadata helps most at a moderate budget (comparison 9). Combined with
  two-stage training it beats the supervised multimodal model at every budget by +0.02 to +0.05 AUC, with every 95 %
  interval above zero (an additional comparison, outside the Holm correction).
* **Weak pre-training alone is not established.** Its point estimates are positive (1–3), but no interval excludes
  zero, and at 1k labels the teacher target does no measurably better than a shuffled target, DAPT on the same posts,
  the plain teacher mean or the best single teacher (4–7). So the experiments do not show that the teacher signal,
  rather than extra training on in-domain text, causes any gain.
* **The autoencoder components show no measurable effect** (11–13).
* **Model selection is the bottleneck at small budgets.** If configurations are chosen on the 1,997 labeled posts of
  the large validation split instead of the 50–200 validation posts inside a small budget, text-only two-stage
  training gains +0.058 AUC [0.028, 0.088] over supervised training at 250 labels. A real low-label setting would not
  have that validation set, so this is an upper bound, not a result.

### Why validation must be author-disjoint

![Validation AUC minus test AUC by budget under post-level and author-disjoint validation](results/analysis/validation_gap.png)

*Figure 3. In-budget validation AUC minus test AUC, by budget. (a) A first full run with the validation posts of each
budget drawn post by post, so that they share authors with its training posts. (b) The main results, with
author-disjoint validation. The two runs use different author partitions; the test split is author-disjoint in both.*

Posts by one author are similar, and the test set contains only new authors. When the validation posts inside a
budget share authors with its training posts, validation rewards memorizing authors (Figure 3a):

* The gap between validation and test AUC grows with the budget, as more posts per author enter training: for
  metadata + LightGBM it reaches 0.28 (0.909 validation vs 0.628 test AUC with all labels), for TF-IDF + LR about
  0.13.
* Selection then fails: with all labels, metadata + LightGBM had the highest validation AUC of every model and was
  chosen as the best baseline, although its test AUC was the second lowest of all models.

With author-disjoint validation (Figure 3b) the gap stays below 0.08 for these models from 250 labels on (at 100 labels
the validation set has only 20 posts), and it does not grow with the budget. All main results use author-disjoint validation. The first run's results are kept in
[`results/post_level_validation/`](results/post_level_validation/RESULTS.md). Its weak-pre-training gain at 250
labels (+0.082) was not reproduced in the main results (+0.017), a further sign of how much selection noise can move a
small-budget comparison.

## Method

```
 raw export ──finsent prepare──► posts: text · self-reported stance (label, never an input) · metadata
                                   │
 teachers (zero-shot) ─┬─ Twitter-RoBERTa ─┐
                       ├─ FinBERT ─────────┼─ PCA weights (training posts) ─► weak target ∈ [−1, 1]
                       └─ VADER ───────────┘
 model
   text ─────► FinBERT (LoRA or full fine-tuning) ─► [CLS] ───────────┐
                                                                      ├─► LayerNorm ─► MLP ─► score
   metadata ─► embeddings + MLP ─► z ─► decoder ─► masked             │
               (denoising autoencoder)   reconstruction loss          │
                                     └────────────────────────────────┘
 training
   stage 1 (weak)   MSE(tanh(score), weak target) on all training posts       + α · reconstruction
   stage 2          BCE(score, stance) on the labeled posts of the budget      + α · reconstruction
                    (classification head re-initialized; stage-1 encoder weights loaded)
   supervised       stage 2 from the pretrained encoder
```

**Models.** Supervised (text; text + metadata), semi-supervised (text + metadata, with reconstruction also on
unlabeled posts) and two-stage (text; text + metadata).

**Baselines.** Zero-shot: the three teachers and their PCA-weighted and mean ensembles. Trained on the same labels:
TF-IDF (word and character n-grams) + logistic regression, NB-SVM, linear SVM, metadata + logistic regression or
LightGBM, TF-IDF + metadata, teacher scores, TF-IDF + teacher scores, and self-training. Each baseline tunes its own
grid per run on the same in-budget validation posts.

## Experimental setup

Details and every setting: [`docs/experimental_setup.md`](docs/experimental_setup.md). In brief:

* **Split.** Authors are disjoint across train / validation / test (70 / 10 / 20 %). The export has no user id, so
  authors are identified by profile fields that are constant per user; clusters holding more than 2 % of posts are
  split further by activity counts.
* **Label budgets.** N ∈ {100, 250, 500, 1k, 2.5k, 5k, 10k, all}, class-stratified, nested across budgets, drawn anew
  for each seed. 20 % of each budget is validation, from authors disjoint from the budget's training posts.
* **Matched tuning.** Stage A: fine-tuning mode × learning rate; stage B: weight decay × dropout for text models, the
  reconstruction weight α for metadata models. Configurations are selected on two selection seeds and rerun with
  fresh final seeds. Small budgets train for a fixed number of steps; larger ones stop early on validation.
* **Controls.** The stage-1 target is replaced by a shuffled target, by DAPT (masked-language-model training for the
  same steps), by the plain teacher mean, or by the best single teacher.
* **Statistics.** The estimand is the expected test AUC of a single training run. The bootstrap resamples authors
  and seeds, pairing seeds across models. The 16 main comparisons are Holm-corrected; δ = 0.01 AUC is the smallest
  effect of interest for equivalence.
* **Test set.** Only `finsent protocol report` reads test predictions, and it refuses to run while any planned run is
  missing. The test split of the reported partition was scored once, after every run had finished.

## Repository layout

```
src/finsent/
  data/          schema.py · prepare.py (raw CSV -> posts) · splits.py (splits, author keys, label budgets)
                 loading.py · synthetic.py (posts with the real export's layout)
  teachers.py    zero-shot teacher scores, PCA-weighted weak target
  models.py      FinBERT encoder (LoRA / full), metadata denoising autoencoder, SentimentModel
  training.py    length-bucketed batching, training loop, prediction
  stats.py       AUC, clustered two-level bootstrap, Holm correction
  protocol/      design.py (models, budgets, seeds, specs, selection) · context.py (split, targets)
                 neural.py (stage 1 / stage 2 runs) · baselines.py · report.py (scores the test split)
                 figures.py · stages.py (resumable stage sequence)
  cli.py         `finsent` command
configs/         default.yaml (all settings behind the results) · synthetic.yaml (smoke run)
                 local.example.yaml (template for the private config)
docs/            experimental_setup.md
notebooks/       colab.ipynb (runs the experiments on a Colab GPU with data on Google Drive)
results/         main/ (reported results) · post_level_validation/ (first run) · analysis/ (Figure 3)
scripts/         thin wrappers around the CLI · make_figures.py (figures from the published tables)
tests/           unit tests and an end-to-end run on synthetic data (offline, CPU)
```

## Reproducing

```bash
pip install -e ".[dev]"
pytest -q            # ~2 min on CPU: unit tests + every stage on synthetic data with tiny offline models
make smoke           # every stage on synthetic data with the real checkpoints and a reduced design (GPU)
python scripts/make_figures.py --validation-gap      # redraw the figures from results/ (no data needed)
```

On the real data, the dataset's column names live in a private, git-ignored config (copy
`configs/local.example.yaml` to `configs/local.yaml`):

```bash
finsent prepare  --config configs/local.yaml          # raw CSV -> prepared posts (CPU, once)
finsent targets  --config configs/local.yaml          # teacher scores and weak target (GPU, once)
make protocol CFG=configs/local.yaml                  # every stage before the report; resumable
make report   CFG=configs/local.yaml                  # scores the test split
```

`notebooks/colab.ipynb` runs the same steps on a Colab GPU, with prepared data and outputs on Google Drive.

**Compute.** About 10 GPU-hours: an NVIDIA A100 trained the first 15 of 28 stage-1 models, then the runtime was
reclaimed and an NVIDIA L4 ran the rest with the same code. The baselines ran on the CPU.

**Determinism.** Each run is seeded. On the same hardware and library versions, two CPU runs of every stage on
synthetic data gave identical outputs. Across GPU types, floating-point results can differ slightly.

**Code version.** The models were trained at commit `f367486` (git tag `tier1-v2`). The code was then reorganized and
the report rewritten without changing any algorithm or setting; on synthetic data the per-run outputs are identical
before and after, and the reported tables were regenerated from the stored predictions with the current code. The
exploratory pipeline of the earlier analyses is preserved at the tag `exploratory-final`.

## Data availability

The StockTwits export belongs to the advisor's group and cannot be shared, so it is not in this repository. Column
names are kept out of the repository too. [`data/README.md`](data/README.md) describes the expected input layout, and
`finsent synthetic` writes a synthetic file with that layout. Everything under `results/` is an aggregate: metrics,
confidence intervals, cluster-size statistics and the teacher-ensemble weights.

## Limitations

* **Single dataset.** Results come from one StockTwits export.
* **Labels.** The labels are self-reported stance, not annotated sentiment, and only about 17 % of posts carry one.
* **Approximate authors.** Author identity is approximated, so the author-disjoint split and the clustered intervals
  are approximate too.
* **No temporal split.** The export has no posting time.
* **Single backbone.** FinBERT is the only text encoder; no large-language-model baseline is included.
* **Low power for comparison 6.** The PCA-weighted and mean ensembles are almost identical (Spearman 0.99).

## Citation

See [`CITATION.cff`](CITATION.cff). License: MIT.
