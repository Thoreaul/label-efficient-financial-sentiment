# Label-efficient sentiment measurement on financial social media

How well can investor sentiment on StockTwits be measured from what a post says, when few posts carry a
label? This repository studies two ways to reduce the need for labels: **weak supervision** from off-the-shelf
sentiment models (pre-training a FinBERT student on a label-free teacher ensemble), and **author and asset
metadata** fed through a denoising autoencoder. Both are evaluated under a **pre-registered protocol**
([`PLAN.md`](PLAN.md)). The protocol has eight label budgets from 100 posts to all of them, an author-disjoint test
split, the same tuning budget for every method, controls that isolate where a gain comes from, and 16 confirmatory
tests with family-wise error control. The target is the poster's own bullish / bearish tag.

> **Provenance.** Research assistant project at the School of Finance, Shanghai University of Finance and Economics
> (advisor: Prof. Han Ma), started in summer 2025. The exploratory notebooks were turned into this package in
> December 2026, when the evaluation was redesigned as the protocol below. The data are private; the code, the
> protocol and all aggregate results are public.

## Main results

Protocol v2, test split scored once on 2026-12-10. Test posts: 4,024 labeled posts from authors never seen in
training (6,547 author clusters across all splits). AUC is the mean over training seeds of single-run test AUC. Intervals come from a
two-level bootstrap over authors and seeds. Full tables: [`results/tier1_v2/RESULTS_T1.md`](results/tier1_v2/RESULTS_T1.md).

![Test AUC by label budget](results/tier1_v2/figures/budget_curves.png)

**What holds up**

* **The full system (two-stage training + metadata) beats the strongest baseline once all labels are used.** The
  margin is +0.051 AUC [0.016, 0.083], Holm-adjusted p = 0.045. The strongest baseline is TF-IDF + teacher scores in a
  logistic regression. The full system is also the best of all systems at every budget, but at 250 and 1,000 labels
  the margin over the baseline (+0.03) is not significant after correction.
* **Metadata helps at a moderate label budget.** With 1,000 labels, adding metadata to the text model gains
  +0.051 AUC [0.022, 0.083] (p = 0.016). With all labels the gain disappears (+0.003).

**What does not hold up (or cannot be decided)**

* **Weak pre-training alone (text only) is not significantly better than supervised training.** The differences are
  +0.017, +0.026 and +0.011 at 250, 1,000 and all labels; all are inconclusive. The large gain at 250 labels seen in
  protocol v1 (+0.082) did not replicate.
* **The source of any weak-supervision gain is not identified.** At 1,000 labels, the PCA-weighted teacher target does
  no measurably better than a shuffled target, masked-language-model training on the same posts (DAPT), the plain
  mean of the teachers, or the best single teacher.
* **The autoencoder components show no measurable effect.** The reconstruction loss adds +0.003 AUC at 1,000
  labels; also reconstructing unlabeled posts adds +0.013 at 250 and +0.002 at 1,000 labels. None is significant.

**Exploratory analyses (outside the 16 tests)**

* With metadata, two-stage training beats supervised training at all eight budgets, by +0.02 to +0.05 AUC. Every
  95 % interval excludes zero.
* If configurations are selected on the large validation split instead of the small in-budget one, text-only
  two-stage training gains +0.058 [0.028, 0.088] at 250 labels. This suggests the confirmatory H1 tests are limited by
  noisy model selection at small budgets. It does not show that the confirmatory test is wrong; the selection on the
  large validation split is not available in a real low-label setting.

### Confirmatory tests

Holm correction over all 16 tests; δ = 0.01 AUC is the smallest effect of interest. The verdicts are:

* *supported* / *contradicted*: Holm-adjusted p < 0.05;
* *equivalent*: the 90 % interval lies inside ±δ;
* *inconclusive*: neither of the above.

| # | Claim | A | B | Labels | ΔAUC | 95 % CI | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | H1 weak pre-training helps | two-stage, text | supervised, text | 250 | +0.017 | [−0.016, +0.044] | 1.00 | inconclusive |
| 2 | | | | 1,000 | +0.026 | [−0.001, +0.052] | 0.77 | inconclusive |
| 3 | | | | all | +0.011 | [−0.006, +0.029] | 1.00 | inconclusive |
| 4 | H2 …because of the teacher signal | two-stage, text | shuffled target | 1,000 | +0.007 | [−0.016, +0.032] | 1.00 | inconclusive |
| 5 | | | DAPT (MLM) | 1,000 | +0.005 | [−0.016, +0.028] | 1.00 | inconclusive |
| 6 | H3 PCA weighting helps | two-stage, text | mean of teachers | 1,000 | −0.004 | [−0.019, +0.011] | 1.00 | inconclusive |
| 7 | | | best single teacher | 1,000 | −0.008 | [−0.022, +0.005] | 1.00 | inconclusive |
| 8 | H4 metadata helps | supervised, text + meta | supervised, text | 250 | +0.018 | [−0.013, +0.052] | 1.00 | inconclusive |
| 9 | | | | 1,000 | **+0.051** | [+0.022, +0.083] | 0.016 | **supported** |
| 10 | | | | all | +0.003 | [−0.016, +0.023] | 1.00 | inconclusive |
| 11 | H5 reconstruction loss helps | supervised, text + meta | α = 0 | 1,000 | +0.003 | [−0.009, +0.016] | 1.00 | inconclusive |
| 12 | H5 reconstruction on unlabeled posts helps | semi-supervised | supervised | 250 | +0.013 | [−0.005, +0.031] | 1.00 | inconclusive |
| 13 | | | | 1,000 | +0.002 | [−0.014, +0.018] | 1.00 | inconclusive |
| 14 | H6 full system beats the best baseline | two-stage, text + meta | TF-IDF + teachers LR | 250 | +0.029 | [−0.006, +0.060] | 1.00 | inconclusive |
| 15 | | | | 1,000 | +0.033 | [+0.005, +0.059] | 0.28 | inconclusive |
| 16 | | | | all | **+0.051** | [+0.016, +0.083] | 0.045 | **supported** |

For H6, the best system and the best baseline are chosen on in-budget validation AUC. The same pair was chosen at
every budget.

### Test AUC by label budget

| System | 100 | 250 | 500 | 1k | 2.5k | 5k | 10k | all |
|---|---|---|---|---|---|---|---|---|
| Two-stage, text + metadata | **0.670** | **0.710** | **0.722** | **0.751** | **0.779** | **0.788** | **0.812** | **0.826** |
| Two-stage, text | 0.638 | 0.661 | 0.675 | 0.698 | 0.739 | 0.770 | 0.790 | 0.802 |
| Supervised, text + metadata | 0.637 | 0.663 | 0.702 | 0.723 | 0.745 | 0.766 | 0.783 | 0.794 |
| Supervised, text + metadata, semi-supervised AE | 0.642 | 0.675 | 0.684 | 0.725 | 0.737 | 0.763 | 0.782 | 0.799 |
| Supervised, text | 0.601 | 0.644 | 0.653 | 0.672 | 0.696 | 0.734 | 0.762 | 0.791 |
| TF-IDF + teacher scores, LR | 0.660 | 0.681 | 0.688 | 0.718 | 0.740 | 0.756 | 0.768 | 0.776 |
| TF-IDF + metadata, LR | 0.572 | 0.599 | 0.632 | 0.666 | 0.697 | 0.718 | 0.732 | 0.742 |
| TF-IDF, LR | 0.543 | 0.573 | 0.606 | 0.640 | 0.684 | 0.713 | 0.731 | 0.743 |
| Self-training (TF-IDF LR) | 0.542 | 0.571 | 0.603 | 0.640 | 0.683 | 0.713 | 0.731 | 0.743 |
| Teacher scores, LR | 0.658 | 0.673 | 0.675 | 0.682 | 0.682 | 0.683 | 0.684 | 0.685 |
| Metadata only, LightGBM | 0.534 | 0.544 | 0.569 | 0.580 | 0.614 | 0.630 | 0.646 | 0.663 |
| Zero-shot: Twitter-RoBERTa / FinBERT / VADER | 0.680 / 0.638 / 0.545 (no labels) | | | | | | | |
| Zero-shot: teacher ensemble, PCA / mean | 0.654 / 0.652 (no labels) | | | | | | | |

Each neural row is the configuration selected for that budget on in-budget validation AUC. The 10 final seeds
(budgets ≤ 500) or 5 final seeds (larger budgets) each draw their own label sample.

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

**Families.**
* Supervised: text, and text + metadata.
* Semi-supervised: text + metadata, with reconstruction also on unlabeled posts.
* Two-stage: text, and text + metadata.

**Baselines.**
* Zero-shot (no labels): the three teachers, and their mean and PCA ensembles.
* Supervised on the same labels: TF-IDF (word and character n-grams) with logistic regression, NB-SVM, linear SVM,
  metadata with logistic regression or LightGBM, TF-IDF + metadata, teacher scores, TF-IDF + teacher scores, and
  self-training.

Each baseline tunes its own grid per run on the same in-budget validation posts.

## Evaluation protocol

The full protocol and its rationale are in [`PLAN.md`](PLAN.md), written before the first protocol run; §11 logs
every later deviation. In brief:

* **Split.** Authors are disjoint across train / validation / test (70 / 10 / 20). The export has no user id, so
  authors are identified by profile fields that are constant per user. Very large clusters (more than 2 % of posts)
  are split further by activity counts. The partition is salted, so the test posts of earlier analyses stay unseen.
* **Label budgets.** N ∈ {100, 250, 500, 1k, 2.5k, 5k, 10k, all} labeled training posts.
  * Draws are class-stratified and nested across budgets.
  * Each seed draws its own sample.
  * 20 % of each budget is validation, from authors disjoint from the budget's training posts.
* **Matched tuning.**
  * Stage A: fine-tuning mode × learning rate. Stage B: weight decay × dropout for text models, the reconstruction
    weight α for metadata models.
  * Configurations are selected on two selection seeds, then rerun with fresh final seeds (5, or 10 for budgets of
    500 or fewer).
  * Small budgets train for a fixed number of steps; larger ones use early stopping on validation.
* **Controls for H2/H3.** The stage-1 target is replaced by a shuffled target, by DAPT (masked-language-model
  training for the same number of steps), by the plain mean of the teachers, or by the best single teacher.
* **Inference.** The estimand is the expected AUC of a single training run. The bootstrap resamples authors (clusters)
  and seeds, with the seed draws paired across systems. The 16 confirmatory tests are Holm-corrected, and equivalence
  is tested with TOST at δ = 0.01.
* **One look at the test split.** Only `finsent protocol report` reads test predictions. It refuses to run while any
  planned run is missing. Before the report, every stage computes and prints validation AUC only.

## Protocol history

**Protocol v1** (partition salt `finsent-user-t1`) was run first, and its test split was scored once on 2026-12-07.
That scoring revealed a design flaw.

* **The flaw.** The validation posts inside each budget came from the same authors as the budget's training posts,
  while the test split is author-disjoint. Validation therefore rewarded memorizing authors.
* **Example.** A metadata-only LightGBM reached 0.909 validation AUC but 0.628 test AUC. It was chosen as the "best
  baseline" at N = all, which invalidated v1's test 16.

**Protocol v2** changes only this: in-budget validation is author-disjoint. To keep the test posts unseen, v2 uses a
fresh partition (salt `finsent-user-t1v2`). Grids, seeds, budgets, tests and δ are unchanged. v1's results are kept
and listed in the [appendix](#appendix-protocol-v1-results).

## Repository layout

```
src/finsent/
  data/          schema.py · prepare.py (raw CSV -> posts) · splits.py (splits, author keys, label budgets)
                 loading.py · synthetic.py (posts with the real export's layout)
  teachers.py    zero-shot teacher scores, PCA-weighted weak target
  models.py      FinBERT encoder (LoRA / full), metadata denoising autoencoder, SentimentModel
  training.py    length-bucketed batching, training loop, prediction
  stats.py       AUC, clustered two-level bootstrap, Holm correction, verdicts
  protocol/      design.py (families, budgets, seeds, specs, selection) · context.py (split, targets)
                 neural.py (stage 1 / stage 2 runs) · baselines.py · report.py (scores the test split)
                 stages.py (resumable stage sequence)
  cli.py         `finsent` command
configs/         default.yaml (all settings behind the results) · synthetic.yaml (smoke run)
                 local.example.yaml (template for the private config)
notebooks/       colab.ipynb (runs the protocol on a Colab GPU with data on Google Drive)
results/         aggregate results of protocol v2 and v1 (tables, figure, split diagnostics)
scripts/         thin wrappers around the CLI
tests/           unit tests and an end-to-end protocol run on synthetic data (offline, CPU)
PLAN.md          pre-registered protocol and deviations log
```

## Reproducing

```bash
pip install -e ".[dev]"
pytest -q            # ~2 min on CPU: unit tests + the whole protocol on synthetic data with tiny offline models
make smoke           # whole protocol on synthetic data with the real checkpoints and a reduced design (GPU)
```

On the real data, the dataset's column names live in a private, git-ignored config (copy
`configs/local.example.yaml` to `configs/local.yaml`):

```bash
finsent prepare  --config configs/local.yaml          # raw CSV -> prepared posts (CPU, once)
finsent targets  --config configs/local.yaml          # teacher scores and weak target (GPU, once)
make protocol CFG=configs/local.yaml                  # every stage before the report; resumable
make report   CFG=configs/local.yaml                  # scores the test split once
```

`notebooks/colab.ipynb` runs the same steps on a Colab GPU. Prepared data and outputs stay on Google Drive.

**Compute.** Protocol v2 took about 10 GPU-hours.
* An A100 trained the first 15 of 28 stage-1 models.
* The A100 runtime was then reclaimed and no A100 was available, so an NVIDIA L4 ran the rest (about 9 hours), with
  the same code. Finished models were not retrained.
* The baselines ran on the CPU.

**Determinism.** Each run is seeded. On the same hardware and library versions, two CPU runs of the whole protocol
on synthetic data gave identical outputs. Across GPU types, floating-point results can differ slightly.

**Code version.** The reported results were produced at commit `f367486` (git tag `tier1-v2`). The code was then
reorganized without changing any algorithm, setting or output format. On synthetic data every protocol output is
identical before and after (PLAN.md §11). The exploratory pipeline of the earlier analyses is preserved at the tag
`exploratory-final`.

## Data availability

The StockTwits export belongs to the advisor's group and cannot be shared, so it is not in this repository. Column
names are kept out of the repository too. [`data/README.md`](data/README.md) describes the expected input layout, and
`finsent synthetic` writes a synthetic file with that layout. Everything under `results/` is an aggregate: metrics,
confidence intervals, cluster-size statistics and the teacher-ensemble weights.

## Limitations

* **Single dataset.** Results come from one StockTwits export.
* **Labels.** The labels are self-reported stance, not annotated sentiment, and only about 17 % of posts carry one.
* **Approximate authors.** Author identity is approximated, so the author-disjoint split and the clustered inference
  are approximate too.
* **No temporal split.** The export has no posting time.
* **Single backbone.** FinBERT is the only text encoder in the protocol.
* **Low power for H3 by design.** The PCA-weighted and mean ensembles are almost identical (Spearman 0.99).
* **Replication not yet run.** The text-hash replication planned in PLAN.md (D2) has not been run.

## Appendix: protocol v1 results

Partition salt `finsent-user-t1`, with in-budget validation split by post. Test split scored once on 2026-12-07.
These results are superseded by v2 because of the flaw described above.

| # | Claim | Labels | ΔAUC | Verdict (Holm) |
|---|---|---|---|---|
| 1–3 | H1 two-stage vs supervised (text) | 250 / 1k / all | +0.082 / +0.003 / +0.018 | supported / inconclusive / inconclusive |
| 4–5 | H2 vs shuffled / DAPT | 1k | +0.007 / −0.013 | inconclusive |
| 6–7 | H3 vs mean / single teacher | 1k | +0.000 / +0.016 | inconclusive |
| 8–10 | H4 metadata vs text | 250 / 1k / all | +0.041 / +0.025 / +0.006 | supported / supported / inconclusive |
| 11 | H5 α vs 0 | 1k | −0.001 | inconclusive |
| 12–13 | H5 semi-supervised AE | 250 / 1k | +0.015 / −0.000 | inconclusive / equivalent |
| 14–16 | H6 best system vs best baseline | 250 / 1k / all | −0.006 / +0.004 / (invalid) | inconclusive / inconclusive / — |

In v1, the full system's test AUC was 0.659 / 0.707 / 0.749 / 0.825 / 0.830 at 100 / 250 / 1k / 10k / all labels.

## Citation

See [`CITATION.cff`](CITATION.cff). License: MIT.
