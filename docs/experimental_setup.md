# Experimental setup

Every setting below is in [`configs/default.yaml`](../configs/default.yaml) (section `experiment`). The README
summarizes the setup and the results; this document gives the details.

## 1. Data and splits

- **Data.** One StockTwits export: 106,464 posts after preparation, 18,554 of them (about 17 %) with the poster's
  self-reported Bullish / Bearish tag, which is the label. The tag is never a model input. The export has no posting
  time, so no temporal split is possible.
- **Author-disjoint split.** Train / validation / test = 70 / 10 / 20 % of authors, assigned by a salted hash of the
  author key (salt `finsent-user-t1v2`).
- **Author key.** The export has no user id. Authors are identified by profile fields that are constant per user:
  - `K_cons`: profile categorical fields and asset-class flags;
  - `K_full`: `K_cons` plus activity counts (finer, but a user's counts can change over time).
  - The key is `K_cons`, except that any `K_cons` cluster holding more than 2 % of all posts (for example the pattern
    with every field missing) is split further by `K_full`. This gives 6,547 author clusters. Their size distribution
    is in `results/main/split_diagnostics.json`.
- **Evaluation set.** Test posts with a stance tag: 4,024 posts. Only the report reads them (§10).

| Split | Posts | Labeled |
|---|---|---|
| Train | 73,089 | 12,533 |
| Validation | 12,466 | 1,997 |
| Test | 20,909 | 4,024 |

## 2. Label budgets and validation

- **Budgets.** N ∈ {100, 250, 500, 1k, 2.5k, 5k, 10k, all} labeled training posts; `all` is the 12,533 labeled
  training posts.
- **Sampling.** Class-stratified (proportional). Each seed draws its own sample, and within a seed the budgets are
  nested: each is a prefix of one per-seed permutation.
- **Validation lives inside the budget and is author-disjoint.** Per seed, the training split's authors are shuffled,
  and a prefix of them holding 20 % of the labeled training posts forms the validation-author pool. A budget of N
  posts takes 0.8 N posts from the other authors (training) and 0.2 N from that pool (validation, at least one post
  per class). The README's validation analysis shows why validation must not share authors with training.
- **Large validation split.** The 1,997 labeled posts of the validation split are used only for the re-selection
  analysis (§9), never for the main results, because a low-label setting would not have them.
- **Unlabeled pool.** Text and metadata of all training-split posts: used by stage 1, by the semi-supervised
  reconstruction and by unsupervised preprocessing (TF-IDF vocabulary, metadata scaling). Labels outside the budget
  are never read; validation and test posts are never in the pool.
- **Seeds.** 10 final seeds for N ≤ 500 and 5 otherwise. Selection seeds (0–1) and final seeds (10–19) are disjoint.
  Final seed s uses stage-1 model 10 + (s mod 5).

## 3. Models

The text encoder is FinBERT (`ProsusAI/finbert`) in every neural model.

| Family | Description |
|---|---|
| `sup_text` | supervised fine-tuning, text only |
| `sup_multimodal` | supervised, text + metadata autoencoder (reconstruction on labeled posts only) |
| `sup_multimodal_ss` | as above, with the reconstruction loss also on unlabeled posts (mixed batches; classification loss on labeled posts only) |
| `twostage_text` | stage 1 on the weak target, then supervised, text only |
| `twostage_multimodal` | stage 1 on the weak target, then supervised, text + metadata (the full system) |

- **Weak target.** Zero-shot scores of three teachers (Twitter-RoBERTa, FinBERT, VADER), combined with the weights of
  their first principal component, fitted on training posts without labels.
- **Stage 1.** One fixed label-free recipe for every target: 2 epochs over the training posts, batch 64, learning rate
  5e-4 (LoRA) or 5e-5 (full fine-tuning), no early stopping, last checkpoint. One stage-1 model per (target, mode,
  seed), shared across budgets.
- **Stage 2.** Loads the stage-1 text (and metadata) encoder and re-initializes the classification head. Both stages
  of a model use the same fine-tuning mode.

## 4. Baselines

All baselines see the same label budget and the same in-budget validation posts, and tune their own grid per run on
those posts (the neural models fix one configuration across final seeds, which favours the baselines). Unsupervised
preprocessing is fit on the unlabeled pool, as for the neural models.

| Group | Baselines |
|---|---|
| No labels | the three teachers (zero-shot); PCA-weighted and mean teacher ensembles |
| Labels only | TF-IDF + LR, NB-SVM, linear SVM, metadata + LR, metadata + LightGBM, TF-IDF + metadata + LR |
| Labels + teacher scores | LR on the three teacher scores; TF-IDF + teacher scores + LR |
| Labels + unlabeled text | self-training: TF-IDF + LR, one round of pseudo-labels on a seeded pool of 20,000 unlabeled training posts above a validation-chosen confidence τ ∈ {0.9, 0.95, 0.99} |

The two teacher-score baselines test whether pre-training on teacher targets beats simply feeding the teacher scores to
a classifier; self-training gives the semi-supervised model a semi-supervised comparator.

## 5. Training and tuning

- **Common.** AdamW with linear warm-up; the same maximum training length for every configuration of a family.
- **N > 1k.** Batch 64, at most 8 epochs, validation after every epoch, early stopping with patience 2 on in-budget
  validation AUC, best checkpoint restored.
- **N ≤ 1k.** A fixed schedule of min(300 steps, 20 epochs) at batch 16 and the last checkpoint, because a validation
  set of 20–200 posts is too noisy to stop on.
- **Full labels: 8 configurations per family.**

| Stage | All families | Text models | Models with metadata |
|---|---|---|---|
| A (4) | LoRA lr ∈ {5e-4, 1e-3}; full fine-tuning lr ∈ {5e-5, 1e-4} | | |
| B (4, at the stage-A winner) | | weight decay {0, 0.1} × head dropout {0.1, 0.3} | reconstruction weight α ∈ {0.03, 0.3, 1, 3} (stage A uses α = 0.1, masking 0.15) |

- **Other budgets.** 4 configurations per family: the two best LoRA and the two best full-fine-tuning learning rates of
  the full-label search, with the stage-B values of the full-label winner.
- **Selection.** Mean in-budget validation AUC over selection seeds 0–1; the selected configuration is then trained
  with the final seeds. The linear baselines' grids (C, n-gram range, min_df; LightGBM leaves, learning rate, rounds)
  are at least as large.

## 6. Controls and ablations

**Stage-1 controls** (for `twostage_text`, at the configuration selected at N = 1k, which was tuned for the PCA target
and so slightly favours it):

| Control | Stage-1 objective |
|---|---|
| `shuffled` | MSE to the PCA target permuted across training posts (same distribution, no signal) |
| `dapt` | masked-language-model training (15 % masking, 80/10/10) on the same posts for the same steps and learning rate; the MLM head comes from `bert-base-uncased` when the FinBERT checkpoint lacks one, and is trainable |
| `mean` | MSE to the mean of the three teachers |
| `single` | MSE to the teacher with the largest PCA weight (chosen without labels) |

**Metadata-branch ablations** (for `sup_multimodal`, at its configuration selected at N = 1k): α = 0 (no
reconstruction loss); input masking 0 and 0.3 instead of 0.15; 5 epochs of metadata pre-training.

## 7. Statistics

- **Metric.** Test AUC. Macro-F1 and balanced accuracy at a threshold chosen on in-budget validation are reported
  but not tested.
- **Estimand.** The mean over seeds of single-run test AUC. (Not the AUC of seed-averaged scores: at a budget every
  seed draws different labels, so averaging scores would pool several budgets' worth of labels.)
- **Intervals.** Two-level bootstrap: resample authors (clusters), then seeds; seeds are drawn jointly for A and B
  when both ran on the same seeds (same label samples); 2,000 resamples; percentile 95 % intervals.
- **Multiple comparisons.** Holm correction over the 16 main comparisons (§8).
- **Reading of a comparison.** *A > B* or *A < B*: Holm-adjusted p < 0.05. *Equivalent*: the 90 % interval lies inside
  ±δ with δ = 0.01 AUC (two one-sided tests at 5 %). Otherwise *not significant*. δ is set at 0.01 because cluster
  resampling makes intervals wider than ±0.005, so a smaller margin could never be met.

## 8. Main comparisons

Δ = test AUC of A − test AUC of B. The best model and the best baseline are chosen per budget on in-budget
validation AUC, not on test AUC.

| # | Group | A | B | N |
|---|---|---|---|---|
| 1–3 | Weak pre-training | `twostage_text` | `sup_text` | 250, 1k, all |
| 4–5 | Source of the gain | `twostage_text` | shuffled target / DAPT | 1k |
| 6–7 | Source of the gain | `twostage_text` | teacher mean / best single teacher | 1k |
| 8–10 | Metadata | `sup_multimodal` | `sup_text` | 250, 1k, all |
| 11 | Autoencoder | `sup_multimodal` | α = 0 | 1k |
| 12–13 | Autoencoder | `sup_multimodal_ss` | `sup_multimodal` | 250, 1k |
| 14–16 | Full system | best neural model | best baseline | 250, 1k, all |

## 9. Additional comparisons (outside the Holm correction)

- `twostage_multimodal` − `sup_multimodal` at every budget.
- The stage-1 controls at N = 250.
- The other metadata-branch ablations (masking 0 and 0.3, metadata pre-training).
- **Re-selection on the large validation split** for `sup_text`, `twostage_text` and `sup_multimodal` at 250, 1k and
  all: configurations are chosen on the 1,997 labeled validation posts instead of the in-budget ones (early stopping
  unchanged; extra runs only where the choice differs). This shows how much noisy selection at small budgets costs.

## 10. Running the experiments

1. Author-key and split diagnostics (no models, no labels).
2. Baselines (CPU).
3. Stage-1 models (all targets and controls, both fine-tuning modes, seeds 0–1 and 10–14).
4. Full-label tuning, then tuning at the other budgets (validation only).
5. Final runs, controls, ablations, re-selection.
6. The report, which alone reads the test split.

Commands: `finsent protocol --config CFG diagnose | baselines | weak | tune_a | tune_b | tune_budgets | final |
controls | ablations | oracle | report` (or `make protocol` and `make report`; see `notebooks/colab.ipynb` for
Colab). Each stage is resumable. Before the report, runs compute and print validation AUC only, and the report refuses
to run while any planned run is missing.

An optional replication on a split by post-text hash (`experiment.split.by: text`, reusing the selections) compares
within-author and cross-author generalization; it has not been run.

## 11. Test-set use and compute

- **Earlier analyses.** Exploratory analyses (on a split by post-text hash and on an earlier author-disjoint split)
  were evaluated on their test sets and influenced this setup. The reported results therefore use a new author
  partition (salt `finsent-user-t1v2`), whose test split was scored once, on 2026-12-10, after every run had finished.
- **First full run.** The setup was first run on another partition (salt `finsent-user-t1`) with in-budget validation
  split post by post. Scoring it showed that validation rewarded memorizing authors (README, "Why validation must be
  author-disjoint"). In-budget validation was made author-disjoint and everything was rerun on the new partition,
  with nothing else changed. The first run's results are used only in that analysis (`results/post_level_validation/`).
  The stage-1 controls at N = 250 (§9) were added after the first run.
- **Compute.** About 10 GPU-hours. An NVIDIA A100 trained the first 15 of 28 stage-1 models; the runtime was then
  reclaimed and no A100 was available, so an NVIDIA L4 ran the rest with the same code. Finished models were not
  retrained; GPU type can change floating-point results slightly. The baselines ran on the CPU.

## 12. Limitations

One dataset; the labels are self-reported stance rather than annotated sentiment; author identity is approximated, so
the author-disjoint split and the clustered intervals are approximate; no temporal split; FinBERT is the only encoder;
the PCA-weighted and mean ensembles are almost identical (Spearman 0.99), so comparison 6 has little power.
